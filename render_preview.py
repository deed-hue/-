#!/usr/bin/env python3
"""用纯 Python 软件光栅化渲染大树模型的预览图（无需 GPU / 三方渲染器）。

用法:  python3 render_preview.py [输出文件] [方位角(度)]
默认输出 model/preview.png
"""

import os
import sys
import math
import numpy as np
from PIL import Image

import generate_tree as gt


def look_at(eye, target, up):
    f = gt.normalize(target - eye)
    r = gt.normalize(np.cross(f, up))
    u = np.cross(r, f)
    return np.stack([r, u, -f]), eye


def render(width=1600, height=1200, azimuth_deg=25.0):
    bark, leaves = gt.build_tree()
    bark_tex = gt.make_bark_texture()
    leaf_tex = gt.make_leaf_texture()

    # --- 相机 ---
    az = math.radians(azimuth_deg)
    eye = np.array([math.sin(az) * 21.5, 6.2, math.cos(az) * 21.5])
    target = np.array([0.0, 5.6, 0.0])
    R, eye = look_at(eye, target, np.array([0.0, 1.0, 0.0]))
    fov = math.radians(42)
    fy = (height / 2) / math.tan(fov / 2)

    light = gt.normalize(np.array([-0.45, 0.8, 0.4]))

    # --- 背景：天空渐变 + 地面 ---
    color = np.zeros((height, width, 3), dtype=float)
    ys = np.linspace(0, 1, height)[:, None]
    sky_top = np.array([132.0, 175.0, 224.0])
    sky_bot = np.array([214.0, 228.0, 238.0])
    color[:] = sky_top + (sky_bot - sky_top) * (ys ** 1.3)[..., None]
    zbuf = np.full((height, width), np.inf, dtype=np.float32)

    def project(pts):
        pc = (pts - eye) @ R.T
        z = -pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = width / 2 + pc[:, 0] * fy / np.maximum(z, 1e-6)
            sy = height / 2 - pc[:, 1] * fy / np.maximum(z, 1e-6)
        return sx, sy, z

    def raster_mesh(V, F, UV, N, tex, alpha_test=False, double_sided=False,
                    ao_center=None, tint=None):
        Va = np.asarray(V, dtype=float)
        UVa = np.asarray(UV, dtype=float)
        Na = np.asarray(N, dtype=float)
        sx, sy, z = project(Va)
        th, tw = tex.shape[0], tex.shape[1]
        for (a, b, c) in F:
            idx = (a, b, c)
            zz = z[list(idx)]
            if np.any(zz < 0.3):
                continue
            xs_ = sx[list(idx)]
            ys_ = sy[list(idx)]
            x0, x1 = int(max(0, xs_.min())), int(min(width - 1, math.ceil(xs_.max())))
            y0, y1 = int(max(0, ys_.min())), int(min(height - 1, math.ceil(ys_.max())))
            if x1 < x0 or y1 < y0:
                continue
            # 边函数
            d = (xs_[1] - xs_[0]) * (ys_[2] - ys_[0]) - (xs_[2] - xs_[0]) * (ys_[1] - ys_[0])
            if abs(d) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                                 np.arange(y0, y1 + 1) + 0.5)
            w0 = ((xs_[1] - gx) * (ys_[2] - gy) - (xs_[2] - gx) * (ys_[1] - gy)) / d
            w1 = ((xs_[2] - gx) * (ys_[0] - gy) - (xs_[0] - gx) * (ys_[2] - gy)) / d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                continue
            # 透视校正插值
            iw = 1.0 / zz
            denom = w0 * iw[0] + w1 * iw[1] + w2 * iw[2]
            zi = 1.0 / denom
            zregion = zbuf[y0:y1 + 1, x0:x1 + 1]
            vis = inside & (zi < zregion)
            if not vis.any():
                continue
            uvs = UVa[list(idx)]
            u = (w0 * uvs[0, 0] * iw[0] + w1 * uvs[1, 0] * iw[1] + w2 * uvs[2, 0] * iw[2]) * zi
            v = (w0 * uvs[0, 1] * iw[0] + w1 * uvs[1, 1] * iw[1] + w2 * uvs[2, 1] * iw[2]) * zi
            px = (u % 1.0 * (tw - 1)).astype(int)
            py = ((1.0 - v % 1.0) * (th - 1)).astype(int)
            texel = tex[py, px]
            if alpha_test:
                vis = vis & (texel[..., 3] > 120)
                if not vis.any():
                    continue
            # 法线插值 + 兰伯特光照
            nrm = Na[list(idx)]
            nx = w0 * nrm[0, 0] + w1 * nrm[1, 0] + w2 * nrm[2, 0]
            ny = w0 * nrm[0, 1] + w1 * nrm[1, 1] + w2 * nrm[2, 1]
            nz = w0 * nrm[0, 2] + w1 * nrm[1, 2] + w2 * nrm[2, 2]
            ln = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
            ndl = (nx * light[0] + ny * light[1] + nz * light[2]) / ln
            if double_sided:
                ndl = np.abs(ndl)
            else:
                ndl = np.maximum(ndl, 0.0)
            shade = 0.38 + 0.72 * ndl
            base = texel[..., :3].astype(float)
            if tint is not None:
                base = base * tint
            if ao_center is not None:
                # 简单环境光遮蔽：靠近树冠中心的叶子更暗
                wx = w0 * Va[a, 0] + w1 * Va[b, 0] + w2 * Va[c, 0]
                wy_ = w0 * Va[a, 1] + w1 * Va[b, 1] + w2 * Va[c, 1]
                wz = w0 * Va[a, 2] + w1 * Va[b, 2] + w2 * Va[c, 2]
                dist = np.sqrt((wx - ao_center[0]) ** 2 + (wy_ - ao_center[1]) ** 2
                               + (wz - ao_center[2]) ** 2)
                ao = np.clip(dist / 5.5, 0.45, 1.0)
                shade = shade * ao
            out = np.clip(base * shade[..., None], 0, 255)
            region = color[y0:y1 + 1, x0:x1 + 1]
            region[vis] = out[vis]
            zregion[vis] = zi[vis]

    # --- 地面（大圆盘，草地色 + 树冠投影) ---
    print("渲染地面 ...")
    gsz, gres = 40.0, 24
    gxs = np.linspace(-gsz, gsz, gres)
    gV, gF, gUV, gN = [], [], [], []
    for i, zw in enumerate(gxs):
        for j, xw in enumerate(gxs):
            gV.append([xw, 0.0, zw])
            gUV.append([j / (gres - 1) * 12, i / (gres - 1) * 12])
            gN.append([0.0, 1.0, 0.0])
    for i in range(gres - 1):
        for j in range(gres - 1):
            a = i * gres + j
            gF.append((a, a + 1, a + gres + 1))
            gF.append((a, a + gres + 1, a + gres))
    rng = np.random.default_rng(3)
    grass = gt.fbm(256, 256, 9, 9, 4, rng)
    g_tex = np.zeros((256, 256, 3))
    g_lo, g_hi = np.array([84.0, 112.0, 58.0]), np.array([126.0, 152.0, 82.0])
    g_tex[:] = g_lo + (g_hi - g_lo) * grass[..., None]
    g_tex = np.clip(g_tex + rng.normal(0, 5, (256, 256, 1)), 0, 255).astype(np.uint8)
    # 树影：把地面顶点靠近树干处压暗（通过 tint 无法逐点做，改为烘焙到纹理采样即可近似）
    raster_mesh(gV, gF, gUV, gN, g_tex)

    # 树冠投影（柔和暗斑），直接在颜色缓冲上叠加
    shx, shy, shz = project(np.array([[1.2, 0.01, 1.0]]))
    print("渲染树干与树枝 ...")
    raster_mesh(bark.v, bark.f, bark.vt, bark.vn, bark_tex)
    print(f"渲染树叶 ({len(leaves.f)} 面) ...")
    raster_mesh(leaves.v, leaves.f, leaves.vt, leaves.vn, leaf_tex,
                alpha_test=True, double_sided=True, ao_center=(0.5, 7.5, 0.0))

    return np.clip(color, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(gt.OUT_DIR, "preview.png")
    azi = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
    img = render(azimuth_deg=azi)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Image.fromarray(img).save(out)
    print(f"预览图已保存: {out}")
