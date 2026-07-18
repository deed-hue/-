#!/usr/bin/env python3
"""程序化生成一棵大树的三维模型。

输出 (model/ 目录):
  tree.obj          — 三维网格（树干、树枝、树叶），带 UV 与法线
  tree.mtl          — 材质定义（树皮 / 树叶）
  bark_texture.png  — 程序生成的树皮纹理（可平铺）
  leaf_texture.png  — 程序生成的叶簇纹理（带透明通道）

用法:  python3 generate_tree.py
"""

import os
import math
import numpy as np

RNG = np.random.default_rng(20260718)
UP = np.array([0.0, 1.0, 0.0])

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


# ---------------------------------------------------------------------------
# 网格容器
# ---------------------------------------------------------------------------
class Mesh:
    def __init__(self):
        self.v = []    # 顶点坐标
        self.vt = []   # UV
        self.vn = []   # 法线
        self.f = []    # 三角面: [(vi, ti, ni) * 3]

    def add_vertex(self, p, uv, n):
        self.v.append(tuple(p))
        self.vt.append(tuple(uv))
        self.vn.append(tuple(n))
        return len(self.v) - 1

    def add_tri(self, a, b, c):
        self.f.append((a, b, c))


# ---------------------------------------------------------------------------
# 沿路径的平行传输标架（避免管状体扭曲）
# ---------------------------------------------------------------------------
def parallel_frames(pts):
    n = len(pts)
    T = []
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        T.append(normalize(t))
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(T[0], ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    N = [normalize(np.cross(T[0], ref))]
    for i in range(1, n):
        axis = np.cross(T[i - 1], T[i])
        s = np.linalg.norm(axis)
        prev = N[-1]
        if s < 1e-9:
            cur = prev
        else:
            axis = axis / s
            cosang = np.clip(np.dot(T[i - 1], T[i]), -1.0, 1.0)
            sinang = s
            cur = (prev * cosang + np.cross(axis, prev) * sinang
                   + axis * np.dot(axis, prev) * (1.0 - cosang))
        cur = normalize(cur - T[i] * np.dot(cur, T[i]))
        N.append(cur)
    B = [normalize(np.cross(T[i], N[i])) for i in range(n)]
    return T, N, B


# ---------------------------------------------------------------------------
# 沿路径生成锥形管状网格（树干 / 树枝）
# ---------------------------------------------------------------------------
def add_tube(mesh, pts, radii, radial, uv_scale=1.2, close_tip=True):
    pts = [np.asarray(p, dtype=float) for p in pts]
    T, N, B = parallel_frames(pts)
    arclen = [0.0]
    for i in range(1, len(pts)):
        arclen.append(arclen[-1] + np.linalg.norm(pts[i] - pts[i - 1]))

    rows = []
    for i, p in enumerate(pts):
        row = []
        for j in range(radial + 1):
            ang = 2.0 * math.pi * j / radial
            d = math.cos(ang) * N[i] + math.sin(ang) * B[i]
            vtx = p + radii[i] * d
            uv = (j / radial, arclen[i] * uv_scale)
            row.append(mesh.add_vertex(vtx, uv, d))
        rows.append(row)

    for i in range(len(pts) - 1):
        for j in range(radial):
            a, b = rows[i][j], rows[i][j + 1]
            c, d = rows[i + 1][j + 1], rows[i + 1][j]
            mesh.add_tri(a, b, c)
            mesh.add_tri(a, c, d)

    if close_tip:
        tip = pts[-1] + T[-1] * max(radii[-1] * 1.6, 0.02)
        vlast = arclen[-1] * uv_scale + 0.05
        ti = mesh.add_vertex(tip, (0.5, vlast), T[-1])
        for j in range(radial):
            mesh.add_tri(rows[-1][j], rows[-1][j + 1], ti)


# ---------------------------------------------------------------------------
# 叶簇面片
# ---------------------------------------------------------------------------
def add_leaf(mesh, center, size):
    """在 center 处放置一片叶簇面片（部分为十字交叉双面片，增加体积感）。"""
    # 叶簇主轴：偏向水平并稍微下垂/上翘，方位随机
    az = RNG.uniform(0, 2 * math.pi)
    pitch = RNG.normal(-0.15, 0.35)  # 弧度，略微下垂
    e1 = normalize(np.array([math.cos(az) * math.cos(pitch),
                             math.sin(pitch),
                             math.sin(az) * math.cos(pitch)]))
    ref = UP if abs(e1[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e2 = normalize(np.cross(e1, ref))
    roll = RNG.uniform(0, 2 * math.pi)
    e2 = normalize(e2 * math.cos(roll) + np.cross(e1, e2) * math.sin(roll))

    quads = [e2]
    if RNG.random() < 0.5:
        quads.append(normalize(np.cross(e1, e2)))  # 交叉的第二面片

    L = size
    W = size * 0.9
    for w_axis in quads:
        n = normalize(np.cross(e1, w_axis))
        c0 = center - w_axis * W / 2
        c1 = center + w_axis * W / 2
        c2 = center + e1 * L + w_axis * W / 2
        c3 = center + e1 * L - w_axis * W / 2
        i0 = mesh.add_vertex(c0, (0.0, 0.0), n)
        i1 = mesh.add_vertex(c1, (1.0, 0.0), n)
        i2 = mesh.add_vertex(c2, (1.0, 1.0), n)
        i3 = mesh.add_vertex(c3, (0.0, 1.0), n)
        mesh.add_tri(i0, i1, i2)
        mesh.add_tri(i0, i2, i3)


# ---------------------------------------------------------------------------
# 树的骨架递归生成
# ---------------------------------------------------------------------------
# 每个层级的参数：段数、径向分段、长度系数、子枝数量、分叉角(度)
LEVEL = {
    0: dict(nseg=14, radial=16, jitter=0.05, tropism=0.22),
    1: dict(nseg=9,  radial=10, jitter=0.14, tropism=0.02),
    2: dict(nseg=7,  radial=7,  jitter=0.20, tropism=0.03),
    3: dict(nseg=5,  radial=5,  jitter=0.26, tropism=0.04),
}
MAX_LEVEL = 3


def grow_path(start, direction, length, r0, r1, level, trunk_flare=False):
    cfg = LEVEL[level]
    nseg = cfg["nseg"]
    step = length / nseg
    d = normalize(np.array(direction, dtype=float))
    p = np.array(start, dtype=float)
    pts, radii = [p.copy()], []
    for i in range(nseg):
        d = normalize(d + RNG.normal(0, cfg["jitter"], 3) + UP * cfg["tropism"])
        p = p + d * step
        pts.append(p.copy())
    for i in range(nseg + 1):
        t = i / nseg
        r = r0 + (r1 - r0) * t
        if trunk_flare:
            r *= 1.0 + 0.75 * math.exp(-t * 9.0)  # 树干基部外扩
        radii.append(r)
    return pts, radii, d


def child_direction(parent_dir, angle_deg, azimuth):
    d = normalize(parent_dir)
    ref = UP if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = normalize(np.cross(d, ref))
    v = normalize(np.cross(d, u))
    th = math.radians(angle_deg)
    return normalize(d * math.cos(th)
                     + (u * math.cos(azimuth) + v * math.sin(azimuth)) * math.sin(th))


def radius_at(radii, t):
    idx = t * (len(radii) - 1)
    i0 = int(idx)
    i1 = min(i0 + 1, len(radii) - 1)
    return radii[i0] + (radii[i1] - radii[i0]) * (idx - i0)


def point_at(pts, t):
    idx = t * (len(pts) - 1)
    i0 = int(idx)
    i1 = min(i0 + 1, len(pts) - 1)
    return pts[i0] + (pts[i1] - pts[i0]) * (idx - i0)


def build_branch(bark, leaves, start, direction, length, r0, level, azimuth_seed=0.0):
    taper = 0.42 if level < MAX_LEVEL else 0.06
    r1 = max(r0 * taper, 0.012)
    pts, radii, end_dir = grow_path(start, direction, length, r0, r1, level,
                                    trunk_flare=(level == 0))
    add_tube(bark, pts, radii, LEVEL[level]["radial"],
             uv_scale=1.0 / max(r0 * 2.4, 0.09),
             close_tip=(level == MAX_LEVEL))

    if level == MAX_LEVEL:
        # 末端小枝：沿外侧 2/3 段布置叶簇
        n_leaf = RNG.integers(10, 15)
        for _ in range(n_leaf):
            t = RNG.uniform(0.3, 1.0)
            c = point_at(np.array(pts), t) + RNG.normal(0, 0.09, 3)
            add_leaf(leaves, c, RNG.uniform(0.46, 0.66))
        add_leaf(leaves, pts[-1], RNG.uniform(0.55, 0.72))
        add_leaf(leaves, pts[-1] + RNG.normal(0, 0.08, 3), RNG.uniform(0.5, 0.65))
        return

    # ---- 生成子枝 ----
    golden = math.radians(137.5)
    if level == 0:
        # 树干：沿上部生出主侧枝，顶端分裂成 3 根延伸枝
        side_ts = [0.50, 0.60, 0.70, 0.80, 0.90]
        for k, t in enumerate(side_ts):
            az = azimuth_seed + golden * (k + 1) + RNG.normal(0, 0.35)
            sp = point_at(np.array(pts), t)
            pr = radius_at(radii, t)
            d = child_direction(end_dir, RNG.uniform(48, 64), az)
            # 下部主枝更长，让树冠横向舒展
            lf = (0.95 - 0.45 * (t - 0.5)) * RNG.uniform(0.9, 1.1)
            build_branch(bark, leaves, sp - end_dir * pr * 0.3, d,
                         length * lf, min(pr * 0.62, r0 * 0.5), 1, az)
        for k in range(3):
            az = azimuth_seed + golden * (k + 7) + RNG.normal(0, 0.3)
            d = child_direction(end_dir, RNG.uniform(22, 38), az)
            build_branch(bark, leaves, pts[-1] - end_dir * r1 * 0.3, d,
                         length * RNG.uniform(0.60, 0.75), r1 * 0.85, 1, az)
        return

    # 中间层级：顶端 3 分叉 + 沿枝身 2 根侧枝
    n_tip = 3
    n_side = 2 if level == 1 else 1
    for k in range(n_tip):
        az = azimuth_seed + golden * (k + 1) + RNG.normal(0, 0.4)
        d = child_direction(end_dir, RNG.uniform(24, 42), az)
        build_branch(bark, leaves, pts[-1] - end_dir * r1 * 0.3, d,
                     length * RNG.uniform(0.62, 0.80), r1 * 0.9, level + 1, az)
    for k in range(n_side):
        t = RNG.uniform(0.45, 0.85)
        az = azimuth_seed + golden * (k + 4) + RNG.normal(0, 0.5)
        sp = point_at(np.array(pts), t)
        pr = radius_at(radii, t)
        d = child_direction(end_dir, RNG.uniform(40, 60), az)
        build_branch(bark, leaves, sp - end_dir * pr * 0.3, d,
                     length * RNG.uniform(0.5, 0.68), pr * 0.6, level + 1, az)

    if level == 2:
        # 次级枝外段也点缀少量叶簇，让树冠更饱满
        for _ in range(5):
            t = RNG.uniform(0.55, 1.0)
            c = point_at(np.array(pts), t) + RNG.normal(0, 0.12, 3)
            add_leaf(leaves, c, RNG.uniform(0.42, 0.58))


def build_tree():
    bark, leaves = Mesh(), Mesh()
    build_branch(bark, leaves, start=(0.0, 0.0, 0.0), direction=(0.02, 1.0, -0.01),
                 length=4.8, r0=0.5, level=0)
    return bark, leaves


# ---------------------------------------------------------------------------
# 可平铺的值噪声（用于纹理）
# ---------------------------------------------------------------------------
def value_noise(w, h, fx, fy, rng):
    grid = rng.random((fy, fx))
    ys = np.linspace(0, fy, h, endpoint=False)
    xs = np.linspace(0, fx, w, endpoint=False)
    X, Y = np.meshgrid(xs, ys)
    x0, y0 = np.floor(X).astype(int), np.floor(Y).astype(int)
    tx, ty = X - x0, Y - y0
    tx = tx * tx * (3 - 2 * tx)
    ty = ty * ty * (3 - 2 * ty)
    g = lambda yy, xx: grid[yy % fy, xx % fx]
    return (g(y0, x0) * (1 - tx) * (1 - ty) + g(y0, x0 + 1) * tx * (1 - ty)
            + g(y0 + 1, x0) * (1 - tx) * ty + g(y0 + 1, x0 + 1) * tx * ty)


def fbm(w, h, fx, fy, octaves, rng, persistence=0.5):
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * value_noise(w, h, fx * 2 ** o, fy * 2 ** o, rng)
        tot += amp
        amp *= persistence
    return out / tot


def make_bark_texture(size=512):
    rng = np.random.default_rng(7)
    # 纵向沟壑：横向频率高、纵向频率低的脊状噪声
    ridge_n = fbm(size, size, 18, 3, 4, rng)
    ridges = 1.0 - np.abs(ridge_n * 2.0 - 1.0)
    ridges = ridges ** 2.6
    detail = fbm(size, size, 9, 9, 5, rng)
    cracks = fbm(size, size, 30, 5, 3, rng)
    v = np.clip(0.80 * ridges + 0.30 * detail + 0.26 * (cracks > 0.60) * -1.0 + 0.10,
                0, 1)
    # 从深褐色沟壑到灰褐色脊面
    dark = np.array([52.0, 38.0, 28.0])
    mid = np.array([98.0, 74.0, 55.0])
    light = np.array([148.0, 126.0, 102.0])
    img = np.zeros((size, size, 3))
    t = v[..., None]
    lo = dark + (mid - dark) * np.clip(t * 2, 0, 1)
    hi = mid + (light - mid) * np.clip(t * 2 - 1, 0, 1)
    img = np.where(t < 0.5, lo, hi)
    # 细颗粒
    grain = rng.normal(0, 6.5, (size, size, 1))
    img = np.clip(img + grain, 0, 255).astype(np.uint8)
    return img


def _leaflet_mask(size, cx, cy, ang, length, width, rng_shift):
    """单片叶子的 (mask, t, u) —— t 沿叶轴 0..1, u 横向 -1..1。"""
    ys, xs = np.mgrid[0:size, 0:size].astype(float)
    dx, dy = xs - cx, ys - cy
    ca, sa = math.cos(ang), math.sin(ang)
    along = (dx * ca + dy * sa) / length          # 0..1 为叶身
    across = (-dx * sa + dy * ca) / (width / 2.0)  # -1..1
    t = along
    # 叶形轮廓：中部最宽、尖端收窄
    prof = np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** 0.85), 0, 1) ** 0.7
    # 轻微锯齿边缘
    edge = 1.0 + 0.05 * np.sin((t + rng_shift) * 70.0)
    inside = (t >= 0.0) & (t <= 1.0) & (np.abs(across) <= prof * edge)
    return inside, t, across


def make_leaf_texture(size=512):
    rng = np.random.default_rng(11)
    img = np.zeros((size, size, 4), dtype=float)
    # 一簇 7~9 片叶子从底部中心呈扇形展开
    n_leaf = 8
    base = (size * 0.5, size * 0.94)
    for i in range(n_leaf):
        frac = i / (n_leaf - 1)
        ang = -math.pi / 2 + (frac - 0.5) * math.radians(150) + rng.normal(0, 0.08)
        length = size * rng.uniform(0.34, 0.46)
        width = size * rng.uniform(0.14, 0.20)
        off = rng.uniform(0.02, 0.12) * size
        cx = base[0] + math.cos(ang) * off + rng.normal(0, 6)
        cy = base[1] + math.sin(ang) * off + rng.normal(0, 6)
        mask, t, u = _leaflet_mask(size, cx, cy, ang, length, width, rng.uniform(0, 9))

        # 叶色：基部深绿 → 尖端偏黄绿，加噪声变化
        g0 = np.array([44.0, 86.0, 34.0]) * rng.uniform(0.85, 1.1)
        g1 = np.array([94.0, 142.0, 52.0]) * rng.uniform(0.9, 1.08)
        tt = np.clip(t, 0, 1)[..., None]
        col = g0 + (g1 - g0) * tt
        noise = fbm(size, size, 10, 10, 3, rng)[..., None] * 26.0 - 13.0
        col = col + noise
        # 主脉与侧脉（浅黄绿）
        vein_main = np.abs(u) < 0.055
        s = t - np.abs(u) * 0.32
        vein_side = (np.abs(((s * 9.0) % 1.0) - 0.5) < 0.055) & (np.abs(u) < 0.85)
        col = np.where((vein_main | vein_side)[..., None], col * 0.82 + 34.0, col)
        # 边缘略暗
        col = col * (1.0 - 0.18 * np.clip(np.abs(u), 0, 1)[..., None] ** 3)

        alpha = mask.astype(float)
        # 后画的叶子覆盖先画的
        put = alpha > img[..., 3]
        for c in range(3):
            img[..., c] = np.where(put, col[..., c], img[..., c])
        img[..., 3] = np.where(put, alpha * 255, img[..., 3])

    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# OBJ / MTL 导出
# ---------------------------------------------------------------------------
def write_obj(path_obj, path_mtl, meshes):
    """meshes: list of (name, material, Mesh)"""
    with open(path_mtl, "w") as m:
        m.write("# 大树模型材质\n\n")
        m.write("newmtl bark\n")
        m.write("Ka 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.03 0.03 0.03\nNs 8\nillum 2\n")
        m.write("map_Kd bark_texture.png\n\n")
        m.write("newmtl leaf\n")
        m.write("Ka 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.06 0.08 0.04\nNs 14\nillum 2\n")
        m.write("d 1.0\nmap_Kd leaf_texture.png\nmap_d leaf_texture.png\n")

    with open(path_obj, "w") as f:
        f.write("# 程序化生成的大树三维模型\n")
        f.write(f"mtllib {os.path.basename(path_mtl)}\n")
        v_off = t_off = n_off = 0
        for name, mat, mesh in meshes:
            f.write(f"\no {name}\nusemtl {mat}\n")
            for p in mesh.v:
                f.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
            for uv in mesh.vt:
                f.write(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
            for n in mesh.vn:
                f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
            for (a, b, c) in mesh.f:
                f.write("f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}\n".format(
                    a + 1 + v_off, b + 1 + v_off, c + 1 + v_off))
            v_off += len(mesh.v)
        f.write("\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("生成树木骨架与网格 ...")
    bark, leaves = build_tree()
    print(f"  树干/树枝: {len(bark.v)} 顶点, {len(bark.f)} 三角面")
    print(f"  树叶:      {len(leaves.v)} 顶点, {len(leaves.f)} 三角面")

    print("生成树皮纹理 ...")
    from PIL import Image
    Image.fromarray(make_bark_texture()).save(os.path.join(OUT_DIR, "bark_texture.png"))
    print("生成叶簇纹理 ...")
    Image.fromarray(make_leaf_texture()).save(os.path.join(OUT_DIR, "leaf_texture.png"))

    print("导出 OBJ / MTL ...")
    write_obj(os.path.join(OUT_DIR, "tree.obj"),
              os.path.join(OUT_DIR, "tree.mtl"),
              [("trunk_and_branches", "bark", bark), ("leaves", "leaf", leaves)])
    hs = [p[1] for p in bark.v]
    print(f"完成。树高约 {max(hs):.1f} 单位，输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
