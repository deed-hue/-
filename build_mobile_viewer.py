#!/usr/bin/env python3
"""把大树模型打包成单文件、零依赖的 WebGL 网页（适合手机端 / Artifact 发布）。

几何数据（交错 float32 顶点 + uint16 索引）与两张纹理全部以 base64 内嵌，
渲染器为手写 WebGL，支持鼠标拖拽 / 触屏单指旋转、滚轮 / 双指缩放。

用法:  python3 build_mobile_viewer.py [输出.html]
"""

import base64
import os
import struct
import sys

import numpy as np

import generate_tree as gt


def pack_mesh(mesh):
    nv = len(mesh.v)
    inter = np.zeros((nv, 8), dtype=np.float32)
    inter[:, 0:3] = np.asarray(mesh.v, dtype=np.float32)
    inter[:, 3:6] = np.asarray(mesh.vn, dtype=np.float32)
    inter[:, 6:8] = np.asarray(mesh.vt, dtype=np.float32)
    idx = np.asarray(mesh.f, dtype=np.uint16).ravel()
    assert nv < 65536
    return (base64.b64encode(inter.tobytes()).decode(),
            base64.b64encode(idx.tobytes()).decode(), len(idx))


def b64_file(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "tree_mobile.html")

    bark, leaves = gt.build_tree()
    bark_v, bark_i, bark_n = pack_mesh(bark)
    leaf_v, leaf_i, leaf_n = pack_mesh(leaves)
    bark_png = b64_file(os.path.join(gt.OUT_DIR, "bark_texture.png"))
    leaf_png = b64_file(os.path.join(gt.OUT_DIR, "leaf_texture.png"))

    html = HTML_TEMPLATE
    for key, val in [("__BARK_V__", bark_v), ("__BARK_I__", bark_i),
                     ("__LEAF_V__", leaf_v), ("__LEAF_I__", leaf_i),
                     ("__BARK_N__", str(bark_n)), ("__LEAF_N__", str(leaf_n)),
                     ("__BARK_PNG__", bark_png), ("__LEAF_PNG__", leaf_png)]:
        html = html.replace(key, val)

    with open(out, "w") as f:
        f.write(html)
    print(f"已生成 {out}  ({os.path.getsize(out) / 1e6:.1f} MB)")


HTML_TEMPLATE = r"""<title>大树 · 三维模型</title>
<style>
  :root {
    --card-bg: rgba(255, 255, 255, .78);
    --card-ink: #26331f;
    --card-sub: #5a6b4d;
    --card-line: rgba(74, 124, 63, .35);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --card-bg: rgba(20, 26, 18, .78);
      --card-ink: #e4ecda;
      --card-sub: #9db08a;
      --card-line: rgba(120, 170, 105, .35);
    }
  }
  :root[data-theme="dark"] {
    --card-bg: rgba(20, 26, 18, .78);
    --card-ink: #e4ecda;
    --card-sub: #9db08a;
    --card-line: rgba(120, 170, 105, .35);
  }
  :root[data-theme="light"] {
    --card-bg: rgba(255, 255, 255, .78);
    --card-ink: #26331f;
    --card-sub: #5a6b4d;
    --card-line: rgba(74, 124, 63, .35);
  }
  html, body { margin: 0; height: 100%; overflow: hidden; }
  body {
    font-family: system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: linear-gradient(#7fb0dc 0%, #c9e0ec 58%, #a8c58f 58.2%, #8fae6f 100%);
  }
  #c { display: block; width: 100vw; height: 100vh; touch-action: none; }
  #card {
    position: fixed; top: max(12px, env(safe-area-inset-top)); left: 12px;
    background: var(--card-bg); color: var(--card-ink);
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    border: 1px solid var(--card-line); border-radius: 10px;
    padding: 10px 14px; max-width: 78vw; user-select: none;
  }
  #card h1 { margin: 0; font-size: 15px; font-weight: 600; letter-spacing: .02em; }
  #card p { margin: 4px 0 0; font-size: 12px; color: var(--card-sub); }
</style>
<canvas id="c"></canvas>
<div id="card">
  <h1>大树 · 三维模型</h1>
  <p>单指拖动旋转 · 双指缩放<br>约 2.2 万三角面 · 程序化生成</p>
</div>
<script>
"use strict";
// ---------- 内嵌数据 ----------
var DATA = {
  bark: { v: "__BARK_V__", i: "__BARK_I__", n: __BARK_N__ },
  leaf: { v: "__LEAF_V__", i: "__LEAF_I__", n: __LEAF_N__ },
  barkPng: "__BARK_PNG__",
  leafPng: "__LEAF_PNG__"
};
function b64buf(s) {
  var bin = atob(s), a = new Uint8Array(bin.length);
  for (var i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
  return a.buffer;
}

// ---------- 极简矩阵库 ----------
function persp(fovy, asp, n, f) {
  var t = 1 / Math.tan(fovy / 2), d = 1 / (n - f);
  return [t / asp,0,0,0, 0,t,0,0, 0,0,(n + f) * d,-1, 0,0,2 * n * f * d,0];
}
function lookAt(e, c, up) {
  var zx = e[0]-c[0], zy = e[1]-c[1], zz = e[2]-c[2];
  var zl = Math.hypot(zx,zy,zz); zx/=zl; zy/=zl; zz/=zl;
  var xx = up[1]*zz-up[2]*zy, xy = up[2]*zx-up[0]*zz, xz = up[0]*zy-up[1]*zx;
  var xl = Math.hypot(xx,xy,xz); xx/=xl; xy/=xl; xz/=xl;
  var yx = zy*xz-zz*xy, yy = zz*xx-zx*xz, yz = zx*xy-zy*xx;
  return [xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0,
          -(xx*e[0]+xy*e[1]+xz*e[2]), -(yx*e[0]+yy*e[1]+yz*e[2]), -(zx*e[0]+zy*e[1]+zz*e[2]), 1];
}
function mul(a, b) {
  var o = new Array(16);
  for (var r = 0; r < 4; r++) for (var c2 = 0; c2 < 4; c2++) {
    var s = 0;
    for (var k = 0; k < 4; k++) s += a[k*4+c2] * b[r*4+k];
    o[r*4+c2] = s;
  }
  return o;
}

// ---------- WebGL ----------
var cv = document.getElementById("c");
var gl = cv.getContext("webgl", { antialias: true, alpha: true });
var VS = "attribute vec3 aP;attribute vec3 aN;attribute vec2 aT;" +
  "uniform mat4 uM;varying vec3 vN;varying vec2 vT;" +
  "void main(){gl_Position=uM*vec4(aP,1.0);vN=aN;vT=aT;}";
var FS = "precision mediump float;varying vec3 vN;varying vec2 vT;" +
  "uniform sampler2D uS;uniform float uCut;uniform vec3 uL;" +
  "void main(){vec4 t=texture2D(uS,vT);" +
  "if(uCut>0.5&&t.a<0.5)discard;" +
  "vec3 n=normalize(vN);if(!gl_FrontFacing)n=-n;" +
  "float hemi=0.5+0.5*n.y;" +
  "vec3 amb=mix(vec3(0.30,0.31,0.26),vec3(0.56,0.59,0.63),hemi);" +
  "float dif=max(dot(n,normalize(uL)),0.0);" +
  "vec3 col=t.rgb*(amb+vec3(1.0,0.96,0.87)*dif*0.95);" +
  "gl_FragColor=vec4(col,1.0);}";
function sh(type, src) {
  var s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  return s;
}
var prog = gl.createProgram();
gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog); gl.useProgram(prog);
var loc = {
  aP: gl.getAttribLocation(prog, "aP"),
  aN: gl.getAttribLocation(prog, "aN"),
  aT: gl.getAttribLocation(prog, "aT"),
  uM: gl.getUniformLocation(prog, "uM"),
  uS: gl.getUniformLocation(prog, "uS"),
  uCut: gl.getUniformLocation(prog, "uCut"),
  uL: gl.getUniformLocation(prog, "uL")
};

function makeMesh(vB64, iB64, count) {
  var vb = gl.createBuffer(), ib = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, b64buf(vB64), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, b64buf(iB64), gl.STATIC_DRAW);
  return { vb: vb, ib: ib, n: count };
}
function makeMeshArrays(inter, idx) {
  var vb = gl.createBuffer(), ib = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, inter, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
  return { vb: vb, ib: ib, n: idx.length };
}
var bark = makeMesh(DATA.bark.v, DATA.bark.i, DATA.bark.n);
var leaf = makeMesh(DATA.leaf.v, DATA.leaf.i, DATA.leaf.n);

// 草地圆盘（程序生成）
(function () {
  var seg = 48, R = 70, verts = [0, 0, 0, 0, 1, 0, 0, 0], idx = [];
  for (var i = 0; i <= seg; i++) {
    var a = i / seg * Math.PI * 2;
    verts.push(Math.cos(a) * R, 0, Math.sin(a) * R, 0, 1, 0,
               Math.cos(a) * 24, Math.sin(a) * 24);
    if (i < seg) idx.push(0, i + 2, i + 1);
  }
  window.ground = makeMeshArrays(new Float32Array(verts), new Uint16Array(idx));
})();

function texFromImage(img) {
  var t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  return t;
}
// 草地纹理：64x64 噪点
var grassTex = (function () {
  var c2 = document.createElement("canvas"); c2.width = c2.height = 64;
  var x = c2.getContext("2d");
  x.fillStyle = "#7d9a58"; x.fillRect(0, 0, 64, 64);
  for (var i = 0; i < 900; i++) {
    var g = 120 + Math.random() * 50 | 0;
    x.fillStyle = "rgb(" + (g - 40) + "," + g + "," + (g - 65) + ")";
    x.fillRect(Math.random() * 64 | 0, Math.random() * 64 | 0, 2, 2);
  }
  return texFromImage(c2);
})();

var texBark = null, texLeaf = null, ready = 0;
function loadTex(b64, cb) {
  var img = new Image();
  img.onload = function () { cb(texFromImage(img)); };
  img.src = "data:image/png;base64," + b64;
}
loadTex(DATA.barkPng, function (t) { texBark = t; });
loadTex(DATA.leafPng, function (t) { texLeaf = t; });

// ---------- 相机与交互 ----------
var theta = 0.45, phi = 1.25, target = [0, 5.6, 0];
var radius = innerWidth < innerHeight ? 30 : 21;   // 竖屏拉远，完整收入树冠
var auto = true;
function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
var lastX = 0, lastY = 0, pinch = 0, touching = false;
cv.addEventListener("pointerdown", function (e) {
  auto = false; touching = true; lastX = e.clientX; lastY = e.clientY;
  cv.setPointerCapture(e.pointerId);
});
cv.addEventListener("pointermove", function (e) {
  if (!touching || pinch) return;
  theta -= (e.clientX - lastX) * 0.006;
  phi = clamp(phi - (e.clientY - lastY) * 0.005, 0.15, 1.52);
  lastX = e.clientX; lastY = e.clientY;
});
cv.addEventListener("pointerup", function () { touching = false; });
cv.addEventListener("wheel", function (e) {
  e.preventDefault(); auto = false;
  radius = clamp(radius * (1 + e.deltaY * 0.001), 6, 60);
}, { passive: false });
cv.addEventListener("touchstart", function (e) {
  if (e.touches.length === 2) {
    pinch = Math.hypot(e.touches[0].clientX - e.touches[1].clientX,
                       e.touches[0].clientY - e.touches[1].clientY);
  }
}, { passive: true });
cv.addEventListener("touchmove", function (e) {
  if (e.touches.length === 2 && pinch) {
    var d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX,
                       e.touches[0].clientY - e.touches[1].clientY);
    radius = clamp(radius * pinch / d, 6, 60);
    pinch = d;
    e.preventDefault();
  }
}, { passive: false });
cv.addEventListener("touchend", function (e) {
  if (e.touches.length < 2) pinch = 0;
});

function resize() {
  var dpr = Math.min(devicePixelRatio || 1, 2);
  cv.width = innerWidth * dpr; cv.height = innerHeight * dpr;
}
addEventListener("resize", resize); resize();

function drawMesh(m, tex, cut) {
  gl.bindBuffer(gl.ARRAY_BUFFER, m.vb);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ib);
  gl.enableVertexAttribArray(loc.aP);
  gl.enableVertexAttribArray(loc.aN);
  gl.enableVertexAttribArray(loc.aT);
  gl.vertexAttribPointer(loc.aP, 3, gl.FLOAT, false, 32, 0);
  gl.vertexAttribPointer(loc.aN, 3, gl.FLOAT, false, 32, 12);
  gl.vertexAttribPointer(loc.aT, 2, gl.FLOAT, false, 32, 24);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.uniform1i(loc.uS, 0);
  gl.uniform1f(loc.uCut, cut);
  gl.drawElements(gl.TRIANGLES, m.n, gl.UNSIGNED_SHORT, 0);
}

function frame() {
  requestAnimationFrame(frame);
  if (!texBark || !texLeaf) return;
  if (auto) theta += 0.0022;
  gl.viewport(0, 0, cv.width, cv.height);
  gl.clearColor(0, 0, 0, 0);
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  var eye = [target[0] + radius * Math.sin(phi) * Math.sin(theta),
             target[1] + radius * Math.cos(phi),
             target[2] + radius * Math.sin(phi) * Math.cos(theta)];
  var m = mul(persp(0.72, cv.width / cv.height, 0.2, 300),
              lookAt(eye, target, [0, 1, 0]));
  gl.uniformMatrix4fv(loc.uM, false, new Float32Array(m));
  gl.uniform3f(loc.uL, -0.45, 0.8, 0.4);
  drawMesh(window.ground, grassTex, 0.0);
  drawMesh(bark, texBark, 0.0);
  drawMesh(leaf, texLeaf, 1.0);
}
frame();
</script>
"""

if __name__ == "__main__":
    main()
