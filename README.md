# 大树三维模型（程序化生成）

一棵程序化生成的大树三维模型：树干、树枝、树叶结构清晰，树皮与叶簇纹理均为程序生成，颜色自然。

![预览](model/preview.png)

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `model/tree.obj` | 三维网格（约 2.2 万三角面），含 UV 坐标与法线，分 `trunk_and_branches`（树干树枝）和 `leaves`（树叶）两个对象 |
| `model/tree.mtl` | 材质定义：`bark`（树皮）与 `leaf`（树叶，带透明通道） |
| `model/bark_texture.png` | 可平铺的树皮纹理（纵向沟壑、棕褐色调） |
| `model/leaf_texture.png` | 叶簇纹理（8 片带叶脉、锯齿边缘的叶子，RGBA 透明背景） |
| `model/preview.png` / `model/preview_back.png` | 两个角度的渲染预览图 |
| `generate_tree.py` | 模型与纹理生成脚本 |
| `render_preview.py` | 纯 Python 软件光栅化预览渲染器 |
| `viewer.html` | 基于 Three.js 的交互式网页查看器 |

## 使用方法

**重新生成模型**（依赖 `numpy` 和 `pillow`）：

```bash
pip install numpy pillow
python3 generate_tree.py     # 生成 model/tree.obj 及纹理
python3 render_preview.py    # 渲染预览图（可选）
```

**在浏览器中交互查看**：

```bash
python3 -m http.server 8000
# 打开 http://localhost:8000/viewer.html — 拖拽旋转、滚轮缩放
```

**导入三维软件**：`model/tree.obj` 为标准 Wavefront OBJ 格式，可直接导入 Blender、
3ds Max、Maya、Unity、Unreal 等（导入时保持 `tree.mtl` 与两张纹理在同一目录）。
树叶材质请开启双面渲染与 Alpha 裁剪（alpha test ≈ 0.5）。

## 生成原理

- **骨架**：4 级递归分枝——树干（基部外扩）→ 主侧枝（下部更长，树冠开阔）→
  次级枝 → 末端小枝，方向带随机扰动与向上生长趋性，方位按黄金角分布。
- **网格**：枝干沿路径用平行传输标架放样为锥形管状体（避免扭曲），
  末端封闭成尖；树叶为约 1500 组叶簇面片（部分十字交叉，增强体积感）。
- **纹理**：树皮由多层可平铺值噪声合成纵向脊状沟壑；叶簇按叶形轮廓函数
  逐片绘制，含主脉、侧脉、锯齿边缘与颜色渐变。
- 随机种子固定，输出可复现。
