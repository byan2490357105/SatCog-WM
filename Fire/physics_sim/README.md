# Fire/physics_sim: 3D Continuous-Physics Wildfire & Bulldozer Simulator

本目录为 `Fire/` 的 **3D 连续物理仿真与数据集引擎**，支持在 **Linux 云端 GPU 服务器** 上以类似机器人 **RViz** 的现代 3D 视口（**Rerun**）实时交互演示山火发生、Rothermel 各向异性热蔓延、3D 飞火粒子、飘动浓烟、推土机沿线动态建造防火带，以及星上 `2 km` GOES 退化视角与世界模型惊奇度曲线。

## 文件说明

- `rothermel_solver.py`：有量纲 **Rothermel (1972) + USFS 标准可燃物模型（FM1/FM4/SH7/TU5/TL8）+ Osher-Sethian Level-Set 水平集 PDE + Alexander (1985) 椭圆波前 + Albini (1979) 3D 飞火**连续物理核，支持两支推土机队动态开挖矿物土防火带。
- `verify_physics_laws.py`：**4 项物理定律自动化验真套件**（无风圆形各向同性 & $R_0$ 误差、风场椭圆长宽比 vs Alexander 1985、上坡/下坡非对称加速、熄灭含水率 $M_x$ 与防火带阻隔/飞火越界），输出 `outputs/physics_laws_verification.png` 与 `outputs/physics_laws_report.json`。
- `export_web_3d_scene.py`：导出“有干预 vs 无干预”双对照物理轨迹到根目录 [`docs/data/palisades_3d_scene.json`](../../docs/data/palisades_3d_scene.json)，供 `docs/` 下的 Three.js **3D 森林 + 火焰 + 浓烟 + 履带推土机 + 星上 HUD 科研台**直接渲染（本机可用 `python -m http.server 8000 --directory docs` 预览，推送后可挂 GitHub Pages 永久访问）。
- `rerun_visualizer.py`：云端 RViz 风格 **Rerun 3D 多视口流式演示端**（3D 山体网格、推土机、3D 火星/浓烟、GOES 2km 热视图、实时遥测曲线）。
- `render_3d_video.py`：无需 Rerun 即可直接运行的 **3D 透视高清 MP4 视频与 6 帧关键帧故事板渲染器**（使用 `matplotlib` + `ffmpeg`）。
- `dataset_bridge.py`：支持加载真实 **WildfireSpreadTS** 地形底图，并直接导出与 `Fire/neural_wm/` 完全兼容的 `.npz` 训练数据集。

## 云端 Linux GPU 服务器快速运行（Rerun 3D RViz 模式）

```bash
cd Fire/physics_sim
pip install -r requirements_cloud.txt

# 方式 A：在云端录制便携式 3D 回放文件，下载到本地用 Rerun Viewer 打开旋转 3D 视角
python rerun_visualizer.py --mode save --out outputs/palisades_3d.rrd --steps 72

# 方式 B：通过 SSH 端口转发实时连接云端 3D 视口 (默认 gRPC 端口 9876)
python rerun_visualizer.py --mode serve --steps 72
```

## 本机 / 无头服务器一键导出高清 3D 视频与数据集

```powershell
python render_3d_video.py
python dataset_bridge.py --export-sample outputs/simcf_physics_sample.npz --episodes 4
```
