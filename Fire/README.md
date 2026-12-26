# SatFire-WM: On-Board Dual-Brain Satellite World Model for Wildfire Intervention

本项目是针对 **2025 年美国南加州特大山火（Palisades & Eaton Fires）** 场景设计的**星上端侧双脑认知多智能体原型**，核心理念为 **“认知即压缩，在轨即决策”（Cognition as Compression, On-Orbit Intervention Decision）**。

## 核心文档与代码结构

- **核心代码包 `satfire_edge/`**：
  - `california_sim.py`：南加州 WUI 地形/燃料/居民区仿真器，含 **90 mph 圣安娜焚风突变**、**飞火越界（Spotting）** 与**施工提前期约束**。
  - `satellite_sensor.py`：卫星观测退化算子（GOES 2 km 热异常模糊 + 顺风浓烟遮挡 + 异步 375 m VIIRS 过境）。
  - `world_model.py`：**System 1（常驻右脑 `<50M`）**——多尺度隐空间粒子推演、预测编码惊奇度 $\mathcal{S}_t$ 监测、在线风场信念修正与并行反事实防火带规划。
  - `edge_agents.py`：**System 2（事件唤醒左脑 `1.5B-3B INT4`）**——包含 `PerceptionAssimilatorAgent`、`WorldModelPlannerAgent`、`DownlinkCommanderAgent`，支持零依赖本地仿真或接入本地 Ollama 真实量化模型。
  - `swap_profiler.py`：面向星载 **Jetson Orin NX 16GB** 的显存、延迟、唤醒占空比、功耗与数传压缩率评估器。

## 快速运行

```powershell
# 默认模式（零外部大模型依赖，直接运行完整加州山火双脑闭环）
python run_california_demo.py

# 如本机已启动 Ollama（例如拉取了 qwen2.5:1.5b），可挂载真实端侧大模型推理
python run_california_demo.py --use-ollama --ollama-model qwen2.5:1.5b
```

运行后将在 `outputs/` 目录生成：
- `outputs/california_onboard_demo.png`：空间过火对比、WUI 资产保护曲线与预测编码惊奇度唤醒图
- `outputs/demo_report.json`：全流程指标与 `<2 KB` 星上战术下传 JSON 报文

## 延迟崩溃对比与 Linux GPU 神经世界模型（旗舰冲顶会扩展）

- **星地延迟崩溃 & 地面断联实证脚本**：`python run_latency_and_ground_ablation.py`（输出 `outputs/latency_and_ground_resilience.png` 与 `outputs/latency_ground_report.json`）
- **Linux GPU PyTorch 神经世界模型代码库 `neural_wm/`**：
  - `model.py`：`<10M` 参数可训练 JEPA/RSSM 世界模型（含遮挡门控 FiLM、表面阻隔与风驱飞火旁路、ONNX 导出包装器）
  - `datasets.py`：`SatFireSimCFDataset`、`WildfireSpreadTSDataset` 与 `NIFCFirelineEvaluator`
  - `train_world_model.py` & `export_and_benchmark_onnx.py`：支持单卡 GPU 训练与 ONNX INT8 量化延迟压测
  - `benchmark_wildfirespreadts.py` & [`SatFire_WM_Kaggle_WildfireSpreadTS.ipynb`](SatFire_WM_Kaggle_WildfireSpreadTS.ipynb)：面向真实 **WildfireSpreadTS（2018–2021 年 23 通道 GeoTIFF）** 的 5 模型同场对比基准（`Persistence` / `UNet-2D` / `ConvLSTM` / `SatFire-WM No-Gate` / `SatFire-WM Full`）
- **3D 连续物理仿真与免费 Google Colab 网页演示**：
  - `physics_sim/`：Rothermel 连续热蔓延、3D 飞火、推土机动态开挖防火带与 Rerun 3D RViz 可视化（详见 [`physics_sim/README.md`](physics_sim/README.md)）
  - [`SatFire_WM_Colab_3D_Demo.ipynb`](SatFire_WM_Colab_3D_Demo.ipynb)：在 Google Colab 免费 T4 GPU 上直接网页交互看 3D 仿真并一键跑通神经世界模型训练与 ONNX 导出
