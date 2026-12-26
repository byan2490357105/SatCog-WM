# SatSlide-WM: On-Board Dual-Brain Satellite World Model for Landslide-Dam & Lifeline Cascade

本项目是面向 **2024 年 1 月 1 日日本能登半岛 7.6 级强震（滑坡–堰塞湖–生命线孤岛级联灾害）** 设计的**星上端侧双脑地质认知多智能体原型**，与 `Fire/`、`Flood/` 共同构成“火、水、地、风”星上灾害世界模型矩阵。

## 核心文档与代码结构

- **核心代码包 `satslide_edge/`**：
  - `noto_sim.py`：能登半岛 48 小时级联仿真器（隐藏边坡安全系数 $FS_t$、$M_w$ 6.2 强余震二次塌方陷阱、堰塞湖蓄水溃决、稀缺重型机械排他调度）。
  - `satellite_sensor.py`：ALOS-2 级退化算子（InSAR 蠕变噪声 + 冬季降雪假阳性失相干 + 极化雪噪滤波 + SAR 堰塞湖面积）。
  - `world_model.py`：**System 1 常驻岩土世界模型**（极化去雪噪、由表面蠕变反演潜在 $FS_t$、多阶段破链反事实 rollout）。
  - `edge_agents.py`：**System 2 事件唤醒端侧多智能体**（`GeoPerceptionAgent`、`CascadePlannerAgent`、`DownlinkRescueCommanderAgent`），输出 **<2 KB 分阶段破链调度与高危路段禁行报文**。
  - `swap_profiler.py`：星载 Jetson Orin NX 16GB SWaP 与数传压缩率评估器。

## 快速运行

```powershell
python run_noto_demo.py
# 可选挂载本地 Ollama 端侧大模型
python run_noto_demo.py --use-ollama --ollama-model qwen2.5:1.5b
```
