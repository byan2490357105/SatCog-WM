# SatFlood-WM: On-Board Dual-Brain Satellite World Model for Flash-Flood Intervention

本项目是面向 **2024 年 10 月西班牙瓦伦西亚 DANA 特大山洪（Barranco del Poyo）** 场景设计的**星上端侧双脑水文认知多智能体原型**，与 `Fire/` 共同构成“火、水、地、风”星上灾害世界模型矩阵。

## 核心文档与代码结构

- **核心代码包 `satflood_edge/`**：
  - `valencia_sim.py`：瓦伦西亚流域 6 级河网路由 + 2D 漫堤泛洪仿真器，含 **15:50 欺骗性回落→18:43 暴涨**、**地面水文站冲毁断联**与**洪峰叠加（Peak-Stacking）**物理机制。
  - `satellite_sensor.py`：水文卫星退化算子（85–96% 厚云致光学全盲 + 云穿透 SAR 斑点观测 + 粗粒度 GPM 降水 + 水文站失联）。
  - `world_model.py`：**System 1（常驻右脑 `<50M`）**——耦合水文图-2D泛洪隐空间推演、预测编码惊奇度 $\mathcal{S}_t$、SAR 接管状态估计与错峰/ETA 规划。
  - `edge_agents.py`：**System 2（事件唤醒左脑 `1.5B-3B INT4`）**——`HydroPerceptionAgent`、`HydroWorldModelPlannerAgent`、`DownlinkAlertCommanderAgent`，输出 **<2 KB 分洪指令 + 无雨城区（Torrent/Paiporta/Catarroja）ETA 熔断报文**。
  - `swap_profiler.py`：星载 Jetson Orin NX 16GB SWaP 与数传压缩率评估器。

## 快速运行

```powershell
python run_valencia_demo.py
# 可选挂载本地 Ollama 端侧大模型
python run_valencia_demo.py --use-ollama --ollama-model qwen2.5:1.5b
```
