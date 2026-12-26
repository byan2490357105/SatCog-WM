# SatTyphoon-WM: On-Board Dual-Brain Satellite World Model for Nearshore RI & Coastal Defense

本项目是面向 **2024 年 9 月超强台风“摩羯”（Super Typhoon Yagi）** 及日本–东南亚西北太平洋台风带设计的**星上端侧双脑气象–海洋认知多智能体原型**，与 `Fire/`、`Flood/`、`Landslide/` 共同完成“火、水、地、风”四元素星上灾害世界模型矩阵。

## 核心文档与代码结构

- **核心代码包 `sattyphoon_edge/`**：
  - `yagi_sim.py`：非对称 Holland 涡旋 + 北半球右前危险半圆风暴潮 + 3 扇区防潮闸门/电网解列仿真器，复现近海暖池 RI（88→150 kt）与路径北抬。
  - `satellite_sensor.py`：葵花-9 红外眼墙亮温 $T_b$ + 暴雨饱和散射计（~78 kt 截断）+ 间歇无饱和跨极化 SAR 眼心风速退化算子。
  - `world_model.py`：**System 1 常驻涡旋世界模型**（绕过散射计饱和反演真实 $V_{\max}$、捕获 RI/路径摆动惊奇度、并行权衡基础设施损毁与误封停经济代价）。
  - `edge_agents.py`：**System 2 事件唤醒端侧多智能体**（`VortexPerceptionAgent`、`CoastalDefensePlannerAgent`、`DownlinkMarineGridCommanderAgent`），输出 **<2 KB 分扇区闸门闭锁与电网孤岛解列报文**。
  - `swap_profiler.py`：星载 Jetson Orin NX 16GB SWaP 与数传压缩率评估器。

## 快速运行

```powershell
python run_yagi_demo.py
# 可选挂载本地 Ollama 端侧大模型
python run_yagi_demo.py --use-ollama --ollama-model qwen2.5:1.5b
```
