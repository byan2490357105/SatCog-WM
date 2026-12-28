# SatHAB-WM: On-Board Dual-Brain Satellite World Model for Lake Taihu Cyanobacterial Bloom & Intake Defense

本项目是面向 **中国太湖等大型浅水湖泊蓝藻水华（*Microcystis* CyanoHAB）** 设计的**星上端侧双脑生态水文认知多智能体原型**，与 `Fire/`、`Flood/`、`Landslide/`、`Typhoon/`、`Pest/` 共同构成六灾种星上认知世界模型矩阵。

## 核心文档与代码结构

- **立项与顶会研究蓝图**：[卫星遥感蓝藻水华干预世界模型_立项与顶会研究蓝图.md](卫星遥感蓝藻水华干预世界模型_立项与顶会研究蓝图.md)
- **核心代码包 `sathab_edge/`**：
  - `taihu_lake_sim.py`：64×64（200 m/像元）浅水湖泊两层垂直迁移（水柱潜伏 $B_{\text{sub}}$ ↔ 表层浮渣 $B_{\text{surf}}$）+ 风致混掺/风停上浮 + 饮用水取水口保卫仿真器。
  - `satellite_sensor.py`：光学表层 FAI（对水下 $B_{\text{sub}}$ 致盲且受云遮挡）+ 穿云 SAR 风速 + 热红外水表温度（WST）退化算子。
  - `world_model.py`：**System 1 常驻两层水柱世界模型**（结合混合期历史记忆与穿云 SAR 风场反演水下潜伏生物量、捕获风停分层惊奇度、反事实权衡精准拦截调水 vs. 盲目全湖停水投药代价）。
  - `edge_agents.py`：**System 2 事件唤醒端侧多智能体**（`BloomPerceptionAgent`、`IntakeDefensePlannerAgent`、`DownlinkWaterCommanderAgent`），输出 **<2 KB `SATHAB_TACTICAL_ALERT_V1` 取水口拦截与应急调水报文**。
  - `swap_profiler.py`：星载 Jetson Orin NX 16GB SWaP 与数传压缩率评估器。

## 快速运行

```powershell
python run_taihu_hab_demo.py
# 可选挂载本地 Ollama 端侧大模型
python run_taihu_hab_demo.py --use-ollama --ollama-model qwen2.5:1.5b
```
