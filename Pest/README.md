# SatPest-WM: On-Board Dual-Brain Satellite World Model for Temperate Forest Pest Containment

本项目是面向 **北纬 40° 附近温带季风与温带海洋性针叶林**（松材线虫病 Pine Wilt Disease / 云杉八齿小蠹 *Ips typographus*）设计的**星上端侧双脑生态认知多智能体原型**，作为 `Fire/`、`Flood/`、`Landslide/`、`Typhoon/` 的生态灾害补充模块。

## 核心文档与代码结构

- **立项与顶会研究蓝图**：[卫星遥感森林虫害干预世界模型_立项与顶会研究蓝图.md](卫星遥感森林虫害干预世界模型_立项与顶会研究蓝图.md)
- **核心代码包 `satpest_edge/`**：
  - `temperate_forest_sim.py`：64×64（100 m/像元）40°N 针叶林 S-G-R-D（健康–绿攻隐伏–红针显性–枯死/伐除）+ PHENIPS 积温羽化相变 + 顺风媒介扩散 + 信息素诱捕带仿真器。
  - `satellite_sensor.py`：RGB 绿攻致盲 + 多云遮挡下 Sentinel-2 红边（NDRE/RE3）/ SWIR + 热红外冠层增温（LST）退化算子。
  - `world_model.py`：**System 1 常驻隐式绿攻世界模型**（穿透薄云反演未变红的绿攻热区 $G_t$、捕获暖干热浪积温惊奇度、反事实权衡羽化前精准伐除+信息素防线 vs. 盲目皆伐代价）。
  - `edge_agents.py`：**System 2 事件唤醒端侧多智能体**（`CanopyPerceptionAgent`、`SanitationPlannerAgent`、`DownlinkForestryCommanderAgent`），输出 **<2 KB `SATPEST_TACTICAL_ALERT_V1` 羽化前精准伐除与诱捕防线报文**。
  - `swap_profiler.py`：星载 Jetson Orin NX 16GB SWaP 与数传压缩率评估器。

## 快速运行

```powershell
python run_temperate_pest_demo.py
# 可选挂载本地 Ollama 端侧大模型
python run_temperate_pest_demo.py --use-ollama --ollama-model qwen2.5:1.5b
```
