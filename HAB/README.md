# SatHAB-WM: On-Board Dual-Brain Satellite World Model for Lake Cyanobacterial Bloom & Intake Defense

本项目是面向 **中国太湖 / 巢湖（训练与同域测试）及北美西伊利湖（跨大洲 OOD 测试）蓝藻水华（*Microcystis* CyanoHAB）** 设计的**星上端侧双脑生态水文认知多智能体系统**，与旗舰 `Fire/`（`SatFire-WM`）对齐，按独立高水平论文标准全栈推进。

## 目录结构

- **Phase-0 原型（保留可复现）**：
  - `sathab_edge/`：两层垂直迁移启发式仿真、光学 FAI/SAR 风场退化算子、双脑多智能体与 Jetson Orin NX SWaP 评估器。
  - `run_taihu_hab_demo.py`：96h 太湖取水口保卫战基线演示。
- **Stage 1 连续物理引擎 `physics_sim/`**：
  - `hydro_buoyancy_solver.py`：量纲化两层水柱连续 PDE 求解器（解析守恒垂向交换 + 自动 CFL 子步保守有限体积迎风平流 + 陆水零通量边界 + 双速风生漂移 + 移动打捞船/浮筒围隔/引江济太调水闸门）；内置太湖北部、巢湖西部、西伊利湖与均匀验证池 4 个 64×64（250 m/像元）水域。
  - `verify_hab_physics_laws.py`：**4/4 物理定律自动化自检**（强风混掺质量守恒、风停上浮指数曲线与 $Q_{10}$ 升温加速、2.5% 风速漂移比与水下滞后、干预单调性与质量非产生）。
  - `dataset_bridge.py`：多湖成对反事实物理轨迹导出器（`control` vs. `skimmer+boom+diversion`）。
- **Stage 1 真实多湖卫星、气象与原位浮标流水线 `data_pipeline/`**：
  - `build_real_hab_dataset.py`：基于 **Microsoft Planetary Computer STAC**（`sentinel-3-olci-wfr-l2-netcdf` 逐日 300 m 计算 `CI_cyano` / `AFAI` / `chl-nn` 及动态 `wqsf` 云陆掩膜，并支持 `sentinel-2-l2a` Hu 2009 FAI 与本地 NOAA NCCOS GeoTIFF 接入）与 **Open-Meteo 历史气象归档**，自动构建 `train`（2019–2022）、`val`（2023）、`test`（2024–2025）、`ood_erie` 及 **风停突发上浮切片（`is_wind_drop`）**。
  - `ingest_noaa_erie_buoys.py`：接入 **NOAA GLERL / NCEI 西伊利湖公开原位站位 CSV**（Phycocyanin / Chl-a / Microcystin），用于强风致盲期的水下隐态物理证伪与真实稀疏点-面同化评测。
- **Stage 2 核心神经世界模型与零稻草人基准 `neural_wm/`**：
  - `model.py`：`<10M` 参数 `SatHABJEPAWorldModel`——含云+强风双门控 FiLM 编码器、两层垂向浮力交换与双速可微平流转移、`SparsePointToFieldAssimilator`（稀疏点-面跨尺度同化）、`compute_decision_aware_voi_map`（决策感知 VoI 主动感知图）、CVaR₈₅ 反事实规划及 `OnnxHABStepWrapper`。
  - `datasets.py`：统一加载真实多湖 `SatHABRealTSDataset`、成对物理 `SatHABPairedPhysicsDataset` 与零 IO 烟雾测试 `HABSyntheticSmokeDataset`。
  - `benchmark_real_hab.py`：Exp 1 & 2——7 模型 × 3 种子真实多湖基准（`Persistence` / `UNet-2D` / `ConvLSTM` / `UTAE` / `SimVP` / `No-Dual-Gate` / `Full`，同 15 通道输入与同参数对照）、6 策略主动感知同化对比、NOAA 原位相关性与 INT8 ONNX 导出。
  - `active_causal_closed_loop.py`：Exp 3——7 策略闭环干预（含优化 `Reactive-FAI` 与 `Static-Corridor-Defense` 非稻草人基线）、安慰剂检验、惊奇度阈值帕累托扫参及生物污损/极端云盖压测。
  - `finetune_system2_qlora.py`：Exp 4——`Qwen2.5-1.5B-Instruct` 4-bit QLoRA + SimPO（含切片交叉熵防 T4 OOM 补丁）。
  - `profile_edge_deployment.py`：Exp 5——FP32/INT8 ONNX 端侧 SWaP-C 剖析。
- **云端一键构建与全栈评测 Notebook**：
  - `SatHAB_WM_Data_Builder_Colab_Kaggle.ipynb`：Colab/Kaggle 一键验证物理定律与构建 `sathab_realts_v1.zip`。
  - `SatHAB_WM_Kaggle_Full_Benchmark.ipynb`：Kaggle 双 T4 满载一键跑通 Exp 1–5 并打包 `<5 MB` `sathab_paper_light.zip`。

## 快速运行

```powershell
# 1. 本地运行 4/4 物理定律自动化校验
python physics_sim/verify_hab_physics_laws.py

# 2. 导出成对反事实物理数据 (.npz)
python physics_sim/dataset_bridge.py --num-pairs 40 --seq-len 8 --out physics_sim/outputs/sathab_paired_physics.npz

# 3. 真实卫星数据构建（需联网，推荐在 Colab/Kaggle 运行 SatHAB_WM_Data_Builder_Colab_Kaggle.ipynb）
python data_pipeline/build_real_hab_dataset.py --out-dir ./sathab_probe_2023 --lakes taihu,chaohu,erie_west --source olci --sanity-check-only

# 4. 运行 Phase-0 原型演示
python run_taihu_hab_demo.py
```
