# SatCog-WM: On-Orbit Dual-Brain Satellite World Model Suite

[![Live 3D Sandbox](https://img.shields.io/badge/Live%203D%20Sandbox-GitHub%20Pages-orange?logo=three.js)](https://byan2490357105.github.io/SatCog-WM/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byan2490357105/SatCog-WM/blob/main/Fire/SatFire_WM_Colab_3D_Demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

**Cognition as Compression, On-Orbit Intervention Decision.**

**SatCog-WM** is an open-source multi-hazard research suite for **on-board satellite cognitive world models**. Instead of downlinking hundreds of megabytes of raw imagery to ground stations and waiting hours for human/cloud reaction, each satellite agent runs a **dual-brain cognitive loop** in orbit:

- **System 1 (Always-On Right Brain, `<10M–50M` params)**: A lightweight latent world model that assimilates degraded satellite observations (2 km GOES thermal blur, smoke/cloud occlusion, SAR speckle, saturated scatterometer), tracks **predictive-coding surprise $\mathcal{S}_t$**, and rolls out counterfactual interventions.
- **System 2 (Event-Driven Left Brain, `1.5B–3B INT4` Edge LLM)**: Wakes up only when $\mathcal{S}_t > \delta$ (regime shift, wind shift, RI, or dam breach), reasons over counterfactual options, and emits a **`<2 KB` tactical alert** to ground responders.

---

## 3D Dimensional Physics & Forest Sandbox (`Fire/physics_sim/` & `docs/`)

`Fire/` (**SatFire-WM**, our flagship branch) includes a **dimensional Rothermel (1972) + Osher-Sethian Level-Set PDE + Albini (1979) 3D Spotting** solver (`rothermel_solver.py`, **4/4 physical laws verified** by `verify_physics_laws.py`: zero-wind circle ROS error 6.9%, Alexander 1985 $L/W$ mean error 6.4%, 35° upslope asymmetry 7.1×, moisture extinction & barrier spotting).

Open the **[Interactive 3D Forest & Bulldozer Sandbox](https://byan2490357105.github.io/SatCog-WM/)** (`docs/`) directly in your browser to explore:
- **3-Strategy Closed-Loop Replay**: `SatFire-WM Closed-Loop` (**98.3%** WUI protected, dynamically dispatching `Bulldozer_Charlie` on 90 mph Albini spotting breach) vs `Static One-Shot` (**94.39%**) vs `No-Intervention` (**62.49%**), complete with 3D wind streamlines, `+30 min` World Model forecast hologram, and side-by-side `GOES 8×8` vs `World Model 16×16` HUD.
- **🧪 Live Physics Lab**: Click 3D terrain to ignite fires or paint firebreaks, and adjust Wind Speed, Direction, and Fuel Moisture ($M_x = 15\%$ physical extinction) in real time via our browser-side `Float32Array` Rothermel + Level-Set engine.

![SatFire-WM 3D Physics Keyframes](Fire/physics_sim/outputs/california_3d_keyframes.png)

![SatFire-WM On-Board Dual-Brain Demo](Fire/outputs/california_onboard_demo.png)

---

## Multi-Hazard Matrix (`[Phase-0 Simulation]` Benchmarks)

All metrics below are verified **Phase-0 simulation outputs** produced by the reproducible scripts in each hazard directory:

| Hazard Branch | Representative Scenario | Key On-Board World Model Result `[Phase-0 Simulation]` | Downlink & Compression | Wake Duty / SWaP |
| :--- | :--- | :--- | :--- | :--- |
| **[`Fire/`](Fire/README.md) (`SatFire-WM`, Flagship)** | 2025 California Palisades & Eaton Wildfires (90 mph Santa Ana + Spotting) | **97.7%** WUI protected vs **92.1%** ground-latency heuristic (`0–180 min` latency ablation: `97.4±0.8%` → `91.6±3.6%`) | **2.57 KB** vs 210.0 MB (**99.9988%**) | **25.0%** wake, **8.52 W** |
| **[`Flood/`](Flood/README.md) (`SatFlood-WM`)** | 2024 Valencia DANA Flash Flood (Gauge blackout + Peak-stacking) | **100.0%** urban protection (**1429 m³/s** vs **5196 m³/s** peak-stacking) | **1.72 KB** (**99.9992%**) | Event-driven Jetson Orin NX profile |
| **[`Landslide/`](Landslide/README.md) (`SatSlide-WM`)** | 2024 Noto Peninsula $M_w$ 7.6 Cascade (Aftershock + Landslide dam) | **100.0%** protection, **0** breach / **0** crew traps, snow-filtered zero false wakeups | **3.22 KB** (**99.9991%**) | Event-driven Jetson Orin NX profile |
| **[`Typhoon/`](Typhoon/README.md) (`SatTyphoon-WM`)** | 2024 Super Typhoon Yagi (Nearshore RI 88→150 kt + Scatterometer saturation) | **86.2%** net protection vs **23.2%** stale NWP & **77.2%** blind lockdown | **2.54 KB** (**99.9992%**) | Event-driven Jetson Orin NX profile |

---

## Repository Structure

```text
SatCog-WM/
├── Fire/                       # Flagship: SatFire-WM
│   ├── satfire_edge/           # Dual-brain System 1 + System 2 + SWaP-C profiler
│   ├── physics_sim/            # 3D continuous Rothermel PDE + 3D embers + bulldozers + Rerun/MP4/dataset bridge
│   ├── neural_wm/              # <10M PyTorch SatFireJEPAWorldModel + ONNX INT8 export (Linux/Colab GPU)
│   ├── SatFire_WM_Colab_3D_Demo.ipynb  # One-click Free T4 Colab 3D Rerun + Plotly + Training notebook
│   ├── run_california_demo.py
│   └── run_latency_and_ground_ablation.py
├── Flood/                      # SatFlood-WM (2024 Valencia DANA flash flood)
├── Landslide/                  # SatSlide-WM (2024 Noto Mw 7.6 cascade)
├── Typhoon/                    # SatTyphoon-WM (2024 Super Typhoon Yagi)
├── LICENSE                     # MIT
└── README.md
```

---

## Quickstart

### 1. Free Browser 3D Physics + Neural Training (Google Colab T4)

Open [`Fire/SatFire_WM_Colab_3D_Demo.ipynb`](Fire/SatFire_WM_Colab_3D_Demo.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`) to:
- Rotate and scrub the **3D Rerun RViz** wildfire + bulldozer simulation directly in your browser (`rr.notebook_show()`),
- Inspect the interactive **Plotly 3D** counterfactual comparison,
- Train `<10M` `SatFireJEPAWorldModel` on T4 GPU and benchmark FP32/INT8 ONNX inference latency.

### 2. Local CPU Execution (Zero Heavy Dependencies)

```bash
# Flagship Fire dual-brain demo & latency/ground-outage ablation
cd Fire
python run_california_demo.py
python run_latency_and_ground_ablation.py

# Other hazard prototypes
cd ../Flood && python run_valencia_demo.py
cd ../Landslide && python run_noto_demo.py
cd ../Typhoon && python run_yagi_demo.py
```

### 3. Linux / Cloud GPU Neural Training (`Fire/neural_wm/`)

```bash
cd Fire/neural_wm
pip install -r requirements.txt
python train_world_model.py --data-mode simcf --num-episodes 400 --epochs 30 --amp
python export_and_benchmark_onnx.py --ckpt checkpoints/best_satfire_wm.pt
```

---

## Roadmap

- [x] Dual-brain Phase-0 prototypes across Fire, Flood, Landslide, Typhoon
- [x] 3D continuous-physics wildfire + bulldozer simulator & Rerun/Colab browser viewer
- [x] `<10M` PyTorch JEPA/RSSM world model & ONNX export pipeline (`Fire/neural_wm/`)
- [ ] Full Linux GPU benchmarks on real `WildfireSpreadTS` + NIFC firelines
- [ ] Future hazard extensions (Polar sea-ice routing, drought, earthquake early response)
