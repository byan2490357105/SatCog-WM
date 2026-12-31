"""Build 14-slide native editable 16:9 academic PPTX for SatHAB-WM."""

from __future__ import annotations

import io
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

HAB_DIR = Path(__file__).resolve().parent
ROOT = HAB_DIR.parent
PAPER_DIR = ROOT / "Paper"
ASSETS_DIR = HAB_DIR / "ppt_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PAPER_DIR))
from build_academic_pptx import (  # noqa: E402
    AMBER,
    BORDER,
    CORAL,
    NAVY,
    SLATE_BG,
    TEAL,
    TEXT_DARK,
    TEXT_MUTED,
    WHITE,
    SlideBuilder,
    write_pptx,
)

# Configure matplotlib for crisp Chinese + English academic rendering
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_NAVY = f"#{NAVY}"
C_TEAL = f"#{TEAL}"
C_CORAL = f"#{CORAL}"
C_AMBER = f"#{AMBER}"
C_SLATE = f"#{SLATE_BG}"
C_BORDER = f"#{BORDER}"
C_DARK = f"#{TEXT_DARK}"
C_MUTED = f"#{TEXT_MUTED}"
C_WHITE = f"#{WHITE}"
C_BLUE = "#2980B9"


class HABSlideBuilder(SlideBuilder):
    """SlideBuilder subclass with SatHAB-WM specific footer."""

    def add_footer(self, total_slides: int) -> None:
        self.add_textbox(
            0.55,
            7.12,
            9.8,
            0.28,
            [("SatHAB-WM | 面向蓝藻水华潜伏态感知与取水口反事实保卫的星上双脑世界模型", 9.0, False, TEXT_MUTED, "l")],
        )
        self.add_textbox(
            11.2,
            7.12,
            1.55,
            0.28,
            [(f"{self.idx} / {total_slides}", 9.5, True, NAVY, "r")],
        )


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = C_SLATE,
    ec: str = C_BORDER,
    tc: str = C_DARK,
    fs: float = 9.5,
    bold: bool = False,
    lw: float = 1.4,
    radius: float = 0.08,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        fontweight="bold" if bold else "normal",
        linespacing=1.32,
    )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = C_NAVY,
    lw: float = 1.8,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=13),
    )


def gen_fig1_buoyancy_paradox() -> Path:
    out = ASSETS_DIR / "fig1_buoyancy_paradox.png"
    fig, ax = plt.subplots(figsize=(6.8, 4.9), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        5.0,
        6.92,
        "[机理示意] 水柱垂直潜伏-上浮悖论与取水口应急两难",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=C_NAVY,
    )

    # Stage 1
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.3, 4.75),
            9.4,
            1.85,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#EEF4FA",
            edgecolor=C_BLUE,
            linewidth=1.6,
        )
    )
    ax.text(0.55, 6.35, "阶段 1：强风混掺期 (W10 > 6 m/s) —— 表观光学致盲", fontsize=9.8, fontweight="bold", color=C_NAVY, va="center")
    _draw_box(ax, 0.55, 4.95, 2.8, 1.15, "风浪湍流垂向搅拌\n表层微囊藻混入水柱\nB_surf -> B_sub (99.4%)", fc=C_WHITE, ec=C_BLUE, fs=8.8)
    _draw_arrow(ax, 3.42, 5.52, 3.85, 5.52, color=C_BLUE)
    _draw_box(ax, 3.92, 4.95, 2.75, 1.15, "光学 FAI 仅测表层数 cm\n水面指数瞬间“假归零”\n+ ~90% 厚云遮挡断流", fc=C_WHITE, ec=C_CORAL, fs=8.8)
    _draw_arrow(ax, 6.74, 5.52, 7.17, 5.52, color=C_CORAL)
    _draw_box(ax, 7.24, 4.95, 2.25, 1.15, "传统卫星误判：\n“水华已消退”\n丧失水下存量记忆", fc="#FDF2F0", ec=C_CORAL, tc=C_CORAL, fs=8.8, bold=True)

    # Stage 2
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.3, 2.55),
            9.4,
            1.85,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#EAF6F3",
            edgecolor=C_TEAL,
            linewidth=1.6,
        )
    )
    ax.text(0.55, 4.15, "阶段 2：风停升温分层 (W10 < 2.5 m/s) —— 暴发上浮与取水口危机", fontsize=9.8, fontweight="bold", color=C_TEAL, va="center")
    _draw_box(ax, 0.55, 2.75, 2.8, 1.15, "SAR 捕获风速骤降信号\n日间热力分层加速\n(30C 半上浮 t50 = 2.27h)", fc=C_WHITE, ec=C_TEAL, fs=8.8)
    _draw_arrow(ax, 3.42, 3.32, 3.85, 3.32, color=C_TEAL)
    _draw_box(ax, 3.92, 2.75, 2.75, 1.15, "伪空胞正浮力暴发上浮\nB_sub -> B_surf 结皮\n按 2.5% W10 顺风漂移", fc=C_WHITE, ec=C_TEAL, fs=8.8)
    _draw_arrow(ax, 6.74, 3.32, 7.17, 3.32, color=C_AMBER)
    _draw_box(ax, 7.24, 2.75, 2.25, 1.15, "高浓度藻团直扑\n东北岸饮用水取水口\n留给响应时间极短", fc="#FEF9E7", ec=C_AMBER, tc=C_NAVY, fs=8.8, bold=True)

    # Stage 3
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.3, 0.35),
            9.4,
            1.85,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#FDF2F0",
            edgecolor=C_CORAL,
            linewidth=1.6,
        )
    )
    ax.text(0.55, 1.95, "阶段 3：传统应急处置两难博弈 —— 缺乏潜伏态认知导致“要么太晚、要么太贵”", fontsize=9.8, fontweight="bold", color=C_CORAL, va="center")
    _draw_box(ax, 0.55, 0.55, 4.15, 1.15, "被动等 FAI 见绿再打捞 (Reactive FAI)\n发现浮渣时已逼近取水口，净保护仅 20.6%", fc=C_WHITE, ec=C_CORAL, fs=8.8)
    _draw_box(ax, 5.25, 0.55, 4.25, 1.15, "盲目全湖停水/投药 (Blind Shutdown)\n生态与城市停水代价达 25.5%，次生灾害高", fc=C_WHITE, ec=C_AMBER, fs=8.8)

    _draw_arrow(ax, 5.0, 4.72, 5.0, 4.44, color=C_NAVY, lw=1.8)
    _draw_arrow(ax, 5.0, 2.52, 5.0, 2.24, color=C_NAVY, lw=1.8)

    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300, facecolor=C_WHITE)
    plt.close(fig)
    return out


def gen_fig2_gap_to_innovation() -> Path:
    out = ASSETS_DIR / "fig2_gap_to_innovation.png"
    fig, ax = plt.subplots(figsize=(12.2, 5.1), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(2.05, 5.95, "当前最强水华监测的 5 大核心不足", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_CORAL)
    ax.text(6.10, 5.95, "SatHAB-WM 针对性破局模块", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEAL)
    ax.text(10.15, 5.95, "解决的问题与核心优势", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_NAVY)

    rows = [
        (
            "1. 光学仅看水表数厘米\n强风混掺下 FAI 归零致盲，误判消退",
            "云-风双门控 FiLM 编码器\n+ 两层 (z_surf, z_sub) 隐空间表征",
            "强风期冻结光学擦除，保留水下记忆\n风停上浮前提前锁定离岸高危核团",
        ),
        (
            "2. 三湖实测晴空率仅 8–10%\n连阴云雾导致监测与预报断流",
            "穿云 SAR 风场/WST 同化\n+ ConvLSTM 加性细胞记忆走廊",
            "跨多日厚云与风暴连续追踪水柱存量\n不依赖单帧晴空光学图像续命",
        ),
        (
            "3. 浮标稀疏、漏检离岸异轴漂移\n且易发生传感器生物污损 (>2.2 sigma)",
            "决策感知 VoI / EVSI 主动补盲\n+ Cauchy 鲁棒点-面同化门控",
            "仅派 K=1~2 艘 USV 专攻咽喉盲区\n自动抑制生物污损异常尖峰干扰",
        ),
        (
            "4. 现有预报只出风险图，无决策\n被动等见绿太晚，全湖停水代价高",
            "两速可微平流 + 3 通道执行器\n+ CVaR85 尾部风险反事实沙盘",
            "联合调度打捞船+围隔+引江济太调水\n太湖 96h 净保护 65.4% (vs 20.6%)",
        ),
        (
            "5. 星拍地算延迟高 (小时级)\n原始多光谱下传数百 MB 占带宽",
            "<10M System 1 常驻 + KL 惊奇度\n按需唤醒 1.5B-INT4 生成战术报文",
            "常态 64B 心跳零图像下传；相变瞬间\n传 <2 KB 报文，压缩率 >99.99%",
        ),
    ]

    ys = [4.75, 3.65, 2.55, 1.45, 0.35]
    for y, (c1, c2, c3) in zip(ys, rows):
        _draw_box(ax, 0.20, y, 3.70, 0.90, c1, fc="#FDF2F0", ec=C_CORAL, tc=C_DARK, fs=8.8)
        _draw_arrow(ax, 3.95, y + 0.45, 4.30, y + 0.45, color=C_TEAL, lw=2.0)
        _draw_box(ax, 4.35, y, 3.50, 0.90, c2, fc="#EAF6F3", ec=C_TEAL, tc=C_NAVY, fs=8.8, bold=True)
        _draw_arrow(ax, 7.90, y + 0.45, 8.25, y + 0.45, color=C_NAVY, lw=2.0)
        _draw_box(ax, 8.30, y, 3.70, 0.90, c3, fc="#EEF4FA", ec=C_NAVY, tc=C_NAVY, fs=8.8)

    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300, facecolor=C_WHITE)
    plt.close(fig)
    return out


def gen_fig3_dual_brain_arch() -> Path:
    out = ASSETS_DIR / "fig3_dual_brain_arch.png"
    fig, ax = plt.subplots(figsize=(7.4, 4.9), dpi=300)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    ax.text(5.6, 7.12, "[架构示意] SatHAB-WM 星上双脑协同与空-天-水主动感知闭环", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_NAVY)

    # Left: Multi-source Inputs
    _draw_box(ax, 0.25, 5.25, 2.35, 1.35, "光学 FAI / CI_cyano\n(云遮 + 仅表层数 cm)", fc=C_SLATE, ec=C_CORAL, fs=8.6)
    _draw_box(ax, 0.25, 3.65, 2.35, 1.35, "穿云 SAR 风场 + WST\n捕获“强风->风停”相变", fc=C_SLATE, ec=C_BLUE, fs=8.6)
    _draw_box(ax, 0.25, 1.85, 2.35, 1.50, "稀疏浮标 / USV 探针\nVoI 主动选点补盲\n(Cauchy 抗污损门控)", fc="#FEF9E7", ec=C_AMBER, fs=8.5)
    _draw_box(ax, 0.25, 0.35, 2.35, 1.20, "静态水文地形底图\n水掩膜/岸距/取水口", fc=C_SLATE, ec=C_NAVY, fs=8.5)

    # Center: System 1
    ax.add_patch(
        patches.FancyBboxPatch(
            (2.95, 0.35),
            4.05,
            6.35,
            boxstyle="round,pad=0.04,rounding_size=0.16",
            facecolor="#EAF6F3",
            edgecolor=C_TEAL,
            linewidth=1.8,
        )
    )
    ax.text(4.97, 6.45, "System 1：常驻快脑 (<10M)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEAL)
    _draw_box(ax, 3.20, 5.05, 3.55, 1.12, "云-风双门控 FiLM 编码器\n分离 surf_vis 与 sub_vis 更新", fc=C_WHITE, ec=C_TEAL, fs=8.6)
    _draw_box(ax, 3.20, 3.65, 3.55, 1.18, "两层浮力交换 + 双速平流转移\nConvLSTM 记忆守护 z_sub 存量", fc=C_WHITE, ec=C_TEAL, fs=8.6)
    _draw_box(ax, 3.20, 2.25, 3.55, 1.15, "点-面贝叶斯同化器\n把稀疏 USV 探针扩散至全湖盆", fc=C_WHITE, ec=C_AMBER, fs=8.6)
    _draw_box(ax, 3.20, 0.65, 3.55, 1.32, "双路认知输出：\n1) VoI/EVSI 主动补盲热力图\n2) KL 惊奇度 S_t = D_KL(q || p)", fc=C_WHITE, ec=C_NAVY, tc=C_NAVY, fs=8.5, bold=True)

    # Right: Gate & System 2
    _draw_box(ax, 7.45, 5.30, 3.50, 1.35, "S_t <= delta (常态/强风混掺)\n仅下传 64B 心跳包\nSystem 2 深度休眠 (零增量功耗)", fc=C_SLATE, ec=C_BORDER, tc=C_MUTED, fs=8.5)
    ax.add_patch(
        patches.FancyBboxPatch(
            (7.45, 0.35),
            3.50,
            4.60,
            boxstyle="round,pad=0.04,rounding_size=0.16",
            facecolor="#EEF4FA",
            edgecolor=C_NAVY,
            linewidth=1.8,
        )
    )
    ax.text(9.20, 4.70, "System 2：唤醒左脑 (1.5B-INT4)", ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_NAVY)
    _draw_box(ax, 7.68, 3.55, 3.05, 0.90, "BloomPerceptionAgent\n诊断风停分层与潜伏核团方位", fc=C_WHITE, ec=C_NAVY, fs=8.4)
    _draw_box(ax, 7.68, 2.40, 3.05, 0.95, "IntakeDefensePlanner\nCVaR85 推演：打捞+围隔+调水", fc=C_WHITE, ec=C_TEAL, fs=8.4)
    _draw_box(ax, 7.68, 1.25, 3.05, 0.95, "DownlinkCommander\n下传 <2 KB 战术报文 (99.99%)", fc=C_WHITE, ec=C_CORAL, tc=C_CORAL, fs=8.4, bold=True)
    _draw_box(ax, 7.68, 0.50, 3.05, 0.58, "太湖/巢湖应急调度 + USV 派单", fc=C_NAVY, ec=C_NAVY, tc=C_WHITE, fs=8.4, bold=True)

    # Arrows
    for y_in in [5.90, 4.30, 2.60, 0.95]:
        _draw_arrow(ax, 2.62, y_in, 2.95, y_in, color=C_NAVY, lw=1.5)
    _draw_arrow(ax, 4.97, 5.03, 4.97, 4.85, color=C_TEAL, lw=1.4)
    _draw_arrow(ax, 4.97, 3.63, 4.97, 3.42, color=C_TEAL, lw=1.4)
    _draw_arrow(ax, 4.97, 2.23, 4.97, 2.00, color=C_TEAL, lw=1.4)
    _draw_arrow(ax, 6.78, 1.50, 7.45, 5.90, color=C_MUTED, lw=1.4)
    _draw_arrow(ax, 6.78, 1.20, 7.45, 3.60, color=C_CORAL, lw=2.0)
    ax.text(
        7.16,
        2.35,
        "S_t > δ\n唤醒",
        fontsize=8.2,
        fontweight="bold",
        color=C_CORAL,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=C_WHITE, edgecolor=C_CORAL, linewidth=0.8),
    )

    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300, facecolor=C_WHITE)
    plt.close(fig)
    return out


def gen_fig4_neural_mechanisms() -> Path:
    out = ASSETS_DIR / "fig4_neural_mechanisms.png"
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    ax.text(5.0, 6.75, "[核心机理] 云-风双门控编码与两层浮力-双速可微平流转移", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_NAVY)

    # Top Panel: CloudWindGatedEncoder
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.25, 3.70),
            9.5,
            2.75,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#EEF4FA",
            edgecolor=C_NAVY,
            linewidth=1.5,
        )
    )
    ax.text(0.50, 6.20, "创新模块 A：CloudWindGatedEncoder（解决强风致盲擦除记忆）", fontsize=9.5, fontweight="bold", color=C_NAVY, va="center")
    _draw_box(ax, 0.50, 4.65, 2.35, 1.25, "光学 FAI + WST\n+ 云掩膜 cloud_mask\n-> FiLM(cloud_vis)", fc=C_WHITE, ec=C_BLUE, fs=8.4)
    _draw_box(ax, 0.50, 3.88, 2.35, 0.62, "SAR 风速 -> mix_prob", fc="#FEF9E7", ec=C_AMBER, fs=8.3)
    _draw_arrow(ax, 2.90, 5.45, 3.45, 5.45, color=C_TEAL)
    _draw_arrow(ax, 2.90, 4.20, 3.45, 4.35, color=C_AMBER)
    _draw_box(ax, 3.50, 5.05, 2.90, 0.85, "表层分支 surf_vis = cloud_vis\n直接同化清晰水面观测", fc=C_WHITE, ec=C_TEAL, fs=8.4)
    _draw_box(ax, 3.50, 3.92, 2.90, 0.92, "潜伏分支 sub_vis =\ncloud_vis * (1 - 0.85*mix_prob)", fc="#EAF6F3", ec=C_TEAL, tc=C_NAVY, fs=8.3, bold=True)
    _draw_arrow(ax, 6.45, 5.45, 6.95, 5.05, color=C_NAVY)
    _draw_arrow(ax, 6.45, 4.38, 6.95, 4.75, color=C_NAVY)
    _draw_box(ax, 7.00, 4.15, 2.50, 1.50, "分离后验头\n(mu_surf, mu_sub)\n强风期零 FAI 不再\n覆盖水下记忆 z_sub", fc=C_WHITE, ec=C_NAVY, tc=C_NAVY, fs=8.5, bold=True)

    # Bottom Panel: VerticalBuoyancyAdvectionTransition
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.25, 0.30),
            9.5,
            3.10,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#EAF6F3",
            edgecolor=C_TEAL,
            linewidth=1.5,
        )
    )
    ax.text(0.50, 3.15, "创新模块 B：VerticalBuoyancyAdvectionTransition（两层交换 + 双速平流）", fontsize=9.5, fontweight="bold", color=C_TEAL, va="center")
    _draw_box(ax, 0.50, 1.65, 2.15, 1.20, "隐态解耦\nz_surf (32 ch)\nz_sub  (32 ch)", fc=C_WHITE, ec=C_TEAL, fs=8.6, bold=True)
    _draw_arrow(ax, 2.70, 2.25, 3.05, 2.25, color=C_TEAL)
    _draw_box(ax, 3.10, 1.65, 2.65, 1.20, "垂向浮力交换\nr_down (风混掺下沉)\nr_up (暖静正浮力上浮)", fc=C_WHITE, ec=C_TEAL, fs=8.4)
    _draw_arrow(ax, 5.80, 2.25, 6.15, 2.25, color=C_NAVY)
    _draw_box(ax, 6.20, 1.65, 3.30, 1.20, "F.grid_sample 双速可微平流\nv_surf (快, 受围隔 boom 阻挡)\nv_sub (剪切滞后, 打捞汇削减)", fc=C_WHITE, ec=C_NAVY, fs=8.3)
    _draw_box(ax, 0.50, 0.50, 9.00, 0.85, "ConvLSTM 加性记忆走廊 (h_fast, c_mem) -> 输出先验 (mu_prior, logvar_prior) & 惊奇度监控", fc=C_NAVY, ec=C_NAVY, tc=C_WHITE, fs=8.8, bold=True)

    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300, facecolor=C_WHITE)
    plt.close(fig)
    return out


def gen_fig5_roadmap() -> Path:
    out = ASSETS_DIR / "fig5_roadmap.png"
    fig, ax = plt.subplots(figsize=(12.2, 2.75), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 2.8)
    ax.axis("off")

    stages = [
        ("Stage 0 (已完成)", "太湖 96h 原型验证\n净保护 65.42% (vs 20.62%)\n压缩 99.9994% | 7.25 W", "#EAF6F3", C_TEAL, C_TEAL),
        ("Stage 1 (已完成)", "PDE 4/4 定律 100% 通过\n2019–2025 三湖真实库建成\n637 序列 (风停突发 57.8%)", "#EAF6F3", C_TEAL, C_TEAL),
        ("Stage 2A (代码就绪 -> 立即开跑)", "Kaggle 双 T4 满载运行 Exp 1–5\n7 模型x3 种子 / 6 主动感知策略\nNOAA 浮标证伪 & INT8 ONNX", "#FEF9E7", C_AMBER, C_NAVY),
        ("Stage 2B (论文与投稿)", "收敛消融与 Wilcoxon 检验\n完成与 SatFire-WM 呼应的\n顶会成稿与开源基准发布", "#EEF4FA", C_NAVY, C_NAVY),
    ]

    xs = [0.20, 3.22, 6.24, 9.26]
    for i, (x, (title, body, fc, ec, tc)) in enumerate(zip(xs, stages)):
        _draw_box(ax, x, 0.25, 2.75, 2.25, f"{title}\n\n{body}", fc=fc, ec=ec, tc=tc, fs=8.8, bold=(i >= 2), lw=1.8)
        if i < 3:
            _draw_arrow(ax, x + 2.78, 1.38, x + 2.99, 1.38, color=C_NAVY, lw=2.0)

    fig.tight_layout(pad=0.15)
    fig.savefig(out, dpi=300, facecolor=C_WHITE)
    plt.close(fig)
    return out


def build_hab_slides(media_registry: Dict[Path, str], figs: Dict[str, Path]) -> List[SlideBuilder]:
    slides: List[SlideBuilder] = []

    # 1. Cover
    s1 = HABSlideBuilder(1)
    s1.add_rect(0.0, 0.0, 0.42, 7.5, NAVY)
    s1.add_rect(0.42, 0.0, 0.10, 7.5, TEAL)
    s1.add_textbox(1.0, 1.15, 11.4, 0.45, [("水华灾害监测 (HAB) 项目启动与立项汇报  ·  对标 Fire 旗舰主线", 13.0, True, TEAL, "l")])
    s1.add_textbox(
        1.0,
        1.75,
        11.5,
        1.45,
        [
            ("面向蓝藻水华潜伏态感知与取水口反事实保卫的星上双脑世界模型", 28.0, True, NAVY, "l"),
            ("SatHAB-WM: Bridging Optical Wind-Mixing Blindness & Counterfactual Intake Defense", 15.0, False, TEXT_MUTED, "l"),
        ],
    )
    s1.add_rect(1.0, 3.55, 11.2, 1.95, SLATE_BG, line_hex=BORDER, rounded=True)
    s1.add_textbox(
        1.25,
        3.70,
        10.7,
        1.65,
        [
            ("本汇报聚焦四大核心问题：", 13.0, True, NAVY, "l"),
            ("1. 为什么做（工作价值）：破解浅水湖泊“强风致盲 -> 风停暴发 -> 取水口危机”生死线。", 11.5, False, TEXT_DARK, "l"),
            ("2. 与现有最强手段相比：正面对标 NOAA CyAN/NCCOS、NASA PACE、GLERL 浮标与 AI/物理预报，讲清弥补的五大不足。", 11.5, False, TEXT_DARK, "l"),
            ("3. 核心创新与阶段实证：严格区分 [文献核查]、[Stage-1 实测]、[Phase-0 实测] 与 [待 Kaggle 双 T4 实测]。", 11.5, True, TEAL, "l"),
        ],
    )
    s1.add_textbox(1.0, 5.90, 11.2, 0.55, [("汇报人：项目组  |  场景覆盖：太湖 / 巢湖（训练与同域测试）→ 北美西伊利湖（跨大洲 OOD）", 11.5, False, TEXT_MUTED, "l")])
    s1.notes = "各位老师同学好，今天汇报我们在水华灾害监测 HAB 方向的立项价值、核心创新点，以及与当前国际最强水华监测手段的正面对比和阶段实测进展。"
    slides.append(s1)

    # 2. Core Paradox & Real Data Evidence
    s2 = HABSlideBuilder(2)
    s2.add_header("01 / Crisis & Core Paradox", "浅水湖泊水华监控面临“强风致盲—骤停暴发—处置两难”三重死结")
    s2.add_image_fit(media_registry, figs["fig1"], 0.45, 1.18, 6.80, 4.90)
    s2.add_rect(7.45, 1.22, 5.35, 2.70, SLATE_BG, line_hex=NAVY, rounded=True)
    s2.add_textbox(
        7.65,
        1.34,
        4.95,
        2.45,
        [
            ("真实卫星审计揭示残酷观测现实 [Stage-1 实测]：", 12.0, True, NAVY, "l"),
            ("• 2019–2025 太湖/巢湖/西伊利湖 2,607 景卫星统计：", 10.8, False, TEXT_DARK, "l"),
            ("  晴空水体覆盖率仅 8.18% / 8.46% / 10.48%（约 90% 被云雾遮挡）。", 10.8, True, CORAL, "l"),
            ("• 全部 637 条时序切片中，风停突发上浮序列占比达 57.8% (368/637)。", 10.8, True, TEAL, "l"),
            ("• 强风浪下表层 FAI 瞬间归零，但水下潜伏藻量 B_sub 依然高企。", 10.8, False, TEXT_DARK, "l"),
        ],
    )
    s2.add_rect(7.45, 4.08, 5.35, 2.00, "FEF9E7", line_hex=AMBER, rounded=True)
    s2.add_textbox(
        7.65,
        4.20,
        4.95,
        1.76,
        [
            ("饮用水取水口保卫战的工程痛点：", 12.0, True, AMBER, "l"),
            ("• 等光学卫星看到湖面成片绿膜再派船打捞，藻团已直扑东北岸取水口；", 10.8, False, TEXT_DARK, "l"),
            ("• 若缺乏潜伏核团位置与漂移推演而盲目全湖停水投药，城市供水与生态代价超 25%。", 10.8, False, TEXT_DARK, "l"),
        ],
    )
    s2.add_textbox(
        0.55,
        6.20,
        12.2,
        0.68,
        [("工作价值定位：把水华监测从“晴天看表层浮渣面积”升级为“全天候追踪水柱潜伏态并提前保卫取水口”。", 12.0, True, NAVY, "l")],
        fill_hex=SLATE_BG,
        line_hex=BORDER,
    )
    s2.notes = "这张图说明我们为什么要做 SatHAB-WM：真实卫星审计表明三湖晴空率只有 8% 到 10%，而且风停突发上浮占了一半以上。传统方法在强风和云层下直接失明。"
    slides.append(s2)

    # 3. SOTA Critique I: Operational Systems
    s3 = HABSlideBuilder(3)
    s3.add_header("02 / SOTA Critique I (Operational)", "与当前最强业务监测手段对比：NOAA/CyAN、PACE 与浮标网存在四大盲区")
    s3.add_table(
        0.55,
        1.25,
        12.2,
        4.65,
        [2.95, 3.05, 3.15, 3.05],
        [
            ["当前最强业务手段 [文献核查]", "核心优势与行业天花板", "未解决的致命不足", "SatHAB-WM 弥补方案"],
            ["NOAA NCCOS / CyAN\n(Sentinel-3 OLCI + LEOFS)", "国际业务金标准：300m 逐日 CI_cyano 监测 + 3–5 天水动力轨迹预报。", "仅探水表数厘米；>15 kt 强风混掺与厚云即盲；无干预优化。", "引入云-风双门控与穿云 SAR，强风期保留水下 B_sub 记忆。"],
            ["NASA PACE OCI\n(2024+ 高光谱水色)", "连续紫外-短波红外高光谱，全球最强藻种与功能群光学辨识力。", "仍受云层与水表穿透深度限制；~1 km 分辨率难锁近岸取水口。", "融合高分静态取水口走廊与 250m 隐空间，聚焦近岸保卫。"],
            ["太湖/伊利湖原位浮标网\n(NOAA GLERL / 太湖站)", "可直测藻蓝蛋白、垂向剖面与微囊藻毒素，点位精度最高。", "空间极度稀疏、易生物污损，看不见离岸数公里异轴潜伏核团。", "VoI/EVSI 主动调度 K 艘无人船补盲 + Cauchy 抗污损门控。"],
            ["传统应急处置\n(见绿打捞 / 全湖停水投药)", "现场工程执行直接，或一刀切强行切断污染源。", "见绿打捞滞后失守；盲目停水/投撒粘土带来 >25% 生态经济代价。", "CVaR85 反事实沙盘联合调度打捞+围隔+调水，低代价保供水。"],
        ],
        font_pt=9.8,
    )
    s3.add_textbox(
        0.55,
        6.08,
        12.2,
        0.76,
        [("核心结论：国际最强业务系统强在“晴天表层监测”与“点位直测”，但在“强风云盲水下记忆、主动补盲、反事实工程调度”三环完全断档。", 11.8, True, TEAL, "l")],
        fill_hex=SLATE_BG,
        line_hex=BORDER,
    )
    s3.notes = "我们把当前国际上最强的业务系统全部拉出来对标：NOAA CyAN 和 NASA PACE 都是光学表层卫星，强风和厚云一遮就瞎；浮标站太稀疏且会污损。我们正好补上这几块短板。"
    slides.append(s3)

    # 4. SOTA Critique II: Academic AI & Physics
    s4 = HABSlideBuilder(4)
    s4.add_header("03 / SOTA Critique II (Academic AI)", "与 2024–2026 前沿学术模型对比：SatHAB-WM 精准占领四合一空白")
    s4.add_table(
        0.55,
        1.25,
        12.2,
        4.35,
        [3.35, 2.15, 2.25, 2.25, 2.20],
        [
            ["前沿学术路线与代表作 [文献核查]", "强风/厚云下\n潜伏态记忆", "主动感知补盲\n+ 抗污损同化", "工程干预\n反事实规划", "星上端侧轻量\n+ 压缩下传"],
            ["时空深度预报 (FAI+CNN-LSTM, Met U-Net, UTAE, SimVP)", "否 (零 FAI 擦除记忆)", "否 (被动映射)", "否 (无动作条件)", "否 (常规回传)"],
            ["机器学习多日预警 (QPSO-RF / LightGBM + THQBCA)", "仅隐式气象回归", "否", "否 (仅风险图)", "否 (地面中心)"],
            ["3D 拉格朗日浮力-湍流模型 (Feng et al., Water Res. 2025)", "是 (物理机制最细)", "否 (无实时点-面同化)", "少见闭环调度", "否 (地面超算)"],
            ["通用遥感世界模型 (RS-WorldModel / EO-WM)", "否 (默认清晰/像素)", "否", "否 (被动生成)", "否 (>100M~数B)"],
            ["SatHAB-WM (本文星上双脑世界模型)", "是 (双门控+两层)", "是 (VoI+Cauchy)", "是 (CVaR85 沙盘)", "是 (<10M+1.5B)"],
        ],
        font_pt=10.0,
    )
    s4.add_rect(0.55, 5.78, 12.2, 1.05, "FEF9E7", line_hex=AMBER, rounded=True)
    s4.add_textbox(
        0.78,
        5.90,
        11.7,
        0.82,
        [
            ("诚实学术边界声明：", 11.8, True, AMBER, "l"),
            ("1) 卫星无法直接测定微囊藻毒素 (Microcystin) 浓度，仍需结合原位采样化验；2) 晴好无遮挡长周期机理复盘中，地面 3D 水动力仿真仍具最高空间保真度。", 11.0, False, TEXT_DARK, "l"),
        ],
    )
    s4.notes = "学术界对比同样清晰：通用时空网络在强风期会被零 FAI 误导；3D 物理仿真太重上不了星；只有 SatHAB-WM 占领了四合一空白，同时我们也诚实承认卫星无法直测藻毒素。"
    slides.append(s4)

    # 5. Core Value & 5 Gaps Bridged
    s5 = HABSlideBuilder(5)
    s5.add_header("04 / Core Value & 5 Gaps Bridged", "核心价值全景：相对现有最优水华监测手段，弥补五大不足并确立五大优势")
    s5.add_image_fit(media_registry, figs["fig2"], 0.50, 1.15, 12.30, 5.10)
    s5.add_rect(0.55, 6.32, 12.2, 0.62, NAVY, rounded=True)
    s5.add_textbox(
        0.78,
        6.42,
        11.7,
        0.42,
        [("一句话总结价值跃迁：从“事后被动数湖面绿色像素”跃迁为“风停上浮前主动派船补盲、精准拦护取水口且压缩 >99.99% 下传”。", 12.0, True, WHITE, "l")],
    )
    s5.notes = "这一页是整场汇报最直观的价值对照图，把当前最强水华监测手段的五个硬伤、我们对应的五个破局模块，以及最终换来的五个量化优势一一对应起来。"
    slides.append(s5)

    # 6. Dual-Brain System Architecture
    s6 = HABSlideBuilder(6)
    s6.add_header("05 / Dual-Brain System Architecture", "总体架构：常驻 <10M 水柱双层世界模型 + 惊奇度唤醒 1.5B-INT4 决策左脑")
    s6.add_image_fit(media_registry, figs["fig3"], 0.40, 1.18, 7.40, 4.90)
    s6.add_rect(7.95, 1.22, 4.85, 2.55, SLATE_BG, line_hex=TEAL, rounded=True)
    s6.add_textbox(
        8.12,
        1.34,
        4.50,
        2.32,
        [
            ("System 1 常驻快脑 (<10M 神经体量)：", 11.8, True, TEAL, "l"),
            ("• 实时同化云遮光学 + 穿云 SAR 风场 + WST + USV 探针。", 10.4, False, TEXT_DARK, "l"),
            ("• 维护两层隐态 (z_surf, z_sub) 与解析 KL 惊奇度 S_t。", 10.4, False, TEXT_DARK, "l"),
            ("• Phase-0 实测：5.65 ms/帧，180 MB 显存，平均功耗 7.25 W。", 10.4, True, NAVY, "l"),
        ],
    )
    s6.add_rect(7.95, 3.92, 4.85, 2.20, WHITE, line_hex=NAVY, rounded=True)
    s6.add_textbox(
        8.12,
        4.04,
        4.50,
        1.96,
        [
            ("System 2 按需唤醒左脑 (1.5B-INT4)：", 11.8, True, NAVY, "l"),
            ("• 仅风停分层 (S_t > delta) 时唤醒，占空比低至 6.2%。", 10.4, False, TEXT_DARK, "l"),
            ("• 3 智能体协同评估 CVaR85，下传 <2 KB 战术报文。", 10.4, False, TEXT_DARK, "l"),
            ("• 替代 288 MB 原始图像流，压缩率达 99.9994%。", 10.4, True, TEAL, "l"),
        ],
    )
    s6.add_textbox(
        0.55,
        6.22,
        12.2,
        0.66,
        [("设计哲学：用 <10M 轻量化物理世界模型解决 94% 常规帧的连续监控，把 1.5B 大模型的宝贵功耗留给相变瞬间的高价值反事实决策。", 11.5, True, TEXT_DARK, "l")],
        fill_hex=SLATE_BG,
        line_hex=BORDER,
    )
    s6.notes = "总体架构延续并深化了 Fire 的双脑设计：右脑常驻 10M 世界模型每帧只花 5.65 毫秒、7.25 瓦功耗；左脑 1.5B 模型平时休眠，只在风停分层惊奇度超限时唤醒一次。"
    slides.append(s6)

    # 7. Technical Innovation I
    s7 = HABSlideBuilder(7)
    s7.add_header("06 / Technical Innovation I", "核心创新一：云-风双门控 FiLM 与两层浮力-双速平流，根治潜伏记忆擦除")
    s7.add_image_fit(media_registry, figs["fig4"], 0.45, 1.18, 6.80, 4.80)
    s7.add_rect(7.45, 1.22, 5.35, 4.76, SLATE_BG, line_hex=BORDER, rounded=True)
    s7.add_textbox(
        7.65,
        1.35,
        4.95,
        4.50,
        [
            ("为何通用 U-Net / ConvLSTM 在水华场景失灵？", 12.0, True, CORAL, "l"),
            ("通用网络看到晴空水面 FAI=0 时，会直接把隐藏状态清零；而微囊藻只是被风搅进了水下。", 10.5, False, TEXT_DARK, "l"),
            ("SatHAB-WM 两大可微物理归纳偏置 [架构设计]：", 12.0, True, NAVY, "l"),
            ("1. 双门控更新：sub_vis = cloud_vis * (1 - 0.85 * mix_prob)，强风期冻结光学对 z_sub 的擦除。", 10.5, False, TEXT_DARK, "l"),
            ("2. 两层垂直交换：学习风致下沉 r_down 与暖静上浮 r_up。", 10.5, False, TEXT_DARK, "l"),
            ("3. 双速可微平流：F.grid_sample 显式区分表层风漂与水下滞后，浮筒围隔 boom 仅阻表层，打捞汇削减两层。", 10.5, True, TEAL, "l"),
        ],
    )
    s7.add_textbox(
        0.55,
        6.16,
        12.2,
        0.72,
        [("代码落点：HAB/neural_wm/model.py 中 CloudWindGatedEncoder 与 VerticalBuoyancyAdvectionTransition 已实现，支持端到端训练与 ONNX 导出。", 11.2, True, NAVY, "l")],
        fill_hex="EAF6F3",
        line_hex=TEAL,
    )
    s7.notes = "技术上第一个核心创新是针对水柱垂直迁移设计的双门控和双速可微平流：它让模型在强风混掺期不会忘记水下藻团，并且能准确模拟浮筒围隔只挡表层漂移的物理约束。"
    slides.append(s7)

    # 8. Technical Innovation II
    s8 = HABSlideBuilder(8)
    s8.add_header("07 / Technical Innovation II", "核心创新二：决策感知 VoI/EVSI 主动补盲 + 抗污损同化 + CVaR85 反事实保卫")
    s8.add_rect(0.55, 1.28, 5.95, 4.70, SLATE_BG, line_hex=TEAL, rounded=True)
    s8.add_rect(0.55, 1.28, 5.95, 0.50, TEAL)
    s8.add_textbox(0.75, 1.35, 5.55, 0.36, [("主动感知与抗生物污损同化 (空-天-水协同)", 13.0, True, WHITE, "l")])
    s8.add_textbox(
        0.75,
        1.92,
        5.55,
        3.95,
        [
            ("• 决策感知 VoI 热力图：VoI = sigma_epi * Corridor_up * Ambiguity_crisis，拒绝把无人船浪费在远离取水口或已确定的安全区。", 11.0, False, TEXT_DARK, "l"),
            ("• 反事实 EVSI 选点：评估在 (r,c) 采样后能否翻转最优布防决策，仅用 K=1~2 次探针击败 Max-Variance 与随机采样。", 11.0, True, NAVY, "l"),
            ("• 跨尺度点-面贝叶斯同化 (SparsePointToFieldAssimilator)：多尺度空洞卷积将稀疏浮标信息扩散至全湖盆。", 11.0, False, TEXT_DARK, "l"),
            ("• Cauchy 鲁棒门控：自动衰减 >2.2 sigma 的传感器生物污损尖峰。", 11.0, True, CORAL, "l"),
        ],
    )

    s8.add_rect(6.80, 1.28, 5.95, 4.70, WHITE, line_hex=NAVY, rounded=True)
    s8.add_rect(6.80, 1.28, 5.95, 0.50, NAVY)
    s8.add_textbox(7.00, 1.35, 5.55, 0.36, [("CVaR85 反事实干预规划与因果严密性验证", 13.0, True, WHITE, "l")])
    s8.add_textbox(
        7.00,
        1.92,
        5.55,
        3.95,
        [
            ("• 3 通道联合工程调度：移动打捞船 (skimmer) + 浮筒围隔 (boom) + 引江济太调水闸门 (diversion)。", 11.0, False, TEXT_DARK, "l"),
            ("• CVaR85 尾部风险最小化：专砍最坏 15% 极端风向漂移导致的取水口沦陷风险，同时避免盲目全湖停水。", 11.0, True, TEAL, "l"),
            ("• 三工况压力覆盖：true_crisis (真危机)、false_alarm (假警报防误停水)、off_axis (异轴侧翼突袭)。", 11.0, False, TEXT_DARK, "l"),
            ("• 异区安慰剂检验 (Placebo Test)：在西南远角施放无效动作，验证保护增益归因于真实走廊因果而非伪相关。", 11.0, True, NAVY, "l"),
        ],
    )
    s8.add_textbox(
        0.55,
        6.16,
        12.2,
        0.72,
        [("机制闭环：卫星发现不确定性咽喉 -> VoI 派 USV 定点采样 -> 抗污损同化修正隐态 -> CVaR85 择优下达最小代价拦截方案。", 11.8, True, TEAL, "l")],
        fill_hex=SLATE_BG,
        line_hex=BORDER,
    )
    s8.notes = "第二个核心创新是空-天-水主动感知和反事实决策：一方面用 EVSI 只派无人船去能翻转决策的咽喉盲区，并防生物污损；另一方面用 CVaR85 防止漏报真危机或误报假警报。"
    slides.append(s8)

    # 9. Stage-1 Verification I: PDE Physics Laws
    s9 = HABSlideBuilder(9)
    s9.add_header("08 / Stage-1 Verification I (Physics)", "Stage-1 连续两层水动力 PDE 引擎通过 4/4 物理定律自检，奠定高保真底座")
    s9.add_image_fit(media_registry, HAB_DIR / "physics_sim" / "outputs" / "hab_physics_laws_verification.png", 0.45, 1.18, 7.65, 5.65)
    s9.add_table(
        8.25,
        1.25,
        4.55,
        3.55,
        [1.55, 1.75, 1.25],
        [
            ["物理定律 [实测]", "核心检验指标", "结果"],
            ["Law 1\n风致混掺守恒", "表层耗尽 99.38%\n总质量误差 0.000%", "通过"],
            ["Law 2\n浮力与 Q10 升温", "30C t50=2.27h\nQ10 加速 1.983x", "通过"],
            ["Law 3\n风漂与剪切滞后", "表层漂移 2.498% W10\n水下滞后 0.32x", "通过"],
            ["Law 4\n干预单调性", "取水口暴露降 88.11%\n净保护 15%->37.1%", "通过"],
        ],
        font_pt=9.6,
    )
    s9.add_rect(8.25, 4.98, 4.55, 1.85, SLATE_BG, line_hex=TEAL, rounded=True)
    s9.add_textbox(
        8.42,
        5.10,
        4.20,
        1.60,
        [
            ("连续 PDE 引擎价值 [Stage-1 实测]：", 11.5, True, NAVY, "l"),
            ("• 250m 分辨率有限体积迎风平流 + 自动 CFL 子步。", 10.2, False, TEXT_DARK, "l"),
            ("• 内置太湖、巢湖、西伊利湖真实岸线与取水口，可一键导出成对反事实物理真值轨迹。", 10.2, True, TEAL, "l"),
        ],
    )
    s9.notes = "我们没有用粗糙启发式规则凑数，而是先建了一个量纲化两层水动力 PDE 求解器，并且 4 条物理定律全部实测通过，质量守恒误差为 0%，Q10 加速 1.983 倍。"
    slides.append(s9)

    # 10. Stage-1 Verification II: Real Multi-Lake Dataset
    s10 = HABSlideBuilder(10)
    s10.add_header("09 / Stage-1 Verification II (Real Data)", "已建成 2019–2025 跨大洲三湖真实卫星序列库：晴空率仅 8–10%，风停突发占 57.8%")
    s10.add_image_fit(media_registry, HAB_DIR / "sathab_realts_v1" / "real_hab_dataset_audit.png", 0.45, 1.25, 7.60, 3.35)
    s10.add_table(
        0.45,
        4.75,
        7.60,
        2.05,
        [1.50, 2.50, 1.80, 1.80],
        [
            ["数据集切分", "湖泊与年份范围", "总序列数", "风停上浮序列"],
            ["train", "太湖 + 巢湖 (2019–2022)", "360", "222"],
            ["val / test", "太湖 + 巢湖 (2023 / 2024–2025)", "31 / 74", "12 / 22"],
            ["ood_erie", "北美西伊利湖 (2019–2025 零样本)", "172", "112"],
        ],
        font_pt=9.6,
    )
    s10.add_rect(8.25, 1.25, 4.55, 5.55, SLATE_BG, line_hex=NAVY, rounded=True)
    s10.add_textbox(
        8.42,
        1.42,
        4.20,
        5.20,
        [
            ("严防泄露与真实世界闭环设计：", 12.2, True, NAVY, "l"),
            ("• 多源真实构建：Microsoft Planetary Computer STAC 卫星序列 + Open-Meteo 历史逐日气象。", 10.6, False, TEXT_DARK, "l"),
            ("• 严格时域与跨洲隔离：2019–2022 训练、2023 验证、2024–2025 测试，并在北美西伊利湖做跨大洲零样本 OOD 验证。", 10.6, True, TEAL, "l"),
            ("• 真实原位浮标接入：ingest_noaa_erie_buoys.py 已对接 NOAA GLERL 公开站位数据，用于强风期水下隐态物理证伪。", 10.6, False, TEXT_DARK, "l"),
            ("• 数据规模：3 湖共 2,607 景有效过境，637 条完整时序。", 10.6, True, NAVY, "l"),
        ],
    )
    s10.notes = "真实数据底座也已经在本机建好打包（sathab_realts_v1.zip）：横跨 2019 到 2025 年，覆盖中国太湖、巢湖和北美西伊利湖，严格按年份和跨大洲切分防泄露。"
    slides.append(s10)

    # 11. Phase-0 Results: Taihu 96h Defense
    s11 = HABSlideBuilder(11)
    s11.add_header("10 / Phase-0 Results (Taihu 96h)", "太湖 96h 取水口保卫战实测：净保护率达 65.4%（较见绿打捞 +44.8 pp），压缩 99.9994%")
    s11.add_image_fit(media_registry, HAB_DIR / "outputs" / "taihu_hab_onboard_demo.png", 0.45, 1.18, 7.70, 5.72)
    s11.add_table(
        8.30,
        1.22,
        4.55,
        2.80,
        [1.95, 1.30, 1.30],
        [
            ["策略 [Phase-0 实测]", "净保护率", "生态/停水代价"],
            ["No Intervention", "15.00%", "0.0%"],
            ["Reactive FAI (见绿打捞)", "20.62%", "1.4%"],
            ["Blind Shutdown (全湖停水)", "46.99%", "25.5%"],
            ["SatHAB-WM (双脑决策)", "65.42%", "2.6%"],
        ],
        font_pt=9.6,
    )
    s11.add_rect(8.30, 4.18, 4.55, 2.70, SLATE_BG, line_hex=TEAL, rounded=True)
    s11.add_textbox(
        8.45,
        4.30,
        4.25,
        2.45,
        [
            ("关键实测亮点 (demo_report.json)：", 11.8, True, NAVY, "l"),
            ("• 提前锁定：前 30h 强风下表面 FAI 为 0，System 1 精准追踪 21.6–25.7 km2 水下 B_sub。", 10.2, False, TEXT_DARK, "l"),
            ("• 精准唤醒：36h 风速骤降至 2.25 m/s 时惊奇度 S_t=4.67 唤醒左脑，仅 1/16 帧唤醒 (6.2%)。", 10.2, False, TEXT_DARK, "l"),
            ("• 极简数传：下传 1.64 KB 战术报文替代 288 MB 影像，压缩 99.9994%，功耗 7.25 W。", 10.2, True, TEAL, "l"),
        ],
    )
    s11.notes = "在太湖 96 小时原型实测中，前 30 小时表面 FAI 完全归零，我们的世界模型精准咬住水下潜伏核团；36 小时风速骤降时唤醒左脑联动调水与预打捞，净保护率达到 65.42%。"
    slides.append(s11)

    # 12. Stage-2 Zero-Strawman Benchmark Suite
    s12 = HABSlideBuilder(12)
    s12.add_header("11 / Stage-2 Zero-Strawman Benchmark", "Stage-2 零稻草人顶会评测体系已全部代码就绪，五大实验待双 T4 GPU 开跑")
    s12.add_table(
        0.55,
        1.25,
        12.2,
        4.55,
        [2.45, 4.15, 3.35, 2.25],
        [
            ["Stage-2 实验", "零稻草人公平对比设计", "核心输出指标", "当前状态"],
            ["Exp 1: 多湖基准\n(benchmark_real_hab)", "7 模型 x 3 种子 (UNet/ConvLSTM/UTAE/SimVP/No-Gate/Full)，同 15 通道输入。", "AUPRC, F1, IoU, Intake-RMSE, ECE, p 值", "代码就绪\n[待 Kaggle T4]"],
            ["Exp 2: 主动感知\n(benchmark_real_hab)", "同 Full 模型对比 6 策略 (Passive/Fixed/Random/Prox/MaxVar/VoI)，对齐 NOAA。", "K=0/1/2/4 RMSE 与 NOAA 相关性", "代码就绪\n[待 Kaggle T4]"],
            ["Exp 3: 因果闭环\n(active_causal_loop)", "7 策略 x 3 湖 x 3 工况；含安慰剂、生物污损与极端云压测。", "Net Prot %, ITE, 单调性, Pareto", "代码就绪\n[待 Kaggle T4]"],
            ["Exp 4: Sys2 微调\n(finetune_sys2_qlora)", "Qwen2.5-1.5B 4-bit QLoRA + SimPO（切片交叉熵防 T4 OOM）。", "战术报文 JSON 解析与动作匹配率", "代码就绪\n[待 Kaggle T4]"],
            ["Exp 5: 端侧压测\n(profile_edge_deploy)", "导出 FP32 / INT8 ONNX 并实测单步延迟与吞吐。", "单帧 ms 延迟、体积与显存", "代码就绪\n[待 Kaggle T4]"],
        ],
        font_pt=9.6,
    )
    s12.add_textbox(
        0.55,
        5.98,
        12.2,
        0.84,
        [("一键复现：已封装 SatHAB_WM_Kaggle_Full_Benchmark.ipynb，可在 Kaggle 双 T4 跑通 Exp 1–5 并导出 <5 MB 结果包。", 11.8, True, TEAL, "l")],
        fill_hex=SLATE_BG,
        line_hex=BORDER,
    )
    s12.notes = "为防止审稿人质疑我们对比弱基线，Stage-2 我们写好了完全公平的零稻草人评测代码：所有基线吃同样的 15 通道输入，并包含 NOAA 浮标真值对齐和安慰剂检验，只待上 Kaggle 双 T4 开跑。"
    slides.append(s12)

    # 13. Cross-Hazard Synergy & Roadmap
    s13 = HABSlideBuilder(13)
    s13.add_header("12 / Fire x HAB Synergy & Roadmap", "与 Fire 形成“火-水”双旗舰范式呼应，下一步快速完成双 T4 全量实测与顶会成稿")
    s13.add_table(
        0.55,
        1.22,
        12.2,
        2.55,
        [2.4, 4.9, 4.9],
        [
            ["对比维度", "SatFire-WM (加州山火 · 旗舰主战场)", "SatHAB-WM (蓝藻水华 · 水生态新支柱)"],
            ["核心不可见/退化难点", "2 km GOES 模糊 + 浓烟遮挡 + 风驱飞火旁路", "强风混掺致光学 FAI 假归零 + ~90% 云盖 + 生物污损"],
            ["世界模型物理归纳偏置", "表面防火带阻隔门控 + 空洞卷积飞火旁路", "云-风双门控 FiLM + 两层浮力交换 + 双速可微平流"],
            ["干预与主动感知闭环", "静态/准静态防火带坐标与提前期 (CVaR85)", "空-天-水 VoI 派 USV 补盲 + 打捞/围隔/引水调水"],
        ],
        font_pt=9.8,
    )
    s13.add_image_fit(media_registry, figs["fig5"], 0.55, 3.92, 12.20, 2.80)
    s13.notes = "把 HAB 和之前的 Fire 放在一起看，就能看出我们整个研究矩阵的体系化优势：同一套“星上双脑+惊奇度压缩+反事实规划”底座，在山火上解决飞火，在水华上解决水下潜伏与主动补盲。"
    slides.append(s13)

    # 14. Q&A & Reviewer Playbook
    s14 = HABSlideBuilder(14)
    s14.add_rect(0.0, 0.0, 13.333, 2.25, NAVY)
    s14.add_textbox(
        0.8,
        0.58,
        11.7,
        1.15,
        [
            ("感谢聆听！请各位老师与同学批评指正", 28.0, True, WHITE, "ctr"),
            ("Q & A  ·  SatHAB-WM Project (太湖 / 巢湖 / 西伊利湖)", 14.5, False, "A3E4D7", "ctr"),
        ],
    )
    s14.add_rect(0.8, 2.65, 11.73, 4.10, SLATE_BG, line_hex=BORDER, rounded=True)
    s14.add_textbox(
        1.1,
        2.85,
        11.1,
        3.70,
        [
            ("水华领域高频专家/审稿人提问备答索引：", 13.0, True, NAVY, "l"),
            ("• Q1 有了地面浮标网为什么还要星上世界模型？ -> 浮标仅覆盖离散点且易污损；SatHAB-WM 保持全湖潜伏核团记忆并用 VoI/EVSI 精准派船补盲。", 11.0, False, TEXT_DARK, "l"),
            ("• Q2 卫星能直接测微囊藻毒素 (Microcystin) 吗？ -> 不能，我们诚实划界：卫星追踪色素/生物量潜伏与漂移风险，高危预警触发近岸采样化验。", 11.0, False, TEXT_DARK, "l"),
            ("• Q3 相比 NOAA LEOFS/FVCOM 3D 水动力预报优势在哪？ -> 无需地面超算小时级求解，10M 端侧模型支持毫秒级反事实推演与工程代价权衡。", 11.0, False, TEXT_DARK, "l"),
            ("• Q4 目前哪些已经跑出真实数字、哪些待运行？ -> PDE 4/4 定律、三湖 637 条真实序列、太湖 96h 原型已实测；Exp 1–5 神经基准待 Kaggle 双 T4 跑出。", 11.0, True, TEAL, "l"),
        ],
    )
    s14.notes = "谢谢大家！这一页整理了水华方向最常被问到的四个问题以及我们的诚实回答边界，欢迎各位老师同学提问。"
    slides.append(s14)

    total = len(slides)
    for s in slides:
        if s.idx > 1:
            s.add_footer(total)
    return slides


def verify_hab_pptx(pptx_path: Path, expected_slides: int = 14) -> None:
    assert pptx_path.exists(), f"Missing {pptx_path}"
    ns = {
        "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    }
    with zipfile.ZipFile(pptx_path, "r") as zf:
        names = set(zf.namelist())
        for name in names:
            if name.endswith(".xml") or name.endswith(".rels"):
                raw = zf.read(name)
                ET.fromstring(raw)
                # Ensure no invalid '#' inside OOXML srgbClr val attributes
                if b"srgbClr" in raw:
                    text = raw.decode("utf-8", errors="ignore")
                    bad_hex = re.findall(r'srgbClr\s+val="#[^"]*"', text)
                    assert not bad_hex, f"Invalid '#' in srgbClr in {name}: {bad_hex}"

        slide_files = sorted(
            [n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")],
            key=lambda s: int(s.replace("ppt/slides/slide", "").replace(".xml", "")),
        )
        assert len(slide_files) == expected_slides, f"Expected {expected_slides} slides, got {len(slide_files)}"

        for sfile in slide_files:
            s_idx = sfile.replace("ppt/slides/slide", "").replace(".xml", "")
            rels_file = f"ppt/slides/_rels/slide{s_idx}.xml.rels"
            assert rels_file in names, f"Missing rels for slide {s_idx}"
            rels_root = ET.fromstring(zf.read(rels_file))
            rid_to_target = {r.attrib["Id"]: r.attrib["Target"] for r in rels_root.findall("rel:Relationship", ns)}

            s_root = ET.fromstring(zf.read(sfile))
            ids = [el.attrib["id"] for el in s_root.findall(".//p:cNvPr", ns)]
            assert len(ids) == len(set(ids)), f"Duplicate shape IDs on slide {s_idx}"

            for pic in s_root.findall(".//p:pic", ns):
                blip = pic.find(".//a:blip", ns)
                rid = blip.attrib[f"{{{ns['r']}}}embed"]
                target = rid_to_target[rid].replace("../", "ppt/")
                assert target in names, f"Missing media {target}"
                with Image.open(io.BytesIO(zf.read(target))) as im:
                    src_ar = im.size[0] / im.size[1]
                ext = pic.find(".//a:ext", ns)
                dst_ar = int(ext.attrib["cx"]) / int(ext.attrib["cy"])
                rel_diff = abs(src_ar - dst_ar) / src_ar
                assert rel_diff < 0.015, f"Image aspect distortion {rel_diff:.3f} on slide {s_idx}"

            texts = [t.text for t in s_root.findall(".//a:t", ns) if t.text]
            joined = "".join(texts)
            assert "SatFire-WM | 星上双脑" not in joined, f"Stale footer found on slide {s_idx}"
            char_cnt = len(joined)
            assert char_cnt < 900, f"Potential text overflow on slide {s_idx}: {char_cnt} chars"

            notes_file = f"ppt/notesSlides/notesSlide{s_idx}.xml"
            assert notes_file in names, f"Missing notes for slide {s_idx}"
            n_root = ET.fromstring(zf.read(notes_file))
            n_texts = "".join(t.text for t in n_root.findall(".//a:t", ns) if t.text)
            assert len(n_texts.strip()) > 10, f"Empty speaker notes on slide {s_idx}"

    print(
        f"[PASS] PPTX verified: {pptx_path.name} | {expected_slides} slides, {expected_slides} notes, "
        "all XML/rels/colors/aspect-ratios/char-counts valid"
    )


def main() -> None:
    figs = {
        "fig1": gen_fig1_buoyancy_paradox(),
        "fig2": gen_fig2_gap_to_innovation(),
        "fig3": gen_fig3_dual_brain_arch(),
        "fig4": gen_fig4_neural_mechanisms(),
        "fig5": gen_fig5_roadmap(),
    }
    media_registry: Dict[Path, str] = {}
    slides = build_hab_slides(media_registry, figs)
    out_pptx = HAB_DIR / "SatHAB-WM_水华灾害监测世界模型_价值创新与立项汇报.pptx"
    write_pptx(slides, media_registry, out_pptx)
    print(f"Saved {len(slides)}-slide editable PPTX: {out_pptx} ({os.path.getsize(out_pptx) / 1024:.1f} KB, {len(media_registry)} figures)")
    verify_hab_pptx(out_pptx, expected_slides=len(slides))


if __name__ == "__main__":
    main()
