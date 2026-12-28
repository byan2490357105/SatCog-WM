"""Render 3D perspective wildfire + dynamic bulldozer firebreak HD MP4 video & 6-panel storyboard."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import numpy as np

from export_web_3d_scene import build_palisades_sh7_terrain
from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
)


def find_ffmpeg() -> str:
    in_path = shutil.which("ffmpeg")
    if in_path:
        return in_path
    fallback = r"G:\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe"
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError("ffmpeg executable not found in PATH or fallback location.")


def compute_3d_facecolors(sim: ContinuousWildfirePhysics, ls: LightSource) -> np.ndarray:
    """Compute shaded 3D terrain facecolors showing chaparral, WUI, glowing flame, char & firebreak."""
    n = sim.n
    elev = sim.terrain.elevation_m
    rgb = np.zeros((n, n, 3), dtype=np.float32)

    elev_n = (elev - elev.min()) / (elev.max() - elev.min() + 1e-6)
    rgb[:, :, 0] = 0.22 + 0.14 * elev_n
    rgb[:, :, 1] = 0.44 + 0.16 * elev_n
    rgb[:, :, 2] = 0.20 + 0.08 * elev_n

    # WUI neighborhood footprint (cool steel blue).
    rgb[sim.terrain.wui_mask] = np.array([0.42, 0.56, 0.72], dtype=np.float32)

    # Apply hillshade lighting on unburned landscape for crisp 3D mountain relief.
    shaded = ls.shade_rgb(rgb, elev, vert_exag=1.8, blend_mode="soft")

    # Overlay unshaded glowing physical states so fire & firebreak pop clearly.
    pre = sim.state == sim.STATE_PREHEATING
    shaded[pre] = np.array([0.92, 0.55, 0.10], dtype=np.float32)

    act = sim.state == sim.STATE_ACTIVE
    heat = np.clip((sim.temp_k - 600.0) / 550.0, 0.0, 1.0)
    shaded[act, 0] = 1.0
    shaded[act, 1] = 0.22 + 0.72 * heat[act]
    shaded[act, 2] = 0.04 + 0.26 * heat[act]

    smol = sim.state == sim.STATE_SMOLDERING
    shaded[smol] = np.array([0.42, 0.14, 0.06], dtype=np.float32)

    char = sim.state == sim.STATE_CHARRED
    shaded[char] = np.array([0.14, 0.13, 0.13], dtype=np.float32)

    fb = sim.state == sim.STATE_FIREBREAK
    shaded[fb] = np.array([0.94, 0.86, 0.58], dtype=np.float32)
    return np.clip(shaded, 0.0, 1.0)


def render_frame(
    sim: ContinuousWildfirePhysics,
    ls: LightSource,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    out_png: Optional[str] = None,
) -> np.ndarray:
    """Render 16:9 3D perspective + GOES sensor + live telemetry frame as RGB uint8 array."""
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.0, 0.95], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.30)

    # Left 2x2 span: 3D Perspective Wildfire + Bulldozers + Embers + Smoke + Satellite
    ax3d = fig.add_subplot(gs[:, :2], projection="3d")
    fc = compute_3d_facecolors(sim, ls)
    ax3d.plot_surface(
        X,
        Y,
        Z,
        facecolors=fc[:-1, :-1],
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )

    n = sim.n
    cs_km = sim.terrain.cell_size_m / 1000.0

    # Bulldozers (cyan diamonds)
    for crew in sim.crews:
        if sim.step_idx >= crew.start_step:
            dr, dc = crew.current_pos
            bx = dc * cs_km
            by = (n - 1 - dr) * cs_km
            bz = sim.terrain.elevation_m[dr, dc] + 55.0
            ax3d.scatter([bx], [by], [bz], color="#00e5ff", edgecolors="#0f2942", s=85, marker="D", zorder=10, label="Bulldozer")

    # 3D Spotting Embers
    if sim.embers:
        ex = [e.c * cs_km for e in sim.embers]
        ey = [(n - 1 - e.r) * cs_km for e in sim.embers]
        ez = [e.z_m for e in sim.embers]
        ax3d.scatter(ex, ey, ez, color="#ffea00", edgecolors="#ff5722", s=22, alpha=0.95, zorder=9)

    # 3D Smoke Plume
    if sim.smoke_parcels:
        sx = [p.c * cs_km for p in sim.smoke_parcels]
        sy = [(n - 1 - p.r) * cs_km for p in sim.smoke_parcels]
        sz = [p.z_m for p in sim.smoke_parcels]
        ax3d.scatter(sx, sy, sz, color="#95a5a6", s=38, alpha=0.28, edgecolors="none", zorder=8)

    # Overhead Satellite Marker & Scan Cone
    sat_x, sat_y, sat_z = 8.0, 8.0, 1280.0
    ax3d.scatter([sat_x], [sat_y], [sat_z], color="#138d75", marker="^", s=110, zorder=12)
    for cx, cy in [(3.0, 3.0), (13.0, 3.0), (13.0, 13.0), (3.0, 13.0)]:
        ax3d.plot([sat_x, cx], [sat_y, cy], [sat_z, 250.0], "--", color="#138d75", alpha=0.28, linewidth=0.9)

    m = sim.history[-1] if sim.history else sim.get_metrics()
    ax3d.view_init(elev=33, azim=-128)
    ax3d.set_xlim(0, 16)
    ax3d.set_ylim(0, 16)
    ax3d.set_zlim(0, 1350)
    ax3d.set_xlabel("West <-> East (km)", fontsize=8.5, labelpad=4)
    ax3d.set_ylabel("South <-> North (km)", fontsize=8.5, labelpad=4)
    ax3d.set_zlabel("Elev (m)", fontsize=8.5, labelpad=4)
    ax3d.set_title(
        f"3D Continuous Rothermel Physics  |  t={m['time_min']:.0f} min  |  Wind={m['wind_mph']:.0f} mph\n"
        f"Orange=Flame | Tan=Excavated Firebreak | Cyan=Bulldozers ({m['firebreak_progress_pct']:.0f}%) | Blue=WUI",
        fontsize=10,
        fontweight="bold",
        color="#0f2942",
    )

    # Right Top: Degraded 2km GOES Thermal View
    ax_goes = fig.add_subplot(gs[0, 2])
    ax_goes.imshow(sim.last_goes_8x8, cmap="inferno", vmin=0.0, vmax=0.85)
    ax_goes.set_title(
        f"Satellite 2km GOES View\nSmoke Occlusion: {m['smoke_occlusion_pct']:.1f}% | Embers: {int(m['active_embers'])}",
        fontsize=9.5,
        color="#0f2942",
    )
    ax_goes.set_xticks([])
    ax_goes.set_yticks([])

    # Right Bottom: Live Telemetry (WUI Protected %, Wind mph, Surprise S_t)
    ax_tel = fig.add_subplot(gs[1, 2])
    ts = [h["time_min"] for h in sim.history]
    prots = [h["wui_protected_pct"] for h in sim.history]
    surps = [h["surprise_st"] * 25.0 for h in sim.history]  # Scaled for shared 0-105 axis
    fbs = [h["firebreak_progress_pct"] for h in sim.history]
    ax_tel.plot(ts, prots, "-", color="#138d75", linewidth=2.2, label="WUI Protected (%)")
    ax_tel.plot(ts, fbs, "--", color="#00acc1", linewidth=1.8, label="Firebreak Built (%)")
    ax_tel.plot(ts, surps, ":", color="#c0392b", linewidth=1.8, label="Surprise S_t (x25)")
    ax_tel.axvline(45.0, color="#d68910", linestyle="-.", linewidth=1.1, label="Santa Ana 90mph Surge")
    ax_tel.set_xlim(0, 220)
    ax_tel.set_ylim(0, 108)
    ax_tel.set_xlabel("Elapsed Time (min)", fontsize=8.5)
    ax_tel.set_title(f"On-Board Telemetry | WUI={m['wui_protected_pct']:.1f}% | Burned={m['burned_area_km2']:.1f} km2", fontsize=9.0)
    ax_tel.grid(True, alpha=0.3)
    ax_tel.legend(fontsize=7.5, loc="lower left")

    fig.canvas.draw()
    if out_png:
        fig.savefig(out_png, dpi=100)
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def render_3d_storyboard_and_video(
    out_dir: str = "outputs",
    steps: int = 72,
    size: int = 64,
    make_video: bool = True,
) -> Path:
    """Render SH7 3D perspective storyboard (and optional HD MP4 video) without requiring Rerun."""
    os.makedirs(out_dir, exist_ok=True)
    terrain = build_palisades_sh7_terrain(size=size)
    n = terrain.size
    scale = n / 64.0
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=2.4,
        seed=42,
        fuel_model=terrain.fuel_model,
        ignition_rc=(int(0.18 * n), int(0.72 * n)),
        ignition_radius_m=320.0,
        enable_spotting=True,
    )
    sim.add_bulldozer_crew(
        BulldozerCrew(
            "Bulldozer_Alpha",
            waypoints=[(int(12 * scale), int(28 * scale)), (int(24 * scale), int(40 * scale)), (int(34 * scale), int(48 * scale))],
            width_cells=1,
            speed_cells_per_step=2.5 * scale,
            start_step=1,
        )
    )
    sim.add_bulldozer_crew(
        BulldozerCrew(
            "Bulldozer_Bravo",
            waypoints=[(int(20 * scale), int(18 * scale)), (int(28 * scale), int(28 * scale)), (int(38 * scale), int(38 * scale))],
            width_cells=1,
            speed_cells_per_step=2.4 * scale,
            start_step=2,
        )
    )
    sim.add_bulldozer_crew(
        BulldozerCrew(
            "Bulldozer_Charlie",
            waypoints=[(int(26 * scale), int(12 * scale)), (int(34 * scale), int(24 * scale)), (int(44 * scale), int(34 * scale))],
            width_cells=2,
            speed_cells_per_step=2.6 * scale,
            start_step=14,
        )
    )

    cs_km = terrain.cell_size_m / 1000.0
    rr, cc = np.mgrid[0:n, 0:n]
    X = cc * cs_km
    Y = (n - 1 - rr) * cs_km
    Z = terrain.elevation_m
    ls = LightSource(azdeg=315, altdeg=42)

    proc = None
    mp4_path = os.path.join(out_dir, "california_3d_physics_demo.mp4")
    if make_video:
        ffmpeg_exe = find_ffmpeg()
        cmd = [
            ffmpeg_exe, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1280x720", "-pix_fmt", "rgb24", "-r", "10", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    key_steps = {4, 14, 24, 36, 52, min(70, steps - 1)}
    key_frames = []
    for s in range(steps):
        m = sim.step()
        if make_video or s in key_steps:
            rgb = render_frame(sim, ls, X, Y, Z)
            if proc is not None and proc.stdin is not None:
                proc.stdin.write(rgb.tobytes())
            if s in key_steps:
                key_frames.append((m["time_min"], m["wind_mph"], m["wui_protected_pct"], m["firebreak_progress_pct"], rgb))

    if proc is not None:
        if proc.stdin is not None:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=130)
    for ax, (t_min, w_mph, wui_p, fb_p, img) in zip(axes.ravel(), key_frames):
        ax.imshow(img)
        ax.set_title(f"t={t_min:.0f} min | Wind={w_mph:.0f} mph | FB={fb_p:.0f}% | WUI={wui_p:.1f}%", fontsize=9.5)
        ax.axis("off")
    plt.tight_layout()
    sb_path = Path(out_dir) / "palisades_3d_storyboard.png"
    plt.savefig(sb_path, bbox_inches="tight")
    plt.close(fig)

    final_m = sim.history[-1]
    print(
        f"3D Physics Demo Complete ({steps} steps = {final_m['time_min']:.0f} min): "
        f"WUI Protected={final_m['wui_protected_pct']:.1f}% | Burned={final_m['burned_area_km2']:.2f} km2 | "
        f"Firebreak={final_m['firebreak_progress_pct']:.0f}%"
    )
    return sb_path


def main() -> None:
    sb = render_3d_storyboard_and_video(out_dir="outputs", steps=72, size=64, make_video=True)
    print(f"Saved Storyboard: {sb}")


if __name__ == "__main__":
    main()
