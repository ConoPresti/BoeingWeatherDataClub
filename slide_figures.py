"""Figures drawn for the final presentation slides.

Run:  .venv/bin/python slide_figures.py
Reads results/launch_wind_profiles.csv and writes results/figures/wind_by_altitude_slide.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BLUE, GREY, INK, MUTE = "#1E429A", "#B9BEC8", "#222222", "#5A5A5A"


def wind_by_altitude_slide():
    """HRRR wind speed against height for every launch, with the median profile highlighted."""
    prof = pd.read_csv(ROOT / "results" / "launch_wind_profiles.csv")
    z = np.arange(10, 1501, 10.0)
    curves = []
    for _, g in prof.groupby("flight_id"):
        g = g.sort_values("z_agl")
        curves.append(np.interp(z, g["z_agl"], g["wind_ms"]))
    curves = np.array(curves)
    med = np.median(curves, axis=0)
    sfc, top = med[0], med[z == 1200][0]

    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, ax = plt.subplots(figsize=(6.6, 5.2), dpi=220)
    for c in curves:
        ax.plot(c, z, color=GREY, lw=1.3, zorder=1)
    ax.plot(med, z, color=BLUE, lw=3.2, zorder=3)
    ax.scatter([sfc, top], [10, 1200], color=BLUE, s=46, zorder=4)
    box = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)
    ax.annotate(f"{sfc:.1f} m/s at 10 m", (sfc, 10), xytext=(sfc + 1.2, 85), color=BLUE, fontsize=12, fontweight="bold", va="center", bbox=box)
    ax.annotate(f"{top:.1f} m/s at 1,200 m", (top, 1200), xytext=(top + 0.9, 1130), color=BLUE, fontsize=12, fontweight="bold", va="center", bbox=box)
    ax.text(med[z == 700][0] + 0.5, 660, "Median of 12 launches", color=BLUE, fontsize=11.5, va="center", bbox=box)
    ax.text(19.6, 260, "Each grey line\nis one launch", color=MUTE, fontsize=11, ha="right", va="center")

    ax.set_xlabel("Wind speed (m/s)")
    ax.set_ylabel("Height above the pad (m)")
    ax.set_xlim(0, float(np.ceil(curves.max() / 2) * 2))
    ax.set_ylim(0, 1500)
    ax.set_xticks(np.arange(0, ax.get_xlim()[1] + 1, 5))
    ax.grid(color="#E6E6E6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#888888")
    ax.tick_params(colors=INK, length=0)
    fig.text(0.03, 0.955, f"Wind at 1,200 m is about {top / sfc:.1f}x the wind at the ground", fontsize=14.5, fontweight="bold", color=INK, ha="left")
    fig.text(0.03, 0.905, "HRRR model wind at the pad at launch time, Nov 2024 to Mar 2026", fontsize=11, color=MUTE, ha="left")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.12)
    out = ROOT / "results" / "figures" / "wind_by_altitude_slide.png"
    fig.savefig(out, facecolor="white")
    lo, hi = curves[:, z == 1200].min(), curves[:, z == 1200].max()
    print(f"median 10 m {sfc:.2f} m/s, 1200 m {top:.2f} m/s, ratio {top / sfc:.2f}; 1200 m range {lo:.1f} to {hi:.1f} m/s; saved {out}")


if __name__ == "__main__":
    wind_by_altitude_slide()
