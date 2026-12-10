"""Figures drawn for the final presentation slides.

Run:  .venv/bin/python slide_figures.py
Reads results/ and data/weather/ and writes three PNGs to results/figures/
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


def _style(ax):
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#888888")
    ax.tick_params(colors=INK, length=0)


def landing_error_slide():
    """Mean landing miss for three estimates that use no flight model: the pad, the mean of the
    other landings (leave-one-out), and layer-mean wind x measured descent time."""
    w = pd.read_csv(ROOT / "results" / "launch_weather.csv")
    w = w[w["landing_recorded"]].reset_index(drop=True)
    E, N, n = w["east_m"].to_numpy(), w["north_m"].to_numpy(), len(w)
    pad = np.hypot(E, N)
    others = np.hypot(E - (E.sum() - E) / (n - 1), N - (N.sum() - N) / (n - 1))
    d = np.radians(w["wind_mean_dir_deg"].to_numpy())
    u, v = -w["wind_mean_ms"] * np.sin(d), -w["wind_mean_ms"] * np.cos(d)
    wind = np.hypot(E - u * w["descent_s"], N - v * w["descent_s"])
    groups = [("All", np.ones(n, bool)), ("Subscale", (w["vehicle"] == "subscale").to_numpy()),
              ("Full-scale", (w["vehicle"] == "fullscale").to_numpy())]
    series = [("Launch pad (no weather)", pad, "#D5D8DE"), ("Average past landing", others, "#9AA1AE"),
              ("Wind x descent time", wind, BLUE)]

    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, ax = plt.subplots(figsize=(6.6, 5.2), dpi=220)
    x = np.arange(len(groups))
    for k, (name, val, col) in enumerate(series):
        h = [val[m].mean() for _, m in groups]
        bars = ax.bar(x + (k - 1) * 0.27, h, 0.25, color=col, label=name)
        for b, hv in zip(bars, h):
            ax.text(b.get_x() + b.get_width() / 2, hv + 10, f"{hv:.0f}", ha="center", va="bottom", fontsize=11,
                    color=BLUE if col == BLUE else MUTE, fontweight="bold" if col == BLUE else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n({m.sum()} flights)" for g, m in groups])
    ax.set_ylabel("Mean landing miss (m)")
    ax.set_ylim(0, 800)
    _style(ax)
    ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=1)
    fig.text(0.03, 0.955, "Wind helps subscale flights, not full-scale", fontsize=14.5, fontweight="bold", color=INK, ha="left")
    fig.text(0.03, 0.905, "Distance from each estimate to the real landing, 11 recorded landings", fontsize=11, color=MUTE, ha="left")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.13)
    out = ROOT / "results" / "figures" / "landing_error_slide.png"
    fig.savefig(out, facecolor="white")
    for g, m in groups:
        print(g, int(m.sum()), [round(float(val[m].mean())) for _, val, _ in series])
    print("saved", out)


def go_no_go_slide(limit_mph=15.0):
    """Worst sustained wind or gust at either station (the go/no-go rule in weather.py) for
    every past launch, against the 15 mph limit."""
    rows = []
    for f in sorted((ROOT / "data" / "weather").glob("*_surface.csv")):
        s = pd.read_csv(f)
        worst = np.nanmax(s[["max_wind_ms", "gust_ms"]].to_numpy(dtype=float)) * 2.23694
        rows.append((f.name.replace("_surface.csv", ""), worst))
    t = pd.DataFrame(rows, columns=["flight", "mph"])
    t["label"] = pd.to_datetime(t["flight"].str[:10]).dt.strftime("%b %-d\n%Y")
    over = t["mph"] >= limit_mph

    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, ax = plt.subplots(figsize=(6.6, 5.2), dpi=220)
    x = np.arange(len(t))
    ax.bar(x, t["mph"], 0.7, color=[BLUE if o else GREY for o in over])
    ax.axhline(limit_mph, color=INK, lw=1.4, ls="--")
    ax.text(4.5, limit_mph + 0.5, f"{limit_mph:.0f} mph limit", ha="center", va="bottom", fontsize=11.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(t["label"], fontsize=8)
    ax.set_ylabel("Worst wind or gust (mph)")
    ax.set_ylim(0, float(np.ceil(t["mph"].max() / 5) * 5 + 5))
    _style(ax)
    ax.text(0.02, 0.97, "Blue: over the limit", transform=ax.transAxes, color=BLUE, fontsize=11.5, fontweight="bold", va="top")
    fig.text(0.03, 0.955, f"The {limit_mph:.0f} mph rule flags {int(over.sum())} of {len(t)} launches that flew", fontsize=14.5, fontweight="bold", color=INK, ha="left")
    fig.text(0.03, 0.905, "Highest wind or gust at KSBN or KMGC within 30 minutes of launch", fontsize=11, color=MUTE, ha="left")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.13)
    out = ROOT / "results" / "figures" / "go_no_go_slide.png"
    fig.savefig(out, facecolor="white")
    print(t.assign(over=over).to_string()); print("saved", out)


if __name__ == "__main__":
    wind_by_altitude_slide()
    landing_error_slide()
    go_no_go_slide()
