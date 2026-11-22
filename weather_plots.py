"""5. Environment Team visuals. Each function returns the figure and saves a PNG to results/figures/."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from weather import MPH_PER_MS

FIG_DIR = Path("results/figures")
VEHICLE_COLORS = {"subscale": "tab:blue", "fullscale": "tab:orange"}


def _save(fig, name, save):
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / name, dpi=150)


def _landed(table):
    w = table[table.landing_recorded].copy()
    w["wind_x_time_m"] = w.wind_mean_ms * w.descent_s
    return w


def plot_wind_vs_displacement(table, save=True):
    """5a. Landing distance against surface wind, average wind up to apogee, and
    average wind x descent time (dashed line: drift = wind x time)."""
    w = _landed(table)
    colors = w.vehicle.map(VEHICLE_COLORS)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, x, label in [(ax[0], "wind_sfc_ms", "Surface wind at KSBN (m/s)"),
                        (ax[1], "wind_mean_ms", "Average wind, ground to apogee (m/s)"),
                        (ax[2], "wind_x_time_m", "Average wind x descent time (m)")]:
        a.scatter(w[x], w.drift_m, c=colors, s=60)
        for _, r in w.iterrows():
            a.annotate(r.flight_id[:10], (r[x], r.drift_m), fontsize=7, xytext=(3, 3), textcoords="offset points")
        a.set_xlabel(label)
        a.set_ylabel("Landing distance from pad (m)")
        a.grid(alpha=0.3)
    lim = max(w.wind_x_time_m.max(), w.drift_m.max()) * 1.1
    ax[2].plot([0, lim], [0, lim], "k--", lw=1)
    for v, c in VEHICLE_COLORS.items():
        ax[0].scatter([], [], c=c, label=v)
    ax[0].legend()
    fig.suptitle("Wind vs. landing displacement")
    fig.tight_layout()
    _save(fig, "wind_vs_displacement.png", save)
    return fig


def plot_wind_arrows(table, save=True):
    """5b. Landing points around the pad, each with an arrow toward where the average wind
    would carry it (length = average wind x descent time)."""
    w = _landed(table)
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, (_, r) in enumerate(w.iterrows()):
        c = cmap(i % 20)
        toward = np.radians(r.wind_mean_dir_deg + 180)
        L = r.wind_x_time_m
        ax.annotate("", xy=(L * np.sin(toward), L * np.cos(toward)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=c, lw=2))
        ax.scatter(r.east_m, r.north_m, color=c, s=70, edgecolor="k", zorder=3, label=r.flight_id)
    ax.scatter(0, 0, marker="^", s=150, c="k", zorder=4, label="pad")
    m = 1.15 * max(w[["east_m", "north_m"]].abs().max().max(), w.wind_x_time_m.max())
    ax.set_xlim(-m, m)
    ax.set_ylim(-m, m)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.axhline(0, c="grey", lw=0.5)
    ax.axvline(0, c="grey", lw=0.5)
    ax.set_xlabel("East of pad (m)")
    ax.set_ylabel("North of pad (m)")
    ax.set_title("Where the wind points vs. where the rocket landed")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    _save(fig, "wind_direction_arrows.png", save)
    return fig


def plot_wind_profiles(weather, live_profile=None, top_m=2000, save=True):
    """5c. HRRR wind speed and direction by height for every launch; the live profile in black."""
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for i, (fid, (_, prof)) in enumerate(weather.items()):
        p = prof[prof.z_agl <= top_m]
        ax[0].plot(p.wind_ms * MPH_PER_MS, p.z_agl, "-o", ms=3, color=cmap(i % 20), label=fid)
        ax[1].plot(p.wind_dir_deg, p.z_agl, "o", ms=3, color=cmap(i % 20))
    if live_profile is not None:
        p = live_profile[live_profile.z_agl <= top_m]
        ax[0].plot(p.wind_ms * MPH_PER_MS, p.z_agl, "k-", lw=3, label="LIVE")
        ax[1].plot(p.wind_dir_deg, p.z_agl, "ks", ms=5)
    ax[0].axvline(15, c="r", ls="--", lw=1)
    ax[0].text(15.3, 50, "15 mph surface limit", color="r", fontsize=8)
    ax[0].set_xlabel("Wind speed (mph)")
    ax[0].set_ylabel("Height above pad (m)")
    ax[1].set_xlabel("Wind from (deg)")
    ax[1].set_xlim(0, 360)
    ax[1].set_xticks(range(0, 361, 90))
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle("Wind by altitude (HRRR)")
    fig.tight_layout()
    _save(fig, "wind_by_altitude.png", save)
    return fig
