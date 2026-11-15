"""Launch-time surface weather from KSBN (South Bend ASOS) via the Iowa Environmental
Mesonet (IEM), converted to the PINN's PadWeather inputs, plus a simple go/no-go check.

KSBN is ~23 km from the Three Oaks, MI pad and has 1-minute ASOS data. The pad's own
pre-launch altimeter pressure is used as the pressure reference (goal 3: pad
measurements as the reference); KSBN supplies temperature, humidity and surface wind.
"""
from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

KSBN_ELEV_M = 237.0
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request"
MS_PER_KT = 0.514444
MPH_PER_MS = 2.23694


def _rh_from_dewpoint(T_c, Td_c):
    a, b = 17.625, 243.04
    return np.exp(a * Td_c / (b + Td_c) - a * T_c / (b + T_c))


def ksbn_1min(launch_utc: datetime, window_min: int = 15) -> pd.DataFrame:
    """1-minute ASOS obs within +/- window_min of launch. Columns in SI units."""
    s = (launch_utc - timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%MZ")
    e = (launch_utc + timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%MZ")
    r = requests.get(f"{IEM}/asos1min.py", timeout=60, params=dict(
        station="SBN", sts=s, ets=e, vars=["tmpf", "dwpf", "sknt", "drct", "gust_sknt", "pres1"],
        tz="UTC", what="download", delim="comma"))
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), na_values=["M"])
    d["valid"] = pd.to_datetime(d["valid(UTC)"], utc=True)
    out = pd.DataFrame({
        "valid": d["valid"],
        "T_c": (d["tmpf"] - 32) * 5 / 9,
        "Td_c": (d["dwpf"] - 32) * 5 / 9,
        "wind_ms": d["sknt"] * MS_PER_KT,
        "wind_dir_deg": d["drct"],
        "gust_ms": d.get("gust_sknt", np.nan) * MS_PER_KT,
        "P_station_hpa": d["pres1"] * 33.8639,
    })
    out["RH"] = _rh_from_dewpoint(out["T_c"], out["Td_c"])
    return out


def ksbn_metar(launch_utc: datetime, hours: int = 2) -> pd.DataFrame:
    """Routine/special METARs around launch (for present-weather / precip codes)."""
    s, e = launch_utc - timedelta(hours=hours), launch_utc + timedelta(hours=hours)
    r = requests.get(f"{IEM}/asos.py", timeout=60, params=dict(
        station="SBN", data=["tmpc", "dwpc", "relh", "alti", "sknt", "drct", "gust", "wxcodes", "p01i"],
        year1=s.year, month1=s.month, day1=s.day, hour1=s.hour, minute1=s.minute,
        year2=e.year, month2=e.month, day2=e.day, hour2=e.hour, minute2=e.minute,
        tz="Etc/UTC", format="onlycomma", latlon="no", missing="M", trace="T",
        report_type=[3, 4]))
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), na_values=["M"])
    d["valid"] = pd.to_datetime(d["valid"], utc=True)
    return d


def pad_weather_from_ksbn(launch_utc: datetime, pad_elev_m: float, pad_P0_pa: float | None = None,
                          window_min: int = 5):
    """Mean KSBN conditions within +/- window_min of launch, corrected to pad elevation.
    Returns dict(T0 [K], RH [0-1], P0 [Pa], wind_ms, wind_dir_deg, n_obs)."""
    d = ksbn_1min(launch_utc, window_min)
    dz = pad_elev_m - KSBN_ELEV_M
    T_c = d["T_c"].mean() - 0.0065 * dz                  # standard-lapse elevation correction
    P_ksbn = d["P_station_hpa"].mean() * 100 * np.exp(-9.80665 * dz / (287.05 * (T_c + 273.15)))
    # vector-mean wind direction
    u = -(d["wind_ms"] * np.sin(np.radians(d["wind_dir_deg"]))).mean()
    v = -(d["wind_ms"] * np.cos(np.radians(d["wind_dir_deg"]))).mean()
    return dict(T0=T_c + 273.15, RH=float(d["RH"].mean()),
                P0=pad_P0_pa if pad_P0_pa is not None else P_ksbn, P0_ksbn_at_pad=P_ksbn,
                wind_ms=float(d["wind_ms"].mean()), gust_ms=float(np.nanmax(d["gust_ms"])) if d["gust_ms"].notna().any() else np.nan,
                wind_dir_deg=float(np.degrees(np.arctan2(-u, -v)) % 360), n_obs=len(d))


PRECIP_CODES = ("RA", "DZ", "SN", "SG", "PL", "GR", "GS", "UP", "TS", "SH", "FZ")


def go_no_go(wind_ms: float, gust_ms: float | None = None, wxcodes: str | None = None,
             max_wind_mph: float = 15.0) -> dict:
    """Team launch limits: surface wind < 15 mph (gusts included) and no precipitation."""
    w_mph = max(wind_ms, gust_ms if gust_ms is not None and np.isfinite(gust_ms) else 0.0) * MPH_PER_MS
    wx = (wxcodes or "") if isinstance(wxcodes, str) else ""
    precip = any(c in wx for c in PRECIP_CODES)
    reasons = []
    if w_mph >= max_wind_mph:
        reasons.append(f"wind {w_mph:.1f} mph >= {max_wind_mph:.0f} mph")
    if precip:
        reasons.append(f"precipitation reported ({wx})")
    return dict(go=not reasons, wind_mph=round(w_mph, 1), precip=precip, reasons=reasons)
