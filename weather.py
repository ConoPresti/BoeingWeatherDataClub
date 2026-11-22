"""Launch-time weather for the Environment Team deliverable.

Sources, kept deliberately few (add more only when these disagree):
  * KSBN South Bend ASOS (23 km ESE, 1-minute data): primary surface station. Supplies the
    pad air temperature and humidity that set the density.
  * KMGC Michigan City AWOS (22 km WSW, ~20-minute reports, whole degrees): cross-check on
    KSBN and the second wind reading for go/no-go. Not blended into density: it sits on the
    Lake Michigan shore, and on 2026-03-01 its humidity and wind differed sharply from the
    inland pad.
  * HRRR via Open-Meteo: one profile source for winds (and temperature) aloft. The same API
    serves archived runs (training) and forecasts (launch day), so inputs stay consistent.
  * The pad altimeter's pre-launch pressure is the pressure reference.

Station data comes from the Iowa Environmental Mesonet (IEM). IEM rate-limits rapid
requests, so calls are spaced out and retried.
"""
from __future__ import annotations

import io
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request"
OPEN_METEO_ARCHIVE = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
MS_PER_KT = 0.514444
MPH_PER_MS = 2.23694

PAD = dict(lat=41.7775, lon=-86.5768, elev_m=199.0)       # Three Oaks, MI (GPS tracker on the pad)
STATIONS = {
    "KSBN": dict(iem="SBN", lat=41.7072, lon=-86.3164, elev_m=237.0, kind="ASOS"),
    "KMGC": dict(iem="MGC", lat=41.7033, lon=-86.8212, elev_m=197.1, kind="AWOS"),
}
T_AGREE_C = 2.0          # KSBN vs KMGC temperature difference that triggers a QC flag


def _rh_from_dewpoint(T_c, Td_c):
    a, b = 17.625, 243.04
    return np.exp(a * Td_c / (b + Td_c) - a * T_c / (b + T_c))


def _get(url, params, tries=4, pause=6.0):
    """GET with retry; IEM answers 'Too many requests' when called back to back."""
    for k in range(tries):
        r = requests.get(url, params=params, timeout=60)
        if r.ok and "Too many requests" not in r.text:
            return r
        time.sleep(pause * (k + 1))
    r.raise_for_status()
    raise RuntimeError(f"rate-limited by {url}")


def _utc(t: datetime) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# --------------------------------------------------------------------------
# Surface stations
# --------------------------------------------------------------------------
def ksbn_1min(launch_utc: datetime, window_min: int = 15) -> pd.DataFrame:
    """KSBN 1-minute ASOS obs within +/- window_min of launch. Columns in SI units."""
    t = _utc(launch_utc)
    r = _get(f"{IEM}/asos1min.py", dict(
        station="SBN", sts=(t - pd.Timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%MZ"),
        ets=(t + pd.Timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%MZ"),
        vars=["tmpf", "dwpf", "sknt", "drct", "gust_sknt", "pres1"],
        tz="UTC", what="download", delim="comma"))
    d = pd.read_csv(io.StringIO(r.text), na_values=["M"])
    out = pd.DataFrame({
        "valid": pd.to_datetime(d["valid(UTC)"], utc=True),
        "T_c": (d["tmpf"] - 32) * 5 / 9,
        "Td_c": (d["dwpf"] - 32) * 5 / 9,
        "wind_ms": d["sknt"] * MS_PER_KT,
        "wind_dir_deg": d["drct"],
        "gust_ms": d["gust_sknt"] * MS_PER_KT if "gust_sknt" in d else np.nan,
        "P_station_hpa": d["pres1"] * 33.8639,
    })
    out["RH"] = _rh_from_dewpoint(out["T_c"], out["Td_c"])
    return out


def metar(station: str, launch_utc: datetime, before_min: int = 90, after_min: int = 60) -> pd.DataFrame:
    """Routine, special and (KSBN) 5-minute reports around launch, in SI units.
    Works for ASOS and AWOS sites. `station` is 'KSBN' or 'KMGC' (or any IEM id)."""
    sid = STATIONS.get(station, {}).get("iem", station.lstrip("K"))
    t = _utc(launch_utc)
    a, b = t - pd.Timedelta(minutes=before_min), t + pd.Timedelta(minutes=after_min)
    r = _get(f"{IEM}/asos.py", dict(
        station=sid, data=["tmpc", "dwpc", "relh", "alti", "sknt", "drct", "gust", "wxcodes", "p01i"],
        year1=a.year, month1=a.month, day1=a.day, hour1=a.hour, minute1=a.minute,
        year2=b.year, month2=b.month, day2=b.day, hour2=b.hour, minute2=b.minute,
        tz="Etc/UTC", format="onlycomma", latlon="no", missing="M", trace="T"))
    d = pd.read_csv(io.StringIO(r.text), na_values=["M"])
    d["valid"] = pd.to_datetime(d["valid"], utc=True)
    return pd.DataFrame({
        "station": station, "valid": d["valid"], "T_c": d["tmpc"], "RH": d["relh"] / 100,
        "alti_inhg": d["alti"], "wind_ms": d["sknt"] * MS_PER_KT, "wind_dir_deg": d["drct"],
        "gust_ms": d["gust"] * MS_PER_KT, "wxcodes": d["wxcodes"], "precip_in": d["p01i"],
    })


def _vector_mean_dir(speed, direction):
    u = -(speed * np.sin(np.radians(direction))).mean()
    v = -(speed * np.cos(np.radians(direction))).mean()
    return float(np.degrees(np.arctan2(-u, -v)) % 360)


def surface_obs(launch_utc: datetime, window_min: int = 30) -> pd.DataFrame:
    """One summary row per station (KSBN, KMGC) for the window around launch."""
    t = _utc(launch_utc)
    rows = []
    for st in STATIONS:
        d = metar(st, t, before_min=window_min, after_min=window_min)
        # station pressure from the altimeter setting (METAR), used when no 1-minute pressure exists
        elev = STATIONS.get(st, {}).get("elev_m", 0.0)
        P_st = (d["alti_inhg"] * 33.8639 * ((288.0 - 0.0065 * elev) / 288.0) ** 5.2561).mean()
        one = ksbn_1min(t, window_min=min(window_min, 15)) if st == "KSBN" else pd.DataFrame()
        if len(one) and np.isfinite(one["T_c"]).any():
            # temperature/humidity come hourly in METARs; the 1-minute feed has them every minute
            T, RH = one["T_c"].mean(), one["RH"].mean()
            wind, wdir = one["wind_ms"].mean(), _vector_mean_dir(one["wind_ms"], one["wind_dir_deg"])
            gust = np.nanmax([d["gust_ms"].max(), one["gust_ms"].max()])
            if np.isfinite(one["P_station_hpa"]).any():
                P_st = one["P_station_hpa"].mean()
        else:
            # AWOS, or KSBN when the 1-minute feed has not caught up yet (it lags for live use)
            T, RH = d["T_c"].mean(), d["RH"].mean()
            wind, wdir = d["wind_ms"].mean(), _vector_mean_dir(d["wind_ms"].fillna(0), d["wind_dir_deg"].fillna(0))
            gust = d["gust_ms"].max()
        codes = " ".join(d["wxcodes"].dropna().astype(str))
        rows.append(dict(station=st, kind=STATIONS[st]["kind"], n_reports=len(d), T_c=T, RH=RH,
                         P_station_hpa=P_st, wind_ms=wind, wind_dir_deg=wdir, gust_ms=gust, wx=codes,
                         max_wind_ms=np.nanmax([d["wind_ms"].max(), wind])))
        time.sleep(2)
    return pd.DataFrame(rows).set_index("station")


# --------------------------------------------------------------------------
# HRRR profile via Open-Meteo
# --------------------------------------------------------------------------
LEVELS_HPA = (1000, 975, 950, 925, 900, 875, 850, 800, 750, 700)


def hrrr_profile(launch_utc: datetime, lat: float = PAD["lat"], lon: float = PAD["lon"],
                 pad_elev_m: float = PAD["elev_m"], model: str = "ncep_hrrr_conus") -> pd.DataFrame:
    """HRRR wind and temperature profile at the pad, linearly interpolated in time to launch.
    Uses the archive endpoint for past launches and the forecast endpoint for recent/future ones.
    Returns rows ordered by height: z_agl [m], T_c, wind_ms, wind_dir_deg (meteorological, FROM),
    u_east, v_north [m/s] (direction the air moves TOWARD). Levels below ground are dropped;
    a 10 m surface row is added."""
    t = _utc(launch_utc)
    now = pd.Timestamp.now(tz="UTC")
    url = OPEN_METEO_ARCHIVE if t < now - pd.Timedelta(days=3) else OPEN_METEO_FORECAST
    hourly = ["temperature_2m", "wind_speed_10m", "wind_direction_10m"]
    for p in LEVELS_HPA:
        hourly += [f"{v}_{p}hPa" for v in ("geopotential_height", "temperature", "wind_speed", "wind_direction")]
    day = t.strftime("%Y-%m-%d")
    r = requests.get(url, timeout=60, params=dict(
        latitude=lat, longitude=lon, start_date=day,
        end_date=(t + pd.Timedelta(hours=1)).strftime("%Y-%m-%d"),
        hourly=",".join(hourly), models=model, wind_speed_unit="ms", timezone="UTC"))
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h["time"] = pd.to_datetime(h["time"], utc=True)
    h = h.set_index("time").astype(float)
    # time interpolation on u/v (not on direction)
    t0 = t.floor("h")
    t1 = t0 + pd.Timedelta(hours=1)
    f = (t - t0) / pd.Timedelta(hours=1)
    rows = []

    def uv(spd, d):
        return -spd * np.sin(np.radians(d)), -spd * np.cos(np.radians(d))

    def at(col_spd, col_dir, col_T, col_z):
        a, b = h.loc[t0], h.loc[t1]
        ua, va = uv(a[col_spd], a[col_dir])
        ub, vb = uv(b[col_spd], b[col_dir])
        z = (1 - f) * a[col_z] + f * b[col_z] if isinstance(col_z, str) else col_z
        return z, (1 - f) * a[col_T] + f * b[col_T], (1 - f) * ua + f * ub, (1 - f) * va + f * vb

    z, T, u, v = at("wind_speed_10m", "wind_direction_10m", "temperature_2m", 10.0)
    rows.append(dict(level="10m", z_agl=10.0, T_c=T, u_east=u, v_north=v))
    for p in LEVELS_HPA:
        z, T, u, v = at(f"wind_speed_{p}hPa", f"wind_direction_{p}hPa", f"temperature_{p}hPa",
                        f"geopotential_height_{p}hPa")
        if z - pad_elev_m > 15:
            rows.append(dict(level=f"{p}hPa", z_agl=z - pad_elev_m, T_c=T, u_east=u, v_north=v))
    prof = pd.DataFrame(rows).sort_values("z_agl").reset_index(drop=True)
    prof["wind_ms"] = np.hypot(prof.u_east, prof.v_north)
    prof["wind_dir_deg"] = np.degrees(np.arctan2(-prof.u_east, -prof.v_north)) % 360
    prof.attrs.update(model=model, endpoint=url, valid=str(t))
    return prof


# --------------------------------------------------------------------------
# Go / no-go
# --------------------------------------------------------------------------
PRECIP_CODES = ("RA", "DZ", "SN", "SG", "PL", "GR", "GS", "UP", "TS", "SH", "FZ")


def go_no_go(wind_ms: float, gust_ms: float | None = None, wxcodes: str | None = None,
             max_wind_mph: float = 15.0) -> dict:
    """Team launch limits: surface wind < 15 mph (gusts included) and no precipitation."""
    w_mph = max(wind_ms, gust_ms if gust_ms is not None and np.isfinite(gust_ms) else 0.0) * MPH_PER_MS
    wx = wxcodes if isinstance(wxcodes, str) else ""
    precip = any(c in wx for c in PRECIP_CODES)
    reasons = []
    if w_mph >= max_wind_mph:
        reasons.append(f"wind {w_mph:.1f} mph >= {max_wind_mph:.0f} mph")
    if precip:
        reasons.append(f"precipitation reported ({wx})")
    return dict(go=not reasons, wind_mph=round(w_mph, 1), precip=precip, reasons=reasons)


def go_no_go_stations(obs: pd.DataFrame, max_wind_mph: float = 15.0) -> dict:
    """Go/no-go on the worst case of both stations: highest sustained wind or gust, and any
    precipitation code at either one."""
    worst = np.nanmax(obs[["max_wind_ms", "gust_ms"]].to_numpy(dtype=float))
    codes = " ".join(obs["wx"].fillna("").astype(str))
    res = go_no_go(worst, None, codes, max_wind_mph)
    res["worst_station"] = obs[["max_wind_ms", "gust_ms"]].max(axis=1).idxmax()
    return res


# --------------------------------------------------------------------------
# Notebook helpers: weather for every launch, cached, as one clean row each
# --------------------------------------------------------------------------
# Wind direction everywhere is meteorological: the direction the wind blows FROM.
# A rocket under a parachute drifts TOWARD wind_dir + 180.

def air_density(P_hpa, T_c, RH):
    """Moist-air density [kg/m^3] from pressure [hPa], temperature [C] and RH (0-1).
    Humid air is slightly LESS dense than dry air at the same P and T."""
    e_s = 6.1094 * np.exp(17.625 * T_c / (T_c + 243.04))           # hPa
    e = RH * e_s
    Tv = (T_c + 273.15) / (1.0 - (e / P_hpa) * (1.0 - 0.622))
    return (P_hpa * 100.0) / (287.05 * Tv)


def pressure_at_pad(P_station_hpa, T_c, station_elev_m, pad_elev_m=PAD["elev_m"]):
    """Move a station pressure to the pad's elevation (hypsometric equation)."""
    return P_station_hpa * np.exp(9.80665 * (station_elev_m - pad_elev_m) / (287.05 * (T_c + 273.15)))


def wind_at(prof: pd.DataFrame, z_m: float):
    """Wind speed [m/s] and direction [deg FROM] at height z_m above the pad, from a profile."""
    u = np.interp(z_m, prof["z_agl"], prof["u_east"])
    v = np.interp(z_m, prof["z_agl"], prof["v_north"])
    return float(np.hypot(u, v)), float(np.degrees(np.arctan2(-u, -v)) % 360)


def layer_mean_wind(prof: pd.DataFrame, z_top_m: float):
    """Average wind (vector mean) from the ground up to z_top_m: the wind a falling rocket feels."""
    z = np.linspace(10.0, z_top_m, 200)
    u = np.interp(z, prof["z_agl"], prof["u_east"]).mean()
    v = np.interp(z, prof["z_agl"], prof["v_north"]).mean()
    return float(np.hypot(u, v)), float(np.degrees(np.arctan2(-u, -v)) % 360)


def get_launch_weather(flight_id: str, launch_utc, cache_dir="data/weather", refresh=False):
    """Surface summary (KSBN + KMGC) and HRRR wind profile for one launch.
    The first call downloads and saves two CSVs; later calls read them back (no internet needed)."""
    from pathlib import Path
    cache = Path(cache_dir)
    f_obs, f_prof = cache / f"{flight_id}_surface.csv", cache / f"{flight_id}_profile.csv"
    if f_obs.exists() and f_prof.exists() and not refresh:
        return pd.read_csv(f_obs, index_col="station"), pd.read_csv(f_prof)
    t = _utc(launch_utc)
    obs = surface_obs(t)
    time.sleep(2)
    prof = hrrr_profile(t)
    cache.mkdir(parents=True, exist_ok=True)
    obs.to_csv(f_obs)
    prof.to_csv(f_prof, index=False)
    return obs, prof


def device_location(timeout: float = 10.0) -> dict:
    """Where this computer is, from its internet connection (ipinfo.io, no key needed).
    Accuracy is about city level; on a phone hotspot it can be tens of km off, so the
    notebook prints the place it found. Falls back to the club's pad if the lookup fails."""
    try:
        r = requests.get("https://ipinfo.io/json", timeout=timeout)
        r.raise_for_status()
        j = r.json()
        lat, lon = (float(x) for x in j["loc"].split(","))
        return dict(lat=lat, lon=lon, place=f"{j.get('city', '?')}, {j.get('region', '?')}", source="this device")
    except Exception:
        return dict(lat=PAD["lat"], lon=PAD["lon"], place="Three Oaks pad", source="default (lookup failed)")


def elevation_m(lat: float, lon: float, timeout: float = 10.0) -> float:
    """Ground elevation [m] at a point (Open-Meteo elevation API); the pad's if the lookup fails."""
    try:
        r = requests.get("https://api.open-meteo.com/v1/elevation", params=dict(latitude=lat, longitude=lon),
                         timeout=timeout)
        r.raise_for_status()
        return float(r.json()["elevation"][0])
    except Exception:
        return PAD["elev_m"]


def distance_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(a)))


def live_weather(launch_utc=None, lat: float = PAD["lat"], lon: float = PAD["lon"],
                 elev_m: float = PAD["elev_m"]):
    """Launch-day pull: current surface obs and the HRRR forecast profile at (lat, lon) for launch_utc
    (default: now)."""
    t = pd.Timestamp.now(tz="UTC") if launch_utc is None else _utc(launch_utc)
    obs = surface_obs(t, window_min=30)
    time.sleep(2)
    return obs, hrrr_profile(t, lat=lat, lon=lon, pad_elev_m=elev_m)


PROFILE_HEIGHTS_M = (300, 600, 900, 1200)


def weather_inputs(obs: pd.DataFrame, prof: pd.DataFrame, top_m: float | None = None,
                 pad_elev_m: float = PAD["elev_m"]) -> dict:
    """One row of clean, model-ready weather. Units are in the column names.
    temp/RH/pressure come from KSBN (KMGC if KSBN is missing), moved to the pad's elevation.
    top_m: top of the layer for the mean wind (use the apogee; default 1000 m)."""
    src = "KSBN" if np.isfinite(obs.loc["KSBN", "T_c"]) else "KMGC"
    elev = STATIONS[src]["elev_m"]
    T = obs.loc[src, "T_c"] - 0.0065 * (pad_elev_m - elev)
    RH = float(obs.loc[src, "RH"])
    P_st = obs.loc[src, "P_station_hpa"] if "P_station_hpa" in obs else np.nan
    if np.isfinite(P_st):
        P, P_src = pressure_at_pad(P_st, obs.loc[src, "T_c"], elev, pad_elev_m), src
    else:   # older cached files have no pressure: fall back to the standard atmosphere at the pad
        P, P_src = 1013.25 * (1 - 2.25577e-5 * pad_elev_m) ** 5.25588, "standard atmosphere"
    gust = np.nanmax(obs["gust_ms"].to_numpy(dtype=float)) if obs["gust_ms"].notna().any() else np.nan
    row = dict(
        weather_source=src, pressure_source=P_src,
        temp_c=round(T, 2), rh_pct=round(100 * RH, 1), pressure_hpa=round(P, 1),
        density_kgm3=round(air_density(P, T, RH), 4),
        wind_sfc_ms=round(obs.loc["KSBN", "wind_ms"], 2),
        wind_sfc_dir_deg=round(obs.loc["KSBN", "wind_dir_deg"], 0),
        gust_ms=round(gust, 2),
        kmgc_wind_ms=round(obs.loc["KMGC", "wind_ms"], 2),
        ksbn_kmgc_temp_diff_c=round(abs(obs.loc["KSBN", "T_c"] - obs.loc["KMGC", "T_c"]), 1),
    )
    for z in PROFILE_HEIGHTS_M:
        s, d = wind_at(prof, z)
        row[f"wind_{z}m_ms"], row[f"wind_{z}m_dir_deg"] = round(s, 2), round(d, 0)
    top = 1000.0 if top_m is None or not np.isfinite(top_m) else float(top_m)
    s, d = layer_mean_wind(prof, top)
    row.update(wind_mean_ms=round(s, 2), wind_mean_dir_deg=round(d, 0), wind_mean_top_m=round(top, 0),
               wx_codes=" ".join(obs["wx"].fillna("").astype(str)).strip())
    return row


# --------------------------------------------------------------------------
# Environment Team public functions (one per deliverable)
# --------------------------------------------------------------------------
def load_launches(path="data/launches.csv") -> pd.DataFrame:
    """Every past launch with a GPS log (built by build_launches.py)."""
    return pd.read_csv(path, parse_dates=["launch_utc"])


def past_launch_weather(launches: pd.DataFrame, cache_dir="data/weather", refresh=False) -> dict:
    """1. Weather for every past launch: {flight_id: (surface obs, HRRR profile)}.
    Downloads once, then reads back from cache_dir. Launches that fail are listed, not fatal."""
    out, failed = {}, []
    for _, f in launches.iterrows():
        try:
            out[f.flight_id] = get_launch_weather(f.flight_id, f.launch_utc, cache_dir, refresh)
        except Exception as e:
            failed.append(f"{f.flight_id}: {type(e).__name__}")
    print(f"weather for {len(out)} of {len(launches)} launches" + (f"; failed: {failed}" if failed else ""))
    return out


def typical_apogee_m(launches_path="data/launches.csv", default=1300.0) -> float:
    """Median GPS apogee of past full-scale launches: the top of the layer for the average wind."""
    try:
        L = pd.read_csv(launches_path)
        return float(L.loc[L.vehicle == "fullscale", "apogee_gps_m"].median())
    except Exception:
        return default


def live_launch_weather():
    """2. Launch-day pull with no inputs: the time is this computer's clock, the place is this
    computer's location. Returns a dict (where, obs, profile, inputs, go_no_go), or None when
    there is no internet."""
    t = pd.Timestamp.now(tz="UTC")
    where = device_location()
    where["elev_m"] = elevation_m(where["lat"], where["lon"])
    where["time_utc"] = t.strftime("%Y-%m-%d %H:%M UTC")
    where["km_to_KSBN"] = round(distance_km(where["lat"], where["lon"], STATIONS["KSBN"]["lat"],
                                            STATIONS["KSBN"]["lon"]), 1)
    print(f"{where['time_utc']} at {where['place']} ({where['lat']:.3f}, {where['lon']:.3f}), "
          f"{where['elev_m']:.0f} m, {where['km_to_KSBN']} km from KSBN  [{where['source']}]")
    if where["km_to_KSBN"] > 60:
        print("note: you are far from KSBN/KMGC, so the surface readings may not match your site")
    try:
        obs, prof = live_weather(t, where["lat"], where["lon"], where["elev_m"])
    except Exception as e:
        print(f"no live weather: {type(e).__name__}")
        return None
    inputs = {"flight_id": "LIVE", **weather_inputs(obs, prof, top_m=typical_apogee_m(), pad_elev_m=where["elev_m"])}
    return dict(where=where, obs=obs, profile=prof, inputs=inputs, go_no_go=launch_go_no_go(obs))


def build_weather_table(launches: pd.DataFrame, weather: dict, save_dir="results"):
    """3. Clean inputs for every launch: one row each (weather_inputs joined to the launch table),
    plus every profile height. Saves launch_weather.csv and launch_wind_profiles.csv."""
    from pathlib import Path
    rows, profs = [], []
    for _, f in launches.iterrows():
        if f.flight_id in weather:
            obs, prof = weather[f.flight_id]
            rows.append({"flight_id": f.flight_id, **weather_inputs(obs, prof, top_m=f.apogee_gps_m)})
            profs.append(prof.assign(flight_id=f.flight_id))
    table = launches.merge(pd.DataFrame(rows), on="flight_id")
    profiles = pd.concat(profs, ignore_index=True) if profs else pd.DataFrame()
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        table.to_csv(Path(save_dir) / "launch_weather.csv", index=False)
        profiles.to_csv(Path(save_dir) / "launch_wind_profiles.csv", index=False)
    return table, profiles


def launch_go_no_go(obs: pd.DataFrame, max_wind_mph: float = 15.0) -> dict:
    """4. GO / NO-GO for one launch: worst wind or gust at either station under max_wind_mph,
    and no precipitation code at either station."""
    g = go_no_go_stations(obs, max_wind_mph)
    return {"go": "GO" if g["go"] else "NO-GO", "worst_wind_mph": float(g["wind_mph"]),
            "worst_station": g["worst_station"], "reasons": "; ".join(g["reasons"])}


def go_no_go_table(weather: dict) -> pd.DataFrame:
    """4. GO / NO-GO for every launch in a weather dict."""
    return pd.DataFrame([{"flight_id": k, **launch_go_no_go(obs)} for k, (obs, _) in weather.items()])


def launch_day_report(live: dict | None = None, save_dir="results"):
    """Everything for launch day in one call, no inputs: pulls live weather for now and here
    (or uses a dict already returned by live_launch_weather), prints GO / NO-GO and saves
    live_weather.csv. Returns the live dict, or None when there is no internet."""
    from pathlib import Path
    live = live_launch_weather() if live is None else live
    if live is None:
        return None
    v = live["go_no_go"]
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{**live["where"], **live["inputs"], **v}]).to_csv(Path(save_dir) / "live_weather.csv",
                                                                       index=False)
    print(f"LAUNCH DAY {live['where']['time_utc']}: {v['go']} "
          f"(worst wind {v['worst_wind_mph']} mph at {v['worst_station']}) {v['reasons']}")
    return live
