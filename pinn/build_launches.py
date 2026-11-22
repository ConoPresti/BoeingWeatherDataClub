"""Build data/launches.csv: one row per past launch with its launch time and landing point.

Reads the GPS tracker (10 Hz) or, when there is none, the ground station (1 Hz) log of each
flight in the Rocketry Team's "Prompt + Data" folder. The 2024-25 flights are zipped; they are
unzipped into a temporary folder automatically.

    python pinn/build_launches.py ["path/to/Prompt + Data"]

Rules (each one handles a real problem in the logs):
  * Launch time: the tracker's UTC time of day, on the date in the FILE NAME. The tracker's own
    date is sometimes wrong (Feb 17 for the Feb 14 flight, Mar 02 for Mar 01). Ground-station
    times are local (America/New_York) and are converted to UTC.
  * Pad: median position of the fixes within 15 ft of the ground.
  * GPS glitches: fixes more than 3 km from the pad are dropped (one log jumps to 34.9 N).
  * Flight: the run of fixes above 100 ft that contains the highest point.
  * Landing: the first fix after apogee below 30 ft (median of the next 30 fixes). If the log
    ends before that, the landing is left blank and landing_recorded is False.
"""
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (Path.home() / "Documents" / "Notre Dame" / "Clubs" / "Data" / "Boeing Fall '26" /
                "drive-download-20261115T184628Z-1-001" / "Prompt + Data")

# flight_id, season, vehicle, zip (or None), tracker file, ground-station file (paths inside the season folder/zip)
FLIGHTS = [
    ("2024-11-10_subscale1", "2024-25", "subscale", "Subscale_1_2024.zip", None,
     "Recovery/Ground Stat_11-10-2024_11_01_45.csv"),
    ("2024-11-24_subscale2", "2024-25", "subscale", "Subscale_2_2024.zip",
     "Subscale #2 - 11-24-24/Recovery/GPSTrk05239_11-24-2024_10_38_50.csv", None),
    ("2024-12-08_subscale3", "2024-25", "subscale", "Subscale_3.zip", None,
     "Recovery/Ground Stat_12-08-2024_11_22_08.csv"),
    ("2024-12-08_subscale4", "2024-25", "subscale", "Subscale_4_2025.zip",
     "Recovery/GPSTrk05239_12-08-2024_14_13_03.csv", None),
    ("2025-02-23_fullscale", "2024-25", "fullscale", "Fullscale_2_23_2025.zip", None,
     "Recovery/Ground Stat_02-23-2025_10_29_55.csv"),
    ("2025-04-12_fullscale1", "2024-25", "fullscale", "Fullscale_2_2025.zip",
     "Recovery/GPSTrk05239_04-12-2025_14_16_40.csv", "Recovery/Ground Stat_04-12-2025_14_10_51.csv"),
    ("2025-04-12_fullscale2", "2024-25", "fullscale", "Fullscale_4_2025.zip",
     "Recovery/GPSTrk05239_04-12-2025_16_20_07.csv", None),
    ("2025-11-16_subscale1", "2025-26", "subscale", None,
     "Flight Data_ Subscale #1 - 11-16-25/Recovery/GPSTrk05239_11-16-2025_12_30_38.csv",
     "Flight Data_ Subscale #1 - 11-16-25/Recovery/Ground Stat_11-16-2025_12_13_52.csv"),
    ("2025-11-23_subscale2", "2025-26", "subscale", None,
     "Flight Data_ Subscale #2 - 11_05_2025/GPSTrk05239_11-23-2025_12_31_21.csv",
     "Flight Data_ Subscale #2 - 11_05_2025/Ground Stat_11-23-2025_12_22_35.csv"),
    ("2025-12-06_subscale3", "2025-26", "subscale", None,
     "Flight Data_ Subscale #3 - 12-6-25/Recovery/GPSTrk05239_12-06-2025_11_12_47.csv",
     "Flight Data_ Subscale #3 - 12-6-25/Recovery/Ground Stat_12-06-2025_10_35_45.csv"),
    ("2026-02-14_fullscale", "2025-26", "fullscale", None,
     "Flight Data_ 2_14_2026/GPS Tracker.xlsx", "Flight Data_ 2_14_2026/Ground Station.xlsx"),
    ("2026-03-01_fullscale", "2025-26", "fullscale", None,
     "Flight Data_ 3_1_2026/GPS Tracker (1).xlsx", "Flight Data_ 3_1_2026/GPS Ground Station.xlsx"),
]
# 4/6/2026 and 4/11/2026 have altimeter logs only (no GPS), so they have no landing point.


def _read(p):
    d = pd.read_excel(p) if str(p).endswith("xlsx") else pd.read_csv(p)
    d.columns = [c.strip() for c in d.columns]
    return d


def _tracker(p, date):
    d = _read(p)
    tod = d["UTCTIME"].astype(str).str.extract(r"(\d\d:\d\d:\d\d\.\d+)")[0]
    agl = d["Altitude AGL"] if "Altitude AGL" in d else d["ALT"] - d["ALT"].iloc[:20].median()
    return pd.DataFrame(dict(t=pd.to_datetime(date + " " + tod, utc=True), lat=d["LAT"], lon=d["LON"],
                             agl_ft=agl, fix=d["FIX"]))


def _ground(p):
    d = _read(p)
    t = (pd.to_datetime(d["DATE"].astype(str).str[:10] + " " + d["TIME"].astype(str))
         .dt.tz_localize("America/New_York", ambiguous="NaT").dt.tz_convert("UTC"))
    return pd.DataFrame(dict(t=t, lat=d["TRACKER Lat"], lon=d["TRACKER Lon"], agl_ft=d["Alt AGL (ft)"],
                             fix=d["FIX"]))


def _one_flight(fid, d):
    d = d[(d.fix >= 2) & (d.lat.abs() > 1)].reset_index(drop=True)
    on_pad = d[d.agl_ft.abs() < 15]
    pad_lat, pad_lon = on_pad.lat.median(), on_pad.lon.median()
    k_e = 111320 * np.cos(np.radians(pad_lat))
    dist = np.hypot((d.lon - pad_lon) * k_e, (d.lat - pad_lat) * 110540)
    d = d[dist < 3000].reset_index(drop=True)
    hi = (d.agl_ft > 100).astype(int)
    run = (hi.diff() != 0).cumsum()
    i_apo = d.agl_ft.idxmax()
    i_first = d[run == run[i_apo]].index[0]
    before = d.loc[:i_first]
    before = before[before.agl_ft < 15]
    t_launch = before.t.iloc[-1] if len(before) else d.t[i_first]
    post = d.loc[i_apo:]
    low = post[post.agl_ft < 30]
    if len(low):
        i_land = low.index[0]
        la, lo = d.lat.loc[i_land:i_land + 30].median(), d.lon.loc[i_land:i_land + 30].median()
        descent = (d.t[i_land] - d.t[i_apo]).total_seconds()
    else:
        la = lo = descent = np.nan
    e, n = (lo - pad_lon) * k_e, (la - pad_lat) * 110540
    return dict(flight_id=fid, launch_utc=t_launch.strftime("%Y-%m-%d %H:%M:%S"),
                pad_lat=round(pad_lat, 5), pad_lon=round(pad_lon, 5),
                apogee_gps_ft=round(d.agl_ft.max()), apogee_gps_m=round(d.agl_ft.max() * 0.3048, 1),
                landing_lat=round(la, 5), landing_lon=round(lo, 5),
                east_m=round(e, 1), north_m=round(n, 1), drift_m=round(np.hypot(e, n), 1),
                drift_bearing_deg=round(np.degrees(np.arctan2(e, n)) % 360, 1),
                descent_s=round(descent, 1), landing_recorded=bool(len(low)))


def build(data_root=DEFAULT_DATA):
    data_root = Path(data_root)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for fid, season, vehicle, zname, trk, gs in FLIGHTS:
            if zname:
                base = Path(tmp) / zname[:-4]
                if not base.exists():
                    zipfile.ZipFile(data_root / "2024-2025 Launch Data" / zname).extractall(base)
            else:
                base = data_root / "2025-2026 Launch Data"
            d = _tracker(base / trk, fid[:10]) if trk else _ground(base / gs)
            row = _one_flight(fid, d)
            row.update(season=season, vehicle=vehicle, gps_source="tracker" if trk else "ground station")
            rows.append(row)
    cols = ["flight_id", "season", "vehicle", "launch_utc", "pad_lat", "pad_lon", "apogee_gps_ft",
            "apogee_gps_m", "landing_lat", "landing_lon", "east_m", "north_m", "drift_m",
            "drift_bearing_deg", "descent_s", "landing_recorded", "gps_source"]
    return pd.DataFrame(rows)[cols]


if __name__ == "__main__":
    out = build(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA)
    (ROOT / "data").mkdir(exist_ok=True)
    out.to_csv(ROOT / "data" / "launches.csv", index=False)
    print(out.to_string())
