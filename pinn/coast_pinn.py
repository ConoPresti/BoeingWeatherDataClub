"""
Coast-phase physics-informed neural network (PINN) for ND Data Club / Boeing.

Model (point mass, burnout -> apogee, SI units):

    dV/dt = -g * z_hat - beta * rho(z) * |V - W| * (V - W)

    V    = (vx, vy, vz)  ground-relative velocity [m/s]
    W    = (wx, wy, 0)   wind [m/s]  (fixed input or learned)
    beta = Cd * A / (2 m)  ballistic drag parameter [m^2/kg]  (learned)
    rho(z) from the pad weather (P0, T0, RH) with a standard lapse rate

The network maps time t -> (z, vx, vy). vz is dz/dt from autograd, so the
altitude curve and the vertical velocity are forced to agree. The physics
residual of the equation above is added to the data loss, and beta (plus
optionally the wind) is learned as a trainable parameter: an inverse problem.

v2 changes (2026-11-15), driven by a data check against the GPS tracker:
  * The barometric altitude reads HIGH at speed (static-port / Venturi error,
    ~230 m too high at burnout on 2026-03-01; GPS and the Blue Raven inertial
    solution agree with each other). Both fits now model the baro channel as
        z_baro = z + c_port * |V_air|^2 / (2 g)
    with c_port learned (a static-pressure coefficient, ~0.1 for 3-1).
  * The inertial velocities (Velocity_Up/DR/CR) are GPS-validated, so they are
    full-weight data, not a low-weight afterthought.
  * Every data term is normalised by its sensor noise sigma (goal 1: each
    source enters at its own timestamps with its own uncertainty).
  * float64 throughout; Adam -> L-BFGS.

Once beta is learned, `simulate_apogee` integrates the same ODE forward under
any weather (temperature, pressure, humidity, wind) to predict apogee.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

G = 9.80665          # m/s^2
R_D = 287.05         # J/(kg K), dry air
LAPSE = -0.0065      # K/m, standard troposphere
FT = 0.3048
ATM = 101325.0

# Default sensor noise (1 sigma). Tune per flight via Flight.sigma.
SIGMA = dict(z=3.0,    # baro altitude [m] after the port-bias correction
             vz=1.5,   # inertial vertical velocity [m/s]
             vh=1.5)   # inertial horizontal velocity [m/s]


# --------------------------------------------------------------------------
# Atmosphere: pad weather -> density at height z above the pad
# --------------------------------------------------------------------------
@dataclass
class PadWeather:
    """Surface conditions at the pad. This is where the weather data enters."""
    P0: float            # pressure at pad [Pa]
    T0: float            # air temperature at pad [K]
    RH: float = 0.0      # relative humidity, 0-1
    wind: object = (0.0, 0.0)  # (downrange, crossrange) [m/s], or a WindProfile w(z)

    def virtual_T0(self) -> float:
        # Tetens saturation vapour pressure; humid air is LESS dense
        Tc = self.T0 - 273.15
        e_s = 610.94 * np.exp(17.625 * Tc / (Tc + 243.04))
        e = self.RH * e_s
        return self.T0 / (1.0 - (e / self.P0) * (1.0 - 0.622))

    def rho0(self) -> float:
        return self.P0 / (R_D * self.virtual_T0())


def rho_np(z, wx: PadWeather):
    Tv0 = wx.virtual_T0()
    T = Tv0 + LAPSE * z
    P = wx.P0 * (T / Tv0) ** (-G / (R_D * LAPSE))
    return P / (R_D * T)


def rho_torch(z, P0, Tv0):
    T = Tv0 + LAPSE * z
    P = P0 * (T / Tv0) ** (-G / (R_D * LAPSE))
    return P / (R_D * T)


# --------------------------------------------------------------------------
# Wind profile w(z) in the altimeter frame (goal 2)
# --------------------------------------------------------------------------
# The Blue Raven reports horizontal motion as downrange (DR) and crossrange (CR).
# DR points along compass azimuth `frame_az`; CR points 90 degrees counter-clockwise of DR
# (frame_az - 90). On 2026-03-01 frame_az ~ 288 deg, found from the GPS ground track and
# confirmed by the HRRR wind direction and the parachute drift.

def enu_to_frame(east, north, frame_az_deg):
    """(east, north) components -> (DR, CR) components."""
    a = np.radians(frame_az_deg)
    b = np.radians(frame_az_deg - 90.0)
    e, n = np.asarray(east, float), np.asarray(north, float)
    return e * np.sin(a) + n * np.cos(a), e * np.sin(b) + n * np.cos(b)


def frame_to_azimuth(dr, cr, frame_az_deg):
    """Compass azimuth [deg] of a vector given in (DR, CR) components."""
    return (frame_az_deg + np.degrees(np.arctan2(-np.asarray(cr), np.asarray(dr)))) % 360


@dataclass
class WindProfile:
    """Piecewise-linear wind w(z) in the altimeter frame. z in m above the pad; constant
    beyond the ends. Values are the direction the air moves TOWARD (ground-relative)."""
    z: np.ndarray
    w_dr: np.ndarray
    w_cr: np.ndarray
    source: str = ""

    @classmethod
    def from_enu(cls, z_agl, u_east, v_north, frame_az_deg, source=""):
        o = np.argsort(np.asarray(z_agl, float))
        dr, cr = enu_to_frame(np.asarray(u_east)[o], np.asarray(v_north)[o], frame_az_deg)
        return cls(np.asarray(z_agl, float)[o], dr, cr, source)

    @classmethod
    def uniform(cls, w_dr, w_cr):
        return cls(np.array([0.0, 1.0]), np.array([w_dr, w_dr], float), np.array([w_cr, w_cr], float), "uniform")

    def __call__(self, z):
        return np.interp(z, self.z, self.w_dr), np.interp(z, self.z, self.w_cr)

    def torch_interp(self, z):
        """Differentiable interpolation for the PINN. z: (N,1) tensor -> (wx, wy) each (N,1)."""
        zg = torch.as_tensor(self.z, dtype=z.dtype)
        vals = torch.as_tensor(np.stack([self.w_dr, self.w_cr], 1), dtype=z.dtype)
        zc = z.squeeze(-1).clamp(zg[0], zg[-1])
        i = torch.searchsorted(zg, zc.detach()).clamp(1, len(zg) - 1)
        f = ((zc - zg[i - 1]) / (zg[i] - zg[i - 1]))[:, None]
        w = vals[i - 1] + f * (vals[i] - vals[i - 1])
        return w[:, :1], w[:, 1:2]


def wind_at(wind, z):
    """(w_dr, w_cr) at height z for a constant tuple or a WindProfile."""
    if isinstance(wind, WindProfile):
        return wind(z)
    return wind[0], wind[1]


# --------------------------------------------------------------------------
# Flight data loaders -> one tidy coast-phase DataFrame in SI units
# --------------------------------------------------------------------------
@dataclass
class Flight:
    name: str
    coast: pd.DataFrame          # columns: t, z, vz_meas, vx_meas, vy_meas (NaN if absent)
    pad: PadWeather
    t_burnout: float
    apogee_obs: float            # m AGL, max of smoothed baro altitude
    notes: list = field(default_factory=list)
    sigma: dict = field(default_factory=lambda: dict(SIGMA))
    port_bias: bool = True       # model the baro static-port error


def _smooth_max(z, k=25):
    return pd.Series(z).rolling(k, center=True, min_periods=1).median().max()


def std_alt_to_pressure(h_asl_m):
    """Invert the ISA pressure altitude the altimeter reports (sea level 15 C, 1013.25 hPa)."""
    return ATM * (1.0 - 2.25577e-5 * np.asarray(h_asl_m)) ** 5.25588


def pressure_to_agl(P, wx: PadWeather):
    """Height above the pad for pressure P under the pad's actual (virtual) temperature
    with the standard lapse rate: the inverse of the density model in rho_np."""
    Tv0 = wx.virtual_T0()
    return Tv0 / LAPSE * ((np.asarray(P) / wx.P0) ** (-R_D * LAPSE / G) - 1.0)


def load_blueraven(path, name="2026-03-01", T0_override=None, RH=0.0):
    """Featherweight Blue Raven export: Flight_Time_(s), Baro_*, Velocity_Up/DR/CR (feet).
    (Previously called a 'MissileWorks-style' export; the CDR confirms a Blue Raven.)"""
    a = pd.read_excel(path)
    t = a["Flight_Time_(s)"].to_numpy()
    t_b = t[np.argmax(a["Burnout_Coast"].to_numpy() == 1)]
    t_apo = t[np.argmax(a["Apogee"].to_numpy() == 1)]
    pre = a[t < 0]
    P0 = pre["Baro_Press_(atm)"].mean() * ATM
    T_bay = (pre["Temperature_(F)"].mean() - 32) * 5 / 9 + 273.15
    T0 = T0_override if T0_override is not None else T_bay
    pad = PadWeather(P0, T0, RH)
    # The altimeter converts pressure to altitude with the ISA (15 C at sea level).
    # Redo it with the actual pad temperature: on 2026-03-01 (about 1 C) the ISA
    # altitude was ~4.5% too high. Pressure is recovered from the 0.1 ft ASL field
    # (finer than the 1e-4 atm pressure column).
    P_fine = std_alt_to_pressure(a["Baro_Altitude_ASL_(feet)"].to_numpy() * FT)
    pad.P0 = float(P_fine[t < 0].mean())
    zall = pressure_to_agl(P_fine, pad)
    # stop 0.1 s before the apogee flag: the ejection charge spikes the baro
    m = (t >= t_b + 0.3) & (t <= t_apo - 0.1)
    c = pd.DataFrame({
        "t": t[m],
        "z": zall[m],
        "vz_meas": a.loc[m, "Velocity_Up"].to_numpy() * FT,
        "vx_meas": a.loc[m, "Velocity_DR"].to_numpy() * FT,
        "vy_meas": a.loc[m, "Velocity_CR"].to_numpy() * FT,
    })
    notes = []
    if T0_override is None:
        notes.append("T0 taken from the avionics-bay thermometer; replace with the KSBN "
                     "observation at launch time for a better density estimate.")
    apo = _smooth_max(zall[(t > t_b) & (t < t_apo + 1.0)])
    return Flight(name, c, pad, t_b, apo, notes)


load_missileworks = load_blueraven   # backwards-compatible name


def load_altusmetrum(path, name="2026-02-14", T0_override=None, RH=0.0, t_coast_start=None):
    """Baro-only export: time, state_name, height (m), speed (m/s), pressure (Pa).
    `t_coast_start` overrides the logged burnout (the 2-14 log flags burnout at
    ~1.0 s although the L1940X burns for 2.2 s)."""
    b = pd.read_excel(path)
    b = b[b["time"].diff().fillna(1) != 0].reset_index(drop=True)
    coast = b[b["state_name"] == "coast"]
    t_b, t_end = coast["time"].min(), coast["time"].max()
    if t_coast_start is not None:
        t_b = t_coast_start
    pre = b[b["time"] < -0.3]
    P0 = pre["pressure"].iloc[:5].mean()
    T_bay = pre["temperature"].iloc[:5].mean() + 273.15
    T0 = T0_override if T0_override is not None else T_bay
    m = (b["time"] >= t_b + 0.3) & (b["time"] <= t_end)
    c = pd.DataFrame({
        "t": b.loc[m, "time"].to_numpy(),
        "z": b.loc[m, "height"].to_numpy(),
        "vz_meas": np.nan,   # 'speed' is baro-derived on this unit, not independent
        "vx_meas": np.nan, "vy_meas": np.nan,
    })
    apo = _smooth_max(b.loc[b["state_name"].isin(["coast", "drogue"]) &
                            (b["time"] < t_end + 1.0), "height"].to_numpy())
    notes = ["Baro-only export: no independent velocity, so the baro port bias, beta "
             "and wind are poorly separated. Treat results as indicative only."]
    return Flight(name, c, PadWeather(P0, T0, RH), t_b, apo, notes, port_bias=False)


def load_gps_tracker(path):
    """Featherweight GPS tracker export (10 Hz). Returns t [s since launch detection],
    east/north [m from the pad], z_agl [m], vz and vh [m/s]. The tracker's date stamp can be
    wrong (3-1 reads Mar 02, 2-14 reads Feb 17); the time of day is fine."""
    g = pd.read_excel(path)
    i0 = g.index[g["Launch detection"] == True][0]
    lat0, lon0 = g.loc[:i0, "LAT"].median(), g.loc[:i0, "LON"].median()
    return pd.DataFrame({
        "t": g["UNIXTIME"] - g.loc[i0, "UNIXTIME"],
        "east": (g["LON"] - lon0) * 111320 * np.cos(np.radians(lat0)),
        "north": (g["LAT"] - lat0) * 110540,
        "z_agl": g["Altitude AGL"] * FT,
        "vz": g["VERTV"] * FT,
        "vh": g["HORZV"] * FT,
    })


def frame_azimuth_from_gps(fl: Flight, gps: pd.DataFrame) -> float:
    """Compass azimuth of the altimeter's DR axis: match the inertial horizontal displacement
    over the coast to the GPS displacement over the same window (CR = DR - 90 deg)."""
    c = fl.coast
    t0, t1 = c["t"].min(), c["t"].max()
    d_dr = np.trapezoid(c["vx_meas"], c["t"])
    d_cr = np.trapezoid(c["vy_meas"], c["t"])
    e = np.interp([t0, t1], gps["t"], gps["east"])
    n = np.interp([t0, t1], gps["t"], gps["north"])
    az_gps = np.degrees(np.arctan2(e[1] - e[0], n[1] - n[0]))
    return float((az_gps - np.degrees(np.arctan2(-d_cr, d_dr))) % 360)


def coast_decel_check(fl: Flight, v_max=25.0, column="z"):
    """Physics sanity check. In a ballistic coast the vertical deceleration
    must be >= g. Fit a line to vz(t) over the slow, low-drag end of the coast.
    column='z' differentiates baro altitude; column='vz_meas' uses inertial vz."""
    c = fl.coast
    if column == "z":
        dt = np.median(np.diff(c["t"]))
        k = max(5, int(1.0 / dt)) | 1
        z_s = pd.Series(c["z"]).rolling(k, center=True, min_periods=1).mean().to_numpy()
        vz = np.gradient(z_s, c["t"])
    else:
        vz = c[column].to_numpy()
        if not np.isfinite(vz).all():
            return np.nan
    sel = (vz < v_max) & (vz > 2)
    if sel.sum() < 10:
        return np.nan
    slope = np.polyfit(c["t"][sel], vz[sel], 1)[0]
    return -slope    # m/s^2, should be >= ~9.8


# --------------------------------------------------------------------------
# The PINN
# --------------------------------------------------------------------------
DT = torch.float64


class CoastPINN(nn.Module):
    WIND_SCALE = 10.0

    def __init__(self, fl: Flight, width=64, depth=4, learn_wind=True):
        super().__init__()
        c = fl.coast
        self.t0, self.t1 = float(c["t"].min()), float(c["t"].max())
        self.T = self.t1 - self.t0
        self.Z = float(np.nanmax(np.abs(c["z"]))) or 1.0
        v_guess = np.nanmax(np.abs(c["vz_meas"])) if np.isfinite(c["vz_meas"]).any() else np.nan
        self.Vs = float(v_guess) if np.isfinite(v_guess) and v_guess > 0 else 2 * self.Z / self.T
        layers, d_in = [], 1
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers += [nn.Linear(d_in, 3)]           # (z, vx, vy), normalised
        self.net = nn.Sequential(*layers).to(DT)
        # beta = CdA/2m, positive via softplus; init 2e-4 m^2/kg
        self.raw_beta = nn.Parameter(torch.tensor(np.log(np.expm1(2e-4)), dtype=DT))
        # wind is stored in units of WIND_SCALE m/s so Adam (step ~lr) can move it by
        # tens of m/s; unscaled it stalls near its initial value.
        self.profile = fl.pad.wind if isinstance(fl.pad.wind, WindProfile) else None
        if self.profile is not None and learn_wind:
            raise ValueError("A WindProfile is a fixed input: use learn_wind=False.")
        w0 = (0.0, 0.0) if self.profile is not None else fl.pad.wind
        self.raw_wind = nn.Parameter(torch.tensor(w0, dtype=DT) / self.WIND_SCALE,
                                     requires_grad=learn_wind)
        self.c_port = nn.Parameter(torch.tensor(0.0, dtype=DT), requires_grad=fl.port_bias)
        self.P0 = torch.tensor(fl.pad.P0, dtype=DT)
        self.Tv0 = torch.tensor(fl.pad.virtual_T0(), dtype=DT)

    @property
    def beta(self):
        return nn.functional.softplus(self.raw_beta)

    @property
    def wind(self):
        return self.raw_wind * self.WIND_SCALE

    def forward(self, t):
        tau = (t - self.t0) / self.T
        out = self.net(tau)
        return out[:, :1] * self.Z, out[:, 1:2] * self.Vs, out[:, 2:3] * self.Vs

    def residuals(self, t):
        t = t.clone().requires_grad_(True)
        z, vx, vy = self(t)
        d = lambda y: torch.autograd.grad(y, t, torch.ones_like(y), create_graph=True)[0]
        vz = d(z)
        az, ax, ay = d(vz), d(vx), d(vy)
        rho = rho_torch(z, self.P0, self.Tv0)
        if self.profile is not None:
            wx, wy = self.profile.torch_interp(z)
        else:
            wx, wy = self.wind[0], self.wind[1]
        ux, uy = vx - wx, vy - wy                              # airspeed components
        Va2 = ux ** 2 + uy ** 2 + vz ** 2
        k = self.beta * rho * torch.sqrt(Va2 + 1e-9)
        r_z = (az + G + k * vz) / G
        r_x = (ax + k * ux) / G
        r_y = (ay + k * uy) / G
        return dict(r_z=r_z, r_x=r_x, r_y=r_y, z=z, vx=vx, vy=vy, vz=vz, Va2=Va2)


@dataclass
class TrainConfig:
    adam_iters: int = 4000
    lbfgs_iters: int = 500
    lr: float = 2e-3
    n_colloc: int = 400
    sigma_phys: float = 2e-3   # physics residual tolerance [g]; small = hard constraint
    seed: int = 0


def _pinn_loss(model, fl, tensors, t_c, cfg):
    t_d, z_d, vz_d, vx_d, vy_d, has_vz, has_vh = tensors
    s = fl.sigma
    o = model.residuals(t_d)
    z_b = o["z"] + (model.c_port * o["Va2"] / (2 * G) if fl.port_bias else 0.0)
    L_z = ((z_b - z_d) / s["z"]).pow(2).mean()
    L_v = torch.zeros((), dtype=DT)
    if has_vz:
        L_v = L_v + ((o["vz"] - vz_d) / s["vz"]).pow(2).mean()
    if has_vh:
        L_v = L_v + ((o["vx"] - vx_d) / s["vh"]).pow(2).mean() + ((o["vy"] - vy_d) / s["vh"]).pow(2).mean()
    p = model.residuals(t_c)
    L_p = ((p["r_z"].pow(2) + p["r_x"].pow(2) + p["r_y"].pow(2)) / cfg.sigma_phys ** 2).mean()
    return L_z + L_v + L_p, L_z, L_v, L_p


def train_pinn(fl: Flight, cfg: TrainConfig = TrainConfig(), learn_wind=True, verbose=True):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = CoastPINN(fl, learn_wind=learn_wind)
    c = fl.coast
    col = lambda k: torch.tensor(c[k].to_numpy(dtype=float), dtype=DT)[:, None]
    t_d, z_d, vz_d, vx_d, vy_d = col("t"), col("z"), col("vz_meas"), col("vx_meas"), col("vy_meas")
    tensors = (t_d, z_d, vz_d, vx_d, vy_d,
               bool(torch.isfinite(vz_d).all()), bool(torch.isfinite(vx_d).all()))
    t_c = torch.linspace(model.t0, model.t1, cfg.n_colloc, dtype=DT)[:, None]
    hist = []

    def log(i, L, L_z, L_v, L_p):
        hist.append((i, L.item(), L_z.item(), L_v.item(), L_p.item(), model.beta.item(),
                     model.c_port.item(), *model.wind.detach().tolist()))

    # Stage 1: Adam with a soft physics weight ramped up (fit data first, then physics)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, cfg.adam_iters // 3), gamma=0.3)
    sp_final = cfg.sigma_phys
    for i in range(cfg.adam_iters):
        ramp = min(1.0, i / (0.5 * cfg.adam_iters))
        cfg.sigma_phys = sp_final * 10 ** (2 * (1 - ramp))     # 100x looser -> final
        opt.zero_grad()
        L, L_z, L_v, L_p = _pinn_loss(model, fl, tensors, t_c, cfg)
        L.backward()
        opt.step()
        sched.step()
        if i % 50 == 0:
            log(i, L, L_z, L_v, L_p)
        if verbose and i % 1000 == 0:
            print(f"adam {i:5d}  loss {L.item():.3e}  baro {L_z.item():.2e}  vel {L_v.item():.2e}  "
                  f"phys {L_p.item():.2e}  beta {model.beta.item():.3e}")
    cfg.sigma_phys = sp_final

    # Stage 2: L-BFGS at the final physics weight
    lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=cfg.lbfgs_iters,
                           history_size=50, line_search_fn="strong_wolfe",
                           tolerance_grad=1e-12, tolerance_change=1e-14)

    def closure():
        lb.zero_grad()
        L, *_ = _pinn_loss(model, fl, tensors, t_c, cfg)
        L.backward()
        return L
    lb.step(closure)
    L, L_z, L_v, L_p = _pinn_loss(model, fl, tensors, t_c, cfg)
    log(cfg.adam_iters + cfg.lbfgs_iters, L, L_z, L_v, L_p)
    model.history = pd.DataFrame(hist, columns=["iter", "loss", "baro", "vel", "phys", "beta",
                                                "c_port", "wind_x", "wind_y"])
    if verbose:
        print(f"final       loss {L.item():.3e}  baro {L_z.item():.2e}  vel {L_v.item():.2e}  "
              f"phys {L_p.item():.2e}\n            beta {model.beta.item():.4e} m^2/kg  "
              f"c_port {model.c_port.item():.3f}  wind " +
              (f"profile ({model.profile.source})" if model.profile is not None
               else f"{np.round(model.wind.detach().numpy(), 2)} m/s"))
    return model


def pinn_state(model: CoastPINN, t: float):
    """(z, vx, vy, vz) from the trained network at time t."""
    o = model.residuals(torch.tensor([[t]], dtype=DT))
    return np.array([o["z"].item(), o["vx"].item(), o["vy"].item(), o["vz"].item()])


def pinn_rmse(model: CoastPINN, fl: Flight):
    """Data-space RMSE of the trained PINN: baro (after port correction) and velocities."""
    c = fl.coast
    o = model.residuals(torch.tensor(c["t"].to_numpy(dtype=float), dtype=DT)[:, None])
    g = lambda k: o[k].detach().numpy().ravel()
    zb = g("z") + (model.c_port.item() * g("Va2") / (2 * G) if fl.port_bias else 0.0)
    out = dict(rmse_z=float(np.sqrt(np.mean((zb - c["z"]) ** 2))))
    if np.isfinite(c["vz_meas"]).all():
        out["rmse_vz"] = float(np.sqrt(np.mean((g("vz") - c["vz_meas"]) ** 2)))
    if np.isfinite(c["vx_meas"]).all():
        out["rmse_vh"] = float(np.sqrt(np.mean((g("vx") - c["vx_meas"]) ** 2 +
                                               (g("vy") - c["vy_meas"]) ** 2) / 2))
    return out


# --------------------------------------------------------------------------
# Forward ODE: predict apogee under any weather
# --------------------------------------------------------------------------
def _rhs(beta, wx: PadWeather):
    def f(t, s):
        z, x, y, vx, vy, vz = s
        w0, w1 = wind_at(wx.wind, max(z, 0.0))
        u = np.array([vx - w0, vy - w1])
        Va = np.sqrt(u @ u + vz * vz)
        k = beta * rho_np(max(z, 0.0), wx) * Va
        return [vz, vx, vy, -k * u[0], -k * u[1], -G - k * vz]
    return f


def simulate_apogee(beta, state0, wx: PadWeather, t0=0.0, dense=False):
    """state0 = (z, vx, vy, vz) at burnout (ground-relative). Returns apogee [m AGL]."""
    z, vx, vy, vz = state0
    ev = lambda t, s: s[5]
    ev.terminal, ev.direction = True, -1
    sol = solve_ivp(_rhs(beta, wx), (t0, t0 + 60), [z, 0, 0, vx, vy, vz], events=ev,
                    max_step=0.05, rtol=1e-8, atol=1e-8, dense_output=dense)
    apo = sol.y_events[0][0][0] if len(sol.t_events[0]) else sol.y[0].max()
    return (apo, sol) if dense else apo


# --------------------------------------------------------------------------
# Classical baseline: fit the same ODE by shooting + least squares
# --------------------------------------------------------------------------
def shooting_fit(fl: Flight, learn_wind=True):
    """Independent check on the PINN: same physics and same noise-weighted data
    terms (incl. the baro port bias), solved with an ODE integrator and nonlinear
    least squares. If the two beta values agree, the PINN is learning the physics
    rather than just curve-fitting."""
    c = fl.coast
    t = c["t"].to_numpy()
    s = fl.sigma
    has_vz = np.isfinite(c["vz_meas"]).all()
    has_vh = np.isfinite(c["vx_meas"]).all()
    z0 = c["z"].iloc[:15].mean()
    vz0 = c["vz_meas"].iloc[0] if has_vz else np.polyfit(t[:50], c["z"].to_numpy()[:50], 1)[0]
    vx0 = c["vx_meas"].iloc[0] if has_vh else 0.0
    vy0 = c["vy_meas"].iloc[0] if has_vh else 0.0
    if learn_wind and isinstance(fl.pad.wind, WindProfile):
        raise ValueError("A WindProfile is a fixed input: use learn_wind=False.")
    w_init = (0.0, 0.0) if isinstance(fl.pad.wind, WindProfile) else fl.pad.wind
    p0 = [np.log(2e-4), z0, vx0, vy0, vz0, w_init[0], w_init[1], 0.0]

    def unpack(p):
        w = (p[5], p[6]) if learn_wind else fl.pad.wind
        cp = p[7] if fl.port_bias else 0.0
        return np.exp(p[0]), w, cp

    def sim(p):
        beta, w, _ = unpack(p)
        wx = PadWeather(fl.pad.P0, fl.pad.T0, fl.pad.RH, w)
        return solve_ivp(_rhs(beta, wx), (t[0], t[-1]), [p[1], 0, 0, p[2], p[3], p[4]],
                         t_eval=t, max_step=0.05, rtol=1e-8, atol=1e-8)

    def resid(p):
        sol = sim(p)
        if sol.y.shape[1] != len(t):
            return np.full(len(t) * 4, 1e3)
        _, w, cp = unpack(p)
        z, vx, vy, vz = sol.y[0], sol.y[3], sol.y[4], sol.y[5]
        w0, w1 = wind_at(w, np.maximum(z, 0.0))
        Va2 = (vx - w0) ** 2 + (vy - w1) ** 2 + vz ** 2
        r = [(z + cp * Va2 / (2 * G) - c["z"].to_numpy()) / s["z"]]
        if has_vz:
            r.append((vz - c["vz_meas"].to_numpy()) / s["vz"])
        if has_vh:
            r += [(vx - c["vx_meas"].to_numpy()) / s["vh"], (vy - c["vy_meas"].to_numpy()) / s["vh"]]
        return np.concatenate(r)

    res = least_squares(resid, p0, x_scale="jac")
    p = res.x
    beta, w, cp = unpack(p)
    r = resid(p)
    n = len(t)
    out = dict(beta=beta, state0=(p[1], p[2], p[3], p[4]), wind=w if isinstance(w, WindProfile) else tuple(w), c_port=cp,
               rmse_z=float(np.sqrt(np.mean((r[:n] * s["z"]) ** 2))), t0=t[0])
    k = n
    if has_vz:
        out["rmse_vz"] = float(np.sqrt(np.mean((r[k:k + n] * s["vz"]) ** 2)))
        k += n
    if has_vh:
        out["rmse_vh"] = float(np.sqrt(np.mean((r[k:] * s["vh"]) ** 2)))
    # 1-sigma parameter uncertainty from the Jacobian (residuals are sigma-normalised)
    try:
        J = res.jac
        active = np.linalg.norm(J, axis=0) > 0          # drop fixed params (e.g. wind given as a profile)
        Ja = J[:, active]
        cov = np.linalg.inv(Ja.T @ Ja) * max(1.0, np.mean(r ** 2))
        out["beta_sigma"] = beta * np.sqrt(cov[0, 0])   # d(beta) = beta * d(log beta); beta is column 0
    except np.linalg.LinAlgError:
        out["beta_sigma"] = np.nan
    return out


def beta_to_cd(beta, mass_kg=16.87, diameter_m=6.112 * 0.0254):
    """Cd = 2 m beta / A. Defaults: 2026 CDR flysheet burnout weight 37.19 lb and
    body diameter 6.112 in (flysheet cells D11 and D7)."""
    A = np.pi * diameter_m ** 2 / 4
    return 2 * mass_kg * beta / A
