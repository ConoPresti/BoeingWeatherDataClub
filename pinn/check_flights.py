"""Quick reproducible check of the 2026 flights: physics sanity check + classical
baseline fit of the drag parameter beta. Run from the repo root:
    python pinn/check_flights.py            # sanity checks + baseline fits
    python pinn/check_flights.py --train    # also train the PINN on 2026-03-01
Offline quick check: it uses the bay thermometer and a learned constant wind. The notebook is the
full version, with KSBN/KMGC surface weather and the HRRR wind profile.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from coast_pinn import (load_blueraven, load_altusmetrum, coast_decel_check,
                        shooting_fit, train_pinn, pinn_rmse, beta_to_cd, TrainConfig)

DATA = HERE.parent / "data" / "flights"
F_0301 = DATA / "2026-03-01" / "altimeter_blueraven.xlsx"
F_0214 = DATA / "2026-02-14" / "altimeter_easymini.xlsx"

flights = [load_blueraven(F_0301, "2026-03-01"), load_altusmetrum(F_0214, "2026-02-14")]
for fl in flights:
    print(f"\n== {fl.name}: {len(fl.coast)} coast samples, observed apogee {fl.apogee_obs:.1f} m AGL")
    print(f"   pad P0={fl.pad.P0:.0f} Pa  T0={fl.pad.T0 - 273.15:.1f} C  rho0={fl.pad.rho0():.4f} kg/m^3")
    print(f"   low-speed coast deceleration: baro {coast_decel_check(fl):.2f} m/s^2, "
          f"inertial {coast_decel_check(fl, column='vz_meas'):.2f} m/s^2 (physical: >= ~9.8)")
    for n in fl.notes:
        print("   note:", n)
    s = shooting_fit(fl)
    print(f"   baseline fit: beta={s['beta']:.3e} +/- {s['beta_sigma']:.1e} m^2/kg (Cd~{beta_to_cd(s['beta']):.2f})"
          f"  wind=({s['wind'][0]:.1f}, {s['wind'][1]:.1f}) m/s  c_port={s['c_port']:.3f}"
          f"  RMSE baro={s['rmse_z']:.1f} m" +
          (f" vz={s['rmse_vz']:.2f} m/s" if 'rmse_vz' in s else "") +
          (f" vh={s['rmse_vh']:.2f} m/s" if 'rmse_vh' in s else ""))

if "--train" in sys.argv:
    fl = flights[0]
    model = train_pinn(fl, TrainConfig())
    b = model.beta.item()
    base = shooting_fit(fl)["beta"]
    print(f"PINN beta {b:.4e} vs baseline {base:.4e}  ({100 * (b / base - 1):+.1f}%)  Cd~{beta_to_cd(b):.2f}")
    print("PINN RMSE:", {k: round(v, 2) for k, v in pinn_rmse(model, fl).items()})
