# Coast PINN: findings from the 2026-03-01 flight (updated 2026-11-15)

## Summary
- The PINN recovers the same drag parameter as the classical shooting fit: $\beta = 3.51\times10^{-4}$ m$^2$/kg ($C_d \approx 0.63$), within 0.05%, with KSBN temperature and humidity and an HRRR wind profile.
- The earlier mismatch (PINN $3.9\times10^{-4}$ vs baseline $1.0\times10^{-4}$) and the impossible 75 m/s wind were both caused by the **barometer, not the inertial data**. The GPS tracker settles this.
- The deceleration-check failure on 3-1 is explained by the same barometer errors.
- The CDR predicts $C_d$ 0.40–0.45 at zero angle of attack (burnout mass 16.87 kg, diameter 6.112 in).
- Re-predicted 3-1 apogee: 1287 m, against 1293 m (corrected baro), 1294 m (inertial) and 1256 m (GPS).

## What was wrong with the data
1. **The barometer reads high at speed (static-port error).** At burnout the baro altitude is about 525 m, while GPS and the Blue Raven inertial solution both give about 290 m. GPS vertical speed (172 m/s at burnout) and horizontal speed (31 m/s at apogee) match the inertial velocities. The error grows with airspeed squared, so both fits now model the barometer as
$$z_{baro} = z + c_{port}\,\frac{|\mathbf V_{air}|^2}{2g},\qquad c_{port}\approx 0.1\ \text{(learned)}$$
2. **The pressure-to-altitude conversion assumes a 15 C standard atmosphere.** KSBN read about 1 C at launch, and cold air makes standard-atmosphere altitude read about 4.5% high. Recomputing altitude from pressure with the actual temperature brings baro apogee to 1293 m, matching inertial (1293 m) and close to GPS (1256 m).
3. **The inertial crossrange velocity is not drifting.** The rocket tilted 21 degrees at burnout and coasted about 590 m horizontally, which the GPS confirms. The 75 m/s wind was the fit trading off a biased altitude curve against real horizontal deceleration.
4. **The pad temperature was wrong.** The avionics-bay thermometer read 16.7 C against KSBN's 1.3 C. Density is 5.5% higher with KSBN, and $\beta$ is 5% lower.

## Fit results (2026-03-01, KSBN T0 = 1.3 C, RH 31%)
| Fit | $\beta$ [m$^2$/kg] | $C_d$ | RMSE baro / $v_z$ / $v_h$ |
|---|---|---|---|
| Shooting, wind learned as a constant (12.6 m/s) | $3.32\times10^{-4}$ | 0.59 | 5.1 m / 3.2 / 1.1 m/s |
| **Shooting, HRRR wind profile** | $3.51\times10^{-4} \pm 0.02\times10^{-4}$ | **0.63** | 5.0 m / 3.3 / 1.2 m/s |
| **PINN, HRRR wind profile (3 seeds)** | $3.51\times10^{-4}$ (spread < 0.01%) | 0.62 | same |

$c_{port} = 0.11$ in every fit. The ± is the statistical error from the fit only; systematics (temperature source, model form) are larger.

## Weather sources (minimal set; add only when these disagree)
| Source | Role |
|---|---|
| KSBN South Bend ASOS, 1-minute, 23 km ESE | Pad temperature and humidity for density (elevation-corrected) |
| KMGC Michigan City AWOS, 20-minute, 22 km WSW | Cross-check on KSBN (flags a difference > 2 C); second wind for go/no-go |
| HRRR via Open-Meteo | Wind profile $\mathbf W(z)$ over the flight; the same API serves archive and forecast |
| Pad altimeter, pre-launch | Pressure reference |

KMGC is not blended into density. It sits on the lakeshore: on 3-1 it read 45% RH and 10-12 kt from the north, against KSBN's 31% and 5-6 kt from the east. Temperatures agreed to about 1 C. Go/no-go uses the worst wind of the two, so 3-1 comes out no-go on KMGC's 15 kt gusts.

## Wind: why it is an input, not a fitted parameter
- Learned as a free constant, the wind comes out at 12.6 m/s from 49 deg.
- HRRR, GFS and ECMWF all give about 4 m/s from about 50 deg over the coast altitudes.
- The direction matches, as does the parachute drift (toward about 245 deg); the speed is three times too high. The free wind is absorbing something the model leaves out, most likely lift while the rocket was tilted.
- Feeding in the HRRR profile gives $\beta = 3.51\times10^{-4}$ m$^2$/kg ($C_d \approx 0.63$). The PINN matches the shooting fit to within 0.05%.
- The altimeter's DR axis points about 286 deg (CR about 196 deg), found by matching the inertial displacement to the GPS track.

## Open issues
- **$C_d$ 0.59 vs 0.40–0.45.** The fitted $C_d$ absorbs angle-of-attack drag from the large tilt. The burnout mass also needs confirming with the rocket team.
- **2026-02-14** is a barometer-only EasyMini log whose burnout flag is at about 1 s (the motor burns 2.2 s). Without independent velocity, the barometer bias, $\beta$ and wind cannot be separated, so it is excluded from training.
- **The ensemble range** is optimizer spread only. A real uncertainty band needs leave-one-flight-out validation on the 2024-25 full-scale flights (Fullscale_2_23_2025 plus the two 4/12/25 flights).
- **Project scope:** Boeing's deliverable is the landing zone. Next stages are the wind profile $w(z)$ (goal 2), the GPS tracker as a 10 Hz loss term (goal 1), and the descent/drift model.

## How to run
Run it in VS Code or PyCharm with the repo's `.venv` as the interpreter. The README covers the one-time setup.
- Notebook: open `notebooks/PINN_Coast_Apogee.ipynb` on branch `pinn-coast-v1` and Run All (about 2 min on CPU).
- Script: `.venv/bin/python pinn/check_flights.py --train`, or the IDE's Run button on that file.
