# Coast PINN: findings from the 2026-03-01 flight (2026-11-15)

## Summary
- The PINN now recovers the same drag parameter as the classical shooting fit: $\beta = 3.33\times10^{-4}$ m$^2$/kg with KSBN weather. Three seeds land within 0.1% of the baseline, and the wind, barometer-bias coefficient and residuals also match.
- The earlier mismatch (PINN $3.9\times10^{-4}$ vs baseline $1.0\times10^{-4}$) and the impossible 75 m/s wind were both caused by the **barometer, not the inertial data**. The GPS tracker settles this.
- The deceleration-check failure on 3-1 is explained by the same barometer errors.
- With burnout mass 16.87 kg and diameter 6.112 in (2026 CDR flysheet), $C_d \approx 0.59$. The CDR predicts 0.40–0.45 at zero angle of attack.

## What was wrong with the data
1. **The barometer reads high at speed (static-port error).** At burnout the baro altitude is about 525 m, while GPS and the Blue Raven inertial solution both give about 290 m. GPS vertical speed (172 m/s at burnout) and horizontal speed (31 m/s at apogee) match the inertial velocities. The error grows with airspeed squared, so both fits now model the barometer as
$$z_{baro} = z + c_{port}\,\frac{|\mathbf V_{air}|^2}{2g},\qquad c_{port}\approx 0.1\ \text{(learned)}$$
2. **The pressure-to-altitude conversion assumes a 15 C standard atmosphere.** KSBN read about 1 C at launch, and cold air makes standard-atmosphere altitude read about 4.5% high. Recomputing altitude from pressure with the actual temperature brings baro apogee to 1293 m, matching inertial (1293 m) and close to GPS (1256 m).
3. **The inertial crossrange velocity is not drifting.** The rocket tilted 21 degrees at burnout and coasted about 590 m horizontally, which the GPS confirms. The 75 m/s wind was the fit trading off a biased altitude curve against real horizontal deceleration.
4. **The pad temperature was wrong.** The avionics-bay thermometer read 16.7 C against KSBN's 1.3 C. Density is 5.5% higher with KSBN, and $\beta$ is 5% lower.

## Fit results (2026-03-01, KSBN T0 = 1.3 C, RH 31%)
| Quantity | Shooting baseline | PINN (3 seeds) |
|---|---|---|
| $\beta$ [m$^2$/kg] | $3.32\times10^{-4}$ | $3.33\times10^{-4}$ (spread < 0.2%) |
| Wind (DR, CR) [m/s] | (6.9, 10.6) | (6.8–7.0, 10.2–10.4) |
| $c_{port}$ | 0.11 | 0.11 |
| RMSE baro / $v_z$ / $v_h$ | about 5 m / 3.1 m/s / 1.1 m/s | same |

## Open issues
- **$C_d$ 0.59 vs 0.40–0.45.** The fitted $C_d$ absorbs angle-of-attack drag from the large tilt. The burnout mass also needs confirming with the rocket team.
- **Wind** is a single layer average over 500–1350 m AGL in the altimeter's DR/CR frame. Check it against HRRR or sounding winds aloft (KSBN surface wind was 2–3 m/s).
- **2026-02-14** is a barometer-only EasyMini log whose burnout flag is at about 1 s (the motor burns 2.2 s). Without independent velocity, the barometer bias, $\beta$ and wind cannot be separated, so it is excluded from training.
- **The ensemble range** is optimizer spread only. A real uncertainty band needs leave-one-flight-out validation on the 2024-25 full-scale flights (Fullscale_2_23_2025 plus the two 4/12/25 flights).
- **Project scope:** Boeing's deliverable is the landing zone. Next stages are the wind profile $w(z)$ (goal 2), the GPS tracker as a 10 Hz loss term (goal 1), and the descent/drift model.

## How to run
Run it in VS Code or PyCharm with the repo's `.venv` as the interpreter. The README covers the one-time setup.
- Notebook: open `notebooks/PINN_Coast_Apogee.ipynb` on branch `pinn-coast-v1` and Run All (about 2 min on CPU).
- Script: `.venv/bin/python pinn/check_flights.py --train`, or the IDE's Run button on that file.
