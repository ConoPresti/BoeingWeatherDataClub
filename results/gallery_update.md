# Environment Team: Project Gallery Update

## What the project is

The Rocketry Team wants to predict where a rocket lands from the weather on launch day. Our team supplies the weather half: clean, consistent weather inputs for every past launch (to train the landing model) and the same inputs live on launch day (to run it).

## What is built

- **Launch table** (`data/launches.csv`): 12 launches from November 2024 to March 2026 (7 subscale, 5 full-scale), each with launch time, pad position, GPS apogee, landing point, drift distance and bearing, and descent time. 11 of 12 have a recorded landing.
- **Weather for every launch** (`weather.py`, cached in `data/weather/`):
    - Surface: KSBN South Bend (1-minute ASOS, 23 km away) for temperature, humidity, pressure and wind; KMGC Michigan City as a cross-check.
    - Aloft: HRRR model wind and temperature profile at the pad, from 10 m to about 3 km, interpolated to launch time.
- **Model-ready table** (`results/launch_weather.csv`): one row per launch with air density, surface wind and gust, wind at 300, 600, 900 and 1200 m, and the average wind from the ground to apogee.
- **Launch-day tools**: a no-input live pull (device clock and location) and an automatic GO / NO-GO check (wind under 15 mph including gusts, no precipitation).
- **Source survey** (`WeatherDataSources.ipynb`): 10 weather sources tested side by side; 4 kept.

## Findings so far

The simplest drift estimate is

$$
d_{\text{pred}} = \bar{v}_{\text{wind}} \cdot t_{\text{descent}}
$$

where $\bar{v}_{\text{wind}}$ is the vector-mean wind from the ground to apogee and $t_{\text{descent}}$ is the time from apogee to landing.

- **Wind aloft is not the surface wind.** On most launch days the wind at 1200 m is 2 to 3 times the surface wind, and the direction turns with height. A surface reading alone is not enough.
- **Direction works about half the time.** On 6 of 11 flights the landing bearing is within $30^\circ$ of where the average wind points (median error $29^\circ$). The misses are large: 5 flights are off by $65^\circ$ to $125^\circ$.
- **Distance works for subscale, not for full-scale.** Correlation between $d_{\text{pred}}$ and measured drift is $r = 0.78$ for subscale (6 flights) but $r = 0.12$ for full-scale (5 flights). Full-scale rockets land 1.3 to 5.5 times farther than wind and descent time alone predict.
- **Light-wind days are the worst.** Both 2025-04-12 full-scale flights had average winds of 2 to 3 m/s but landed 640 m and 1000 m away. Something other than wind during descent (most likely horizontal travel on the way up) dominates.
- **Median miss** of the simple estimate is about 360 m, so a physics-based model is justified.
- **The GO / NO-GO rule is stricter than practice.** It flags 8 of the 12 launches the team actually flew as NO-GO, almost always from gusts at KSBN. Either the gust threshold or the use of an airport 23 km away needs review with the Rocketry Team.

Sample size is 11 flights, so these are patterns to test, not conclusions.

## What comes next

1. Feed the weather table and wind profiles into the physics-informed landing model (`PINN_Data.ipynb`), which fits descent drag and horizontal coupling per vehicle instead of assuming the rocket moves exactly with the wind.
2. Measure drift from the apogee position rather than the pad, to separate ascent travel from parachute drift.
3. Tune the GO / NO-GO thresholds against the flights that were actually flown.
4. End product: on launch day, one call returns GO / NO-GO plus a predicted landing zone.

## Visuals

| File | Shows |
| --- | --- |
| `results/figures/wind_direction_arrows.png` | Landing points around the pad against where the average wind points |
| `results/figures/wind_vs_displacement.png` | Landing distance against surface wind, average wind, and wind times descent time |
| `results/figures/wind_by_altitude.png` | HRRR wind speed and direction by height for all 12 launches |
