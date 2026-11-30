# Environment Team: Project Gallery Update

## What the project is

The Rocketry Team wants to predict where a rocket lands from the weather on launch day. Our team supplies the weather half: clean, consistent weather inputs for every past launch (to train the landing model) and the same inputs live on launch day (to run it).

## What is built

- **Launch table** (`data/launches.csv`): 12 launches from November 2024 to March 2026 (7 subscale, 5 full-scale), each with launch time, pad position, GPS apogee, landing point, drift distance and bearing, and descent time. 11 of 12 have a recorded landing.
- **Weather for every launch** (`weather.py`, cached in `data/weather/`):
    - Surface: KSBN South Bend (23 km away) for temperature, humidity, pressure and wind: 1-minute data for 8 of 12 launches, hourly reports for the other 4. KMGC Michigan City as a cross-check (11 of 12 launches).
    - Aloft: HRRR model wind and temperature profile at the pad, from 10 m to about 3 km, interpolated to launch time.
- **Model-ready table** (`results/launch_weather.csv`): one row per launch with air density, surface wind and gust, wind at 300, 600, 900 and 1200 m, and the average wind from the ground to apogee.
- **Launch-day tools**: a live pull and a GO / NO-GO check (wind under 15 mph, no precipitation). Both run but need fixes before use: the live wind profile is taken at the laptop's internet location rather than the pad, and the rule is too strict (see below).
- **Source survey** (`WeatherDataSources.ipynb`): 10 weather sources tested side by side; 4 kept.

## Findings so far

The simplest drift estimate is

$$
d_{\text{pred}} = \bar{v}_{\text{wind}} \cdot t_{\text{descent}}
$$

where $\bar{v}_{\text{wind}}$ is the vector-mean wind from the ground to apogee and $t_{\text{descent}}$ is the time from apogee to landing.

- **Wind aloft is not the surface wind.** The wind at 1200 m is typically about twice the surface wind (median 1.9, range 0.6 to 4.7), and the direction turns with height. A surface reading alone is not enough.
- **Direction works about half the time.** On 6 of 11 flights the landing bearing is within $30^\circ$ of where the average wind points (median error $29^\circ$). The misses are large: 5 flights are off by $65^\circ$ to $125^\circ$.
- **Distance works for subscale, not for full-scale.** Correlation between $d_{\text{pred}}$ and measured drift is $r = 0.78$ for subscale (6 flights) but $r = 0.12$ for full-scale (5 flights). This uses the measured descent time, which is not known before launch, and is only suggestive at this sample size. Full-scale rockets land 1.3 to 5.5 times farther than wind and descent time alone predict.
- **Light-wind days are the worst.** Both 2025-04-12 full-scale flights had average winds of 2 to 3 m/s but landed 640 m and 1000 m away. Something other than wind during descent (most likely horizontal travel on the way up) dominates.
- **Median miss** of the simple estimate is about 360 m (mean 421 m). Tested leave-one-out, it is not statistically better than predicting the pad (519 m) or the average past landing (461 m).
- **The GO / NO-GO rule is stricter than practice.** It flags 8 of the 12 launches the team actually flew as NO-GO, mostly from short wind peaks at KSBN, some recorded after launch. Under a sustained-wind rule only 1 of 12 exceeded 15 mph. Whether the limit means sustained wind or gusts is a question for the Rocketry Team.

Sample size is 11 flights, so these are patterns to test, not conclusions.

## What comes next

1. Feed the weather table and wind profiles into a descent drift simulator (`PINN_Data.ipynb`, in progress; it covers 2 flights and has no weather wired in yet).
2. Measure drift from the apogee position rather than the pad, to separate ascent travel from parachute drift.
3. Tune the GO / NO-GO thresholds against the flights that were actually flown.
4. End product: on launch day, one call returns GO / NO-GO plus a predicted landing zone.

## Visuals

| File | Shows |
| --- | --- |
| `results/figures/wind_direction_arrows.png` | Landing points around the pad against where the average wind points |
| `results/figures/wind_vs_displacement.png` | Landing distance against surface wind, average wind, and wind times descent time |
| `results/figures/wind_by_altitude.png` | HRRR wind speed and direction by height for all 12 launches |
