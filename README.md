# BoeingWeatherDataClub

ND Data Club x Boeing, Environment Team: the weather side of the launch-day landing prediction tool.

## Files
| File | What it is |
|---|---|
| `WeatherDataSources.ipynb` | Tests every weather source we considered (AviationWeather, IEM 1/5-minute, Open-Meteo, RTMA-RU, HRRR, NEXRAD, weather balloons) |
| `Weather_Data.ipynb` | The weather deliverable: past-launch weather, live pull, clean inputs, go/no-go, plots |
| `weather.py` | The functions the notebook calls (other teams can import these) |
| `weather_plots.py` | The three plots |
| `build_launches.py` | Rebuilds `data/launches.csv` from the Rocketry Team's raw GPS logs |
| `data/launches.csv` | Every past launch: launch time (UTC), pad, apogee, landing point |

## Run
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
Open `Weather_Data.ipynb` with the `.venv` kernel and Run All. The first run downloads weather for every launch
(a few minutes) and saves it to `data/weather/`; later runs read it back. Outputs go to `results/`.

## Main functions (`weather.py`)
| Function | Returns |
|---|---|
| `past_launch_weather(launches)` | surface obs + HRRR profile for every launch |
| `live_launch_weather()` | the same for launch day: time from this computer's clock, place from its internet location |
| `weather_inputs(obs, profile, apogee_m)` | one clean row: temperature, pressure, humidity, density, wind (surface, by height, average) |
| `launch_go_no_go(obs)` | GO / NO-GO against the limits (wind < 15 mph, no precipitation) |
| `launch_day_report()` | all of the above for launch day in one call, no inputs |

The PINN work (apogee) is kept on the `pinn-coast-v1` branch.
