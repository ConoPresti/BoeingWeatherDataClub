# BoeingWeatherDataClub

ND Data Club x Boeing, Environmental & Weather Analysis team. All code here runs locally in **VS Code** or
**PyCharm** (Python 3.10+).

## Setup (once)
From the repo root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\pip install -r requirements.txt`.

- **VS Code:** open the repo folder. `.vscode/settings.json` points the interpreter at `.venv`. Install the
  Python and Jupyter extensions, then pick `.venv` as the kernel when opening a notebook.
- **PyCharm:** open the repo folder and set the project interpreter to `.venv`
  (Settings > Project > Python Interpreter > Add > Existing). Notebooks use the project interpreter.

## Contents
| Path | What it is |
|---|---|
| `WeatherDataSources.ipynb` | Weather source pulls (AWC, IEM ASOS, Open-Meteo, RTMA-RU, HRRR, NEXRAD VWP, Wyoming soundings) |
| `pinn/coast_pinn.py` | Coast-phase PINN (burnout to apogee) and the classical shooting-fit baseline |
| `pinn/weather.py` | Launch-time weather: KSBN and KMGC surface observations (Iowa Environmental Mesonet), HRRR wind profile (Open-Meteo), go/no-go |
| `pinn/check_flights.py` | Data sanity checks and baseline fits; `--train` also trains the PINN |
| `notebooks/PINN_Coast_Apogee.ipynb` | End-to-end run: data check, beta fit, `predict_apogee()`, scenario CSV |
| `data/flights/` | Altimeter and GPS exports for the 2026 flights |
| `docs/pinn_findings.md` | Current findings |
| `results/` | CSV outputs written by the notebook |

## Run
- **Notebook:** open `notebooks/PINN_Coast_Apogee.ipynb` and Run All. It takes about 2 minutes on CPU and needs
  internet for the KSBN pull.
- **Script:** run `pinn/check_flights.py` with the IDE's Run button, or from a terminal:

```bash
.venv/bin/python pinn/check_flights.py --train
```
