# Environment Team: Deliverable Definition

Written 2026-11-30 for the Boeing final presentation on 2026-12-10. Based on the team planning doc, the code on `main`, the ascent work on `pinn-coast-v1`, and an audit that ran the code and tested simple landing predictors on the 11 recorded landings.

## Where the project stands

- **Weather half:** real and reproducible from the cached files. It needs about a day of corrections.
- **Apogee half:** a reconstruction of one flight (2026-03-01). Drag was fitted on that flight and tested on no other, so it is not yet a predictor.
- **Landing half:** does not exist yet. There is no `predict_landing()` anywhere in the repo.

## What the data supports today

Leave-one-out landing error on 11 flights (11 flights on 9 days):

| Predictor | Mean error (m) | Subscale | Full-scale |
| --- | --- | --- | --- |
| The pad (no drift) | 519 | 373 | 694 |
| Mean of the other flights' landings | 461 | 427 | 501 |
| HRRR average wind $\times$ measured descent time | 421 | 294 | 574 |
| Launch-day honest: $56.7\ \text{s} \times$ average wind to the vehicle's median apogee | 412 | 230 | 631 |
| Regression on wind components (6 parameters) | 421 | 296 | 571 |

No wind model is statistically better than predicting the pad (smallest $p = 0.13$) or the mean past landing. Knowing the measured apogee and descent time does not help. Regression overfits: 302 m in-sample becomes 421 m leave-one-out.

The one pattern with physical support: landings sit north of where wind $\times$ time puts them on 10 of 11 flights (mean $+262$ m), and full-scale flights miss by more. The rocket travels sideways on the way up, and nothing models that yet. On 2026-03-01, starting the drift from the GPS apogee position instead of the pad cuts the error from 687 m to 94 m (one flight, in-sample).

## Bare minimum for December 10

About 30 hours across the team.

| # | Artefact | Done when | Status | Hours |
| --- | --- | --- | --- | --- |
| 1 | Past-launch weather tables with a column saying which KSBN feed each row used | Table regenerates offline; 8 rows say 1-minute, 4 say hourly | Works; fallback not recorded | 1 |
| 2 | Hand-off to Team 3: `features.csv` (launch-day-knowable only, with u/v wind components) and `targets.csv`, plus a data dictionary | No feature is derived from measured apogee, descent time or landing | Missing; current CSV mixes inputs and outcomes | 3 |
| 3 | Live pull fixed to the pad's coordinates, with a 90-minute look-back for temperature | Report shows pad lat/lon, KSBN as the source, and the age of the newest reading | Runs, but pulls the wind profile at the laptop's internet location | 2 |
| 4 | Go/no-go rule fixed: sustained KSBN wind before launch; gusts and KMGC advisory | 1 of 12 past launches is NO-GO (2025-11-16) | Flags 8 of 12 launches the team flew, partly from readings after launch | 3 |
| 5 | Three figures on `main` with one-sentence captions | Scatter caption says wind alone does not explain distance | Two on `main`, no captions | 2 |
| 6 | `predict_landing(weather_row, vehicle)` returning east/north, lat/lon, 90% radius and go/no-go | Leave-one-out script prints 412 m against 519 m and 461 m baselines | Missing | 4 |
| 7 | Landing CSV and a map: pad, predicted point, 90% circle, actual landings | 11 rows; mean error matches item 6 | Missing | 3 |
| 8 | Apogee section presented as a reconstruction of one flight, with position at apogee and no fake range | Scenario CSV has no row where low equals high | Runs on the branch; range is 0.019 ft wide | 5 |
| 9 | Ascent files copied onto `main` (not merged) | `python pinn/check_flights.py` runs on a fresh clone | Not done; a straight merge conflicts | 3 |
| 10 | README and the weather notebook committed with outputs | A teammate reproduces the CSVs and figures offline | README is empty | 1.5 |
| 11 | Descent notebook fixed and renamed "descent drift simulator" (optional) | Runs without the Team 1 workbook | Broken outside the author's laptop | 4 |

If time is short, drop 11 and 9 first. Protect 2, 4, 6 and 7: those are what Team 3 and Boeing will look at.

## Wording to correct before presenting

| Current claim | Evidence | Say instead |
| --- | --- | --- |
| KSBN 1-minute data for every launch | 8 of 12 | "1-minute data for 8 of 12 launches; hourly reports for the other 4" |
| Pressure from the pad altimeter | KSBN in all 12 rows | "KSBN pressure moved to pad elevation" |
| Automatic GO / NO-GO check | 8 of 12 flown launches flagged | "1 of 12 exceeded 15 mph sustained; sustained vs gust is an open question" |
| Apogee predicted 1287 m vs 1293 m measured | Fitted on the same flight | "In-sample reconstruction; no held-out test yet" |
| $C_d \approx 0.63 \pm 0.5\%$ | 0.35 to 0.63 depending on fit window | "Effective $C_d$ 0.63 on a flight tilted $21^\circ$; design value 0.40 to 0.45" |
| A $\pm$ range on each prediction | Low equals high in every row | Remove, or label "assumed input spreads, about $\pm 140$ ft" |
| The PINN predicts | Neural network and plain ODE fit agree to 0.05% | "The PINN confirms the classical fit; the working model is the ODE" |
| Descent PINN in progress | No neural network in `PINN_Data.ipynb`; 2 flights; no weather | "A descent drift simulator is in progress" |
| Uncertainty ellipse | 11 points cannot support it | "90% circle of about 1 km" |

The 90% circle covers 10 of 11 past landings by construction, so it is not independent validation.

## What to develop beyond the minimum

Ranked by value per hour.

1. **Chain ascent to descent (6 to 8 h, needs GPS tracks).** Landing = position at apogee + descent drift. This is the only lead with evidence behind it, and it is the actual landing-zone product. Needs Team 1's GPS tracks or the raw logs, and apogee velocity as well as position.
2. **Report error by vehicle (1 h).** Full-scale is the number that matters and it is the worse one (623 m vs 206 m for the one-coefficient model).
3. **Show the mean past landing as a second baseline circle (1 h).** Landings average 285 m east and 195 m north of the pad.
4. **Leave-one-day-out scoring (0.5 h).** Numbers do not change; pre-empts the question.
5. **Burnout-state table so apogee can be predicted for a new flight (6 to 10 h, needs Team 1 data).** Today every scenario replays the 2026-03-01 burnout.
6. **Monte Carlo range from real flight-to-flight scatter (3 h after item 5).**

Do not build: more PINN training or a landing PINN, a two-stage parachute model (tested: 411 m vs 395 m for a single gain), an uncertainty ellipse, regression models inside this team, a RocketPy model from scratch, or more weather sources.

## Questions only others can answer

| Question | Who | Blocks |
| --- | --- | --- |
| Does 15 mph mean sustained or gust, and measured where? | Rocketry team | Go/no-go rule |
| Do tracker logs start at liftoff? | Rocketry team | Launch time for 7 of 12 flights |
| Can the raw logs or Team 1 workbook be shared? | Team 1 | Stretch items 1, 5, 6; running the descent notebook |
| Are full-scale descent rates of 18 to 25 m/s real? When did drogue and main deploy? | Rocketry team, Team 1 | Any descent-time model |
| Motor, burnout mass, rail angle and direction per flight | Rocketry team | $C_d$, apogee prediction |
| Is there a pre-flight RocketPy or OpenRocket prediction per flight? | Rocketry team, Team 3 | RocketPy comparison |
| Exact `predict_landing()` inputs, outputs and units; circle or ellipse | Team 3 | Items 2, 6, 7 |
| How far ahead of launch must the prediction be issued? What accuracy is useful? | Boeing | Forecast vs live input; headline number |

## Not yet checked

- The weather notebooks through a real Jupyter kernel.
- `build_launches.py` (raw logs are not in the repo).
- How much an HRRR forecast issued hours ahead differs from the archived values used for training.
- The copy-onto-`main` recipe in item 9.
