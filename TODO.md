Environment Team: work to finish by Dec 10 (Boeing final presentation)

Finished product: predict_landing() for Team 3 (landing point, 90% circle, go/no-go),
a CSV of past predictions vs actual landings, a map, and the weather tables behind them.

Must do
1. predict_landing(): wind-average model. Draft tested, 412 m leave-one-out vs 519 m for "lands on the pad". Not added yet.
2. Split results/launch_weather.csv into features (known before launch) and targets. descent_s and measured apogee are outcomes, not inputs.
3. Go/no-go: use sustained KSBN wind before launch. Current rule flags 8 of 12 launches we flew.
4. Live pull: use the pad's coordinates, not the laptop's internet location.
5. Landing CSV and map (pad, prediction, circle, actual landings).
6. Apogee slide: present 2026-03-01 as a fit to one flight. Remove the low/high columns (they are equal).
7. README: how to run. Commit the three figures with one-line captions.

Michael's notebook (PINN_Data.ipynb)
8. Read the workbook from the repo, not /Users/michaelshohat/...
9. Fix simulate(): Flight -> FlightData, delete "h = y", remove -G from the north equation.
10. Fix lat_long_to_meters (remove np.radians) and the field names in leave_one_flight_out.
11. Feed it results/launch_wind_profiles.csv and data/launches.csv. Rename it: there is no neural network in it.

If time
12. Start the drift from the rocket's position at apogee, not the pad. Needs the GPS tracks.
13. Report error for subscale and full-scale separately.

Ask
- Rocketry team: is the 15 mph limit sustained wind or gusts? Do tracker logs start at liftoff?
- Team 1: commit the workbook (Team1_Variable_DictionaryAutomated.xlsx) or share it in Drive.
- Team 3: exact inputs and outputs of predict_landing(); is a circle fine instead of an ellipse?

Not doing: more PINN training, two-stage parachute model, uncertainty ellipse, our own regression models.
