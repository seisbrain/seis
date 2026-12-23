# First read: HASH and source-parameter guides

Everything was run on the installed worktree. Scripts and logs are in this folder. "Page" is `docs/user_guide/hash.qmd` or `source.qmd`. All data are synthetic.

## Behaviour

**1. The `pre_filt` that the page uses for Wood-Anderson records and peak motion (where it does no harm), followed by `spectra` with its defaults, gives stress drops 18 to 700 times too high.** The page itself does not take these records on to `spectra`, nor does it warn of it.
- "Real data" removes the response with `pre_filt=(0.15, 0.3, 16, 19)`. `spectra` then fits up to 30 Hz. The filter cuts signal and noise alike, so the weights stay high above 16 Hz.
- `m3.py`: counts made with ObsPy's example response, then the page's `remove_response` line, `spectra`, `fit_spectra`, `source_parameters`. The true fc is 8, 5 and 3 Hz.

| `pre_filt` | Mw (true 2.5, 3.0, 3.5) | fc (Hz) | Stress drop (MPa) |
|---|---|---|---|
| (0.15, 0.3, 16, 19) | 2.62, 3.09, 3.53 | 18.0 ± 0.4, 18.5 ± 0.1, 26.0 ± 2.6 | 13, 74, 894 |
| (0.15, 0.3, 40, 45) | 2.50, 3.00, 3.50 | 7.9, 5.0, 3.0 | 0.7, 1.0, 1.3 |

- `m1.py`: `freqmax=16` repairs it. In `m1.py` half the fits get status 4 (a `FitFailedWarning`), and the other half pass as status 0.
- Not documented on the page, in the `spectra` docstring or in About.
- Remedy: say it on the page and set `freqmax=16` there. In code, warn when the signal and noise spectra both collapse near the top of the band, or carry `pre_filt` in the patch attrs and cap `freqmax` with it.

**2. HASH gives grades A and B to wrong mechanisms when depths are fixed at the surface or given in km.**
- `m4.py`: 20 events of 20/50/0, 30 stations, all polarities right, true depths 8 to 14 km. No warning in any case.
```
true depths       {'A': 20}          rotation: median 9, max 20
depths fixed at 0 {'A': 9, 'B': 11}  rotation: median 57, max 74
depths in km      {'A': 9, 'B': 11}  rotation: median 57, max 74
```
- Random mechanisms (`h2.py`, 40 events), depth fixed at 0: 26 of 31 A/B mechanisms are more than 30° off.
- Shallow events (0.1 to 2 km) fixed at 8 km: 18 of 18 A/B are more than 30° off.
- The original does the same, run on the same data: 20 of 24 A/B at depth 0, and 7 of 7 for the shallow events. This is HASH's behaviour, not a porting fault.
- The page says only that a relocation can move mechanisms "tens of degrees". It does not say that the grade stays A.
- A held depth gets the default `depth_uncertainty` of 1000 m. With `depth_uncertainty` of 5000 m on the origins, the same events give no A and 5 B, and coverage rises from 29 % to 57 %.
- Hypoinverse already writes `depth_type="operator assigned"` for held depths.
- Remedy: warn for that type, for sources at or above the model's top (clamped silently, stated only in the docstring), and when all depths are below about 100 m.

**3. One station gives an uncertainty of exactly 0, written into the QuakeML.**
- `m2.py`, no warning about it:
```
Mw 2.997 mag_uncertainty 0.0 station_count 1    ML 3.412  0.0  1
fc_lower 0.0 (the station fit itself says 0.044)
```
- The interval is the weighted spread of the stations, not the error of the mean. The docstring and About give the formula; the page does not.
- Remedy: NaN for one station (or the fit's own interval), and a `QualityWarning` below 3 stations.

**4. Noise halves the stress drop and the interval does not show it.**
- `m5.py`: 20 events, Mw 3, fc 8 Hz, 8 stations, white noise.

| Noise / peak velocity | `snr` column | fc (Hz) | Stress drop / truth | Truth within 2 intervals |
|---|---|---|---|---|
| 0.003 | 26 | 7.92 ± 0.08 | 0.97 | 19/20 |
| 0.01 | 8 | 7.64 ± 0.19 | 0.87 | 13/20 |
| 0.03 | 3 | 6.42 ± 0.4 | 0.52 | 1/20 |
| 0.1 | 1 | 5.16 ± 0.5 | 0.27 | 0/20 |

- In the last row 149 of 155 usable fits sit at the t\* bound with status 0, still averaged and without a warning.
- I assume the cause is that the energy integral subtracts the noise but the fit does not. I did not test this.
- Remedy: exclude or warn about t\* at a bound, and warn when `snr` is below about 10.

**5. Wrong S/P ratios give more grade A, not less.**
- `e3.py`: 20 events, 16 stations.

| Ratios given | Grade A | A more than 30° off | Median `sp_misfit` |
|---|---|---|---|
| right | 10 | 0 | 0.23 |
| P/S instead of S/P | 13 | 10 | 1.68 |
| log10 instead of linear | 14 | 9 | 0.80 |
| random | 7 | 5 | 0.52 |

- The log10 case warns only about the 13 negative ratios. The inverted case gives no warning about the ratios.
- About says the S/P grade leaves out the misfit, as hash_driver3 does.
- Remedy: a `PoorFitWarning` when `sp_misfit` exceeds about 1.5 times `sp_noise`.
- Also, picks without an `onset` count as emergent, so with S/P ratios every polarity is dropped. All 20 events became D without a word about it.

**6. Local magnitudes of pure noise.**
- `m2.py`: records with only noise give ML 0.45 ± 0.13 from 7 stations, no warning.
- `e2.py`: noise at 3 of 8 stations turns ML 3.46 into 1.59 ± 2.40. Noise-only spectra give Mw 1.2 ± 0.2, with only energy and one fit-failed warning.
- The docstring describes no signal-to-noise test.
- Remedy: compare with a window before P, and leave out channels below a ratio of 3.

**7. Units and empty results.**
- Model in km/s: Mw −3.00 ± 0.002, no warning (`m2.py`). HASH with that model blames "too few observations".
- P picks only: `spectra` returns 0 spectra and `source_parameters` 0 rows, with no warning at all (`m2.py`).
- HASH messages that name the wrong cause (`e1.py`):
  - Longitude sign wrong, or `max_station_distance=120`: "too few observations". It should say "20 polarities, 0 within 120 m".
  - Latitude and longitude swapped in the stations: "invalid observation, source depth or depth uncertainty".
- Records in nm/s give Mw +6.0. Acceleration taken as velocity gives Mw +0.79 and stress drop ×126. The page says that data without stated units are taken as they are.

**8. Short clipped pulses are missed.**
- `c1.py`: 40 records clipped at 30 % of the peak: 0 of 80 horizontal channels found, ML 0.31 too low, stress drop ×0.35.
- My records are single pulses, so few samples are flat. A real coda touches the limit more often.
- The page states the 10-sample rule, but not that small, high-frequency events pass it.

**Works well:** QuakeML, CSV and model files read back with the same grades; numeric event ids; duplicate ids refused clearly; `U/D`, `up/down` and `±1` polarities refused with the allowed values; default gap limits, with the gaps in the message; missing stations.

## Trust

**HASH** (`h1.py`, `h2.py`): 40 random mechanisms per row, gap limits off, stations within 60 km. "In 1σ" and "in 2σ": share of the fault-normal and slip-vector errors within 1 and 2 times the stated plane uncertainties.

| Case | A / B / C / D | Median rotation | A/B more than 30° off | In 1σ | In 2σ |
|---|---|---|---|---|---|
| 30 stations | 10/19/6/5 | 19° | 3 | 0.86 | 1.00 |
| 16 stations | 0/10/10/20 | 30° | 2 | 0.80 | 0.99 |
| 8 stations | 0/0/0/40 | 45° | – | 0.80 | 1.00 |
| 16 stations in 180° | 0/4/4/32 | 42° | 1 | 0.72 | 0.99 |
| 16 stations in 90° | 0/0/2/38 | 49° | – | 0.64 | 0.99 |
| 30 stations, 10 % wrong | 9/17/7/7 | 21° | 5 | 0.79 | 1.00 |
| 30 stations, 20 % wrong | 2/11/13/14 | 34° | 6 | 0.65 | 0.99 |
| 30 stations, 50 % (random) | 0/0/12/28 | 86° | – | 0.30 | 0.69 |
| network of 20, 1 reversed | 2/11/11/16 | 29° | 3 | 0.72 | 0.99 |
| network of 20, 3 reversed | 4/5/8/23 | 46° | 6 | 0.61 | 0.95 |
| all polarities reversed | 10/18/7/5 | 86° | 28 of 28 | 0.00 | 0.08 |
| model without the 4 km layer | 9/18/9/4 | 22° | 5 | 0.84 | 0.99 |
| depth +5 km | 11/21/8/0 | 20° | 6 | 0.89 | 0.99 |
| depth −4 km | 5/16/9/10 | 35° | 9 | 0.61 | 0.96 |
| depth fixed at 0 | 7/24/5/4 | 58° | 26 of 31 | 0.29 | 0.76 |

- Stated uncertainties are cautious for good data.
- Scaling the whole model by ±10 % changes nothing, as expected: ray paths depend only on velocity ratios.
- Only depth and a network-wide sign error mislead the grades badly.

**Source parameters** (`s1.py`, `s2.py`): 24 events, 8 stations, truth inside the event interval.

| Case | Mw bias | Mw in 1 / 2 | fc ratio | Stress-drop ratio | Stress drop in 1 / 2 |
|---|---|---|---|---|---|
| noise 0.01 | 0.00 | 0.71 / 0.92 | 0.96 | 0.87 | 0.21 / 0.58 |
| amplitude scatter 0.2 (log10), 8 stations | −0.03 | 0.71 / 0.88 | 0.96 | 0.83 | 0.71 / 1.00 |
| same, 3 stations | +0.03 | 0.50 / 0.75 | 0.95 | 0.98 | 0.50 / 0.71 |
| same, 2 stations | 0.00 | 0.21 / 0.50 | 0.96 | 0.87 | 0.25 / 0.54 |
| same, 1 station | −0.02 | 0 / 0 | 0.95 | 0.77 | 0 / 0 |
| velocities ×0.9 | −0.09 | 0 / 0 | 1.00 | 0.98 | 0.29 / 0.46 |
| depth fixed at 0, 3 km/s top layer | −0.60 | 0 / 0 | 0.96 | 0.84 | 0.42 / 0.83 |
| fc 20 Hz, band to 30 Hz | 0.00 | 0.58 / 0.79 | 0.94 | 0.74 | 0.54 / 0.79 |
| fc 40 Hz, band to 30 Hz | 0.00 | 0.58 / 0.79 | 0.99 | 0.44 | 0.63 / 0.92 |
| fc 0.3 Hz, 5 s window | −0.45 | 0 / 0 | 2.31 | 2.56 | 0 / 0 |
| t\* fixed at 0.005 (true 0.02) | +0.01 | 0 / 0 | 0.62 | 0.26 | 0 / 0 |
| t\* fixed at 0.04 (true 0.02) | −0.02 | 0 / 0 | 2.14 | 9.2 | 0 / 0 |

- The fc 0.3 Hz case is a trap: Mw 4.5 to 5.5 with the default 5 s window comes out 0.45 low, all fits have status 0, and there is no warning. With fc = 40 Hz, 90 of 192 fits remain usable.
- Stress-drop ratios with a wrong depth or model use the β at the catalog depth in the true model.

## Pages

**`hash.qmd`**
- **Read the results:** grades A to D are used and never defined. Bring About's table here, plus: "A: about 9 in 10 within 30° when depths and signs are right. The grade knows nothing of a wrong depth, a network-wide reversed polarity or bad S/P ratios."
- **Choose the main options:** `depth_uncertainty` is missing. Proposed: "Depths fixed or poorly known: set `depth_uncertainty` to their real error (5000.0 m), otherwise 1 km is assumed and a wrong mechanism can be graded A. An origin's own depth uncertainty takes precedence."
- **Start:** state the pick columns: `polarity` is `positive`/`negative`, `onset` is `impulsive`/`emergent`, missing counts as emergent. Link the table in the tutorial and `pick.polarity`. Neither is linked now.
- **Add S/P ratios:** add "Without `onset`, no polarity is used" and "check `sp_misfit`: above about 0.4, suspect the ratios".
- **Get the statistics as numbers:** the comment says "text: pyarrow strings", as does `basics.qmd` under Arrays. `quality` and `event_id` are numpy arrays, so `.to_pylist()` raises `AttributeError`.
- **Check what the polarities constrain:** says "Two cases"; add fixed depths and reversed networks as cases without a warning.

**`source.qmd`**
- **Real data** and **Measure Mw**: "Keep `freqmax` at or below the third corner of `pre_filt` (here 16), and `freqmin` at or above the second. Otherwise the filter is fitted as source and attenuation." The section stops at peak motion; carry it on to `spectra`.
- **Average the stations:** "The interval is the spread between stations, not the error of the mean. One station gives 0. Errors common to all stations (velocity, density, depth) are not in it: velocities 10 % off shift Mw by 0.09."
- **Check the fits:** give numbers: `snr` above about 10, and `window_length` of several times 1/fc for large events. For a fixed t\*: "wrong by a factor of 2 to 4 changes the stress drop 4 to 9 times."
- **Which function:** say that S picks are needed, or `phase="P"`.
- **Local magnitude:** say that no signal-to-noise test is made.

## What I did not run

- SourceSpec is not installed, so I cannot say whether findings 3 and 4 are its behaviour. About says the averages and weights follow it.
- HASH v1.2 was not run with S/P ratios, few stations or reversed stations. It was run for good data, depth fixed at 0, depth in km, shallow events and random polarities.
- No real records, borehole sensors, 3D rays, `boatwright` spreading, or comparison of ML curves. ML uncertainties have no coverage figure.
- I did not open the case study embedded in the page.
