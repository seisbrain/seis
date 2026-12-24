# Notes: seis-velocity

There is no original: the crate is written from papers (Crosson, 1976; Pavlis and Booker, 1980; Tarantola and Valette, 1982; Hildreth, 1957), listed in `src/lib.rs`. The rays are `seis_core::ray::layered`'s.

VELEST (Kissling and others, 1994) solves the same problem and is an oracle of `tests/oracle_tests/test_velocity.py`. It states no licence, so its source was not opened, and neither were the copies and translations of it that others published, nor the README and examples of its archive. Its user's guide (ETH Zurich, 1995) and its results on made-up picks were read. `scripts/build_reference.sh` downloads and builds it: `cmake/velest/clock.c` stands in for four calls of its first computer that gfortran lacks, and variables are kept and start at 0, as its compilers had them.

## Where it differs from VELEST on purpose

1. **Uncertainties, not dampings.** The start model and the delays count as data with uncertainties, so what is sought doesn't depend on a damping or on the number of steps. Test: `test_the_optimum_is_that_of_scipy`.
2. **Each event is located to the end** for each trial model, from more than one depth, and its unknowns are projected out. An event stuck between two layers doesn't hold the others back. Test: `exact_times_give_the_model_back`.
3. **The P delays average 0.** VELEST holds that of one station at 0. Both leave the S delays free. Tests: `test_the_truth_comes_back`, `test_what_all_s_picks_share_is_in_the_delays`.
4. **What layers can't explain is an uncertainty of the times**, one for P and one for S, found from the residuals. Test: `uncertainties_hold_the_truth`.
5. **A pick more than 3 times its uncertainty off** counts with a third of its residual as uncertainty. Test: `test_wrong_picks`.
6. **More start models** are part of the call, slower and faster than the one given in all layers together, every second one also with a slower top and a faster bottom. Tests: `test_a_start_model_that_is_too_fast`, `test_a_start_model_of_one_velocity`. Start models with tops drawn at random give the uncertainties the part of tops that are wrong. Tests: `test_the_seed_draws_the_tops`, `test_the_uncertainties_hold_wrong_tops`.

Not included: shots, reflections, the location of single events in a fixed model (`seis.locate.hypoinverse` and `seis.locate.nonlinloc` do that), and changes of the layers' depths.

## Numbers

- Work is in km and km/s, results in m and m/s.
- The catalog's hypocentre counts with an uncertainty of 1000 km, so that an event whose picks leave a direction open has a location at all.
- The objective has edges where the first arrival changes from one ray to another. The search therefore also ends when five steps together lower it by less than 1e-3 (`STALLED`), and has converged then if a full step moves nothing by more than its uncertainty (`NEAR`).
- The order of events, picks and stations changes the last digits of sums, so the Python function sorts them first.
