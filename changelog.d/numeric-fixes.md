### Fixed

- NonLinLoc (`seis.locate.nonlinloc`) with station `delays` that change the order of an event's arrivals: the arrivals are now sorted by their times less the delays, as NLLoc does. They were sorted by the times as picked. The default `method`, `EDT_OT_WT`, weights each arrival by its pairs with the later ones, so hypocenters, origin times and uncertainties can change for such events ([#63](https://github.com/seisbrain/seis/issues/63)).
