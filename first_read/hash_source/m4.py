# depths fixed at 0 m (true 8-14 km): the example's mechanism, all stations, all polarities right
import numpy as np, warnings, seis.source.hash as hash
from seis import examples, source
ex = examples.make_synthetic(n_events=20, n_stations=30, mechanism=(20, 50, 0), depth_range=(8000, 14000))
truth = ex.truth.set_index("event_id")
o = ex.catalog.origins; ids = o.event_id
o = o.assign(latitude=truth.latitude.loc[ids].values, longitude=truth.longitude.loc[ids].values, depth=truth.depth.loc[ids].values)
for name, depth in (("true depths", o.depth), ("depths fixed at 0", 0.0), ("depths in km", o.depth / 1000)):
    with warnings.catch_warnings(record=True) as c:
        warnings.simplefilter("always")
        cat = hash.focal_mechanisms(ex.catalog.replace(origins=o.assign(depth=depth)), ex.inventory, ex.model)
    fm = cat.focal_mechanisms.query("preferred")
    rot = source.kagan_angle(fm.strike_1, fm.dip_1, fm.rake_1, 20, 50, 0)
    print(name, fm.quality.value_counts().sort_index().to_dict(), "rotation from truth: median %.0f, max %.0f" % (np.median(rot), rot.max()), [w.category.__name__ for w in c])
    print("  ", fm.comments.iloc[0][0] if len(fm) else "")
