//! Synthetic datasets: recovery of known locations, and differential tests
//! against the original program on configurations the EXAMPLE does not
//! exercise (other norms, file formats, station datum, P-only, data cuts,
//! merge cuts, near-surface events, bootstrap).

mod common;

use aseis_growclust::io::*;
use aseis_growclust::{Config, DEGKM, Datum, Norm, SampleType, TdifFormat, relocate};
use common::*;

/// Per-cluster centroid-relative coordinates (km): (x, y, z).
fn relative(lat: &[f64], lon: &[f64], dep: &[f64], members: &[usize]) -> Vec<[f64; 3]> {
    let n = members.len() as f64;
    let mlat = members.iter().map(|&k| lat[k]).sum::<f64>() / n;
    let mlon = members.iter().map(|&k| lon[k]).sum::<f64>() / n;
    let mdep = members.iter().map(|&k| dep[k]).sum::<f64>() / n;
    let c = mlat.to_radians().cos();
    members
        .iter()
        .map(|&k| {
            [
                (lon[k] - mlon) * c * DEGKM,
                (lat[k] - mlat) * DEGKM,
                dep[k] - mdep,
            ]
        })
        .collect()
}

fn rms_error(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let s: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>())
        .sum();
    (s / a.len() as f64).sqrt()
}

#[test]
fn recovers_true_relative_locations() {
    let syn = synthetic(&SynthSpec {
        noise: 0.002,
        ..SynthSpec::default()
    });
    let st = syn.stations.clone();
    let d = syn.dts();
    let mut cfg = Config {
        tt_dep1: 20.0,
        tt_del1: 100.0,
        tt_ddel: 1.0,
        ..Default::default()
    };
    for norm in [Norm::L1, Norm::L2, Norm::RobustL2] {
        cfg.norm = norm;
        let out = relocate(
            &syn.events.view(),
            &st.view(),
            &d.view(),
            &syn.model.view(),
            &cfg,
        )
        .unwrap();
        let e = &out.events;
        for c in 0..2 {
            let members: Vec<usize> = (c * 15..(c + 1) * 15).collect();
            assert!(
                members
                    .iter()
                    .all(|&k| e.cluster[k] == e.cluster[members[0]]),
                "{norm:?}: cluster {c} split"
            );
            assert_eq!(e.cluster_size[members[0]], 15);
            let truth = relative(&syn.true_lat, &syn.true_lon, &syn.true_dep, &members);
            let cat = relative(
                &syn.events.lat,
                &syn.events.lon,
                &syn.events.depth,
                &members,
            );
            let got = relative(&e.lat, &e.lon, &e.depth, &members);
            let (before, after) = (rms_error(&cat, &truth), rms_error(&got, &truth));
            // The catalog errors are 0.4 km (uniform half-width, 0.4 km rms
            // in 3-D); with 2 ms noise on 12 stations the relative positions
            // are recovered to tens of meters.
            assert!(
                after < 0.08 && after < before / 4.0,
                "{norm:?} cluster {c}: {before} -> {after}"
            );
            // Origin times are relative too: true time errors are recovered
            // up to a constant per cluster.
            let off: Vec<f64> = members
                .iter()
                .map(|&k| e.time_offset[k] - syn.true_t0[k])
                .collect();
            let m = off.iter().sum::<f64>() / off.len() as f64;
            assert!(
                off.iter().all(|o| (o - m).abs() < 0.01),
                "{norm:?}: {off:?}"
            );
        }
        assert!(out.summary.rms_p < 0.005 && out.summary.rms_s < 0.005);
    }
}

/// A merge cut and a change of the config that relaxes it.
type Cut = (&'static str, fn(&mut Config));

/// One synthetic configuration for the differential tests.
struct Case {
    name: &'static str,
    spec: SynthSpec,
    edit: fn(&mut ControlFile),
    /// Pass the config's namelist to the original as a second argument.
    namelist: bool,
    /// Merge cuts this case reaches: relaxing each must change the merges.
    cuts: &'static [Cut],
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "defaults",
            spec: SynthSpec::default(),
            edit: |_| {},
            namelist: false,
            cuts: &[],
        },
        Case {
            name: "l2-datum-formats",
            spec: SynthSpec {
                seed: 2,
                n_clusters: 3,
                per_cluster: 10,
                ..SynthSpec::default()
            },
            edit: |c| {
                c.evlist_fmt = 2;
                c.stlist_fmt = 2;
                c.config.datum = Datum::MeanStationElevation;
                c.config.norm = Norm::L2;
                c.config.nit = 10;
                c.config.boxwid = 2.0;
            },
            namelist: true,
            cuts: &[],
        },
        Case {
            name: "robust-ponly-data-cuts",
            spec: SynthSpec {
                seed: 3,
                noise: 0.01,
                ..SynthSpec::default()
            },
            edit: |c| {
                c.evlist_fmt = 3;
                c.config.tdif_fmt = TdifFormat::T2MinusT1;
                c.config.norm = Norm::RobustL2;
                c.config.p_only = true;
                c.config.rmincut = 0.55;
                c.config.rmin = 0.7;
                c.config.ngoodmin = 8;
                c.config.rpsavgmin = 0.6;
                c.config.delmax = 50.0;
                c.config.rmsmax = 0.03;
                c.config.rmedmax = 0.02;
                c.config.vpvs_factor = 1.75;
                c.config.rayparam_min = 0.05;
            },
            namelist: true,
            cuts: &[],
        },
        Case {
            name: "rms-cuts",
            spec: SynthSpec {
                seed: 3,
                noise: 0.01,
                ..SynthSpec::default()
            },
            edit: |c| {
                c.config.rmsmax = 0.01;
                c.config.rmedmax = 0.004;
            },
            namelist: true,
            cuts: &[
                ("rmsmax", |c| c.rmsmax = 1.0),
                ("rmedmax", |c| c.rmedmax = 1.0),
            ],
        },
        Case {
            name: "near-surface-shift-distance-cuts",
            spec: SynthSpec {
                seed: 4,
                depth: 1.0,
                spread: 0.6,
                cat_err: 0.6,
                separation: 3.0,
                ..SynthSpec::default()
            },
            edit: |c| {
                c.config.hshiftmax = HSHIFTMAX;
                c.config.vshiftmax = VSHIFTMAX;
                c.config.nclustshiftmin = 3;
                c.config.distmax = 1.5;
                c.config.distmax2 = DISTMAX2;
                c.config.nbranch_min = 2;
                c.stlist_fmt = 2;
                c.config.datum = Datum::MeanStationElevation;
            },
            namelist: true,
            cuts: &[
                ("hshiftmax", |c| c.hshiftmax = 100.0),
                ("vshiftmax", |c| c.vshiftmax = 100.0),
                ("distmax2", |c| c.distmax2 = 100.0),
                ("distmax", |c| c.distmax = 100.0),
            ],
        },
    ]
}

const HSHIFTMAX: f64 = 0.1;
const VSHIFTMAX: f64 = 0.15;
const DISTMAX2: f64 = 1.0;

fn setup(case: &Case) -> (tempfile::TempDir, Option<&'static str>) {
    let syn = synthetic(&case.spec);
    let d = tempfile::tempdir().unwrap();
    let c = write_dataset(d.path(), &syn, case.edit);
    let nml = case.namelist.then(|| {
        std::fs::write(d.path().join("params.nml"), format_namelist(&c.config)).unwrap();
        "params.nml"
    });
    (d, nml)
}

/// Every merge cut a case is meant to exercise rejects at least one merge:
/// relaxing it changes the merger history. (Removing the cut from the code
/// makes the relaxed and the strict run identical, failing this test.)
#[test]
fn every_cut_is_reached() {
    for case in cases() {
        let (d, nml) = setup(&case);
        let inp = read_control_inputs(
            &d.path().join("gc.inp"),
            nml.map(|n| d.path().join(n)).as_deref(),
            d.path(),
        )
        .unwrap();
        let run = |cfg: &Config| {
            relocate(
                &inp.events.view(),
                &inp.stations.view(),
                &inp.dts.view(),
                &inp.model.view(),
                cfg,
            )
            .unwrap()
        };
        let base = run(&inp.control.config);
        for (cut, relax) in case.cuts {
            let mut cfg = inp.control.config.clone();
            relax(&mut cfg);
            let other = run(&cfg);
            eprintln!(
                "{} {cut}: {} merges, {} when relaxed",
                case.name,
                base.merges.len(),
                other.merges.len()
            );
            assert_ne!(other.merges, base.merges, "{} {cut}", case.name);
        }
    }
}

/// Against the double-precision build of the original the rewrite is
/// expected to agree to the printed digit (the only differences left are
/// the order of floating-point operations, ~1e-15 relative).
#[test]
fn synthetic_cases_match_double_precision_original() {
    let Some(bin) = oracle_f64() else { return };
    for case in cases() {
        let (d, nml) = setup(&case);
        run_fortran(&bin, d.path(), "gc.inp", nml);
        let r = rust_run(d.path(), "gc.inp", nml);
        eprintln!(
            "{}: {} of {} relocated, {} merges",
            case.name,
            r.out.summary.n_relocated,
            r.out.summary.n_events,
            r.out.merges.len()
        );
        assert!(
            r.out.summary.n_relocated > 0,
            "{}: nothing relocated",
            case.name
        );
        assert_matches_f64_run(d.path(), &r, case.name, false);
    }
}

/// The bootstrap against the double-precision original, with a station
/// datum and both resampling schemes: everything but the random draws is
/// compared (see `common::check_bootstrap`).
#[test]
fn bootstrap_matches_double_precision_original() {
    let Some(bin) = oracle_f64() else { return };
    for samp in [SampleType::PerPair, SampleType::Global] {
        let syn = synthetic(&SynthSpec {
            seed: 8,
            noise: 0.01,
            ..SynthSpec::default()
        });
        let d = tempfile::tempdir().unwrap();
        let ctl = write_dataset(d.path(), &syn, |c| {
            c.config.nboot = 12;
            c.config.samp_type = samp;
            c.stlist_fmt = 2;
            c.config.datum = Datum::MeanStationElevation;
        });
        std::fs::write(d.path().join("params.nml"), format_namelist(&ctl.config)).unwrap();
        run_fortran(&bin, d.path(), "gc.inp", Some("params.nml"));
        let r = rust_run(d.path(), "gc.inp", Some("params.nml"));
        assert!(r.out.datum_km > 0.3, "{}", r.out.datum_km);
        assert_matches_f64_run(d.path(), &r, &format!("bootstrap {samp:?}"), true);
    }
}

/// Against the single-precision original (the reference build) the same
/// cases agree to rounding. Near-ties in the grid search are rare on these
/// small, well-conditioned clusters, so the bounds (no relocation
/// mismatch, >= 90 % equal cluster sizes, p90 <= 10 m / 20 m and 3 ms)
/// are much tighter than on the EXAMPLE.
#[test]
fn synthetic_cases_match_single_precision_original() {
    let Some(bin) = oracle() else { return };
    for case in cases() {
        // separate directories: both programs write the same file names
        let (d, nml) = setup(&case);
        let run = run_control_file(
            &d.path().join("gc.inp"),
            nml.map(|n| d.path().join(n)).as_deref(),
            d.path(),
        )
        .unwrap();
        let out_cat = &run.inputs.control.out_cat;
        let rust = parse_catalog(&text(&d.path().join(out_cat)), "rust").unwrap();
        let (d2, _) = setup(&case);
        run_fortran(&bin, d2.path(), "gc.inp", nml);
        let fort = parse_catalog(&text(&d2.path().join(out_cat)), "fortran").unwrap();
        let c = compare_catalogs(&rust, &fort, run.inputs.events.len());
        eprintln!("{}: {}", case.name, c.summary());
        assert_eq!(c.relocated_mismatch, 0.0, "{}", case.name);
        assert!(c.same_size >= 0.9, "{}", case.name);
        assert!(c.same_counts() >= 0.9, "{}", case.name);
        assert!(CatalogDiff::pct(&c.dh, 90.0) <= 10.0, "{}", case.name);
        assert!(CatalogDiff::pct(&c.dz, 90.0) <= 20.0, "{}", case.name);
        assert!(CatalogDiff::pct(&c.dt, 90.0) <= 0.003, "{}", case.name);
    }
}

/// Bootstrap uncertainties use different random numbers, so they are
/// compared statistically: the median MAD over relocated events must agree
/// within a factor of 1.5 for each component (with 40 resamples, the
/// sampling error of a MAD is ~20%, and the median over events reduces it).
#[test]
fn bootstrap_matches_original_statistically() {
    let Some(bin) = oracle() else { return };
    for samp in [SampleType::Global, SampleType::PerPair] {
        let syn = synthetic(&SynthSpec {
            seed: 7,
            noise: 0.01,
            ..SynthSpec::default()
        });
        let d = tempfile::tempdir().unwrap();
        let ctl = write_dataset(d.path(), &syn, |c| {
            c.config.nboot = 40;
            c.config.samp_type = samp;
        });
        std::fs::write(d.path().join("params.nml"), format_namelist(&ctl.config)).unwrap();
        run_fortran(&bin, d.path(), "gc.inp", Some("params.nml"));
        let fort = parse_catalog(&text(&d.path().join(&ctl.out_cat)), "fortran").unwrap();
        let fboot = parse_bootstrap(&text(&d.path().join(&ctl.out_boot)), "fortran").unwrap();
        let run = run_control_file(
            &d.path().join("gc.inp"),
            Some(&d.path().join("params.nml")),
            d.path(),
        )
        .unwrap();
        let rboot = parse_bootstrap(&text(&d.path().join(&ctl.out_boot)), "rust").unwrap();
        assert_eq!((rboot.nq, rboot.nboot), (fboot.nq, fboot.nboot));
        let ev = &run.output.events;
        let reloc: Vec<usize> = (0..ev.lat.len())
            .filter(|&k| ev.cluster_size[k] > 1 && fort.cluster_size[k] > 1)
            .collect();
        assert!(reloc.len() >= 20);
        let med = |v: Vec<f64>| {
            assert!(v.iter().all(|x| x.is_finite()));
            let mut v = v;
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for (name, ours, theirs) in [
            ("h", &ev.mad_h, &fort.mad_h),
            ("z", &ev.mad_z, &fort.mad_z),
            ("t", &ev.mad_t, &fort.mad_t),
        ] {
            let a = med(reloc.iter().map(|&k| ours[k]).collect());
            let b = med(reloc.iter().map(|&k| theirs[k]).collect());
            eprintln!("{samp:?} MAD {name}: rust {a:.4} original {b:.4}");
            assert!(
                a > 0.0 && b > 0.0 && a / b < 1.5 && b / a < 1.5,
                "{samp:?} {name}: {a} vs {b}"
            );
        }
    }
}
