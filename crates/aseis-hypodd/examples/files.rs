//! Runs the port on the original's files, for timing against the original
//! (PORTING.md, *Performance*; `benches/compare.sh`):
//!
//! ```text
//! files gen DIR N_EVENTS N_STATIONS SEED RADIUS_KM
//! files ph2dt DIR INP
//! files reloc DIR INP
//! ```
//!
//! `gen` writes a synthetic case: station.dat, phase.dat, ph2dt.inp
//! (MAXDIST 200, MAXSEP 10, MAXNGH 10, MINLNK 8, MINOBS 8, MAXOBS 50) and
//! svd.inp / lsqr.inp (two sets of four iterations, catalog P and S data,
//! the second set with a 6-MAD residual cutoff; they read the dt.ct,
//! event.sel and station.sel that ph2dt writes). `ph2dt` writes
//! port_dt.ct, `reloc` port.reloc, port.loc, port.res and port.sta. Both
//! print `read=`, `compute=` and `write=` times (s) on stderr.

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use aseis_hypodd::control::{
    HypoddControl, HypoddFiles, Ph2dtControl, format_hypodd_inp, format_ph2dt_inp,
    parse_hypodd_inp, parse_ph2dt_inp,
};
use aseis_hypodd::io::{
    format_dt_ct, format_phase, format_stations, parse_dt_cc, parse_dt_ct, parse_events,
    parse_phase, parse_stations, read_file, write_file,
};
use aseis_hypodd::output::{format_loc, format_reloc, format_res, format_sta};
use aseis_hypodd::synthetic::{SyntheticConfig, generate};
use aseis_hypodd::{
    Col, DataTypes, HypoddConfig, IterationSet, Ph2dtConfig, Solver, ph2dt, relocate,
};

type Res = Result<(), Box<dyn Error>>;

fn arg(a: &[String], k: usize) -> Result<&str, Box<dyn Error>> {
    a.get(k)
        .map(String::as_str)
        .ok_or_else(|| "usage: files gen|ph2dt|reloc DIR ...".into())
}

fn gen_case(a: &[String]) -> Res {
    let dir = Path::new(arg(a, 2)?);
    std::fs::create_dir_all(dir)?;
    let cfg = SyntheticConfig {
        n_events: arg(a, 3)?.parse()?,
        n_stations: arg(a, 4)?.parse()?,
        seed: arg(a, 5)?.parse()?,
        cluster_radius: arg(a, 6)?.parse()?,
        pick_noise: 0.01,
        ..Default::default()
    };
    let s = generate(&cfg)?;
    write_file(
        dir.join("station.dat"),
        &format_stations(&s.stations.code, s.stations.view())?,
    )?;
    write_file(
        dir.join("phase.dat"),
        &format_phase(s.catalog.view(), s.picks.view(), &s.stations.code)?,
    )?;
    let ph2dt_config = Ph2dtConfig {
        max_dist: 200.0,
        max_sep: 10.0,
        max_ngh: 10,
        min_lnk: 8,
        min_obs: 8,
        max_obs: 50,
        min_weight: 0.0,
    };
    write_file(
        dir.join("ph2dt.inp"),
        &format_ph2dt_inp(&Ph2dtControl {
            station_file: "station.dat".into(),
            phase_file: "phase.dat".into(),
            config: ph2dt_config,
        }),
    )?;
    let set = |wr: f64| IterationSet {
        niter: 4,
        wt_ccp: -9.0,
        wt_ccs: -9.0,
        wr_cc: -9.0,
        wd_cc: -9.0,
        wt_ctp: 1.0,
        wt_cts: 0.5,
        wr_ct: wr,
        wd_ct: -9.0,
        damp: 70.0,
    };
    for (solver, name) in [(Solver::Svd, "svd"), (Solver::Lsqr, "lsqr")] {
        let control = HypoddControl {
            files: HypoddFiles {
                dt_ct: Some("dt.ct".into()),
                events: Some("event.sel".into()),
                stations: Some("station.sel".into()),
                loc: Some(format!("{name}.loc")),
                reloc: Some(format!("{name}.reloc")),
                sta: Some(format!("{name}.sta")),
                res: Some(format!("{name}.res")),
                ..Default::default()
            },
            config: HypoddConfig {
                data: DataTypes::Catalog,
                max_dist: 200.0,
                min_ds: -999.0,
                max_ds: -999.0,
                max_gap: -999.0,
                solver,
                iterations: vec![set(-9.0), set(6.0)],
                cluster: 0,
                ..HypoddConfig::new(cfg.model.clone())
            },
        };
        write_file(
            dir.join(format!("{name}.inp")),
            &format_hypodd_inp(&control),
        )?;
    }
    Ok(())
}

fn run_ph2dt(a: &[String]) -> Res {
    let dir = Path::new(arg(a, 2)?);
    let t0 = Instant::now();
    let ctl = parse_ph2dt_inp(&read_file(dir.join(arg(a, 3)?))?)?;
    let st = parse_stations(&read_file(dir.join(&ctl.station_file))?)?;
    let ph = parse_phase(&read_file(dir.join(&ctl.phase_file))?, &st.code)?;
    let t1 = Instant::now();
    let r = ph2dt(ph.events.view(), st.view(), ph.picks.view(), &ctl.config)?;
    let t2 = Instant::now();
    let out = format_dt_ct(r.dt.view(), Col::from(&ph.events.id[..]), &st.code)?;
    write_file(dir.join("port_dt.ct"), &out)?;
    let t3 = Instant::now();
    eprintln!(
        "read={:.4} compute={:.4} write={:.4} n_dt={}",
        (t1 - t0).as_secs_f64(),
        (t2 - t1).as_secs_f64(),
        (t3 - t2).as_secs_f64(),
        r.dt.len()
    );
    Ok(())
}

fn run_reloc(a: &[String]) -> Res {
    let dir = Path::new(arg(a, 2)?);
    let t0 = Instant::now();
    let ctl = parse_hypodd_inp(&read_file(dir.join(arg(a, 3)?))?)?;
    let f = &ctl.files;
    let need = |p: &Option<String>| p.clone().ok_or("hypoDD.inp names no station or event file");
    let st = parse_stations(&read_file(dir.join(need(&f.stations)?))?)?;
    let ev = parse_events(&read_file(dir.join(need(&f.events)?))?)?;
    let ids = Col::from(&ev.id[..]);
    let ct = match &f.dt_ct {
        Some(p) => Some(parse_dt_ct(&read_file(dir.join(p))?, ids, &st.code)?.0),
        None => None,
    };
    let cc = match &f.dt_cc {
        Some(p) => Some(parse_dt_cc(&read_file(dir.join(p))?, ids, &st.code)?.0),
        None => None,
    };
    let t1 = Instant::now();
    let r = relocate(
        ev.view(),
        st.view(),
        ct.as_ref().map(|c| c.view()),
        cc.as_ref().map(|c| c.view()),
        &ctl.config,
    )?;
    let t2 = Instant::now();
    let events = r.events.columns();
    write_file(dir.join("port.reloc"), &format_reloc(&events, ev.view())?)?;
    write_file(dir.join("port.loc"), &format_loc(&events, ev.view())?)?;
    write_file(
        dir.join("port.res"),
        &format_res(&r.residuals.columns(), ids, &st.code)?,
    )?;
    write_file(
        dir.join("port.sta"),
        &format_sta(&r.stations.columns(), &st.code, st.view())?,
    )?;
    let t3 = Instant::now();
    eprintln!(
        "read={:.4} compute={:.4} write={:.4} iterations={}",
        (t1 - t0).as_secs_f64(),
        (t2 - t1).as_secs_f64(),
        (t3 - t2).as_secs_f64(),
        r.iterations.iteration.len()
    );
    Ok(())
}

fn main() -> Res {
    let a: Vec<String> = std::env::args().collect();
    match arg(&a, 1)? {
        "gen" => gen_case(&a),
        "ph2dt" => run_ph2dt(&a),
        "reloc" => run_reloc(&a),
        m => Err(format!("unknown mode {m}").into()),
    }
}
