//! Readers and writers for the original program's files, and a driver that
//! reproduces the command-line program (`growclust control.inp [params]`).

mod control;
mod fortran;
mod inputs;
mod outputs;

use std::path::{Path, PathBuf};

pub use control::{
    ControlFile, apply_namelist, format_control_file, format_namelist, is_none_path,
    parse_control_file,
};
use inputs::scan_xcor;
pub use inputs::{
    DiffTimeArrays, EventList, StationList, VelocityModelData, XcorData, format_event_list,
    format_station_list, format_velocity_model, format_xcor, parse_event_list, parse_station_list,
    parse_velocity_model, parse_xcor, read_xcor,
};
pub use outputs::{
    BootstrapFile, CatalogFile, ClusterFile, ClusterHeader, ClusterMember, LogNames,
    format_bootstrap, format_catalog, format_clusters, format_fine_model, format_log, format_table,
    parse_bootstrap, parse_catalog, parse_clusters, parse_fine_model, parse_table,
};

use crate::config::Datum;
use crate::error::{GrowClustError, Result};
use crate::run::{Output, relocate_with_tables};
use crate::velocity::TravelTimeTables;

/// Read a whole text file ([`seis_core::text::read_text`]).
pub fn read_text(path: &Path) -> Result<String> {
    seis_core::text::read_text(path).map_err(|e| GrowClustError::io(path, e))
}

/// Write a whole text file, atomically ([`seis_core::text::replace_file`]).
pub fn write_text(path: &Path, text: &str) -> Result<()> {
    seis_core::text::replace_file(path, text.as_bytes()).map_err(|e| GrowClustError::io(path, e))
}

/// The inputs named by a control file, read as the original reads them.
#[derive(Clone, Debug)]
pub struct ControlInputs {
    /// The control file, with the namelist applied to its config. With
    /// station format 2 the datum is set to the mean elevation of all
    /// listed stations ([`crate::Datum::Km`]), as in the original.
    pub control: ControlFile,
    /// The event list.
    pub events: EventList,
    /// The station list.
    pub stations: StationList,
    /// The velocity model.
    pub model: VelocityModelData,
    /// The differential times, resolved to event and station indices.
    pub dts: DiffTimeArrays,
}

/// Read the control file, the optional `&growclust_params` namelist and the
/// input files it names. Relative file names are resolved against
/// `base_dir` (the original uses the working directory).
pub fn read_control_inputs(
    control: &Path,
    params: Option<&Path>,
    base_dir: &Path,
) -> Result<ControlInputs> {
    let mut ctl = parse_control_file(&read_text(control)?, &control.display().to_string())?;
    if let Some(p) = params {
        apply_namelist(&read_text(p)?, &mut ctl.config, &p.display().to_string())?;
    }
    if ctl.xcordat_fmt != 1 {
        return Err(GrowClustError::param(
            "xcordat_fmt",
            "only the text (dt.cc) format 1 is supported",
        ));
    }
    ctl.config.validate()?;
    let rd = |p: &str| read_text(&base_dir.join(p));
    let events = parse_event_list(&rd(&ctl.evlist)?, ctl.evlist_fmt, &ctl.evlist)?;
    let stations = parse_station_list(&rd(&ctl.stlist)?, ctl.stlist_fmt, &ctl.stlist)?;
    let xcor_path = base_dir.join(&ctl.xcordat);
    let xcor_file =
        std::fs::File::open(&xcor_path).map_err(|e| GrowClustError::io(&xcor_path, e))?;
    // Unknown events and stations are reported after model errors.
    let dts = scan_xcor(
        std::io::BufReader::with_capacity(1 << 20, xcor_file),
        &xcor_path,
        &ctl.xcordat,
        &events,
        &stations,
    )?;
    let model = parse_velocity_model(&rd(&ctl.vzmodel)?, &ctl.vzmodel)?;
    let dts = dts?;
    if ctl.config.datum == Datum::MeanStationElevation {
        ctl.config.datum = Datum::Km(crate::stats::mean(&stations.elev) / 1000.0);
    }
    Ok(ControlInputs {
        control: ctl,
        events,
        stations,
        model,
        dts,
    })
}

/// Everything read and computed by [`run_control_file`].
#[derive(Clone, Debug)]
pub struct ControlRun {
    /// The inputs.
    pub inputs: ControlInputs,
    /// The travel-time tables.
    pub tables: TravelTimeTables,
    /// The relocation results.
    pub output: Output,
}

/// Run GrowClust as the command-line program does: read the inputs with
/// [`read_control_inputs`], then write the interpolated model, the
/// travel-time tables and the output files.
pub fn run_control_file(
    control: &Path,
    params: Option<&Path>,
    base_dir: &Path,
) -> Result<ControlRun> {
    let inputs = read_control_inputs(control, params, base_dir)?;
    let ControlInputs {
        control: ctl,
        events,
        stations,
        model,
        dts,
    } = &inputs;
    let cfg = &ctl.config;
    let path = |p: &str| -> PathBuf { base_dir.join(p) };
    let tables = TravelTimeTables::build(&model.view(), cfg)?;
    write_text(&path(&ctl.vzfine), &format_fine_model(&tables.fine_model))?;
    write_text(&path(&ctl.tt_p), &format_table(&tables.p, &ctl.vzfine))?;
    write_text(&path(&ctl.tt_s), &format_table(&tables.s, &ctl.vzfine))?;

    let output = relocate_with_tables(&events.view(), &stations.view(), &dts.view(), &tables, cfg)?;
    write_text(&path(&ctl.out_cat), &format_catalog(events, &output, cfg)?)?;
    if !is_none_path(&ctl.out_clust) {
        write_text(
            &path(&ctl.out_clust),
            &format_clusters(events, &output, cfg)?,
        )?;
    }
    let names = LogNames {
        files: [
            control.display().to_string(),
            ctl.evlist.clone(),
            ctl.stlist.clone(),
            ctl.xcordat.clone(),
            ctl.vzmodel.clone(),
            ctl.tt_p.clone(),
            ctl.tt_s.clone(),
            ctl.out_cat.clone(),
            ctl.out_clust.clone(),
            ctl.out_log.clone(),
            ctl.out_boot.clone(),
        ],
    };
    write_text(&path(&ctl.out_log), &format_log(&names, cfg, &output))?;
    if cfg.nboot >= 3
        && !is_none_path(&ctl.out_boot)
        && let Some(text) = format_bootstrap(events, &output, cfg)?
    {
        write_text(&path(&ctl.out_boot), &text)?;
    }
    Ok(ControlRun {
        inputs,
        tables,
        output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/small")
            .join(name)
    }

    /// The small fixture (`tests/data/small`, see its control file) in
    /// `dir`, with the control file edited.
    fn small_example(dir: &Path, edit: impl FnOnce(&mut ControlFile)) -> PathBuf {
        for sub in ["IN", "OUT", "TT"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        for f in [
            "IN/evlist.txt",
            "IN/stlist.txt",
            "IN/vzmodel.txt",
            "IN/xcordata.txt",
        ] {
            std::fs::copy(fixture(f), dir.join(f)).unwrap();
        }
        let mut ctl =
            parse_control_file(&read_text(&fixture("small.inp")).unwrap(), "ctl").unwrap();
        edit(&mut ctl);
        let path = dir.join("small.inp");
        write_text(&path, &format_control_file(&ctl)).unwrap();
        path
    }

    #[test]
    fn driver_writes_the_requested_files() {
        let d = tempfile::tempdir().unwrap();
        let ctl = small_example(d.path(), |c| {
            c.out_clust = "NONE".into();
            c.config.nboot = 3;
        });
        let nml = d.path().join("params.nml");
        let cfg = crate::Config {
            norm: crate::Norm::L2,
            seed: 7,
            ..crate::Config::default()
        };
        write_text(&nml, &format_namelist(&cfg)).unwrap();
        let run = run_control_file(&ctl, Some(&nml), d.path()).unwrap();
        let c = &run.inputs.control.config;
        assert_eq!(
            (c.norm, c.nboot, c.datum),
            (crate::Norm::L2, 3, Datum::Zero)
        );
        assert_eq!(run.inputs.events.len(), 251);
        assert!(run.output.summary.n_relocated > 10);
        assert!(run.output.bootstrap.is_some());
        let out = |p: &str| d.path().join(p);
        assert!(!out("OUT/out.growclust_clust").exists());
        let boot =
            parse_bootstrap(&read_text(&out("OUT/out.growclust_boot")).unwrap(), "boot").unwrap();
        assert_eq!((boot.nq, boot.nboot), (251, 3));
        let cat = parse_catalog(&read_text(&out("OUT/out.growclust_cat")).unwrap(), "cat").unwrap();
        assert_eq!(cat.cluster, run.output.events.cluster);
        let tt = parse_table(&read_text(&out("TT/tt.sg")).unwrap(), "tt").unwrap();
        assert_eq!(tt.phase, crate::Phase::S);
        assert_eq!(tt.n_dep(), run.tables.s.n_dep());
        assert!(
            read_text(&out("OUT/out.growclust_log"))
                .unwrap()
                .contains("small.inp")
        );
        let published = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vendor/growclust/EXAMPLE/TT/vzfine.txt");
        assert_eq!(
            read_text(&out("TT/vzfine.txt")).unwrap(),
            read_text(&published).unwrap()
        );
    }

    #[test]
    fn station_format_2_uses_the_mean_of_all_listed_stations() {
        let d = tempfile::tempdir().unwrap();
        let ctl = small_example(d.path(), |c| c.stlist_fmt = 2);
        // elevations 100, 200, ... m on all stations (most are unused)
        let st =
            parse_station_list(&read_text(&fixture("IN/stlist.txt")).unwrap(), 1, "st").unwrap();
        let n = st.len();
        let with_elev = StationList {
            elev: (1..=n).map(|k| 100.0 * k as f64).collect(),
            ..st
        };
        write_text(
            &d.path().join("IN/stlist.txt"),
            &format_station_list(&with_elev, 2).unwrap(),
        )
        .unwrap();
        let inp = read_control_inputs(&ctl, None, d.path()).unwrap();
        let want = 0.05 * (n + 1) as f64;
        assert!(matches!(inp.control.config.datum, Datum::Km(x) if (x - want).abs() < 1e-12));
    }

    #[test]
    fn driver_errors() {
        let d = tempfile::tempdir().unwrap();
        let missing = d.path().join("missing.inp");
        assert!(matches!(
            run_control_file(&missing, None, d.path()),
            Err(GrowClustError::Io { .. })
        ));
        let ctl = small_example(d.path(), |c| c.xcordat_fmt = 0);
        assert!(matches!(
            run_control_file(&ctl, None, d.path()),
            Err(GrowClustError::InvalidParameter {
                name: "xcordat_fmt",
                ..
            })
        ));
        let ctl = small_example(d.path(), |_| {});
        assert!(matches!(
            run_control_file(&ctl, Some(&missing), d.path()),
            Err(GrowClustError::Io { .. })
        ));
        let ctl = small_example(d.path(), |c| c.config.rmsmax = -1.0);
        assert!(matches!(
            run_control_file(&ctl, None, d.path()),
            Err(GrowClustError::InvalidParameter { .. })
        ));
        let ctl = small_example(d.path(), |c| c.out_cat = "NO_SUCH_DIR/cat".into());
        assert!(matches!(
            run_control_file(&ctl, None, d.path()),
            Err(GrowClustError::Io { .. })
        ));
        assert!(write_text(&d.path().join("no/such/file"), "").is_err());
    }

    /// The order of input errors is that of reading each file whole: a
    /// read error of dt.cc, then its parse errors, then those of the
    /// velocity model, then unknown events and stations. Read errors name
    /// the resolved path, parse errors the path in the control file.
    #[test]
    fn input_error_order() {
        let d = tempfile::tempdir().unwrap();
        let ctl = small_example(d.path(), |_| {});
        let (xcor, vz) = (
            d.path().join("IN/xcordata.txt"),
            d.path().join("IN/vzmodel.txt"),
        );
        let read = || read_control_inputs(&ctl, None, d.path()).unwrap_err();
        let parse_path = |e: GrowClustError| match e {
            GrowClustError::Parse { path, .. } => path,
            e => panic!("{e}"),
        };
        // an unknown station and a bad model: the model error
        std::fs::write(
            &xcor,
            "# 1 2
NOSUCH 0.1 0.9 P
",
        )
        .unwrap();
        std::fs::write(
            &vz, "0 x
",
        )
        .unwrap();
        assert_eq!(parse_path(read()), "IN/vzmodel.txt");
        // a bad dt.cc line (after an unknown station) and a bad model: the
        // dt.cc error
        std::fs::write(
            &xcor,
            "# 1 2
NOSUCH 0.1 0.9 P
PAH 0.1
",
        )
        .unwrap();
        assert_eq!(parse_path(read()), "IN/xcordata.txt");
        // dt.cc a directory: a read error naming the resolved path
        std::fs::remove_file(&xcor).unwrap();
        std::fs::create_dir(&xcor).unwrap();
        match read() {
            GrowClustError::Io { path, .. } => assert_eq!(path, xcor),
            e => panic!("{e}"),
        }
    }
}
