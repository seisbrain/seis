//! Run a GrowClust control file: `run_ctl control.inp [params.nml]`.
//! Relative paths in the control file are resolved against the current
//! directory, as in the original program.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: run_ctl control.inp [params.nml]");
        std::process::exit(2);
    }
    let params = args.get(2).map(std::path::Path::new);
    let t0 = std::time::Instant::now();
    match aseis_growclust::io::run_control_file(
        std::path::Path::new(&args[1]),
        params,
        std::path::Path::new("."),
    ) {
        Ok(run) => {
            let s = &run.output.summary;
            println!(
                "events {} relocated {} pairs {} used {} rmsP {:.4} rmsS {:.4} ({:.2} s)",
                s.n_events,
                s.n_relocated,
                s.n_pairs,
                s.n_pairs_used,
                s.rms_p,
                s.rms_s,
                t0.elapsed().as_secs_f64()
            );
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
