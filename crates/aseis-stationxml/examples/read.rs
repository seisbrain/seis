//! Read StationXML files and print what was read and how long it took
//! (`cargo run --release -p aseis-stationxml --example read -- FILE...`).
use std::time::Instant;

fn main() {
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).expect("readable file");
        for parallel in [false, true] {
            let t = Instant::now();
            match aseis_stationxml::read(&bytes, parallel) {
                Ok((_, doc)) => println!(
                    "{path}: parallel={parallel} {:.3} s, {} networks, {} stations, {} channels, {} responses, {} dropped",
                    t.elapsed().as_secs_f64(),
                    doc.networks.len(),
                    doc.stations.len(),
                    doc.channels.len(),
                    doc.responses.len(),
                    doc.dropped.len()
                ),
                Err(e) => println!("{path}: {e}"),
            }
        }
    }
}
