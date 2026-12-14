//! Readers and writers for the Hypoinverse files needed to run the
//! original examples and the aseis wrapper's inputs: station format #2,
//! station delays, CRH and CRT crust models and Y2000 archive (phase)
//! files, plus [`build_dataset`] to turn them into flat input arrays.

mod archive;
mod dataset;
mod files;
mod fortran;

pub use archive::{
    ArchiveEvent, ArchiveHeader, ArchivePhase, ArchiveReading, ArchiveTerminator, read_archive,
    write_archive,
};
pub use dataset::{Dataset, Letters, TrialSource, build_dataset};
pub use files::{
    DelayRecord, StationRecord, read_crh, read_crt, read_delays, read_stations, write_crh,
    write_crt, write_delays, write_stations,
};
