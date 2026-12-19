//! Turns fuzzer bytes into bounded inputs: traces that are mostly ordinary
//! numbers but include NaN, infinities, zeros and extremes, and parameters
//! over and beyond their valid ranges.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/trace.rs");
