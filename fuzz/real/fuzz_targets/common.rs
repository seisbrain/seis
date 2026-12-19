//! Turns fuzzer bytes into bounded inputs: numbers that are mostly
//! ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special16.rs");
