//! Turns fuzzer bytes into bounded inputs: small arrays of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/vec.rs");
