//! Streaming CRC-32 (IEEE), CRC-32C (Castagnoli) and SHA-256 for `no_std`.
#![no_std]
#![forbid(unsafe_code)]

mod crc;
mod sha256;

pub use crc::{Crc32, Crc32c, crc32, crc32c};
pub use sha256::{Sha256, sha256};
