//! Plugin SDK (spec/abi-v1.md): an arena per context with a fixed-state watermark,
//! step dispatch (decode `Input`, call the plugin, encode `Output`), manifest encoding,
//! and the exports for shared libraries and wasm32.
//!
//! A plugin implements [`Plugin`] and calls [`export_plugin!`]. All unsafe code lives in
//! the [`glue`] module (exported symbols, the context table, the wasm allocator); the rest
//! of this crate is safe. Plugin crates that use the macro must use `#![deny(unsafe_code)]`
//! rather than `forbid`, because the expansion carries `#[allow(unsafe_code)]` for its
//! exported functions; the plugin's own code stays unsafe-free.
#![no_std]
#![deny(unsafe_code)]

extern crate alloc;

pub mod archive;
pub mod codec;
mod context;
pub mod dtype;
pub mod glue;
pub mod pool;
pub mod live;
pub mod names;
pub mod nest;
pub mod reads;
pub mod tables;
pub mod walk;
mod sessions;
pub mod zip;

pub use context::{Arena, Context, Plugin, Probe};
pub use sessions::Sessions;
pub use pparse_cbor as cbor;
pub use pparse_msg as msg;
