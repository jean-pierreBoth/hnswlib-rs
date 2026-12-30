#![cfg_attr(feature = "stdsimd", feature(portable_simd))]
//
// for logging (debug mostly, switched at compile time in cargo.toml)
use env_logger::Builder;

use std::sync::LazyLock;

pub mod api;
pub mod datamap;
pub mod filter;
pub mod flatten;
pub mod hnsw;
pub mod hnswio;
pub mod libext;
pub mod prelude;

pub(crate) mod delet;

// we impose our version of anndists
pub use anndists;

static _LOGINIT: LazyLock<i32> = LazyLock::<i32>::new(|| init_log());

// install a logger facility
#[allow(unused)]
fn init_log() -> i32 {
    Builder::from_default_env().init();
    println!("\n ************** initializing logger *****************\n");
    1
}
