pub mod drc;
pub mod place;
pub mod route;

pub use drc::{DrcReport, run_kicad_drc};
pub use place::{PlaceSummary, run_placement};
pub use route::{RouteSummary, run_routing};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PnrError {
    #[error(transparent)]
    Core(#[from] pcbmaxxin_core::CoreError),
    #[error(transparent)]
    Gpu(#[from] pcbmaxxin_gpu::GpuError),
    #[error("DRC error: {0}")]
    Drc(String),
}
