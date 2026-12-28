pub mod delaunay_route;
pub mod drc;
pub mod dsn;
pub mod fanout;
pub mod ocean;
mod octilinear;
pub mod place;
pub mod relax;
pub mod route;

pub use delaunay_route::run_delaunay_routing;
pub use drc::{DrcReport, run_kicad_drc};
pub use dsn::{export_specctra_dsn, import_specctra_ses, run_freerouting_cli, run_viahop_inprocess};
pub use fanout::{EscapePort, FanoutResult, FanoutSummary, run_template_fanout};
pub use ocean::OceanSummary;
pub use place::{PlaceSummary, run_placement};
pub use relax::{RelaxSummary, run_trace_relaxation};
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
    #[error("DRC timeout: {0}")]
    DrcTimeout(String),
    #[error("DRC cancelled")]
    DrcCancelled,
}
