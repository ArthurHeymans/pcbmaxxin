pub mod board;
pub mod electrical;
pub mod geometry;
pub mod knobs;
pub mod metrics;
pub mod project;
pub mod render;
pub mod sexpr;

pub use board::{
    Board, CopperLayer, CopperSelection, Footprint, Net, Pad, PadCopper, Rect, Side, TrackSegment,
    Via,
};
pub use knobs::{
    Anchor, BoardEdge, Cluster, Keepout, Knobs, PinBinding, PlaceKnobs, Repulsion, RouteKnobs,
};
pub use metrics::{CongestionGrid, LayoutMetrics, evaluate_board};
pub use render::render_board_png;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("KiCad parse error: {0}")]
    KiCad(#[from] kiutils_kicad::Error),
    #[error("S-expression error: {0}")]
    Sexpr(#[from] kiutils_sexpr::ParseError),
    #[error("board error: {0}")]
    Board(String),
    #[error("knobs error: {0}")]
    Knobs(String),
    #[error("render error: {0}")]
    Render(String),
}
