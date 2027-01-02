//! Negotiated octilinear routing, KiCad-verified plane repair and the exact
//! copper model they share.

use pcbmaxxin_core::{Board, Knobs, TrackSegment, Via};
use serde::Serialize;

mod bridge;
mod copper;
pub mod negotiated;
mod planes;
use copper::Circuit;
pub use planes::{RepairAdded, repair_planes, repair_planes_with_stitches};

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct OceanSummary {
    pub coarse_pitch_mm: f64,
    pub routed_connections: usize,
    pub failed_connections: usize,
    pub signal_vias: usize,
    pub power_vias: usize,
    pub total_segments: usize,
    pub all_octilinear: bool,
    pub stage2_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone)]
struct Pin2Pin {
    net_id: u32,
    src_xy: (f64, f64),
    dst_xy: (f64, f64),
    src_layers: u32,
    dst_layers: u32,
    hpwl: f64,
}

pub(crate) use pcbmaxxin_core::geometry::{
    point_segment_distance as pt_seg_dist, segment_box_distance as seg_box_dist,
    segment_segment_distance as seg_seg_dist,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_primitives_handle_degenerate_and_boundary_cases() {
        // Degenerate zero-length segments.
        assert_eq!(pt_seg_dist((3.0, 4.0), (0.0, 0.0), (0.0, 0.0)), 5.0);
        assert_eq!(
            seg_seg_dist((0.0, 0.0), (0.0, 0.0), (3.0, 4.0), (3.0, 4.0)),
            5.0
        );
        // Crossing and reversed segments are symmetric.
        let d1 = seg_seg_dist((0.0, 0.0), (2.0, 2.0), (0.0, 2.0), (2.0, 0.0));
        let d2 = seg_seg_dist((2.0, 0.0), (0.0, 2.0), (2.0, 2.0), (0.0, 0.0));
        assert_eq!(d1, 0.0);
        assert_eq!(d2, 0.0);
        // Box containment (both endpoints inside, and segment crossing corner).
        assert_eq!(
            seg_box_dist((1.0, 1.0), (2.0, 2.0), 0.0, 0.0, 5.0, 5.0),
            0.0
        );
        assert_eq!(
            seg_box_dist((-1.0, 1.0), (1.0, -1.0), 0.0, 0.0, 5.0, 5.0),
            0.0
        );
        // Outside parallel segment matches perpendicular distance.
        assert!((seg_box_dist((0.0, 7.0), (5.0, 7.0), 0.0, 0.0, 5.0, 5.0) - 2.0).abs() < 1e-12);
    }
}
