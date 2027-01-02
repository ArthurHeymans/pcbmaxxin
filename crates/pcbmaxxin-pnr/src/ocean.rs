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

pub(crate) fn seg_box_dist(a: (f64, f64), b: (f64, f64), x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    // Check if either endpoint or closest point to box center is inside box, plus 4 box edges.
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let l2 = vx * vx + vy * vy;
    let u = if l2 > 1e-12 {
        (((cx - a.0) * vx + (cy - a.1) * vy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let px = a.0 + u * vx;
    let py = a.1 + u * vy;
    if px >= x0 && px <= x1 && py >= y0 && py <= y1 {
        return 0.0;
    }
    let edges = [
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ];
    let mut best = f64::INFINITY;
    for (e0, e1) in edges {
        best = best.min(seg_seg_dist(a, b, e0, e1));
        if best == 0.0 {
            return 0.0;
        }
    }
    best
}

fn pt_seg_dist(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let l2 = vx * vx + vy * vy;
    let u = if l2 > 1e-12 {
        (((p.0 - a.0) * vx + (p.1 - a.1) * vy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.0 - (a.0 + u * vx)).hypot(p.1 - (a.1 + u * vy))
}

pub(crate) fn seg_seg_dist(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> f64 {
    let rx = b.0 - a.0;
    let ry = b.1 - a.1;
    let sx = d.0 - c.0;
    let sy = d.1 - c.1;
    let rxs = rx * sy - ry * sx;
    if rxs.abs() > 1e-12 {
        let qpx = c.0 - a.0;
        let qpy = c.1 - a.1;
        let t = (qpx * sy - qpy * sx) / rxs;
        let u = (qpx * ry - qpy * rx) / rxs;
        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
            return 0.0;
        }
    }
    pt_seg_dist(a, c, d)
        .min(pt_seg_dist(b, c, d))
        .min(pt_seg_dist(c, a, b))
        .min(pt_seg_dist(d, a, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_primitives_handle_degenerate_and_boundary_cases() {
        // Degenerate zero-length segments.
        assert_eq!(pt_seg_dist((3.0, 4.0), (0.0, 0.0), (0.0, 0.0)), 5.0);
        assert_eq!(seg_seg_dist((0.0, 0.0), (0.0, 0.0), (3.0, 4.0), (3.0, 4.0)), 5.0);
        // Crossing and reversed segments are symmetric.
        let d1 = seg_seg_dist((0.0, 0.0), (2.0, 2.0), (0.0, 2.0), (2.0, 0.0));
        let d2 = seg_seg_dist((2.0, 0.0), (0.0, 2.0), (2.0, 2.0), (0.0, 0.0));
        assert_eq!(d1, 0.0);
        assert_eq!(d2, 0.0);
        // Box containment (both endpoints inside, and segment crossing corner).
        assert_eq!(seg_box_dist((1.0, 1.0), (2.0, 2.0), 0.0, 0.0, 5.0, 5.0), 0.0);
        assert_eq!(seg_box_dist((-1.0, 1.0), (1.0, -1.0), 0.0, 0.0, 5.0, 5.0), 0.0);
        // Outside parallel segment matches perpendicular distance.
        assert!((seg_box_dist((0.0, 7.0), (5.0, 7.0), 0.0, 0.0, 5.0, 5.0) - 2.0).abs() < 1e-12);
    }
}
