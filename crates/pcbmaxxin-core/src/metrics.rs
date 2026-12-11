use std::collections::{HashMap, HashSet};

use rstar::{AABB, RTree, RTreeObject};
use serde::{Deserialize, Serialize};

use crate::{Board, Knobs, Rect, Side};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutMetrics {
    pub footprint_count: usize,
    pub pad_count: usize,
    pub signal_net_count: usize,
    pub hpwl_mm: f64,
    pub overlap_area_mm2: f64,
    pub overlapping_pairs: usize,
    pub out_of_bounds_count: usize,
    pub pin_binding_violations: usize,
    pub repulsion_violations: usize,
    pub routed_segment_count: usize,
    pub routed_length_mm: f64,
    pub via_count: usize,
    pub peak_congestion: f32,
}

#[derive(Debug, Clone)]
pub struct CongestionGrid {
    pub nx: usize,
    pub ny: usize,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
struct IndexedBox {
    idx: usize,
    side: Side,
    rect: Rect,
}

impl RTreeObject for IndexedBox {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.rect.x0, self.rect.y0], [self.rect.x1, self.rect.y1])
    }
}

/// Evaluate placement, knob adherence, and RUDY congestion metrics using an `rstar` R*-tree.
pub fn evaluate_board(board: &Board, knobs: &Knobs) -> (LayoutMetrics, CongestionGrid) {
    let ignored: HashSet<&str> = knobs.route.ignore_nets.iter().map(String::as_str).collect();
    let pad_count: usize = board.footprints.iter().map(|f| f.pads.len()).sum();

    let mut net_pts: HashMap<u32, Vec<(f64, f64)>> = HashMap::new();
    for fp in &board.footprints {
        for pad in &fp.pads {
            if pad.net_id == 0 {
                continue;
            }
            if let Some(name) = board.net_name_by_id.get(&pad.net_id)
                && ignored.contains(name.as_str())
            {
                continue;
            }
            net_pts
                .entry(pad.net_id)
                .or_default()
                .push(fp.pad_world_pos(pad));
        }
    }

    let mut hpwl_mm = 0.0;
    let mut signal_net_count = 0usize;

    let nx = 64usize;
    let ny = 64usize;
    let mut congestion = vec![0.0f32; nx * ny];
    let bw = board.outline.width().max(1.0);
    let bh = board.outline.height().max(1.0);

    for pts in net_pts.values() {
        if pts.len() < 2 {
            continue;
        }
        signal_net_count += 1;
        let (min_x, min_y, max_x, max_y) = pts.iter().fold(
            (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
            |(x0, y0, x1, y1), &(x, y)| (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
        );
        let dx = max_x - min_x;
        let dy = max_y - min_y;
        hpwl_mm += dx + dy;

        let area = (dx.max(0.5) * dy.max(0.5)) as f32;
        let rudy = (dx + dy) as f32 / area;
        let gx0 = (((min_x - board.outline.x0) / bw) * nx as f64)
            .floor()
            .clamp(0.0, (nx - 1) as f64) as usize;
        let gx1 = (((max_x - board.outline.x0) / bw) * nx as f64)
            .floor()
            .clamp(0.0, (nx - 1) as f64) as usize;
        let gy0 = (((min_y - board.outline.y0) / bh) * ny as f64)
            .floor()
            .clamp(0.0, (ny - 1) as f64) as usize;
        let gy1 = (((max_y - board.outline.y0) / bh) * ny as f64)
            .floor()
            .clamp(0.0, (ny - 1) as f64) as usize;
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                congestion[gy * nx + gx] += rudy;
            }
        }
    }

    let margin = knobs.place.courtyard_margin_mm;
    let boxes: Vec<IndexedBox> = board
        .footprints
        .iter()
        .enumerate()
        .map(|(idx, f)| IndexedBox {
            idx,
            side: f.side,
            rect: f.world_bbox(margin),
        })
        .collect();

    // Spatial R*-tree overlap query.
    let tree = RTree::bulk_load(boxes.clone());
    let mut overlap_area_mm2 = 0.0;
    let mut overlapping_pairs = 0usize;
    for b in &boxes {
        for other in tree.locate_in_envelope_intersecting(b.envelope()) {
            if other.idx <= b.idx || other.side != b.side {
                continue;
            }
            let area = b.rect.overlap_area(other.rect);
            if area > 1e-4 {
                overlap_area_mm2 += area;
                overlapping_pairs += 1;
            }
        }
    }

    let out_of_bounds_count = boxes
        .iter()
        .filter(|b| {
            b.rect.x0 < board.outline.x0 - 0.1
                || b.rect.x1 > board.outline.x1 + 0.1
                || b.rect.y0 < board.outline.y0 - 0.1
                || b.rect.y1 > board.outline.y1 + 0.1
        })
        .count();

    let by_ref = board.footprint_index_by_refdes();
    let pin_binding_violations = knobs
        .pin_bindings
        .iter()
        .filter(|pb| {
            let (Some(&i), Some(&j)) = (
                by_ref.get(pb.part.as_str()),
                by_ref.get(pb.target_part.as_str()),
            ) else {
                return false;
            };
            let a = &board.footprints[i];
            let b = &board.footprints[j];
            let (tx, ty) = pb
                .target_pin
                .as_deref()
                .and_then(|pin| b.pads.iter().find(|p| p.name == pin))
                .map(|p| b.pad_world_pos(p))
                .unwrap_or((b.x, b.y));
            (a.x - tx).hypot(a.y - ty) > pb.max_dist_mm
        })
        .count();

    let clusters_map: HashMap<&str, &[String]> = knobs
        .clusters
        .iter()
        .map(|c| (c.name.as_str(), c.members.as_slice()))
        .collect();
    let repulsion_violations = knobs
        .repulsions
        .iter()
        .filter(|rep| {
            let (Some(ga), Some(gb)) = (
                clusters_map.get(rep.group_a.as_str()),
                clusters_map.get(rep.group_b.as_str()),
            ) else {
                return false;
            };
            ga.iter().any(|ra| {
                by_ref.get(ra.as_str()).is_some_and(|&ia| {
                    gb.iter().any(|rb| {
                        by_ref.get(rb.as_str()).is_some_and(|&ib| {
                            let fa = &board.footprints[ia];
                            let fb = &board.footprints[ib];
                            (fa.x - fb.x).hypot(fa.y - fb.y) < rep.min_dist_mm
                        })
                    })
                })
            })
        })
        .count();

    let routed_length_mm: f64 = board
        .segments
        .iter()
        .map(|s| (s.x1 - s.x0).hypot(s.y1 - s.y0))
        .sum();
    let peak_congestion = congestion.iter().copied().fold(0.0f32, f32::max);

    let metrics = LayoutMetrics {
        footprint_count: board.footprints.len(),
        pad_count,
        signal_net_count,
        hpwl_mm,
        overlap_area_mm2,
        overlapping_pairs,
        out_of_bounds_count,
        pin_binding_violations,
        repulsion_violations,
        routed_segment_count: board.segments.len(),
        routed_length_mm,
        via_count: board.vias.len(),
        peak_congestion,
    };

    (
        metrics,
        CongestionGrid {
            nx,
            ny,
            values: congestion,
        },
    )
}
