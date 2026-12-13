use std::collections::{HashMap, HashSet};

use rstar::{AABB, RTree, RTreeObject};
use serde::{Deserialize, Serialize};

use crate::{Board, Knobs, Rect, Side, TrackSegment};

/// Name-based candidates only. A polarity suffix is not proof of a signal
/// constraint. Match the entire prefix and the exact complementary suffix.
pub fn differential_pairs(board: &Board) -> Vec<(u32, u32)> {
    let ids: HashMap<_, _> = board
        .net_name_by_id
        .iter()
        .map(|(&id, name)| (name.as_str(), id))
        .collect();
    let mut pairs = Vec::new();
    for (&id, name) in &board.net_name_by_id {
        if id == 0 || board.pours.contains_key(&id) {
            continue;
        }
        for (pos, neg) in [
            ("_P", "_N"),
            ("_DP", "_DM"),
            ("TXP", "TXN"),
            ("RXP", "RXN"),
            ("D+", "D-"),
            ("d+", "d-"),
            ("USB+", "USB-"),
        ] {
            if let Some(prefix) = name.strip_suffix(pos)
                && let Some(&mate) = ids.get(format!("{prefix}{neg}").as_str())
                && mate != 0
                && !board.pours.contains_key(&mate)
            {
                pairs.push((id, mate));
                break;
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

/// Planar copper only. Use with the DRC open list, not as a delay estimate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairMetrics {
    pub nets: [String; 2],
    pub trace_mm: [f64; 2],
    pub vias: [usize; 2],
    pub parallel_mm: [f64; 2],
}

// Project adjacent same-layer parallel traces onto the reference segment.
// Merge intervals so splitting a trace or overlapping a branch cannot
// count the same reference length twice. 0.30 mm is a reporting threshold,
// not an impedance target or a substitute for the design's clearance.
fn parallel_length(wire: &TrackSegment, mates: &[&TrackSegment], band: (f64, f64)) -> f64 {
    let (dx, dy) = (wire.x1 - wire.x0, wire.y1 - wire.y0);
    let len = dx.hypot(dy);
    if len == 0. {
        return 0.;
    }
    let (ux, uy) = (dx / len, dy / len);
    let project = |x: f64, y: f64| (x - wire.x0) * ux + (y - wire.y0) * uy;
    let mut spans = Vec::new();
    for other in mates {
        if other.layer != wire.layer {
            continue;
        }
        let (dx,dy) = (other.x1 - other.x0, other.y1 - other.y0);
        let length = dx.hypot(dy);
        let cross = dx * uy - dy * ux;
        let normal = (other.x0 - wire.x0) * uy - (other.y0 - wire.y0) * ux;
        let in_band = |n:f64| (band.0..=band.1).contains(&(n.abs() - (wire.width + other.width) / 2.));
        if length == 0. || cross.abs() > 1e-6 * length || !in_band(normal) || !in_band(normal+cross) {
            continue;
        }
        let (a, b) = (project(other.x0, other.y0), project(other.x1, other.y1));
        let (lo, hi) = (a.min(b).max(0.), a.max(b).min(len));
        if lo < hi {
            spans.push((lo, hi));
        }
    }
    spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut end: f64 = 0.;
    let mut total = 0.;
    for (lo, hi) in spans {
        total += (hi - lo.max(end)).max(0.);
        end = end.max(hi);
    }
    total
}

impl PairMetrics {
    pub fn measure(
        board: &Board,
        ids: [u32; 2],
        tracks: &[TrackSegment],
        vias: &[crate::Via],
    ) -> Self {
        Self::in_band(board, ids, tracks, vias, (0., 0.300001))
    }

    /// Same-layer projected overlap within an inclusive edge-gap band in mm.
    pub fn in_band(
        board: &Board,
        ids: [u32; 2],
        tracks: &[TrackSegment],
        vias: &[crate::Via],
        band: (f64, f64),
    ) -> Self {
        let sides = ids.map(|id| tracks.iter().filter(|s| s.net_id == id).collect::<Vec<_>>());
        Self {
            nets: ids.map(|id| board.net_name_by_id[&id].clone()),
            trace_mm: sides
                .each_ref()
                .map(|side| side.iter().map(|s| (s.x1 - s.x0).hypot(s.y1 - s.y0)).sum()),
            vias: ids.map(|id| vias.iter().filter(|v| v.net_id == id).count()),
            parallel_mm: [0, 1].map(|i| {
                sides[i]
                    .iter()
                    .map(|s| parallel_length(s, &sides[1 - i], band))
                    .sum()
            }),
        }
    }
}

/// Adjacent saved pour copper under named pair segments, sampled every
/// 0.1 mm. This is a geometric proxy, not a continuity or impedance test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceCoverage {
    pub reference_net: String,
    pub sampled_mm: f64,
    pub backed_mm: f64,
    pub longest_unbacked_run_mm: f64,
    /// Sum all contiguous unbacked fragments sharing same-layer endpoints.
    /// A branching region includes all arms, not just its longest path.
    #[serde(default)]
    pub largest_unbacked_region_mm: f64,
    /// Per signal layer: (sampled mm, backed mm).
    #[serde(default)]
    pub by_layer: std::collections::BTreeMap<String, (f64,f64)>,
}

pub fn reference_coverage(board: &Board, reference: &str) -> Option<ReferenceCoverage> {
    let pair_ids: HashSet<_> = differential_pairs(board)
        .into_iter()
        .flat_map(|(a, b)| [a, b])
        .collect();
    net_reference_coverage(board, reference, &pair_ids)
}

/// Sample only the requested nets against adjacent saved fills, independent
/// of naming conventions. The caller must refill the candidate first.
pub fn net_reference_coverage(
    board: &Board,
    reference: &str,
    ids: &HashSet<u32>,
) -> Option<ReferenceCoverage> {
    let fills=board.saved_fills();
    coverage_from_fills(board,reference,ids,fills.iter().filter(|(name,_)|name==reference).map(|(_,p)|p))
}

/// Restrict the samples to a caller-selected subset of the refilled polygons.
pub fn coverage_from_fills<'a>(board:&Board, reference:&str, ids:&HashSet<u32>, fills:impl Iterator<Item=&'a crate::board::Pour>) -> Option<ReferenceCoverage> {
    const PITCH: f64 = 0.1;
    if ids.is_empty() {
        return None;
    }
    let layers = &board.copper_layers;
    let origin = (board.outline.x0, board.outline.y0);
    let nx = ((board.outline.width() / PITCH).ceil() as usize).checked_add(1)?;
    let ny = ((board.outline.height() / PITCH).ceil() as usize).checked_add(1)?;
    let area = nx.checked_mul(ny)?;
    let volume = area.checked_mul(layers.len())?;
    if volume > 32_000_000 {
        return None;
    }
    let mut filled = vec![false; volume];
    let mut found = false;
    for polygon in fills {
        if let Some(l) = layers.iter().position(|l| l.name == polygon.layer)
        {
            polygon.rasterize(origin, PITCH, nx, &mut filled[l * area..(l + 1) * area]);
            found = true;
        }
    }
    if !found {
        return None;
    }
    let mut result = ReferenceCoverage {
        reference_net: reference.to_owned(),
        sampled_mm: 0.,
        backed_mm: 0.,
        longest_unbacked_run_mm: 0.,
        largest_unbacked_region_mm: 0.,
        by_layer: Default::default(),
    };
    let mut tails=HashMap::<(u32,usize,i64,i64),f64>::new();
    let mut joins=HashMap::<_,Vec<_>>::new();
    for s in board
        .segments
        .iter()
        .filter(|s| ids.contains(&s.net_id))
    {
        let l = layers.iter().position(|l| l.name == s.layer)?;
        let (dx, dy) = (s.x1 - s.x0, s.y1 - s.y0);
        let length = dx.hypot(dy);
        let samples = (length / PITCH).ceil() as usize;
        if samples == 0 {
            continue;
        }
        let step = length / samples as f64;
        let tally=result.by_layer.entry(s.layer.clone()).or_default();
        let mut unbacked: f64 = 0.;
        let endpoint=|x:f64,y:f64|(s.net_id,l,(x*1e6).round() as i64,(y*1e6).round() as i64);
        let start=endpoint(s.x0,s.y0);
        let end=endpoint(s.x1,s.y1);
        let mut prefix=true;
        for k in 0..samples {
            let t = (k as f64 + 0.5) / samples as f64;
            let x = ((s.x0 + t * dx - origin.0) / PITCH).round() as isize;
            let y = ((s.y0 + t * dy - origin.1) / PITCH).round() as isize;
            let backed = (x as usize) < nx
                && (y as usize) < ny
                && [l.wrapping_sub(1), l + 1]
                    .iter()
                    .any(|&i| i < layers.len() && filled[i * area + y as usize * nx + x as usize]);
            result.sampled_mm += step;
            tally.0+=step;
            if backed {
                tally.1+=step;
                result.backed_mm += step;
                if prefix {
                    *tails.entry(start).or_default()+=unbacked;
                    prefix=false;
                }
                unbacked = 0.;
            } else {
                unbacked += step;
                result.longest_unbacked_run_mm = result.longest_unbacked_run_mm.max(unbacked);
            }
        }
        *tails.entry(end).or_default()+=unbacked;
        if prefix {
            // Entire segment is unbacked. Count its length once, but link
            // both ends even if the adjacent track has reversed orientation.
            tails.entry(start).or_default();
            joins.entry(start).or_default().push(end);
            joins.entry(end).or_default().push(start);
        }
    }
    result.largest_unbacked_region_mm=result.longest_unbacked_run_mm;
    let mut seen=HashSet::new();
    for &seed in tails.keys() {
        let mut pending=vec![seed];
        let mut mm=0.;
        while let Some(p)=pending.pop() {
            if !seen.insert(p) {continue;}
            mm+=tails[&p];
            if let Some(other)=joins.get(&p) {pending.extend(other);}
        }
        result.largest_unbacked_region_mm=result.largest_unbacked_region_mm.max(mm);
    }
    (result.sampled_mm > 0.).then_some(result)
}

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
    pub signal_via_count: usize,
    pub power_via_count: usize,
    pub vias_per_signal_net: f64,
    pub octilinear_length_pct: f64,
    pub off_axis_pad_exits: usize,
    pub peak_congestion: f32,
    #[serde(default)]
    pub pair_candidates: Vec<PairMetrics>,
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
            (
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ),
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
    let octilinear_length_mm: f64 = board
        .segments
        .iter()
        .filter_map(|s| {
            let dx = s.x1 - s.x0;
            let dy = s.y1 - s.y0;
            let len = dx.hypot(dy);
            if len < 1e-5 {
                return None;
            }
            let deg = dy.atan2(dx).to_degrees().rem_euclid(45.0);
            let dist_to_45 = deg.min(45.0 - deg);
            (dist_to_45 <= 1.5).then_some(len)
        })
        .sum();
    let octilinear_length_pct = if routed_length_mm > 1e-6 {
        100.0 * octilinear_length_mm / routed_length_mm
    } else {
        100.0
    };

    // Separate power/zone stitching vias from signal layer-change vias.
    let mut power_via_count = 0usize;
    let mut signal_via_count = 0usize;
    for via in &board.vias {
        let is_power_zone = board.zone_layers_by_net.contains_key(&via.net_id)
            || board
                .net_name_by_id
                .get(&via.net_id)
                .is_some_and(|n| ignored.contains(n.as_str()));
        if is_power_zone {
            power_via_count += 1;
        } else {
            signal_via_count += 1;
        }
    }
    let vias_per_signal_net = if signal_net_count > 0 {
        signal_via_count as f64 / signal_net_count as f64
    } else {
        0.0
    };

    // Count SMD pad exits departing > 12 deg off the pad's long axis.
    let mut off_axis_pad_exits = 0usize;
    for fp in &board.footprints {
        if fp.pads.len() < 4 {
            continue;
        }
        let rad = fp.rot_deg.to_radians();
        for pad in &fp.pads {
            if pad.thru_hole || pad.net_id == 0 {
                continue;
            }
            // Only rectangular/oblong SMD pads have a well-defined long axis.
            if (pad.size_x - pad.size_y).abs() < 0.05 {
                continue;
            }
            let (wx, wy) = fp.pad_world_pos(pad);
            let (lx, ly) = if pad.size_x > pad.size_y {
                (rad.cos(), -rad.sin())
            } else {
                (rad.sin(), rad.cos())
            };
            for seg in &board.segments {
                if seg.net_id != pad.net_id {
                    continue;
                }
                let (dx, dy) = if (seg.x0 - wx).hypot(seg.y0 - wy) < 0.05 {
                    (seg.x1 - seg.x0, seg.y1 - seg.y0)
                } else if (seg.x1 - wx).hypot(seg.y1 - wy) < 0.05 {
                    (seg.x0 - seg.x1, seg.y0 - seg.y1)
                } else {
                    continue;
                };
                let len = dx.hypot(dy);
                if len < 0.05 {
                    continue;
                }
                let cos_a = ((dx * lx + dy * ly) / len).abs().clamp(0.0, 1.0);
                if cos_a.acos().to_degrees() > 12.0 {
                    off_axis_pad_exits += 1;
                }
            }
        }
    }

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
        signal_via_count,
        power_via_count,
        vias_per_signal_net,
        octilinear_length_pct,
        off_axis_pad_exits,
        peak_congestion,
        pair_candidates: differential_pairs(board)
            .into_iter()
            .map(|(a, b)| PairMetrics::measure(board, [a, b], &board.segments, &board.vias))
            .collect(),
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
