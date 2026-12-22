use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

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
            ("_DP", "_DN"),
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
fn parallel_overlap(
    wire: &TrackSegment,
    mates: &[&TrackSegment],
    band: (f64, f64),
) -> (f64, f64) {
    let (dx, dy) = (wire.x1 - wire.x0, wire.y1 - wire.y0);
    let len = dx.hypot(dy);
    if len == 0. {
        return (0., f64::INFINITY);
    }
    let (ux, uy) = (dx / len, dy / len);
    let project = |x: f64, y: f64| (x - wire.x0) * ux + (y - wire.y0) * uy;
    let mut spans = Vec::new();
    let mut min_gap = f64::INFINITY;
    for other in mates {
        if other.layer != wire.layer {
            continue;
        }
        let (dx, dy) = (other.x1 - other.x0, other.y1 - other.y0);
        let length = dx.hypot(dy);
        let cross = dx * uy - dy * ux;
        let normal = (other.x0 - wire.x0) * uy - (other.y0 - wire.y0) * ux;
        let gap = |n: f64| n.abs() - (wire.width + other.width) / 2.;
        let (g0, g1) = (gap(normal), gap(normal + cross));
        if length == 0.
            || cross.abs() > 1e-6 * length
            || !(band.0..=band.1).contains(&g0)
            || !(band.0..=band.1).contains(&g1)
        {
            continue;
        }
        let (a, b) = (project(other.x0, other.y0), project(other.x1, other.y1));
        let (lo, hi) = (a.min(b).max(0.), a.max(b).min(len));
        if lo < hi {
            spans.push((lo, hi));
            min_gap = min_gap.min(g0.min(g1).max(0.));
        }
    }
    spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut end: f64 = 0.;
    let mut total = 0.;
    for (lo, hi) in spans {
        total += (hi - lo.max(end)).max(0.);
        end = end.max(hi);
    }
    (total, min_gap)
}

fn parallel_length(wire: &TrackSegment, mates: &[&TrackSegment], band: (f64, f64)) -> f64 {
    parallel_overlap(wire, mates, band).0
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

fn is_ground_name(name: &str) -> bool {
    let tail = name.rsplit('/').next().unwrap_or(name);
    let u = tail.to_ascii_uppercase();
    matches!(
        u.as_str(),
        "GND"
            | "GNDD"
            | "GNDA"
            | "AGND"
            | "DGND"
            | "PGND"
            | "SGND"
            | "VSS"
            | "AVSS"
            | "DVSS"
            | "CHASSIS"
            | "EARTH"
    )
}

/// Advisory return-path coverage against saved ground fills across all routed
/// non-pour, non-ground signal nets. Returns `None` when the board carries no
/// saved ground fills.
pub fn ground_reference_coverage(board: &Board) -> Option<ReferenceCoverage> {
    let fills = board.saved_fills();
    let mut names = std::collections::BTreeSet::new();
    let mut ref_fills = Vec::new();
    for (name, pour) in &fills {
        if is_ground_name(name) {
            names.insert(name.as_str());
            ref_fills.push(pour);
        }
    }
    if ref_fills.is_empty() {
        return None;
    }
    let ref_label = names.into_iter().collect::<Vec<_>>().join(",");
    let signal_ids: HashSet<u32> = board
        .segments
        .iter()
        .map(|s| s.net_id)
        .filter(|&id| {
            id != 0
                && !board.pours.contains_key(&id)
                && board
                    .net_name_by_id
                    .get(&id)
                    .is_some_and(|n| !is_ground_name(n))
        })
        .collect();
    coverage_from_fills(board, &ref_label, &signal_ids, ref_fills.into_iter())
}

/// Advisory same-layer tight-gap parallel run between two distinct non-pair signal nets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrosstalkRun {
    pub nets: [String; 2],
    pub layer: String,
    pub parallel_mm: f64,
    pub min_gap_mm: f64,
}

struct SegEntry {
    idx: usize,
    net_id: u32,
    bbox: AABB<[f64; 2]>,
}

impl RTreeObject for SegEntry {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        self.bbox
    }
}

/// Report the strongest same-layer parallel coupling candidates between
/// unrelated signal nets (excluding differential pair mates and ground/pour nets).
pub fn crosstalk_runs(
    board: &Board,
    max_gap_mm: f64,
    min_parallel_mm: f64,
    limit: usize,
) -> Vec<CrosstalkRun> {
    let pair_set: HashSet<(u32, u32)> = differential_pairs(board)
        .into_iter()
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    let is_signal = |id: u32| {
        id != 0
            && !board.pours.contains_key(&id)
            && board
                .net_name_by_id
                .get(&id)
                .is_some_and(|n| !is_ground_name(n))
    };
    let mut by_layer: BTreeMap<&str, Vec<&TrackSegment>> = BTreeMap::new();
    for s in &board.segments {
        if is_signal(s.net_id) {
            by_layer.entry(s.layer.as_str()).or_default().push(s);
        }
    }
    let mut scored: Vec<(f64, CrosstalkRun)> = Vec::new();
    for (layer, segs) in by_layer {
        let entries: Vec<SegEntry> = segs
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                let pad = s.width * 0.5;
                SegEntry {
                    idx,
                    net_id: s.net_id,
                    bbox: AABB::from_corners(
                        [s.x0.min(s.x1) - pad, s.y0.min(s.y1) - pad],
                        [s.x0.max(s.x1) + pad, s.y0.max(s.y1) + pad],
                    ),
                }
            })
            .collect();
        let tree = RTree::bulk_load(entries);
        // Group candidate partner segments by (net_a < net_b, seg_a_idx) so
        // each segment's overlapping intervals along its partner net are merged
        // once without double-counting split segments.
        let mut partners: HashMap<(u32, u32, usize), Vec<&TrackSegment>> = HashMap::new();
        for (idx, s) in segs.iter().enumerate() {
            let expand = s.width * 0.5 + max_gap_mm + 1e-6;
            let query = AABB::from_corners(
                [s.x0.min(s.x1) - expand, s.y0.min(s.y1) - expand],
                [s.x0.max(s.x1) + expand, s.y0.max(s.y1) + expand],
            );
            for hit in tree.locate_in_envelope_intersecting(query) {
                if hit.net_id <= s.net_id
                    || pair_set.contains(&(s.net_id.min(hit.net_id), s.net_id.max(hit.net_id)))
                {
                    continue;
                }
                partners
                    .entry((s.net_id, hit.net_id, idx))
                    .or_default()
                    .push(segs[hit.idx]);
            }
        }
        let mut pair_totals: HashMap<(u32, u32), (f64, f64, f64)> = HashMap::new();
        for ((id_a, id_b, seg_idx), mates) in partners {
            let seg = segs[seg_idx];
            // Include touching/overlapping parallel runs (g < 0 clamped to 0).
            let min_band = -(seg.width + mates.iter().map(|m| m.width).fold(0.0_f64, f64::max));
            let (p, g) = parallel_overlap(seg, &mates, (min_band, max_gap_mm + 1e-6));
            if p > 0.0 && g.is_finite() {
                let clamped_g = g.max(0.0);
                let entry = pair_totals
                    .entry((id_a, id_b))
                    .or_insert((0.0, f64::INFINITY, 0.0));
                entry.0 += p;
                entry.1 = entry.1.min(clamped_g);
                entry.2 += p / clamped_g.max(0.05);
            }
        }
        for ((id_a, id_b), (total, min_gap, score)) in pair_totals {
            if total >= min_parallel_mm && min_gap.is_finite() {
                let (Some(na), Some(nb)) = (
                    board.net_name_by_id.get(&id_a),
                    board.net_name_by_id.get(&id_b),
                ) else {
                    continue;
                };
                let mut names = [na.clone(), nb.clone()];
                names.sort();
                scored.push((
                    score,
                    CrosstalkRun {
                        nets: names,
                        layer: layer.to_owned(),
                        parallel_mm: (total * 1000.0).round() / 1000.0,
                        min_gap_mm: (min_gap * 1000.0).round() / 1000.0,
                    },
                ));
            }
        }
    }
    scored.sort_by(|(sa, a), (sb, b)| {
        sb.total_cmp(sa)
            .then_with(|| a.nets.cmp(&b.nets))
            .then_with(|| a.layer.cmp(&b.layer))
    });
    scored.truncate(limit);
    scored.into_iter().map(|(_, r)| r).collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopperHop {
    pub track_mm: f64,
    pub vias: usize,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub via_pour: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReturnHop {
    pub track_mm: f64,
    pub vias: usize,
    pub target: String,
}

/// Advisory supply + return path audit for a candidate bypass capacitor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BypassLoop {
    pub cap: String,
    pub ic: String,
    pub ic_pin: String,
    pub rail: String,
    pub placement_mm: f64,
    pub supply: Option<CopperHop>,
    pub return_path: Option<ReturnHop>,
    pub total_loop_mm: Option<f64>,
    pub total_vias: Option<usize>,
}

type NodeKey = (usize, i64, i64);

#[derive(Clone, Copy)]
struct HeapItem {
    score: f64,
    track_mm: f64,
    vias: usize,
    node: usize,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.total_cmp(&other.score).is_eq()
            && self.vias == other.vias
            && self.node == other.node
    }
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.vias.cmp(&self.vias))
            .then_with(|| self.node.cmp(&other.node))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct NetGraph {
    nodes: Vec<NodeKey>,
    index: HashMap<NodeKey, usize>,
    adj: Vec<Vec<(usize, f64, usize)>>,
    via_nodes: HashSet<usize>,
}

fn pad_sdf_metrics(fp: &crate::Footprint, pad: &crate::Pad, px: f64, py: f64) -> f64 {
    let (wx, wy) = fp.pad_world_pos(pad);
    let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
    let (x, y) = (px - wx, py - wy);
    let r = pad
        .corner_radius
        .min(pad.size_x * 0.5)
        .min(pad.size_y * 0.5)
        .max(0.);
    let dx = ((cos * x - sin * y).abs() - pad.size_x * 0.5 + r).max(0.);
    let dy = ((sin * x + cos * y).abs() - pad.size_y * 0.5 + r).max(0.);
    dx.hypot(dy) - r
}

impl NetGraph {
    fn intern(&mut self, key: NodeKey) -> usize {
        if let Some(&idx) = self.index.get(&key) {
            return idx;
        }
        let idx = self.nodes.len();
        self.nodes.push(key);
        self.adj.push(Vec::new());
        self.index.insert(key, idx);
        idx
    }

    fn build(board: &Board, net_id: u32) -> Self {
        let mut g = Self {
            nodes: Vec::new(),
            index: HashMap::new(),
            adj: Vec::new(),
            via_nodes: HashSet::new(),
        };
        let layer_of = |name: &str| board.copper_layers.iter().position(|l| l.name == name);
        let um = |v: f64| (v * 1e3).round() as i64;
        let segs: Vec<(usize, &TrackSegment)> = board
            .segments
            .iter()
            .filter(|s| s.net_id == net_id)
            .filter_map(|s| Some((layer_of(&s.layer)?, s)))
            .collect();
        for &(l, s) in &segs {
            g.intern((l, um(s.x0), um(s.y0)));
            g.intern((l, um(s.x1), um(s.y1)));
        }
        let nlayers = board.copper_layers.len();
        for v in board.vias.iter().filter(|v| v.net_id == net_id) {
            let (x, y) = (um(v.x), um(v.y));
            let ids: Vec<usize> = (0..nlayers).map(|l| g.intern((l, x, y))).collect();
            for &id in &ids {
                g.via_nodes.insert(id);
            }
            for i in 0..ids.len() {
                for j in i + 1..ids.len() {
                    g.adj[ids[i]].push((ids[j], 0.0, 1));
                    g.adj[ids[j]].push((ids[i], 0.0, 1));
                }
            }
        }
        // Through-hole pads bridge all copper layers with zero via penalty;
        // SMD pads intern their centers so T-junctions landing mid-segment attach.
        for fp in &board.footprints {
            for pad in fp.pads.iter().filter(|p| p.net_id == net_id) {
                let (wx, wy) = fp.pad_world_pos(pad);
                let (x, y) = (um(wx), um(wy));
                if pad.thru_hole {
                    let ids: Vec<usize> = (0..nlayers).map(|l| g.intern((l, x, y))).collect();
                    for i in 0..ids.len() {
                        for j in i + 1..ids.len() {
                            g.adj[ids[i]].push((ids[j], 0.0, 0));
                            g.adj[ids[j]].push((ids[i], 0.0, 0));
                        }
                    }
                } else if nlayers > 0 {
                    let l = match pad.copper_side.unwrap_or(fp.side) {
                        Side::Front => 0,
                        Side::Back => nlayers - 1,
                    };
                    g.intern((l, x, y));
                }
            }
        }
        // Group nodes per layer so segment T-junctions (vias, pads, or track
        // endpoints landing on the interior of a segment) connect cleanly.
        let mut layer_nodes: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); nlayers];
        for (idx, &(l, x_um, y_um)) in g.nodes.iter().enumerate() {
            if l < nlayers {
                layer_nodes[l].push((idx, x_um as f64 * 1e-3, y_um as f64 * 1e-3));
            }
        }
        for (l, s) in segs {
            let a = g.intern((l, um(s.x0), um(s.y0)));
            let b = g.intern((l, um(s.x1), um(s.y1)));
            let (dx, dy) = (s.x1 - s.x0, s.y1 - s.y0);
            let len = dx.hypot(dy);
            if len <= 1e-6 {
                g.adj[a].push((b, 0.0, 0));
                g.adj[b].push((a, 0.0, 0));
                continue;
            }
            let (ux, uy) = (dx / len, dy / len);
            let tol = s.width * 0.5 + 1e-3;
            let (min_x, max_x) = (s.x0.min(s.x1) - tol, s.x0.max(s.x1) + tol);
            let (min_y, max_y) = (s.y0.min(s.y1) - tol, s.y0.max(s.y1) + tol);
            let mut chain = vec![(0.0_f64, a), (len, b)];
            for &(nid, nx, ny) in &layer_nodes[l] {
                if nid == a || nid == b || nx < min_x || nx > max_x || ny < min_y || ny > max_y {
                    continue;
                }
                let rx = nx - s.x0;
                let ry = ny - s.y0;
                let proj = rx * ux + ry * uy;
                let perp = (rx * uy - ry * ux).abs();
                if proj > 1e-4 && proj < len - 1e-4 && perp <= tol {
                    chain.push((proj, nid));
                }
            }
            chain.sort_by(|x, y| x.0.total_cmp(&y.0));
            for pair in chain.windows(2) {
                let seg_len = (pair[1].0 - pair[0].0).max(0.0);
                g.adj[pair[0].1].push((pair[1].1, seg_len, 0));
                g.adj[pair[1].1].push((pair[0].1, seg_len, 0));
            }
        }
        g
    }

    fn pad_nodes(&self, board: &Board, fp: &crate::Footprint, pad: &crate::Pad) -> Vec<usize> {
        let allowed_layer = if pad.thru_hole {
            None
        } else {
            let side = pad.copper_side.unwrap_or(fp.side);
            match side {
                Side::Front => Some(0),
                Side::Back => Some(board.copper_layers.len().saturating_sub(1)),
            }
        };
        let mut out = Vec::new();
        for (idx, &(l, x_um, y_um)) in self.nodes.iter().enumerate() {
            if allowed_layer.is_some_and(|al| al != l) {
                continue;
            }
            let (nx, ny) = (x_um as f64 * 1e-3, y_um as f64 * 1e-3);
            if pad_sdf_metrics(fp, pad, nx, ny) <= 0.05 {
                out.push(idx);
            }
        }
        out
    }

    fn shortest_path(&self, starts: &[usize], goals: &HashSet<usize>) -> Option<(f64, usize, usize)> {
        if starts.is_empty() || goals.is_empty() {
            return None;
        }
        let mut best = vec![f64::INFINITY; self.nodes.len()];
        let mut heap = BinaryHeap::new();
        for &s in starts {
            best[s] = 0.0;
            heap.push(HeapItem {
                score: 0.0,
                track_mm: 0.0,
                vias: 0,
                node: s,
            });
        }
        while let Some(item) = heap.pop() {
            if item.score > best[item.node] {
                continue;
            }
            if goals.contains(&item.node) {
                return Some((item.track_mm, item.vias, item.node));
            }
            for &(next, len, via) in &self.adj[item.node] {
                let track_mm = item.track_mm + len;
                let vias = item.vias + via;
                let score = track_mm + 2.0 * vias as f64;
                if score + 1e-9 < best[next] {
                    best[next] = score;
                    heap.push(HeapItem {
                        score,
                        track_mm,
                        vias,
                        node: next,
                    });
                }
            }
        }
        None
    }
}

fn is_capacitor_refdes(refdes: &str) -> bool {
    let mut chars = refdes.chars();
    matches!(chars.next(), Some('C' | 'c')) && chars.next().is_some_and(|c| c.is_ascii_digit())
}

fn pour_touches(p: &crate::board::Pour, x: f64, y: f64, probe: f64) -> bool {
    if p.contains_disk(x, y, 0.0) {
        return true;
    }
    let d = probe * std::f64::consts::FRAC_1_SQRT_2;
    [
        (probe, 0.0),
        (-probe, 0.0),
        (0.0, probe),
        (0.0, -probe),
        (d, d),
        (d, -d),
        (-d, d),
        (-d, -d),
    ]
    .into_iter()
    .any(|(dx, dy)| p.contains_disk(x + dx, y + dy, 0.0))
}

/// Advisory bypass-capacitor supply and return loop audit (Horowitz & Hill §10.8).
/// Candidate caps are inferred (`C<digits>` 2-pad parts between GND and a rail
/// within 15 mm of an IC power pin); this is diagnostic only, not pass/fail.
pub fn bypass_loops(board: &Board) -> Vec<BypassLoop> {
    let is_gnd = |net_id: u32| {
        board
            .net_name_by_id
            .get(&net_id)
            .is_some_and(|n| is_ground_name(n))
    };
    let ics: Vec<&crate::Footprint> = board
        .footprints
        .iter()
        .filter(|fp| fp.refdes.to_uppercase().starts_with('U') && fp.pads.len() >= 4)
        .collect();
    if ics.is_empty() {
        return Vec::new();
    }
    let fills = board.saved_fills();
    let fills_by_net: HashMap<u32, Vec<&crate::board::Pour>> = {
        let mut map: HashMap<u32, Vec<&crate::board::Pour>> = HashMap::new();
        for (name, pour) in &fills {
            if let Some((&id, _)) = board.net_name_by_id.iter().find(|(_, n)| *n == name) {
                map.entry(id).or_default().push(pour);
            }
        }
        map
    };
    let front_layer = board
        .copper_layers
        .first()
        .map(|l| l.name.as_str())
        .unwrap_or("F.Cu");
    let back_layer = board
        .copper_layers
        .last()
        .map(|l| l.name.as_str())
        .unwrap_or("B.Cu");
    // Use pad half-extent + thermal-relief spoke allowance so KiCad's relief
    // clearance cutout around a pad does not falsely report no pour contact.
    let pad_hits_fill = |fp: &crate::Footprint, pad: &crate::Pad, pours: &[&crate::board::Pour]| {
        if pours.is_empty() {
            return false;
        }
        let (wx, wy) = fp.pad_world_pos(pad);
        let pad_layer = match pad.copper_side.unwrap_or(fp.side) {
            Side::Front => front_layer,
            Side::Back => back_layer,
        };
        let probe = (pad.size_x.max(pad.size_y) * 0.5) + 0.25;
        pours
            .iter()
            .any(|p| (pad.thru_hole || p.layer == pad_layer) && pour_touches(p, wx, wy, probe))
    };
    let mut graphs: HashMap<u32, NetGraph> = HashMap::new();
    let mut results = Vec::new();
    for fp in &board.footprints {
        if !is_capacitor_refdes(&fp.refdes) || fp.pads.len() != 2 {
            continue;
        }
        let (p0, p1) = (&fp.pads[0], &fp.pads[1]);
        let (gnd_pad, rail_pad) = if is_gnd(p0.net_id) && p1.net_id != 0 && !is_gnd(p1.net_id) {
            (p0, p1)
        } else if is_gnd(p1.net_id) && p0.net_id != 0 && !is_gnd(p0.net_id) {
            (p1, p0)
        } else {
            continue;
        };
        let Some(rail_name) = board.net_name_by_id.get(&rail_pad.net_id).cloned() else {
            continue;
        };
        let (rx, ry) = fp.pad_world_pos(rail_pad);
        let mut best: Option<(f64, &crate::Footprint, &crate::Pad)> = None;
        for &ic in &ics {
            for pad in &ic.pads {
                if pad.net_id != rail_pad.net_id {
                    continue;
                }
                let (px, py) = ic.pad_world_pos(pad);
                let d = (rx - px).hypot(ry - py);
                if d < 15.0 && best.is_none_or(|(bd, _, _)| d < bd) {
                    best = Some((d, ic, pad));
                }
            }
        }
        let Some((placement_mm, ic, ic_pad)) = best else {
            continue;
        };
        let rail_pours = fills_by_net
            .get(&rail_pad.net_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let rail_graph = graphs
            .entry(rail_pad.net_id)
            .or_insert_with(|| NetGraph::build(board, rail_pad.net_id));
        let rail_starts = rail_graph.pad_nodes(board, fp, rail_pad);
        let rail_goals: HashSet<usize> = rail_graph
            .pad_nodes(board, ic, ic_pad)
            .into_iter()
            .collect();
        let supply = rail_graph
            .shortest_path(&rail_starts, &rail_goals)
            .map(|(mm, vias, _)| CopperHop {
                track_mm: (mm * 1000.0).round() / 1000.0,
                vias,
                via_pour: false,
            })
            .or_else(|| {
                // Plane-fed supply rail: measure track+vias from cap rail pad
                // to the rail pour + IC rail pad to the rail pour when both
                // reach a saved fill on this rail.
                if rail_pours.is_empty() {
                    return None;
                }
                let fill_nodes: HashSet<usize> = rail_graph
                    .nodes
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &(l, x_um, y_um))| {
                        let lname = &board.copper_layers.get(l)?.name;
                        let (nx, ny) = (x_um as f64 * 1e-3, y_um as f64 * 1e-3);
                        let probe = if rail_graph.via_nodes.contains(&idx) {
                            0.25
                        } else {
                            0.05
                        };
                        rail_pours
                            .iter()
                            .any(|p| p.layer == *lname && pour_touches(p, nx, ny, probe))
                            .then_some(idx)
                    })
                    .collect();
                let cap_leg = if pad_hits_fill(fp, rail_pad, rail_pours) {
                    Some((0.0, 0usize))
                } else {
                    rail_graph
                        .shortest_path(&rail_starts, &fill_nodes)
                        .map(|(mm, v, _)| (mm, v))
                }?;
                let ic_leg = if pad_hits_fill(ic, ic_pad, rail_pours) {
                    Some((0.0, 0usize))
                } else {
                    let ic_starts: Vec<usize> = rail_goals.iter().copied().collect();
                    rail_graph
                        .shortest_path(&ic_starts, &fill_nodes)
                        .map(|(mm, v, _)| (mm, v))
                }?;
                Some(CopperHop {
                    track_mm: ((cap_leg.0 + ic_leg.0) * 1000.0).round() / 1000.0,
                    vias: cap_leg.1 + ic_leg.1,
                    via_pour: true,
                })
            });

        let gnd_pours = fills_by_net
            .get(&gnd_pad.net_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let gnd_graph = graphs
            .entry(gnd_pad.net_id)
            .or_insert_with(|| NetGraph::build(board, gnd_pad.net_id));
        let gnd_starts = gnd_graph.pad_nodes(board, fp, gnd_pad);
        let mut ic_gnd_nodes = HashSet::new();
        for p in ic.pads.iter().filter(|p| p.net_id == gnd_pad.net_id) {
            ic_gnd_nodes.extend(gnd_graph.pad_nodes(board, ic, p));
        }
        let mut fill_nodes = HashSet::new();
        let mut fill_via_nodes = HashSet::new();
        if !gnd_pours.is_empty() {
            for (idx, &(l, x_um, y_um)) in gnd_graph.nodes.iter().enumerate() {
                let Some(layer) = board.copper_layers.get(l) else {
                    continue;
                };
                let (nx, ny) = (x_um as f64 * 1e-3, y_um as f64 * 1e-3);
                let is_via = gnd_graph.via_nodes.contains(&idx);
                let probe = if is_via { 0.25 } else { 0.05 };
                if gnd_pours
                    .iter()
                    .any(|p| p.layer == layer.name && pour_touches(p, nx, ny, probe))
                {
                    if is_via {
                        fill_via_nodes.insert(idx);
                    } else {
                        fill_nodes.insert(idx);
                    }
                }
            }
        }
        let ic_reaches_fill = !gnd_pours.is_empty()
            && (ic
                .pads
                .iter()
                .any(|p| p.net_id == gnd_pad.net_id && pad_hits_fill(ic, p, gnd_pours))
                || {
                    let ic_starts: Vec<usize> = ic_gnd_nodes.iter().copied().collect();
                    let mut plane_goals = fill_nodes.clone();
                    plane_goals.extend(&fill_via_nodes);
                    gnd_graph.shortest_path(&ic_starts, &plane_goals).is_some()
                });
        let return_path = if ic_reaches_fill && pad_hits_fill(fp, gnd_pad, gnd_pours) {
            Some(ReturnHop {
                track_mm: 0.0,
                vias: 0,
                target: "gnd_fill".into(),
            })
        } else {
            let mut all_goals = ic_gnd_nodes.clone();
            // Only treat a GND fill or GND via hitting a fill as a return-path
            // goal when the IC's own GND also reaches that saved ground pour.
            if ic_reaches_fill {
                all_goals.extend(&fill_nodes);
                all_goals.extend(&fill_via_nodes);
            }
            gnd_graph
                .shortest_path(&gnd_starts, &all_goals)
                .map(|(mm, vias, hit)| {
                    let target = if ic_gnd_nodes.contains(&hit) {
                        "ic_gnd_pin"
                    } else if fill_nodes.contains(&hit) {
                        "gnd_fill"
                    } else {
                        "gnd_via"
                    };
                    ReturnHop {
                        track_mm: (mm * 1000.0).round() / 1000.0,
                        vias,
                        target: target.into(),
                    }
                })
        };
        let (total_loop_mm, total_vias) = match (&supply, &return_path) {
            (Some(s), Some(r)) => (
                Some(((s.track_mm + r.track_mm) * 1000.0).round() / 1000.0),
                Some(s.vias + r.vias),
            ),
            _ => (None, None),
        };
        results.push(BypassLoop {
            cap: fp.refdes.clone(),
            ic: ic.refdes.clone(),
            ic_pin: ic_pad.name.clone(),
            rail: rail_name,
            placement_mm: (placement_mm * 1000.0).round() / 1000.0,
            supply,
            return_path,
            total_loop_mm,
            total_vias,
        });
    }
    results.sort_by(|a, b| {
        b.total_loop_mm
            .unwrap_or(-1.0)
            .total_cmp(&a.total_loop_mm.unwrap_or(-1.0))
            .then_with(|| a.cap.cmp(&b.cap))
    });
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usb_pairs_match_dm_and_dn_suffixes() {
        let mut board =
            Board::load(std::path::Path::new("tests/fixtures/bl616-u8.kicad_pcb")).unwrap();
        board.pours.clear();
        board.net_name_by_id = [
            (1, "USB_DP"),
            (2, "USB_DN"),
            (3, "OTG_DP"),
            (4, "OTG_DM"),
            (5, "AUX_DP"),
        ]
        .map(|(id, name)| (id, name.to_owned()))
        .into();
        assert_eq!(differential_pairs(&board), [(1, 2), (3, 4)]);
    }

    #[test]
    fn parallel_length_matches_coverage_oracle_on_overlaps_and_splits() {
        let seg = |x0, y0, x1, y1| TrackSegment {
            x0,
            y0,
            x1,
            y1,
            width: 0.2,
            layer: "F.Cu".into(),
            net_id: 1,
        };
        let wire = seg(0.0, 0.0, 10.0, 0.0);
        // Reversed, overlapping, nested, touching, out-of-band, and wrong-layer mates.
        let m1 = seg(3.0, 0.35, 1.0, 0.35);
        let m2 = seg(2.0, 0.35, 5.0, 0.35);
        let m_nested = seg(2.5, 0.35, 4.0, 0.35);
        let m3 = seg(5.0, 0.35, 6.0, 0.35);
        let m4 = seg(8.0, 0.35, 12.0, 0.35);
        let m_far = seg(0.0, 2.0, 10.0, 2.0);
        let mut m_layer = seg(0.0, 0.35, 10.0, 0.35);
        m_layer.layer = "B.Cu".into();
        let mates = [&m1, &m2, &m_nested, &m3, &m4, &m_far, &m_layer];
        let got = parallel_length(&wire, &mates, (0.0, 0.30));
        // Union of [1, 3], [2, 5], [5, 6], [8, 10] has exact length 7.0.
        assert!((got - 7.0).abs() < 1e-9, "got {got}");
        assert!((0.0..=10.0).contains(&got));
        // Splitting the reference wire must preserve total length.
        let left = seg(0.0, 0.0, 4.0, 0.0);
        let right = seg(4.0, 0.0, 10.0, 0.0);
        let split = parallel_length(&left, &mates, (0.0, 0.30))
            + parallel_length(&right, &mates, (0.0, 0.30));
        assert!((split - got).abs() < 1e-9, "split {split} vs {got}");
    }
}
