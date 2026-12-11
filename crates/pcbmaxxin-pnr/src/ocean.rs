//! Ocean-boiling GPU-native octilinear PCB router:
//!   Stage 1: Deterministic power/GND plane stitching (`fanout.rs`) locked as obstacles.
//!   Stage 2: Parallel-universe coarse 8-direction planar PathFinder (high via cost,
//!            diagonal-crossing prevention, diverse net orderings & layer biases).
//!   Stage 3: Exact `OctiChain` embedding + dynamic 45° bump insertion +
//!            CUDA Simultaneous 45° Offset Push-and-Shove (`run_gpu_octi_shove`).

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::time::Instant;

use pcbmaxxin_core::{Board, Knobs, TrackSegment, Via};
use pcbmaxxin_gpu::{
    GpuOctiShoveProblem, GpuWaveConn, run_gpu_octi_shove, run_gpu_octi_wave_batch,
};
use rayon::prelude::*;
use rstar::{AABB, RTree, RTreeObject};
use serde::Serialize;

use crate::fanout::run_template_fanout;
use crate::octilinear::{OctiChain, all_octilinear};

#[derive(Debug, Clone, Serialize)]
pub struct OceanSummary {
    pub universes: usize,
    pub best_universe: usize,
    pub coarse_pitch_mm: f64,
    pub routed_connections: usize,
    pub failed_connections: usize,
    pub signal_vias: usize,
    pub power_vias: usize,
    pub total_segments: usize,
    pub bumps_inserted: usize,
    pub all_octilinear: bool,
    pub stage2_ms: f64,
    pub gpu_shove_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Copy)]
struct StaticObs {
    x: f32,
    y: f32,
    hw: f32,
    hh: f32,
    layer_mask: u32,
    net_id: u32,
}

#[derive(Clone)]
struct Pin2Pin {
    net_id: u32,
    net_name: String,
    src_xy: (f64, f64),
    dst_xy: (f64, f64),
    src_layers: u32,
    dst_layers: u32,
    hpwl: f64,
}

#[derive(Clone)]
struct UniverseResult {
    universe_id: usize,
    paths: Vec<Vec<(usize, usize, usize)>>,
    unrouted: usize,
    congested: usize,
    vias: usize,
    length_steps: usize,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct HeapItem {
    f: u32,
    g: u32,
    idx: u32,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.cmp(&self.f).then_with(|| other.g.cmp(&self.g))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Run the full Ocean GPU octilinear routing pipeline on `board`.
pub fn run_ocean_routing(
    board: &mut Board,
    knobs: &Knobs,
    universes: usize,
    coarse_pitch_mm: f64,
    shove_iters: u32,
    use_gpu_wave: bool,
) -> OceanSummary {
    let t_total = Instant::now();

    // Capture which copper layers originally carried signal traces (before stripping) and detect
    // any BGA footprints (>= 36 SMD pads on a >= 6x6 2D grid) for 4-layer signal routing & dogbones!
    let orig_seg_layers: HashSet<String> = board
        .segments
        .iter()
        .map(|s| s.layer.clone())
        .collect();
    let bga_refs: HashSet<String> = board
        .footprints
        .iter()
        .filter(|fp| {
            let smd: Vec<(f64, f64)> = fp
                .pads
                .iter()
                .filter(|p| !p.thru_hole)
                .map(|p| fp.pad_world_pos(p))
                .collect();
            if smd.len() < 36 {
                return false;
            }
            let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
            for &(x, y) in &smd {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            let (bw, bh) = (max_x - min_x, max_y - min_y);
            if bw <= 1.0 || bh <= 1.0 {
                return false;
            }
            let interior = smd
                .iter()
                .filter(|&&(x, y)| {
                    x > min_x + 0.15 * bw
                        && x < max_x - 0.15 * bw
                        && y > min_y + 0.15 * bh
                        && y < max_y - 0.15 * bh
                })
                .count();
            interior >= 12
        })
        .map(|fp| fp.refdes.clone())
        .collect();

    // Stage 1: Strip existing routes and place deterministic 0-DRC power stitching + BGA dogbones / IC escapes.
    board.strip_routes();
    let fan = run_template_fanout(board, knobs);
    let plane_nets: HashSet<u32> = board
        .zone_layers_by_net
        .iter()
        .filter(|(_, z_layers)| z_layers.iter().any(|l| l.starts_with("In")) || z_layers.len() >= 2)
        .map(|(&id, _)| id)
        .filter(|&id| id != 0)
        .collect();
    let locked_vias: Vec<Via> = fan.vias;
    let fanout_sig_vias: Vec<Via> = fan.signal_vias;
    let power_stub_count = fan.summary.power_stubs;
    let power_segs: Vec<TrackSegment> = fan.segments.iter().take(power_stub_count).cloned().collect();
    let escape_segs: Vec<TrackSegment> = fan.segments.iter().skip(power_stub_count).cloned().collect();
    let power_vias = locked_vias.len();
    // Map (fp_refdes, pad_name) -> (port_x, port_y, port_layer, escape_seg_idx) for multi-pin nets only.
    let mut pad_count_by_net: HashMap<u32, usize> = HashMap::new();
    for fp in &board.footprints {
        for p in &fp.pads {
            if p.net_id != 0 {
                *pad_count_by_net.entry(p.net_id).or_default() += 1;
            }
        }
    }
    // On fine grids (pitch <= 0.28 mm), route QFP/QFN directly from raw pads so outward stubs
    // never trap pins, while ALWAYS using BGA quadrant dogbone escape ports!
    let use_escape_ports = coarse_pitch_mm > 0.28 || !bga_refs.is_empty();
    let escape_by_pad: HashMap<(&str, &str), (f64, f64, &str, usize)> = if use_escape_ports {
        fan.ports
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                pad_count_by_net.get(&p.net_id).copied().unwrap_or(0) >= 2
                    && (coarse_pitch_mm > 0.28 || bga_refs.contains(&p.fp_refdes))
            })
            .map(|(idx, p)| {
                (
                    (p.fp_refdes.as_str(), p.pad_name.as_str()),
                    (p.x, p.y, p.layer.as_str(), idx),
                )
            })
            .collect()
    } else {
        HashMap::new()
    };

    // Determine signal routing layers: exclude dedicated internal power planes (`kind == "power"`,
    // or internal plane-only zones on non-BGA boards with no existing inner-layer signal routing).
    let plane_layers: HashSet<String> = board
        .zone_layers_by_net
        .values()
        .flatten()
        .filter(|l| l.as_str() != "F.Cu" && l.as_str() != "B.Cu")
        .cloned()
        .collect();
    let allow_inner_signals = !bga_refs.is_empty()
        || orig_seg_layers
            .iter()
            .any(|l| l.as_str() != "F.Cu" && l.as_str() != "B.Cu");
    let mut sig_layers: Vec<String> = board
        .copper_layers
        .iter()
        .filter(|l| {
            if l.name == "F.Cu" || l.name == "B.Cu" {
                return true;
            }
            if l.kind == "power" {
                return false;
            }
            allow_inner_signals || !plane_layers.contains(&l.name)
        })
        .map(|l| l.name.clone())
        .collect();
    if sig_layers.is_empty() {
        sig_layers = vec!["F.Cu".into(), "B.Cu".into()];
    }
    let nlayers = sig_layers.len().min(8);
    let layer_idx_of = |name: &str| -> Option<usize> {
        sig_layers.iter().take(nlayers).position(|l| l == name)
    };
    let all_layers_mask: u32 = (1u32 << nlayers) - 1;

    // Build static obstacle list (pads, drills, keepouts, locked power vias/stubs).
    let mut obstacles: Vec<StaticObs> = Vec::new();
    for fp in &board.footprints {
        let rad = fp.rot_deg.to_radians();
        let rc = rad.cos().abs();
        let rs = rad.sin().abs();
        let smd_mask = 1u32
            << if fp.side == pcbmaxxin_core::Side::Front {
                0
            } else {
                nlayers - 1
            };
        for pad in &fp.pads {
            let (px, py) = fp.pad_world_pos(pad);
            let pw = pad.size_x * rc + pad.size_y * rs;
            let ph = pad.size_x * rs + pad.size_y * rc;
            let mask = if pad.thru_hole { all_layers_mask } else { smd_mask };
            obstacles.push(StaticObs {
                x: px as f32,
                y: py as f32,
                hw: (0.5 * pw) as f32,
                hh: (0.5 * ph) as f32,
                layer_mask: mask,
                net_id: pad.net_id,
            });
        }
    }
    for ko in &board.keepouts {
        if !ko.no_tracks {
            continue;
        }
        let mut mask = 0u32;
        if ko.layers.is_empty() {
            mask = all_layers_mask;
        } else {
            for l in &ko.layers {
                if l == "*.Cu" {
                    mask = all_layers_mask;
                } else if let Some(li) = layer_idx_of(l) {
                    mask |= 1u32 << li;
                }
            }
        }
        if mask != 0 {
            obstacles.push(StaticObs {
                x: (0.5 * (ko.rect.x0 + ko.rect.x1)) as f32,
                y: (0.5 * (ko.rect.y0 + ko.rect.y1)) as f32,
                hw: (0.5 * (ko.rect.x1 - ko.rect.x0)) as f32,
                hh: (0.5 * (ko.rect.y1 - ko.rect.y0)) as f32,
                layer_mask: mask,
                net_id: 0,
            });
        }
    }
    for v in &locked_vias {
        obstacles.push(StaticObs {
            x: v.x as f32,
            y: v.y as f32,
            hw: (0.5 * v.size) as f32,
            hh: (0.5 * v.size) as f32,
            layer_mask: all_layers_mask,
            net_id: v.net_id,
        });
    }
    for v in &fanout_sig_vias {
        if pad_count_by_net.get(&v.net_id).copied().unwrap_or(0) >= 2 {
            obstacles.push(StaticObs {
                x: v.x as f32,
                y: v.y as f32,
                hw: (0.5 * v.size) as f32,
                hh: (0.5 * v.size) as f32,
                layer_mask: all_layers_mask,
                net_id: v.net_id,
            });
        }
    }
    // Keep Stage-1 axial escape stubs in a separate list so Stage 2 uses wire-only
    // inflation (avoiding merging 0.50mm QFP escape ports), while Stage 3 GPU shove sees full boxes.
    let mut escape_obs: Vec<StaticObs> = Vec::new();
    for s in power_segs.iter().chain(
        escape_segs
            .iter()
            .filter(|s| use_escape_ports && pad_count_by_net.get(&s.net_id).copied().unwrap_or(0) >= 2),
    ) {
        if let Some(li) = layer_idx_of(&s.layer) {
            let cx = 0.5 * (s.x0 + s.x1);
            let cy = 0.5 * (s.y0 + s.y1);
            let hw = 0.5 * (s.x1 - s.x0).abs() + 0.5 * s.width;
            let hh = 0.5 * (s.y1 - s.y0).abs() + 0.5 * s.width;
            escape_obs.push(StaticObs {
                x: cx as f32,
                y: cy as f32,
                hw: hw as f32,
                hh: hh as f32,
                layer_mask: 1u32 << li,
                net_id: s.net_id,
            });
        }
    }
    // Sample `Edge.Cuts` segments as hard all-layer obstacles (handles notched/cutout board edges!).
    let edge_cut_margin = 0.45f32;
    for &(ex0, ey0, ex1, ey1) in &board.edge_cuts {
        let len = (ex1 - ex0).hypot(ey1 - ey0);
        if len < 1e-4 {
            continue;
        }
        // Represent horizontal/vertical edge cuts as single exact AABB; diagonals as sampled boxes.
        if (ex0 - ex1).abs() < 1e-3 || (ey0 - ey1).abs() < 1e-3 {
            obstacles.push(StaticObs {
                x: (0.5 * (ex0 + ex1)) as f32,
                y: (0.5 * (ey0 + ey1)) as f32,
                hw: (0.5 * (ex1 - ex0).abs()) as f32 + edge_cut_margin,
                hh: (0.5 * (ey1 - ey0).abs()) as f32 + edge_cut_margin,
                layer_mask: all_layers_mask,
                net_id: 0,
            });
        } else {
            let steps = (len / 0.5).ceil().max(1.0) as usize;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                obstacles.push(StaticObs {
                    x: (ex0 + t * (ex1 - ex0)) as f32,
                    y: (ey0 + t * (ey1 - ey0)) as f32,
                    hw: edge_cut_margin,
                    hh: edge_cut_margin,
                    layer_mask: all_layers_mask,
                    net_id: 0,
                });
            }
        }
    }

    // Build MST pin-to-pin connections for all signal nets + unstitched plane-net SMD pads.
    let ignore_upper: HashSet<String> = knobs
        .route
        .ignore_nets
        .iter()
        .map(|s| s.to_uppercase())
        .collect();

    // Collect already-connected plane-net anchor points (locked stitching vias + thru-hole pads).
    let mut plane_anchors: HashMap<u32, Vec<(f64, f64)>> = HashMap::new();
    for v in &locked_vias {
        plane_anchors.entry(v.net_id).or_default().push((v.x, v.y));
    }
    let stitched_pad_pts: Vec<(u32, f64, f64)> = power_segs
        .iter()
        .flat_map(|s| [(s.net_id, s.x0, s.y0), (s.net_id, s.x1, s.y1)])
        .collect();

    type PadEntry = ((f64, f64), u32);
    let mut pads_by_net: BTreeMap<u32, Vec<PadEntry>> = BTreeMap::new();
    let mut raw_pad_pts: Vec<(u32, f64, f64, u32)> = Vec::new();
    let mut port_to_raw: HashMap<(u32, i32, i32), (f64, f64, u32)> = HashMap::new();
    let mut unstitched_plane_pads: Vec<(u32, String, (f64, f64), u32)> = Vec::new();
    for fp in &board.footprints {
        let smd_mask = 1u32
            << if fp.side == pcbmaxxin_core::Side::Front {
                0
            } else {
                nlayers - 1
            };
        for pad in &fp.pads {
            if pad.net_id == 0 {
                continue;
            }
            let pos = fp.pad_world_pos(pad);
            let mask = if pad.thru_hole { all_layers_mask } else { smd_mask };
            if plane_nets.contains(&pad.net_id) {
                if pad.thru_hole {
                    plane_anchors.entry(pad.net_id).or_default().push(pos);
                } else {
                    let already = stitched_pad_pts.iter().any(|&(nid, sx, sy)| {
                        nid == pad.net_id && (sx - pos.0).hypot(sy - pos.1) < 0.08
                    });
                    if !already {
                        let name = board
                            .net_name_by_id
                            .get(&pad.net_id)
                            .cloned()
                            .unwrap_or_default();
                        unstitched_plane_pads.push((pad.net_id, name, pos, mask));
                    }
                }
                continue;
            }
            if !plane_nets.is_empty()
                && let Some(name) = board.net_name_by_id.get(&pad.net_id)
            {
                let up = name.to_uppercase();
                if ignore_upper.contains(&up) || up == "GND" || up.ends_with("/GND") {
                    continue;
                }
            }
            raw_pad_pts.push((pad.net_id, pos.0, pos.1, mask));
            let (route_pos, route_mask) = if let Some(&(ex, ey, elayer, _)) =
                escape_by_pad.get(&(fp.refdes.as_str(), pad.name.as_str()))
            {
                let emask = if bga_refs.contains(&fp.refdes) {
                    all_layers_mask
                } else {
                    layer_idx_of(elayer).map_or(mask, |li| 1u32 << li)
                };
                let key = (pad.net_id, (ex * 100.0).round() as i32, (ey * 100.0).round() as i32);
                port_to_raw.insert(key, (pos.0, pos.1, mask));
                ((ex, ey), emask)
            } else {
                (pos, mask)
            };
            pads_by_net
                .entry(pad.net_id)
                .or_default()
                .push((route_pos, route_mask));
        }
    }

    let mut conns: Vec<Pin2Pin> = Vec::new();
    // Connect each unstitched plane-net SMD pad to its nearest plane anchor (stitched via or TH pad).
    for (net_id, net_name, pos, mask) in unstitched_plane_pads {
        if let Some(anchors) = plane_anchors.get(&net_id)
            && let Some(&(ax, ay)) = anchors
                .iter()
                .min_by(|a, b| {
                    (a.0 - pos.0)
                        .hypot(a.1 - pos.1)
                        .total_cmp(&(b.0 - pos.0).hypot(b.1 - pos.1))
                })
        {
            let d = (ax - pos.0).hypot(ay - pos.1);
            if d > 0.05 {
                conns.push(Pin2Pin {
                    net_id,
                    net_name,
                    src_xy: pos,
                    dst_xy: (ax, ay),
                    src_layers: mask,
                    dst_layers: all_layers_mask,
                    hpwl: d,
                });
            }
        }
    }
    for (net_id, pins) in &pads_by_net {
        if pins.len() < 2 {
            continue;
        }
        let net_name = board
            .net_name_by_id
            .get(net_id)
            .cloned()
            .unwrap_or_default();
        // Prim's MST over pads of this net.
        let mut in_tree = vec![false; pins.len()];
        in_tree[0] = true;
        for _ in 1..pins.len() {
            let mut best = (f64::INFINITY, 0usize, 0usize);
            for (u, &in_u) in in_tree.iter().enumerate() {
                if !in_u {
                    continue;
                }
                for (v, &in_v) in in_tree.iter().enumerate() {
                    if in_v {
                        continue;
                    }
                    let d = (pins[u].0.0 - pins[v].0.0).hypot(pins[u].0.1 - pins[v].0.1);
                    if d < best.0 {
                        best = (d, u, v);
                    }
                }
            }
            if best.0.is_finite() {
                in_tree[best.2] = true;
                if best.0 > 0.05 {
                    conns.push(Pin2Pin {
                        net_id: *net_id,
                        net_name: net_name.clone(),
                        src_xy: pins[best.1].0,
                        dst_xy: pins[best.2].0,
                        src_layers: pins[best.1].1,
                        dst_layers: pins[best.2].1,
                        hpwl: best.0,
                    });
                }
            }
        }
    }

    // Stage 2: Parallel-Universe Coarse 8-Direction Planar PathFinder.
    let t_s2 = Instant::now();
    let pitch = coarse_pitch_mm.clamp(0.20, 0.80);
    let x0 = board.outline.x0;
    let y0 = board.outline.y0;
    let nx = ((board.outline.width() / pitch).ceil() as usize).max(4);
    let ny = ((board.outline.height() / pitch).ceil() as usize).max(4);
    let n2d = nx * ny;
    let total_cells = n2d * nlayers;

    let to_grid = |xy: (f64, f64)| -> (usize, usize) {
        let gx = (((xy.0 - x0) / pitch).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy = (((xy.1 - y0) / pitch).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        (gx, gy)
    };
    let to_world = |gx: usize, gy: usize| -> (f64, f64) {
        (x0 + gx as f64 * pitch, y0 + gy as f64 * pitch)
    };

    // Static obstacle owner grid: 0 = open, u32::MAX = multi-net/keepout blocked, net_id = owned by that net.
    // Separate `hard_blocked` tracks keepouts & board edges that even pad-exit moves cannot cross.
    let mut static_owner = vec![0u32; total_cells];
    let mut hard_blocked = vec![false; total_cells];
    // Exact cell-center rounded-box distance check (NO floor/ceil over-rasterization!).
    // On 0.50mm QFP/QFN pads (hw=0.15), a trace centered at 0.00 has exact distance 0.35mm > 0.30mm from neighbor at 0.50!
    let pad_inflate = 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm;
    for obs in &obstacles {
        let ox = obs.x as f64;
        let oy = obs.y as f64;
        let ohw = obs.hw as f64;
        let ohh = obs.hh as f64;
        let rx = ohw + pad_inflate;
        let ry = ohh + pad_inflate;
        let gx0 = (((ox - rx - x0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((ox + rx - x0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((oy - ry - y0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((oy + ry - y0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        let is_round_bga = !bga_refs.is_empty() && (ohw - ohh).abs() < 0.01 && ohw <= 0.26;
        // On 0.80mm BGAs with 0.42mm vias + 5-mil trace/clr, the exact midpoint between two vias
        // has 0.00mm margin, so a 0.25mm coarse grid misses the channel unless we relax round-BGA
        // inflation slightly in Stage 2A (GPU shove + 0.0625mm micro-polish centers it afterward!).
        let cur_inflate = if is_round_bga {
            0.5 * knobs.route.trace_width_mm + 0.65 * knobs.route.clearance_mm
        } else {
            pad_inflate
        };
        for gy in gy0..=gy1 {
            let cy = y0 + gy as f64 * pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            for gx in gx0..=gx1 {
                let cx = x0 + gx as f64 * pitch;
                let dist = if is_round_bga {
                    ((cx - ox).hypot(cy - oy) - ohw).max(0.0)
                } else {
                    let ddx = ((cx - ox).abs() - ohw).max(0.0);
                    ddx.hypot(ddy)
                };
                if dist >= cur_inflate {
                    continue;
                }
                for l in 0..nlayers {
                    if (obs.layer_mask & (1u32 << l)) == 0 {
                        continue;
                    }
                    let idx = l * n2d + gy * nx + gx;
                    let cur = static_owner[idx];
                    let next = if obs.net_id == 0 {
                        hard_blocked[idx] = true;
                        u32::MAX
                    } else if cur == 0 || cur == obs.net_id {
                        obs.net_id
                    } else {
                        u32::MAX
                    };
                    static_owner[idx] = next;
                }
            }
        }
    }
    // Rasterize escape stubs with tight wire-only inflation (`0.04 mm`) so adjacent 0.5mm QFP ports stay open.
    for obs in &escape_obs {
        let rx = obs.hw as f64 + 0.04;
        let ry = obs.hh as f64 + 0.04;
        let gx0 = (((obs.x as f64 - rx - x0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((obs.x as f64 + rx - x0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((obs.y as f64 - ry - y0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((obs.y as f64 + ry - y0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        for l in 0..nlayers {
            if (obs.layer_mask & (1u32 << l)) == 0 {
                continue;
            }
            let base = l * n2d;
            for gy in gy0..=gy1 {
                let row = base + gy * nx;
                for gx in gx0..=gx1 {
                    let cur = static_owner[row + gx];
                    if cur == 0 {
                        static_owner[row + gx] = obs.net_id;
                    } else if cur != obs.net_id {
                        static_owner[row + gx] = u32::MAX;
                    }
                }
            }
        }
    }
    // Block board edge border cells (`0.60 mm` edge clearance to satisfy KiCad 0.50 mm rule).
    let edge_cells = ((0.60 / pitch).ceil() as usize).max(1);
    for l in 0..nlayers {
        let base = l * n2d;
        for gy in 0..ny {
            for gx in 0..nx {
                if gx < edge_cells || gx + edge_cells >= nx || gy < edge_cells || gy + edge_cells >= ny {
                    static_owner[base + gy * nx + gx] = u32::MAX;
                    hard_blocked[base + gy * nx + gx] = true;
                }
            }
        }
    }

    // Precompute via-clearance static owner per 2D cell using exact cell-center rounded-box distance!
    // Include `escape_obs` so Stage 2A never drops a via on top of a foreign Stage-1 escape stub!
    let mut via_static_owner = vec![0u32; n2d];
    let via_inflate = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.02;
    for obs in obstacles.iter().chain(escape_obs.iter()) {
        let ox = obs.x as f64;
        let oy = obs.y as f64;
        let ohw = obs.hw as f64;
        let ohh = obs.hh as f64;
        let rx = ohw + via_inflate;
        let ry = ohh + via_inflate;
        let gx0 = (((ox - rx - x0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((ox + rx - x0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((oy - ry - y0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((oy + ry - y0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        let is_drill_or_keepout = obs.net_id == 0 || obs.layer_mask == all_layers_mask;
        let is_round_bga = !bga_refs.is_empty() && (ohw - ohh).abs() < 0.01 && ohw <= 0.26;
        for gy in gy0..=gy1 {
            let cy = y0 + gy as f64 * pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            let row = gy * nx;
            for gx in gx0..=gx1 {
                let cx = x0 + gx as f64 * pitch;
                let dist = if is_round_bga {
                    ((cx - ox).hypot(cy - oy) - ohw).max(0.0)
                } else {
                    let ddx = ((cx - ox).abs() - ohw).max(0.0);
                    ddx.hypot(ddy)
                };
                if dist >= via_inflate {
                    continue;
                }
                let cur = via_static_owner[row + gx];
                let next = if is_drill_or_keepout {
                    u32::MAX
                } else if cur == 0 || cur == obs.net_id {
                    obs.net_id
                } else {
                    u32::MAX
                };
                via_static_owner[row + gx] = next;
            }
        }
    }
    let via_edge = ((0.60 + 0.5 * knobs.route.via_diameter_mm) / pitch).ceil() as usize;
    for gy in 0..ny {
        for gx in 0..nx {
            if gx < via_edge || gx + via_edge >= nx || gy < via_edge || gy + via_edge >= ny {
                via_static_owner[gy * nx + gx] = u32::MAX;
            }
        }
    }
    let via_halo_r2 = {
        let r = (knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.05) / pitch;
        (r * r).ceil() as isize
    };
    let via_halo_cells = (((knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.05) / pitch).ceil() as isize).max(2);
    let via_trace_r = ((0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm) / pitch).ceil() as isize;
    let via_trace_r2 = {
        let r = (0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm) / pitch;
        (r * r).ceil() as isize
    };

    let base_via_cost_mm = knobs.route.via_cost.max(32.0) as f64;
    let num_u = universes.max(1);

    let mut best_universe: UniverseResult = if use_gpu_wave {
        // Run `min(num_u, 4)` GPU batched 8-dir octilinear wavefront universes sequentially on RTX 3090
        // (each universe uses full GPU parallelism across 16-24 nets at once!).
        let gpu_u = num_u.min(3);
        let u_via_steps = ((base_via_cost_mm / pitch) * 10.0).round() as u32;
        (0..gpu_u)
            .map(|u_id| {
                run_gpu_wave_universe(
                    u_id,
                    nx,
                    ny,
                    nlayers,
                    pitch,
                    &static_owner,
                    &hard_blocked,
                    &via_static_owner,
                    via_halo_cells,
                    via_halo_r2,
                    &conns,
                    &to_grid,
                    u_via_steps,
                )
            })
            .min_by_key(|r| (r.unrouted, r.congested, r.vias, r.length_steps, r.universe_id))
            .unwrap()
    } else {
        let u_via_steps = ((base_via_cost_mm / pitch) * 10.0).round() as u32;
        (0..num_u)
            .into_par_iter()
            .map(|u_id| {
                run_single_universe(
                    u_id,
                    nx,
                    ny,
                    nlayers,
                    &static_owner,
                    &hard_blocked,
                    &via_static_owner,
                    via_halo_cells,
                    via_halo_r2,
                    via_trace_r,
                    via_trace_r2,
                    &conns,
                    to_grid,
                    u_via_steps,
                )
            })
            .min_by_key(|r| (r.unrouted, r.congested, r.vias, r.length_steps, r.universe_id))
            .unwrap()
    };

    // Round 2 Failed-Net Promotion: only run if Round 1 left > 6% of connections unrouted.
    if !use_gpu_wave && best_universe.unrouted * 100 > conns.len() * 6 && num_u >= 4 {
        let failed_nets: HashSet<u32> = best_universe
            .paths
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_empty())
            .map(|(ci, _)| conns[ci].net_id)
            .collect();
        let mut perm: Vec<usize> = Vec::with_capacity(conns.len());
        for (ci, c) in conns.iter().enumerate() {
            if failed_nets.contains(&c.net_id) {
                perm.push(ci);
            }
        }
        for (ci, c) in conns.iter().enumerate() {
            if !failed_nets.contains(&c.net_id) {
                perm.push(ci);
            }
        }
        let promoted_conns: Vec<Pin2Pin> = perm.iter().map(|&ci| conns[ci].clone()).collect();
        let r2_u = num_u.min(4);
        let best_r2 = (0..r2_u)
            .into_par_iter()
            .map(|k| {
                let u_via_mm = 28.0 + (k % 4) as f64 * 6.0;
                let u_via_steps = ((u_via_mm / pitch) * 10.0).round() as u32;
                run_single_universe(
                    100 + k,
                    nx,
                    ny,
                    nlayers,
                    &static_owner,
                    &hard_blocked,
                    &via_static_owner,
                    via_halo_cells,
                    via_halo_r2,
                    via_trace_r,
                    via_trace_r2,
                    &promoted_conns,
                    to_grid,
                    u_via_steps,
                )
            })
            .min_by_key(|r| (r.unrouted, r.congested, r.vias, r.length_steps, r.universe_id))
            .unwrap();
        if (best_r2.unrouted, best_r2.congested, best_r2.vias, best_r2.length_steps)
            < (
                best_universe.unrouted,
                best_universe.congested,
                best_universe.vias,
                best_universe.length_steps,
            )
        {
            let mut remapped = vec![Vec::new(); conns.len()];
            for (pi, path) in best_r2.paths.into_iter().enumerate() {
                remapped[perm[pi]] = path;
            }
            best_universe = UniverseResult {
                universe_id: best_r2.universe_id,
                paths: remapped,
                unrouted: best_r2.unrouted,
                congested: best_r2.congested,
                vias: best_r2.vias,
                length_steps: best_r2.length_steps,
            };
        }
    }

    let stage2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;

    // Precompute rectangular SMD pad extents `(net_id, px, py, hw, hh)` so EVERY trace leaves
    // fine-pitch pads dead-center along the pad's long axis past the adjacent pad tip!
    let mut pad_extents: Vec<(u32, f64, f64, f64, f64)> = Vec::new();
    for fp in &board.footprints {
        let rad = fp.rot_deg.to_radians();
        let rc = rad.cos().abs();
        let rs = rad.sin().abs();
        for pad in &fp.pads {
            if pad.thru_hole || pad.net_id == 0 {
                continue;
            }
            let pw = pad.size_x * rc + pad.size_y * rs;
            let ph = pad.size_x * rs + pad.size_y * rc;
            if (ph - pw).abs() > 0.05 {
                let (px, py) = fp.pad_world_pos(pad);
                pad_extents.push((pad.net_id, px, py, 0.5 * pw, 0.5 * ph));
            }
        }
    }

    // Stage 3: Extract single-layer OctiChains + signal vias from Stage 2A, then run
    // Stage 2B fine-pitch (0.25 mm) rescue for any connections that failed on the coarse grid!
    let mut chains: Vec<OctiChain> = Vec::new();
    let mut sig_vias: Vec<Via> = Vec::new();
    let mut seen_vias: HashSet<(u32, i32, i32)> = HashSet::new();
    let mut routed_flags = vec![false; conns.len()];

    for (ci, path) in best_universe.paths.iter().enumerate() {
        if path.is_empty() {
            continue;
        }
        let conn = &conns[ci];
        routed_flags[ci] = true;
        if path.len() == 1 {
            // Same-cell short hop (e.g. QFP escape port to adjacent crystal pad): direct octilinear link.
            let layer_name = sig_layers[path[0].2].clone();
            if let Some(ch) = OctiChain::from_polyline(
                conn.net_id,
                layer_name,
                knobs.route.trace_width_mm,
                &[conn.src_xy, conn.dst_xy],
                0.25,
            ) {
                chains.push(ch);
            }
            continue;
        }
        // Split path at layer transitions (vias).
        let mut run_start = 0usize;
        for k in 1..path.len() {
            if path[k].2 != path[k - 1].2 {
                // Emit chain for `run_start..=k-1` on layer `path[run_start].2`.
                let mut pts = Vec::with_capacity(k - run_start + 2);
                if run_start == 0 {
                    pts.push(conn.src_xy);
                }
                for &(gx, gy, _) in &path[run_start..k] {
                    pts.push(to_world(gx, gy));
                }
                prepend_append_axial_pad_exits(&mut pts, conn.net_id, &pad_extents);
                let layer_name = sig_layers[path[run_start].2].clone();
                if let Some(ch) = OctiChain::from_polyline(
                    conn.net_id,
                    layer_name,
                    knobs.route.trace_width_mm,
                    &pts,
                    0.15,
                ) {
                    chains.push(ch);
                }
                // Place signal via at `path[k - 1]`.
                let (vx, vy) = to_world(path[k - 1].0, path[k - 1].1);
                let vkey = (conn.net_id, (vx * 100.0).round() as i32, (vy * 100.0).round() as i32);
                if seen_vias.insert(vkey) {
                    sig_vias.push(Via {
                        x: vx,
                        y: vy,
                        size: knobs.route.via_diameter_mm,
                        drill: knobs.route.via_drill_mm,
                        net_id: conn.net_id,
                    });
                }
                run_start = k;
            }
        }
        // Final layer run ending at exact `conn.dst_xy`.
        let mut pts = Vec::with_capacity(path.len() - run_start + 2);
        if run_start == 0 {
            pts.push(conn.src_xy);
        }
        for &(gx, gy, _) in &path[run_start..] {
            pts.push(to_world(gx, gy));
        }
        pts.push(conn.dst_xy);
        prepend_append_axial_pad_exits(&mut pts, conn.net_id, &pad_extents);
        let layer_name = sig_layers[path[run_start].2].clone();
        if let Some(ch) = OctiChain::from_polyline(
            conn.net_id,
            layer_name,
            knobs.route.trace_width_mm,
            &pts,
            0.15,
        ) {
            chains.push(ch);
        }
    }

    // Stage 2B: Fast fine-pitch (0.20 mm, 0.15 mm neck-down) rescue for dense QFP/QFN connections!
    let failed_indices: Vec<usize> = (0..conns.len()).filter(|&ci| !routed_flags[ci]).collect();
    if !failed_indices.is_empty() && pitch > 0.24 {
        let f_pitch = 0.20f64;
        let rescue_width = knobs.route.trace_width_mm;
        let fnx = ((board.outline.width() / f_pitch).ceil() as usize).max(4);
        let fny = ((board.outline.height() / f_pitch).ceil() as usize).max(4);
        let fn2d = fnx * fny;
        let ftotal = fn2d * nlayers;
        let f_to_grid = |xy: (f64, f64)| -> (usize, usize) {
            let gx = (((xy.0 - x0) / f_pitch).round() as isize).clamp(0, (fnx - 1) as isize) as usize;
            let gy = (((xy.1 - y0) / f_pitch).round() as isize).clamp(0, (fny - 1) as isize) as usize;
            (gx, gy)
        };
        let f_to_world = |gx: usize, gy: usize| -> (f64, f64) {
            (x0 + gx as f64 * f_pitch, y0 + gy as f64 * f_pitch)
        };

        let mut f_static = vec![0u32; ftotal];
        let mut f_hard = vec![false; ftotal];
        let f_pad_inf = 0.5 * rescue_width + 0.55 * knobs.route.clearance_mm;
        for obs in &obstacles {
            let rx = obs.hw as f64 + f_pad_inf;
            let ry = obs.hh as f64 + f_pad_inf;
            let gx0 = (((obs.x as f64 - rx - x0) / f_pitch).floor() as isize).clamp(0, (fnx - 1) as isize) as usize;
            let gx1 = (((obs.x as f64 + rx - x0) / f_pitch).ceil() as isize).clamp(0, (fnx - 1) as isize) as usize;
            let gy0 = (((obs.y as f64 - ry - y0) / f_pitch).floor() as isize).clamp(0, (fny - 1) as isize) as usize;
            let gy1 = (((obs.y as f64 + ry - y0) / f_pitch).ceil() as isize).clamp(0, (fny - 1) as isize) as usize;
            for l in 0..nlayers {
                if (obs.layer_mask & (1u32 << l)) == 0 {
                    continue;
                }
                let base = l * fn2d;
                for gy in gy0..=gy1 {
                    let row = base + gy * fnx;
                    for gx in gx0..=gx1 {
                        let cur = f_static[row + gx];
                        let next = if obs.net_id == 0 {
                            f_hard[row + gx] = true;
                            u32::MAX
                        } else if cur == 0 || cur == obs.net_id {
                            obs.net_id
                        } else {
                            u32::MAX
                        };
                        f_static[row + gx] = next;
                    }
                }
            }
        }
        // Rasterize already-routed Stage 2A chains onto `f_static` using exact Euclidean circle (0.44 mm).
        for ch in &chains {
            let Some(li) = layer_idx_of(&ch.layer) else { continue; };
            let base = li * fn2d;
            for seg in ch.to_track_segments() {
                let len = (seg.x1 - seg.x0).hypot(seg.y1 - seg.y0);
                let steps = (len / (f_pitch * 0.5)).ceil().max(1.0) as usize;
                for k in 0..=steps {
                    let t = k as f64 / steps as f64;
                    let (cx, cy) = f_to_grid((seg.x0 + t * (seg.x1 - seg.x0), seg.y0 + t * (seg.y1 - seg.y0)));
                    for dy in -2isize..=2 {
                        for dx in -2isize..=2 {
                            if dx * dx + dy * dy > 4 {
                                continue;
                            }
                            let gx = cx as isize + dx;
                            let gy = cy as isize + dy;
                            if gx >= 0 && gx < fnx as isize && gy >= 0 && gy < fny as isize {
                                let idx = base + (gy as usize) * fnx + (gx as usize);
                                let cur = f_static[idx];
                                f_static[idx] = if cur == 0 || cur == seg.net_id { seg.net_id } else { u32::MAX };
                            }
                        }
                    }
                }
            }
        }
        let mut f_via_static = vec![0u32; fn2d];
        let f_via_inf = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.05;
        for obs in obstacles.iter().chain(
            sig_vias.iter().map(|v| {
                // Temporary stack-allocated view handled below.
                let _ = v;
                &obstacles[0]
            }).take(0)
        ) {
            let rx = obs.hw as f64 + f_via_inf;
            let ry = obs.hh as f64 + f_via_inf;
            let gx0 = (((obs.x as f64 - rx - x0) / f_pitch).floor() as isize).clamp(0, (fnx - 1) as isize) as usize;
            let gx1 = (((obs.x as f64 + rx - x0) / f_pitch).ceil() as isize).clamp(0, (fnx - 1) as isize) as usize;
            let gy0 = (((obs.y as f64 - ry - y0) / f_pitch).floor() as isize).clamp(0, (fny - 1) as isize) as usize;
            let gy1 = (((obs.y as f64 + ry - y0) / f_pitch).ceil() as isize).clamp(0, (fny - 1) as isize) as usize;
            let is_drill = obs.net_id == 0 || obs.layer_mask == all_layers_mask;
            for gy in gy0..=gy1 {
                let row = gy * fnx;
                for gx in gx0..=gx1 {
                    let cur = f_via_static[row + gx];
                    f_via_static[row + gx] = if is_drill { u32::MAX } else if cur == 0 || cur == obs.net_id { obs.net_id } else { u32::MAX };
                }
            }
        }
        for v in &sig_vias {
            let rx = 0.5 * v.size + f_via_inf;
            let gx0 = (((v.x - rx - x0) / f_pitch).floor() as isize).clamp(0, (fnx - 1) as isize) as usize;
            let gx1 = (((v.x + rx - x0) / f_pitch).ceil() as isize).clamp(0, (fnx - 1) as isize) as usize;
            let gy0 = (((v.y - rx - y0) / f_pitch).floor() as isize).clamp(0, (fny - 1) as isize) as usize;
            let gy1 = (((v.y + rx - y0) / f_pitch).ceil() as isize).clamp(0, (fny - 1) as isize) as usize;
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    f_via_static[gy * fnx + gx] = u32::MAX;
                    for l in 0..nlayers {
                        let idx = l * fn2d + gy * fnx + gx;
                        let cur = f_static[idx];
                        f_static[idx] = if cur == 0 || cur == v.net_id { v.net_id } else { u32::MAX };
                    }
                }
            }
        }
        let f_edge = ((0.60 / f_pitch).ceil() as usize).max(1);
        for l in 0..nlayers {
            let base = l * fn2d;
            for gy in 0..fny {
                for gx in 0..fnx {
                    if gx < f_edge || gx + f_edge >= fnx || gy < f_edge || gy + f_edge >= fny {
                        f_static[base + gy * fnx + gx] = u32::MAX;
                        f_hard[base + gy * fnx + gx] = true;
                        f_via_static[gy * fnx + gx] = u32::MAX;
                    }
                }
            }
        }

        let failed_conns: Vec<Pin2Pin> = failed_indices.iter().map(|&ci| conns[ci].clone()).collect();
        let f_via_r = (knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.05) / f_pitch;
        let f_via_halo_cells = (f_via_r.ceil() as isize).max(2);
        let f_via_halo_r2 = (f_via_r * f_via_r).ceil() as isize;
        let f_vt_r = ((0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm) / f_pitch).ceil() as isize;
        let f_vt_r2 = {
            let r = (0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm) / f_pitch;
            (r * r).ceil() as isize
        };
        let f_via_cost = ((knobs.route.via_cost.max(15.0) as f64 / f_pitch) * 10.0).round() as u32;

        let rescue = run_single_universe(
            0,
            fnx,
            fny,
            nlayers,
            &f_static,
            &f_hard,
            &f_via_static,
            f_via_halo_cells,
            f_via_halo_r2,
            f_vt_r,
            f_vt_r2,
            &failed_conns,
            f_to_grid,
            f_via_cost,
        );

        for (local_i, path) in rescue.paths.iter().enumerate() {
            if path.is_empty() {
                continue;
            }
            let ci = failed_indices[local_i];
            let conn = &conns[ci];
            routed_flags[ci] = true;
            if path.len() == 1 {
                let layer_name = sig_layers[path[0].2].clone();
                if let Some(ch) = OctiChain::from_polyline(
                    conn.net_id,
                    layer_name,
                    rescue_width,
                    &[conn.src_xy, conn.dst_xy],
                    0.25,
                ) {
                    chains.push(ch);
                }
                continue;
            }
            let mut run_start = 0usize;
            for k in 1..path.len() {
                if path[k].2 != path[k - 1].2 {
                    let mut pts = Vec::with_capacity(k - run_start + 2);
                    if run_start == 0 {
                        pts.push(conn.src_xy);
                    }
                    for &(gx, gy, _) in &path[run_start..k] {
                        pts.push(f_to_world(gx, gy));
                    }
                    prepend_append_axial_pad_exits(&mut pts, conn.net_id, &pad_extents);
                    let layer_name = sig_layers[path[run_start].2].clone();
                    if let Some(ch) = OctiChain::from_polyline(
                        conn.net_id,
                        layer_name,
                        rescue_width,
                        &pts,
                        0.30,
                    ) {
                        chains.push(ch);
                    }
                    let (vx, vy) = f_to_world(path[k - 1].0, path[k - 1].1);
                    let vkey = (conn.net_id, (vx * 100.0).round() as i32, (vy * 100.0).round() as i32);
                    if seen_vias.insert(vkey) {
                        sig_vias.push(Via {
                            x: vx,
                            y: vy,
                            size: knobs.route.via_diameter_mm,
                            drill: knobs.route.via_drill_mm,
                            net_id: conn.net_id,
                        });
                    }
                    run_start = k;
                }
            }
            let mut pts = Vec::with_capacity(path.len() - run_start + 2);
            if run_start == 0 {
                pts.push(conn.src_xy);
            }
            for &(gx, gy, _) in &path[run_start..] {
                pts.push(f_to_world(gx, gy));
            }
            pts.push(conn.dst_xy);
            prepend_append_axial_pad_exits(&mut pts, conn.net_id, &pad_extents);
            let layer_name = sig_layers[path[run_start].2].clone();
            if let Some(ch) = OctiChain::from_polyline(
                conn.net_id,
                layer_name,
                rescue_width,
                &pts,
                0.30,
            ) {
                chains.push(ch);
            }
        }
    }

    // Add escape stubs + signal vias to static obstacle list so GPU shove clears them too.
    let pad_obs_len = obstacles.len();
    obstacles.extend(escape_obs);
    let base_obs_len = obstacles.len();
    let sync_via_obstacles =
        |obstacles: &mut Vec<StaticObs>, sig_vias: &[Via]| {
            obstacles.truncate(base_obs_len);
            for v in sig_vias {
                obstacles.push(StaticObs {
                    x: v.x as f32,
                    y: v.y as f32,
                    hw: (0.5 * v.size) as f32,
                    hh: (0.5 * v.size) as f32,
                    layer_mask: all_layers_mask,
                    net_id: v.net_id,
                });
            }
        };
    sync_via_obstacles(&mut obstacles, &sig_vias);

    // Stage 3A: Octilinear Pull-Tight Shortcut + Redundant-Via Pair Elimination!
    pull_tight_chains(
        &mut chains,
        &obstacles,
        &sig_layers,
        knobs.route.clearance_mm,
    );
    let _vias_removed = eliminate_redundant_vias(
        &mut chains,
        &mut sig_vias,
        &obstacles,
        &sig_layers,
        &raw_pad_pts,
        knobs.route.clearance_mm,
    );
    // Rebuild obstacle list's signal vias to match surviving `sig_vias` after via elimination.
    obstacles.retain(|o| {
        // Keep everything except removed signal vias (re-added cleanly below if needed).
        let _ = o;
        true
    });

    // Dynamic 45° bump insertion: whenever an interior or long segment passes over a
    // foreign static obstacle, insert a 45° bump so the GPU shover can hug around it!
    let mut bumps_inserted = 0usize;
    let clr_req = 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm;
    for chain in &mut chains {
        let Some(li) = layer_idx_of(&chain.layer) else {
            continue;
        };
        let lbit = 1u32 << li;
        let mut s_idx = 0usize;
        let mut chain_bumps = 0usize;
        while s_idx < chain.segs.len() && chain_bumps < 4 {
            let verts = chain.vertices();
            let a = verts[s_idx];
            let b = verts[s_idx + 1];
            let seg_len = (b.0 - a.0).hypot(b.1 - a.1);
            if seg_len < 1.2 || ((s_idx == 0 || s_idx + 1 == chain.segs.len()) && seg_len < 2.2) {
                s_idx += 1;
                continue;
            }
            let min_x = a.0.min(b.0);
            let max_x = a.0.max(b.0);
            let min_y = a.1.min(b.1);
            let max_y = a.1.max(b.1);
            let mut hit_obs: Option<((f64, f64), f64, f64)> = None;
            for obs in &obstacles {
                if (obs.layer_mask & lbit) == 0 || obs.net_id == chain.net_id {
                    continue;
                }
                let ox = obs.x as f64;
                let oy = obs.y as f64;
                let r = obs.hw.max(obs.hh) as f64 + clr_req;
                if ox + r < min_x || ox - r > max_x || oy + r < min_y || oy - r > max_y {
                    continue;
                }
                // Point-to-segment distance.
                let vx = b.0 - a.0;
                let vy = b.1 - a.1;
                let u = (((ox - a.0) * vx + (oy - a.1) * vy) / (seg_len * seg_len)).clamp(0.0, 1.0);
                if u < 0.12 || u > 0.88 {
                    continue;
                }
                let cx = a.0 + u * vx;
                let cy = a.1 + u * vy;
                let dist = (ox - cx).hypot(oy - cy);
                if dist < r {
                    let (nx, ny) = chain.segs[s_idx].heading.normal();
                    let side = if (cx - ox) * nx + (cy - oy) * ny >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    hit_obs = Some(((ox, oy), r.clamp(0.25, 0.7), side));
                    break;
                }
            }
            if let Some((center, span, side)) = hit_obs
                && chain.insert_45_bump(s_idx, center, span, side).is_some()
            {
                bumps_inserted += 1;
                chain_bumps += 1;
                s_idx += 4;
                continue;
            }
            s_idx += 1;
        }
    }

    // Stage 3B: 2-Pass Monotonic GPU Simultaneous 45° Offset Push-and-Shove + Pull-Tight Polish!
    let mut gpu_shove_ms = 0.0;
    if shove_iters > 0 && !chains.is_empty() {
        gpu_shove_ms += run_gpu_shove_pass(
            &mut chains,
            &obstacles,
            board,
            knobs,
            &sig_layers,
            shove_iters,
        );
        pull_tight_chains(
            &mut chains,
            &obstacles,
            &sig_layers,
            knobs.route.clearance_mm,
        );
        gpu_shove_ms += run_gpu_shove_pass(
            &mut chains,
            &obstacles,
            board,
            knobs,
            &sig_layers,
            (shove_iters / 2).max(80),
        );
        let _ = eliminate_redundant_vias(
            &mut chains,
            &mut sig_vias,
            &obstacles,
            &sig_layers,
            &raw_pad_pts,
            knobs.route.clearance_mm,
        );
    }

    // Hard 0-short / 0-crossing commit guard: never emit a chain that physically shorts or
    // crosses another net (prefer unrouted over a short/crossing!).
    prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);

    // Closed-loop rstar clearance polish + 2-cycle Stage 2C True Connected-Component Raw-Pad Rescue!
    if !chains.is_empty() {
        ripup_clearance_violators(
            &mut chains,
            &mut sig_vias,
            &obstacles,
            board,
            knobs,
            &sig_layers,
            all_layers_mask,
            false,
        );
        sync_via_obstacles(&mut obstacles, &sig_vias);

        // 2-tier rescue: Tier 1 (0.25mm) rescues long board-spanning nets (USB, SPI, GPIO),
        // Tier 2 (0.125mm) rescues ultra-tight 0.50mm QFP/QFN pins (U5, U8)!
        for &rescue_pitch in &[0.25f64, 0.125f64] {
            let added = rescue_unconnected_conns(
                &conns,
                &port_to_raw,
                &mut chains,
                &mut sig_vias,
                &obstacles,
                pad_obs_len,
                base_obs_len,
                board,
                knobs,
                &sig_layers,
                all_layers_mask,
                rescue_pitch,
            );
            sync_via_obstacles(&mut obstacles, &sig_vias);
            pull_tight_chains(
                &mut chains,
                &obstacles,
                &sig_layers,
                knobs.route.clearance_mm,
            );
            if shove_iters > 0 {
                gpu_shove_ms += run_gpu_shove_pass(
                    &mut chains,
                    &obstacles,
                    board,
                    knobs,
                    &sig_layers,
                    180,
                );
            }
            let _ = eliminate_redundant_vias(
                &mut chains,
                &mut sig_vias,
                &obstacles,
                &sig_layers,
                &raw_pad_pts,
                knobs.route.clearance_mm,
            );
            sync_via_obstacles(&mut obstacles, &sig_vias);
            prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);
            sync_via_obstacles(&mut obstacles, &sig_vias);
            let _ = added;
        }

        // Final 2-pass post-rescue clearance polish on the RTX 3090!
        let eff_clr = knobs.route.clearance_mm + 0.018;
        for _polish in 0..2 {
            ripup_clearance_violators(
                &mut chains,
                &mut sig_vias,
                &obstacles,
                board,
                knobs,
                &sig_layers,
                all_layers_mask,
                false,
            );
            sync_via_obstacles(&mut obstacles, &sig_vias);
            if shove_iters > 0 {
                gpu_shove_ms += run_gpu_shove_pass(
                    &mut chains,
                    &obstacles,
                    board,
                    knobs,
                    &sig_layers,
                    200,
                );
            }
            prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);
            sync_via_obstacles(&mut obstacles, &sig_vias);
        }
        // Final reconnect pass (2 quick cycles at 0.125mm) + atomic 1-2 blocker ripup-reroute!
        for _rc in 0..2 {
            let final_added = rescue_unconnected_conns(
                &conns,
                &port_to_raw,
                &mut chains,
                &mut sig_vias,
                &obstacles,
                pad_obs_len,
                base_obs_len,
                board,
                knobs,
                &sig_layers,
                all_layers_mask,
                0.125,
            );
            if final_added == 0 {
                break;
            }
            sync_via_obstacles(&mut obstacles, &sig_vias);
            pull_tight_chains(&mut chains, &obstacles, &sig_layers, eff_clr);
            if shove_iters > 0 {
                gpu_shove_ms += run_gpu_shove_pass(
                    &mut chains,
                    &obstacles,
                    board,
                    knobs,
                    &sig_layers,
                    200,
                );
            }
            prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);
            sync_via_obstacles(&mut obstacles, &sig_vias);
        }
        // Straighten off-grid pad-snap exits along each SMD pad's exact long axis (fixes 0.195mm U8/U5/J7 clearance!).
        align_pad_exits(&mut chains, board, &obstacles, &sig_layers, eff_clr);
        // Final monotonic same-layer clearance polish + 45-deg bump insertion + 2-pass single-layer A* via minimizer!
        ripup_clearance_violators(
            &mut chains,
            &mut sig_vias,
            &obstacles,
            board,
            knobs,
            &sig_layers,
            all_layers_mask,
            false,
        );
        sync_via_obstacles(&mut obstacles, &sig_vias);
        let _ = eliminate_redundant_vias(
            &mut chains,
            &mut sig_vias,
            &obstacles,
            &sig_layers,
            &raw_pad_pts,
            eff_clr,
        );
        sync_via_obstacles(&mut obstacles, &sig_vias);
        for _vp in 0..3 {
            let removed = eliminate_vias_single_layer_astar(
                &mut chains,
                &mut sig_vias,
                &obstacles,
                board,
                knobs,
                &sig_layers,
                &raw_pad_pts,
                knobs.route.clearance_mm,
            );
            sync_via_obstacles(&mut obstacles, &sig_vias);
            if removed == 0 {
                break;
            }
        }
        bumps_inserted += insert_clearance_bumps(&mut chains, &obstacles, &sig_layers, eff_clr);
        if shove_iters > 0 {
            gpu_shove_ms += run_gpu_shove_pass(
                &mut chains,
                &obstacles,
                board,
                knobs,
                &sig_layers,
                260,
            );
        }
        prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);
        sync_via_obstacles(&mut obstacles, &sig_vias);
        // Reconnect any chain pruned by `prune_hard_shorts` at 0.125mm, then run atomic 1-2 blocker rescue!
        let post_added = rescue_unconnected_conns(
            &conns,
            &port_to_raw,
            &mut chains,
            &mut sig_vias,
            &obstacles,
            pad_obs_len,
            base_obs_len,
            board,
            knobs,
            &sig_layers,
            all_layers_mask,
            0.125,
        );
        if post_added > 0 {
            sync_via_obstacles(&mut obstacles, &sig_vias);
            prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);
            sync_via_obstacles(&mut obstacles, &sig_vias);
        }
        // Final exact 0.0625mm (8 cells = 0.50mm pitch!) local-window micro-rescue (with 1-2 blocker rip-up!)
        // + 2-pass clearance zeroing!
        let mut micro_rescued = 0usize;
        for _mr in 0..3 {
            let r = micro_rescue_unconnected(
                &conns,
                &port_to_raw,
                &mut chains,
                &mut sig_vias,
                &obstacles,
                base_obs_len,
                board,
                knobs,
                &sig_layers,
                all_layers_mask,
                &pad_extents,
            );
            micro_rescued += r;
            if r < 2 {
                break;
            }
            sync_via_obstacles(&mut obstacles, &sig_vias);
            if shove_iters > 0 {
                gpu_shove_ms += run_gpu_shove_pass(
                    &mut chains,
                    &obstacles,
                    board,
                    knobs,
                    &sig_layers,
                    200,
                );
            }
            prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);
            sync_via_obstacles(&mut obstacles, &sig_vias);
        }
        if post_added > 0 || micro_rescued > 0 {
            let _ = eliminate_vias_single_layer_astar(
                &mut chains,
                &mut sig_vias,
                &obstacles,
                board,
                knobs,
                &sig_layers,
                &raw_pad_pts,
                knobs.route.clearance_mm,
            );
            sync_via_obstacles(&mut obstacles, &sig_vias);
        }
        nudge_violating_vias(
            &mut chains,
            &mut sig_vias,
            &mut obstacles,
            base_obs_len,
            &sig_layers,
            all_layers_mask,
            eff_clr,
        );
        if shove_iters > 0 {
            gpu_shove_ms += run_gpu_shove_pass(
                &mut chains,
                &obstacles,
                board,
                knobs,
                &sig_layers,
                160,
            );
        }
        for _mc in 0..2 {
            zero_clearance_nudge(&mut chains, &obstacles, &sig_layers, eff_clr);
            let fixed = micro_zero_clearance(
                &mut chains,
                &mut sig_vias,
                &obstacles,
                board,
                knobs,
                &sig_layers,
                all_layers_mask,
                &pad_extents,
                eff_clr,
            );
            sync_via_obstacles(&mut obstacles, &sig_vias);
            if fixed == 0 {
                break;
            }
        }
        zero_clearance_nudge(&mut chains, &obstacles, &sig_layers, eff_clr);
        align_pad_exits(&mut chains, board, &obstacles, &sig_layers, eff_clr);
        prune_hard_shorts(&mut chains, &mut sig_vias, &obstacles, &sig_layers, &raw_pad_pts);
        sync_via_obstacles(&mut obstacles, &sig_vias);
    }

    // Emit final copper: locked power fanout + ONLY connected axial escape stubs/dogbone vias + 100%-octilinear signal chains + vias.
    let mut final_segs = power_segs;
    let mut sig_segs = Vec::new();
    for ch in &chains {
        sig_segs.extend(ch.to_track_segments());
    }
    // Keep only axial escape stubs (and their dogbone fanout vias) whose outer port connects to a routed signal segment.
    let routed_endpoints: Vec<(u32, f64, f64)> = sig_segs
        .iter()
        .flat_map(|s| [(s.net_id, s.x0, s.y0), (s.net_id, s.x1, s.y1)])
        .collect();
    if use_escape_ports {
        for es in escape_segs {
            let connected = routed_endpoints.iter().any(|&(nid, x, y)| {
                nid == es.net_id && (x - es.x1).hypot(y - es.y1) < 0.08
            });
            if connected {
                final_segs.push(es);
            }
        }
    }
    let octi_ok = all_octilinear(&sig_segs, 0.05);
    final_segs.extend(sig_segs);

    // Only deduplicate exact co-located vias (< 0.10 mm) AND drop any signal via landing on a
    // same-net through-hole pad (a PTH pad already connects all layers; placing a via on it causes hole_to_hole!).
    let pth_pads: Vec<(u32, f64, f64, f64)> = board
        .footprints
        .iter()
        .flat_map(|fp| {
            fp.pads.iter().filter(|p| p.thru_hole).map(|p| {
                let (px, py) = fp.pad_world_pos(p);
                let d = p.size_x.max(p.size_y);
                (p.net_id, px, py, d)
            })
        })
        .collect();
    let mut final_vias: Vec<Via> = locked_vias;
    let mut dedup_sig_vias: Vec<Via> = Vec::with_capacity(sig_vias.len());
    // Pre-collect per-net copper touchpoints with their layer mask so we never emit a dangling signal via!
    let mut seg_pts_by_net: HashMap<u32, Vec<(f64, f64, u32)>> = HashMap::new();
    for s in &final_segs {
        if let Some(li) = layer_idx_of(&s.layer) {
            let m = 1u32 << li;
            let entry = seg_pts_by_net.entry(s.net_id).or_default();
            entry.push((s.x0, s.y0, m));
            entry.push((s.x1, s.y1, m));
        }
    }
    for v in sig_vias.into_iter().chain(fanout_sig_vias.into_iter().filter(|fv| {
        use_escape_ports
            && routed_endpoints
                .iter()
                .any(|&(nid, x, y)| nid == fv.net_id && (x - fv.x).hypot(y - fv.y) < 0.08)
    })) {
        let mut lmask = 0u32;
        if let Some(pts) = seg_pts_by_net.get(&v.net_id) {
            for &(px, py, m) in pts {
                if (px - v.x).hypot(py - v.y) < 0.5 * v.size + 0.08 {
                    lmask |= m;
                }
            }
        }
        for &(nid, px, py, pm) in &raw_pad_pts {
            if nid == v.net_id && (px - v.x).hypot(py - v.y) < 0.5 * v.size + 0.08 {
                lmask |= pm;
            }
        }
        if lmask.count_ones() < 2 {
            continue;
        }
        let on_same_net_pth = pth_pads.iter().any(|&(nid, px, py, psize)| {
            nid == v.net_id && (px - v.x).hypot(py - v.y) < (0.5 * psize - 0.02).max(0.10)
        });
        if on_same_net_pth {
            continue;
        }
        let dup = final_vias
            .iter()
            .chain(dedup_sig_vias.iter())
            .any(|e| (e.x - v.x).hypot(e.y - v.y) < 0.08);
        if !dup {
            dedup_sig_vias.push(v);
        }
    }
    let signal_vias = dedup_sig_vias.len();
    final_vias.extend(dedup_sig_vias);

    // 4-layer GND return-path stitching: if the board has BOTH an outer-layer GND pour (`F.Cu`)
    // AND an internal GND plane (`In1.Cu`/`In2.Cu`), place safe open-space GND stitching vias
    // (>= 1.2 mm from all pads/keepouts/traces/vias and >= 1.5 mm from Edge.Cuts) so outer GND
    // pour regions are never left as floating RF islands!
    let mut stitch_pwr_vias = 0usize;
    if let Some((&gnd_net, gnd_layers)) = board.zone_layers_by_net.iter().find(|(nid, layers)| {
        let name_is_gnd = board
            .nets
            .iter()
            .find(|n| n.id == **nid)
            .is_some_and(|n| n.name.eq_ignore_ascii_case("GND"));
        name_is_gnd
            && layers.iter().any(|l| l == "F.Cu")
            && layers.iter().any(|l| l != "F.Cu" && l != "B.Cu")
    }) {
        let _ = gnd_layers;
        let step = 3.5f64;
        let mut y = board.outline.y0 + 1.75;
        while y <= board.outline.y1 - 1.75 {
            let mut x = board.outline.x0 + 1.75;
            while x <= board.outline.x1 - 1.75 {
                let inside_ok = board.edge_cuts.is_empty() || {
                    let mut crossings = 0usize;
                    for &(ax, ay, bx, by) in &board.edge_cuts {
                        if (ay > y) != (by > y) {
                            let x_int = ax + (y - ay) * (bx - ax) / (by - ay);
                            if x < x_int {
                                crossings += 1;
                            }
                        }
                    }
                    crossings % 2 == 1
                };
                let edge_ok = board.edge_cuts.iter().all(|&(ax, ay, bx, by)| {
                    seg_box_dist((ax, ay), (bx, by), x, y, x, y) >= 1.00
                });
                let obs_ok = obstacles.iter().all(|o| {
                    let ddx = ((x - o.x as f64).abs() - o.hw as f64).max(0.0);
                    let ddy = ((y - o.y as f64).abs() - o.hh as f64).max(0.0);
                    ddx.hypot(ddy) >= 0.90
                });
                let seg_ok = final_segs.iter().all(|s| {
                    seg_box_dist((s.x0, s.y0), (s.x1, s.y1), x, y, x, y) >= 0.90
                });
                let via_ok = final_vias
                    .iter()
                    .all(|v| (v.x - x).hypot(v.y - y) >= 2.50);
                if inside_ok && edge_ok && obs_ok && seg_ok && via_ok {
                    final_vias.push(Via {
                        x,
                        y,
                        size: knobs.route.via_diameter_mm,
                        drill: knobs.route.via_drill_mm,
                        net_id: gnd_net,
                    });
                    stitch_pwr_vias += 1;
                }
                x += step;
            }
            y += step;
        }
    }
    let power_vias = power_vias + stitch_pwr_vias;

    let total_segments = final_segs.len();
    board.append_routes(final_segs, final_vias);

    let routed_connections = routed_flags.iter().filter(|&&r| r).count();
    let failed_connections = conns.len().saturating_sub(routed_connections);

    OceanSummary {
        universes: num_u,
        best_universe: best_universe.universe_id,
        coarse_pitch_mm: pitch,
        routed_connections,
        failed_connections,
        signal_vias,
        power_vias,
        total_segments,
        bumps_inserted,
        all_octilinear: octi_ok,
        stage2_ms,
        gpu_shove_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
    }
}

/// GPU-accelerated batched 8-direction octilinear wavefront PathFinder universe on RTX 3090
/// with diff-pair parallel ribbon attraction and 1-cell clearance halo for fine grids (0.25 mm).
#[allow(clippy::too_many_arguments)]
fn run_gpu_wave_universe<F>(
    universe_id: usize,
    nx: usize,
    ny: usize,
    nlayers: usize,
    pitch: f64,
    static_owner: &[u32],
    hard_blocked: &[bool],
    via_static_owner: &[u32],
    via_halo_cells: isize,
    via_halo_r2: isize,
    conns: &[Pin2Pin],
    to_grid: &F,
    via_cost_steps: u32,
) -> UniverseResult
where
    F: Fn((f64, f64)) -> (usize, usize),
{
    let n2d = nx * ny;
    let total = n2d * nlayers;
    let fine_grid = pitch <= 0.32;
    // Trace-to-trace clearance halo radius in cells (`1` cell on 0.25mm grid -> 0.50mm pitch).
    let trace_halo_r: isize = if fine_grid { 1 } else { 0 };
    // Via-to-trace clearance halo radius in cells (`2` cells on 0.25mm, `1` cell on 0.42mm).
    let via_trace_r: isize = ((0.60 / pitch).ceil() as isize).clamp(1, 3);
    let via_trace_r2 = via_trace_r * via_trace_r;

    // Pair up differential nets (`_DP`/`_DM`, `TXP`/`TXN`, `RXP`/`RXN`, `_P`/`_N`).
    let mut diff_partner: Vec<Option<usize>> = vec![None; conns.len()];
    for i in 0..conns.len() {
        let Some(key_i) = diff_pair_base(&conns[i].net_name) else {
            continue;
        };
        for j in (i + 1)..conns.len() {
            if let Some(key_j) = diff_pair_base(&conns[j].net_name)
                && key_i == key_j
                && conns[i].net_id != conns[j].net_id
            {
                diff_partner[j] = Some(i);
                break;
            }
        }
    }

    let mut order: Vec<usize> = (0..conns.len()).collect();
    order.sort_by(|&a, &b| {
        net_priority(&conns[a].net_name)
            .cmp(&net_priority(&conns[b].net_name))
            .then_with(|| conns[a].net_name.cmp(&conns[b].net_name))
            .then_with(|| conns[a].hpwl.total_cmp(&conns[b].hpwl))
    });
    let hv_mode = (universe_id % 3) as u32;

    let mut occ_count = vec![0u16; total];
    let mut occ_owner = vec![0u32; total];
    let mut halo_count = vec![0u16; total];
    let mut halo_owner = vec![0u32; total];
    let mut via_occ_count = vec![0u16; n2d];
    let mut via_trace_halo = vec![0u16; n2d];
    let mut via_trace_owner = vec![0u32; n2d];
    let mut hist = vec![0u32; total];
    let mut paths: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); conns.len()];

    let mut cell_cost = vec![0u32; total];
    let mut cell_owner = vec![0u32; total];
    let mut via_owner = vec![0u32; n2d];

    let passes = 14usize;
    let pad_cells = ((12.0 / pitch).ceil() as usize).max(32);

    for pass in 0..passes {
        let hard_planar = pass >= passes - 3;
        let present_pen = 55u32 + (pass as u32) * 45;
        let batch_size = if hard_planar {
            1
        } else if pass < 5 {
            16
        } else {
            6
        };

        // Select connections to route/reroute in this pass.
        let mut active: Vec<usize> = Vec::new();
        for &ci in &order {
            let conn = &conns[ci];
            if pass == 0 || paths[ci].is_empty() {
                active.push(ci);
                continue;
            }
            let clashed = paths[ci].iter().any(|&(gx, gy, l)| {
                let idx = l * n2d + gy * nx + gx;
                let v2 = gy * nx + gx;
                occ_count[idx] > 1
                    || (halo_count[idx] > 0 && halo_owner[idx] != conn.net_id)
                    || (via_trace_halo[v2] > 0 && via_trace_owner[v2] != conn.net_id)
            });
            if clashed {
                active.push(ci);
            }
        }
        if active.is_empty() {
            break;
        }

        for chunk in active.chunks(batch_size) {
            // Rip up all connections in this batch before building the GPU cost grid.
            for &ci in chunk {
                rip_up_gpu_path(
                    &paths[ci],
                    nx,
                    ny,
                    n2d,
                    trace_halo_r,
                    via_trace_r,
                    via_trace_r2,
                    &mut occ_count,
                    &mut occ_owner,
                    &mut halo_count,
                    &mut halo_owner,
                    &mut via_occ_count,
                    &mut via_trace_halo,
                    &mut via_trace_owner,
                );
                paths[ci].clear();
            }

            // Build flat GPU `cell_cost`, `cell_owner`, `via_owner` arrays.
            for idx in 0..total {
                let so = static_owner[idx];
                if hard_blocked[idx] || so == u32::MAX {
                    cell_cost[idx] = u32::MAX;
                    cell_owner[idx] = 0;
                    continue;
                }
                if so != 0 {
                    // Owned by a specific pad net: blocked for all others, free for `so`.
                    cell_cost[idx] = u32::MAX;
                    cell_owner[idx] = so;
                    continue;
                }
                let v2 = idx % n2d;
                let mut c = hist[idx];
                let mut own = 0u32;
                if occ_count[idx] > 0 {
                    own = occ_owner[idx];
                    c = if hard_planar {
                        u32::MAX
                    } else {
                        c.saturating_add(present_pen * (occ_count[idx] as u32))
                    };
                } else if halo_count[idx] > 0 {
                    own = halo_owner[idx];
                    c = if hard_planar {
                        u32::MAX
                    } else {
                        c.saturating_add(present_pen)
                    };
                }
                if via_trace_halo[v2] > 0 && c != u32::MAX {
                    if own == 0 {
                        own = via_trace_owner[v2];
                    }
                    c = if hard_planar {
                        u32::MAX
                    } else {
                        c.saturating_add(present_pen * 2)
                    };
                }
                cell_cost[idx] = c;
                cell_owner[idx] = own;
            }

            // Diff-pair parallel ribbon attraction when routing a single `_N` partner net!
            if chunk.len() == 1
                && let Some(partner_ci) = diff_partner[chunk[0]]
                && !paths[partner_ci].is_empty()
            {
                let partner_net = conns[partner_ci].net_id;
                let mut near_partner = vec![false; n2d];
                for &(px, py, _) in &paths[partner_ci] {
                    for dy in -5isize..=5 {
                        for dx in -5isize..=5 {
                            let gx = px as isize + dx;
                            let gy = py as isize + dy;
                            if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                                near_partner[(gy as usize) * nx + (gx as usize)] = true;
                            }
                        }
                    }
                }
                for l in 0..nlayers {
                    let base = l * n2d;
                    for v2 in 0..n2d {
                        if !near_partner[v2] && cell_cost[base + v2] < u32::MAX - 20 {
                            cell_cost[base + v2] += 6;
                        }
                    }
                }
                let _ = partner_net;
            }

            // Build `via_owner` with Euclidean via-to-via exclusion halo.
            via_owner.copy_from_slice(via_static_owner);
            for vy in 0..ny {
                for vx in 0..nx {
                    if via_occ_count[vy * nx + vx] == 0 {
                        continue;
                    }
                    let x_lo = (vx as isize - via_halo_cells).max(0) as usize;
                    let x_hi = (vx as isize + via_halo_cells).min(nx as isize - 1) as usize;
                    let y_lo = (vy as isize - via_halo_cells).max(0) as usize;
                    let y_hi = (vy as isize + via_halo_cells).min(ny as isize - 1) as usize;
                    for hy in y_lo..=y_hi {
                        let ddy = hy as isize - vy as isize;
                        for hx in x_lo..=x_hi {
                            let ddx = hx as isize - vx as isize;
                            if ddx * ddx + ddy * ddy <= via_halo_r2 {
                                via_owner[hy * nx + hx] = u32::MAX;
                            }
                        }
                    }
                }
            }

            // Allow fine-grid pad-exit cells ONLY for the owning net (never `cell_owner = 0` in multi-net batches!).
            if fine_grid {
                for &ci in chunk {
                    let conn = &conns[ci];
                    let (sx, sy) = to_grid(conn.src_xy);
                    let (tx, ty) = to_grid(conn.dst_xy);
                    for &(px, py) in &[(sx, sy), (tx, ty)] {
                        for l in 0..nlayers {
                            let base = l * n2d;
                            for dy in -2isize..=2 {
                                for dx in -2isize..=2 {
                                    let gx = px as isize + dx;
                                    let gy = py as isize + dy;
                                    if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                                        let idx = base + (gy as usize) * nx + (gx as usize);
                                        if !hard_blocked[idx] && cell_cost[idx] == u32::MAX && occ_count[idx] == 0 {
                                            if chunk.len() == 1 {
                                                cell_cost[idx] = 35;
                                                cell_owner[idx] = conn.net_id;
                                            } else if static_owner[idx] == conn.net_id {
                                                cell_cost[idx] = 0;
                                                cell_owner[idx] = conn.net_id;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let full_board_retry = pass >= 4;
            let gpu_conns: Vec<GpuWaveConn> = chunk
                .iter()
                .map(|&ci| {
                    let conn = &conns[ci];
                    let (sx, sy) = to_grid(conn.src_xy);
                    let (tx, ty) = to_grid(conn.dst_xy);
                    let (bx0, by0, bx1, by1) = if full_board_retry {
                        (0, 0, nx - 1, ny - 1)
                    } else {
                        (
                            sx.min(tx).saturating_sub(pad_cells),
                            sy.min(ty).saturating_sub(pad_cells),
                            (sx.max(tx) + pad_cells).min(nx - 1),
                            (sy.max(ty) + pad_cells).min(ny - 1),
                        )
                    };
                    GpuWaveConn {
                        net_id: conn.net_id,
                        sx: sx as u32,
                        sy: sy as u32,
                        src_mask: conn.src_layers,
                        tx: tx as u32,
                        ty: ty as u32,
                        dst_mask: conn.dst_layers,
                        bx0: bx0 as u32,
                        by0: by0 as u32,
                        bx1: bx1 as u32,
                        by1: by1 as u32,
                    }
                })
                .collect();

            let max_steps = ((nx + ny) as u32).clamp(160, 480);
            let Ok(res) = run_gpu_octi_wave_batch(
                nx as u32,
                ny as u32,
                nlayers as u32,
                via_cost_steps,
                hv_mode,
                &cell_cost,
                &cell_owner,
                &via_owner,
                &gpu_conns,
                max_steps,
            ) else {
                continue;
            };

            for (local_k, &ci) in chunk.iter().enumerate() {
                let raw = &res.paths[local_k];
                if raw.is_empty() {
                    continue;
                }
                let conn = &conns[ci];
                let decoded: Vec<(usize, usize, usize)> = raw
                    .iter()
                    .map(|&gidx| {
                        let u = gidx as usize;
                        let l = u / n2d;
                        let rem = u - l * n2d;
                        let gy = rem / nx;
                        let gx = rem - gy * nx;
                        (gx, gy, l)
                    })
                    .collect();
                commit_gpu_path(
                    &decoded,
                    conn.net_id,
                    nx,
                    ny,
                    n2d,
                    trace_halo_r,
                    via_trace_r,
                    via_trace_r2,
                    &mut occ_count,
                    &mut occ_owner,
                    &mut halo_count,
                    &mut halo_owner,
                    &mut via_occ_count,
                    &mut via_trace_halo,
                    &mut via_trace_owner,
                );
                paths[ci] = decoded;
            }
        }

        // Update PathFinder history on congested cells.
        for idx in 0..total {
            if occ_count[idx] > 1 {
                hist[idx] = hist[idx].saturating_add(25 * (occ_count[idx] as u32 - 1));
            }
        }
    }

    let unrouted = paths.iter().filter(|p| p.is_empty()).count();
    let congested = occ_count.iter().filter(|&&c| c > 1).count();
    let vias: usize = paths
        .iter()
        .map(|p| p.windows(2).filter(|w| w[0].2 != w[1].2).count())
        .sum();
    let length_steps: usize = paths.iter().map(|p| p.len()).sum();

    UniverseResult {
        universe_id,
        paths,
        unrouted,
        congested,
        vias,
        length_steps,
    }
}

#[allow(clippy::too_many_arguments)]
fn rip_up_gpu_path(
    path: &[(usize, usize, usize)],
    nx: usize,
    ny: usize,
    n2d: usize,
    trace_halo_r: isize,
    via_trace_r: isize,
    via_trace_r2: isize,
    occ_count: &mut [u16],
    occ_owner: &mut [u32],
    halo_count: &mut [u16],
    halo_owner: &mut [u32],
    via_occ_count: &mut [u16],
    via_trace_halo: &mut [u16],
    via_trace_owner: &mut [u32],
) {
    for w in path.windows(2) {
        if w[0].2 != w[1].2 {
            let (vx, vy) = (w[0].0, w[0].1);
            let v2 = vy * nx + vx;
            via_occ_count[v2] = via_occ_count[v2].saturating_sub(1);
            for dy in -via_trace_r..=via_trace_r {
                for dx in -via_trace_r..=via_trace_r {
                    if dx * dx + dy * dy > via_trace_r2 {
                        continue;
                    }
                    let hx = vx as isize + dx;
                    let hy = vy as isize + dy;
                    if hx >= 0 && hx < nx as isize && hy >= 0 && hy < ny as isize {
                        let h2 = (hy as usize) * nx + (hx as usize);
                        via_trace_halo[h2] = via_trace_halo[h2].saturating_sub(1);
                        if via_trace_halo[h2] == 0 {
                            via_trace_owner[h2] = 0;
                        }
                    }
                }
            }
        }
    }
    for &(gx, gy, l) in path {
        let base = l * n2d;
        let idx = base + gy * nx + gx;
        occ_count[idx] = occ_count[idx].saturating_sub(1);
        if occ_count[idx] == 0 {
            occ_owner[idx] = 0;
        }
        if trace_halo_r > 0 {
            for dy in -trace_halo_r..=trace_halo_r {
                for dx in -trace_halo_r..=trace_halo_r {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let hx = gx as isize + dx;
                    let hy = gy as isize + dy;
                    if hx >= 0 && hx < nx as isize && hy >= 0 && hy < ny as isize {
                        let hidx = base + (hy as usize) * nx + (hx as usize);
                        halo_count[hidx] = halo_count[hidx].saturating_sub(1);
                        if halo_count[hidx] == 0 {
                            halo_owner[hidx] = 0;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_gpu_path(
    path: &[(usize, usize, usize)],
    net_id: u32,
    nx: usize,
    ny: usize,
    n2d: usize,
    trace_halo_r: isize,
    via_trace_r: isize,
    via_trace_r2: isize,
    occ_count: &mut [u16],
    occ_owner: &mut [u32],
    halo_count: &mut [u16],
    halo_owner: &mut [u32],
    via_occ_count: &mut [u16],
    via_trace_halo: &mut [u16],
    via_trace_owner: &mut [u32],
) {
    for w in path.windows(2) {
        if w[0].2 != w[1].2 {
            let (vx, vy) = (w[0].0, w[0].1);
            let v2 = vy * nx + vx;
            via_occ_count[v2] = via_occ_count[v2].saturating_add(1);
            for dy in -via_trace_r..=via_trace_r {
                for dx in -via_trace_r..=via_trace_r {
                    if dx * dx + dy * dy > via_trace_r2 {
                        continue;
                    }
                    let hx = vx as isize + dx;
                    let hy = vy as isize + dy;
                    if hx >= 0 && hx < nx as isize && hy >= 0 && hy < ny as isize {
                        let h2 = (hy as usize) * nx + (hx as usize);
                        via_trace_halo[h2] = via_trace_halo[h2].saturating_add(1);
                        if via_trace_halo[h2] == 1 {
                            via_trace_owner[h2] = net_id;
                        }
                    }
                }
            }
        }
    }
    for &(gx, gy, l) in path {
        let base = l * n2d;
        let idx = base + gy * nx + gx;
        occ_count[idx] = occ_count[idx].saturating_add(1);
        if occ_count[idx] == 1 {
            occ_owner[idx] = net_id;
        }
        if trace_halo_r > 0 {
            for dy in -trace_halo_r..=trace_halo_r {
                for dx in -trace_halo_r..=trace_halo_r {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let hx = gx as isize + dx;
                    let hy = gy as isize + dy;
                    if hx >= 0 && hx < nx as isize && hy >= 0 && hy < ny as isize {
                        let hidx = base + (hy as usize) * nx + (hx as usize);
                        halo_count[hidx] = halo_count[hidx].saturating_add(1);
                        if halo_count[hidx] == 1 {
                            halo_owner[hidx] = net_id;
                        }
                    }
                }
            }
        }
    }
}

fn diff_pair_base(name: &str) -> Option<String> {
    let u = name.to_uppercase();
    for suffix in ["_DP", "_DM", "_TXP", "_TXN", "_RXP", "_RXN", "_P", "_N", "D+", "D-"] {
        if let Some(base) = u.strip_suffix(suffix)
            && !base.is_empty()
        {
            return Some(base.to_owned());
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn run_single_universe<F>(
    universe_id: usize,
    nx: usize,
    ny: usize,
    nlayers: usize,
    static_owner: &[u32],
    hard_blocked: &[bool],
    via_static_owner: &[u32],
    via_halo_cells: isize,
    via_halo_r2: isize,
    via_trace_r: isize,
    via_trace_r2: isize,
    conns: &[Pin2Pin],
    to_grid: F,
    via_cost_steps: u32,
) -> UniverseResult
where
    F: Fn((f64, f64)) -> (usize, usize),
{
    let n2d = nx * ny;
    let total = n2d * nlayers;
    let mut order: Vec<usize> = (0..conns.len()).collect();
    if universe_id < 100 {
        match universe_id % 5 {
            0 => order.sort_by(|&a, &b| conns[a].hpwl.total_cmp(&conns[b].hpwl)),
            1 => order.sort_by(|&a, &b| conns[b].hpwl.total_cmp(&conns[a].hpwl)),
            2 => order.sort_by(|&a, &b| {
                // Quilter-style Circuit Comprehension ordering: diff-pairs first, then named buses, then by length.
                net_priority(&conns[a].net_name)
                    .cmp(&net_priority(&conns[b].net_name))
                    .then_with(|| conns[a].net_name.cmp(&conns[b].net_name))
                    .then_with(|| conns[a].hpwl.total_cmp(&conns[b].hpwl))
            }),
            3 => order.sort_by(|&a, &b| {
                net_priority(&conns[a].net_name)
                    .cmp(&net_priority(&conns[b].net_name))
                    .then_with(|| conns[a].hpwl.total_cmp(&conns[b].hpwl))
            }),
            _ => {
                // Deterministic LCG shuffle per universe.
                let mut rng = (universe_id as u64 + 1).wrapping_mul(6364136223846793005);
                for i in (1..order.len()).rev() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let j = ((rng >> 33) as usize) % (i + 1);
                    order.swap(i, j);
                }
            }
        }
    }

    // Layer directional bias varies per universe: 0 = H/V, 1 = V/H, 2 = isotropic.
    let hv_mode = universe_id % 3;

    // Occupancy: count of distinct nets using each cell + owner net (for same-net sharing).
    let mut occ_count = vec![0u16; total];
    let mut occ_owner = vec![0u32; total];
    let mut via_occ_count = vec![0u16; n2d];
    let mut via_occ_owner = vec![0u32; n2d];
    // 1-cell trace-clearance halo around every placed signal via (all layers).
    let mut via_trace_halo = vec![0u16; n2d];
    let mut via_trace_owner = vec![0u32; n2d];
    let mut hist = vec![0u32; total];
    let mut paths: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); conns.len()];

    // Scratch buffers for A* (epoch-stamped to avoid clearing every net!).
    let mut g_score = vec![u32::MAX; total];
    let mut parent = vec![u32::MAX; total];
    let mut stamp = vec![0u32; total];
    let mut epoch = 0u32;
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(4096);

    const DIRS: [(isize, isize, u32); 8] = [
        (1, 0, 10),
        (-1, 0, 10),
        (0, 1, 10),
        (0, -1, 10),
        (1, 1, 14),
        (1, -1, 14),
        (-1, 1, 14),
        (-1, -1, 14),
    ];

    let passes = if conns.len() <= 1 {
        1usize
    } else if nx > 500 {
        8usize
    } else if nx >= 330 {
        28usize
    } else {
        22usize
    };
    for pass in 0..passes {
        let hard_planar = passes == 1 || pass >= passes.saturating_sub(4);
        let present_pen = if nx > 500 {
            200u32 + (pass as u32) * 400
        } else {
            50u32 + (pass as u32) * 40
        };
        let mut any_congested = false;

        for &ci in &order {
            let conn = &conns[ci];
            // On pass > 0, rip-up & reroute nets that are unrouted, congested, or have a diagonal/via-halo clash.
            if pass > 0 && !paths[ci].is_empty() {
                let congested = paths[ci].iter().any(|&(gx, gy, l)| {
                    let idx = l * n2d + gy * nx + gx;
                    let v2 = gy * nx + gx;
                    occ_count[idx] > 1
                        || (via_trace_halo[v2] > 0 && via_trace_owner[v2] != conn.net_id)
                }) || paths[ci].windows(2).any(|w| {
                    let (ax, ay, al) = w[0];
                    let (bx, by, bl) = w[1];
                    if al != bl || ax == bx || ay == by {
                        return false;
                    }
                    let c1 = al * n2d + ay * nx + bx;
                    let c2 = al * n2d + by * nx + ax;
                    (occ_count[c1] > 0 && occ_owner[c1] != conn.net_id)
                        || (occ_count[c2] > 0 && occ_owner[c2] != conn.net_id)
                });
                if !congested {
                    continue;
                }
            }
            // Rip up old path + its vias & via-trace halos.
            for w in paths[ci].windows(2) {
                if w[0].2 != w[1].2 {
                    let (vx, vy) = (w[0].0, w[0].1);
                    let v2 = vy * nx + vx;
                    via_occ_count[v2] = via_occ_count[v2].saturating_sub(1);
                    if via_occ_count[v2] == 0 {
                        via_occ_owner[v2] = 0;
                    }
                    for dy in -via_trace_r..=via_trace_r {
                        for dx in -via_trace_r..=via_trace_r {
                            if dx * dx + dy * dy > via_trace_r2 {
                                continue;
                            }
                            let hx = vx as isize + dx;
                            let hy = vy as isize + dy;
                            if hx >= 0 && hx < nx as isize && hy >= 0 && hy < ny as isize {
                                let h2 = (hy as usize) * nx + (hx as usize);
                                via_trace_halo[h2] = via_trace_halo[h2].saturating_sub(1);
                                if via_trace_halo[h2] == 0 {
                                    via_trace_owner[h2] = 0;
                                }
                            }
                        }
                    }
                }
            }
            for &(gx, gy, l) in &paths[ci] {
                let idx = l * n2d + gy * nx + gx;
                occ_count[idx] = occ_count[idx].saturating_sub(1);
                if occ_count[idx] == 0 {
                    occ_owner[idx] = 0;
                }
            }
            paths[ci].clear();

            let (sx, sy) = to_grid(conn.src_xy);
            let (tx, ty) = to_grid(conn.dst_xy);

            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                stamp.fill(0);
                epoch = 1;
            }
            heap.clear();

            for l in 0..nlayers {
                if (conn.src_layers & (1u32 << l)) != 0 {
                    let sidx = l * n2d + sy * nx + sx;
                    stamp[sidx] = epoch;
                    g_score[sidx] = 0;
                    parent[sidx] = u32::MAX;
                    let h = octile_h(sx, sy, tx, ty);
                    heap.push(HeapItem {
                        f: h,
                        g: 0,
                        idx: sidx as u32,
                    });
                }
            }

            let mut found: Option<usize> = None;
            let mut expansions = 0usize;
            while let Some(cur) = heap.pop() {
                let u = cur.idx as usize;
                if cur.g > g_score[u] {
                    continue;
                }
                let l = u / n2d;
                let rem = u - l * n2d;
                let gy = rem / nx;
                let gx = rem - gy * nx;

                if gx == tx && gy == ty && (conn.dst_layers & (1u32 << l)) != 0 {
                    found = Some(u);
                    break;
                }
                expansions += 1;
                let max_exp = if nx > 500 {
                    180_000
                } else if nlayers >= 4 {
                    140_000
                } else {
                    100_000
                };
                if expansions > max_exp {
                    break;
                }

                // 8-direction planar moves.
                for &(dx, dy, base_step) in &DIRS {
                    let ngx = gx as isize + dx;
                    let ngy = gy as isize + dy;
                    if ngx < 0 || ngx >= nx as isize || ngy < 0 || ngy >= ny as isize {
                        continue;
                    }
                    let ngx = ngx as usize;
                    let ngy = ngy as usize;
                    let v = l * n2d + ngy * nx + ngx;

                    // Force strictly axial (0/90-deg) first step out of / into raw pads so traces
                    // never cut diagonally across adjacent 0.50mm QFP/QFN pads!
                    if dx != 0 && dy != 0 {
                        let at_src = gx == sx && gy == sy;
                        let at_dst = ngx == tx && ngy == ty;
                        if at_src || at_dst {
                            continue;
                        }
                    }

                    let is_dst = ngx == tx && ngy == ty;
                    let d_src = ngx.abs_diff(sx).max(ngy.abs_diff(sy));
                    let d_dst = ngx.abs_diff(tx).max(ngy.abs_diff(ty));
                    let near_d = d_src.min(d_dst);
                    let owner = static_owner[v];
                    let mut pad_exit_pen = 0u32;
                    // On fine grids (nx > 500, 0.125mm), allow 4-cell (0.50mm) pad escape for 0.5mm QFPs!
                    let max_near = if nx > 500 {
                        4
                    } else if nx > 320 {
                        3
                    } else {
                        1
                    };
                    if !is_dst && owner != 0 && owner != conn.net_id {
                        if near_d <= max_near && !hard_blocked[v] {
                            pad_exit_pen = 25 * (near_d as u32);
                        } else {
                            continue;
                        }
                    }

                    // Enforce 45° diagonal clearance (prevents both 0.297mm diagonal squeeze AND X-crossings!).
                    let mut diag_pen = 0u32;
                    if dx != 0 && dy != 0 {
                        let c1 = l * n2d + gy * nx + ngx;
                        let c2 = l * n2d + ngy * nx + gx;
                        let clash1 = occ_count[c1] > 0 && occ_owner[c1] != conn.net_id;
                        let clash2 = occ_count[c2] > 0 && occ_owner[c2] != conn.net_id;
                        if clash1 || clash2 {
                            if hard_planar {
                                continue;
                            }
                            diag_pen = if clash1 && clash2 {
                                present_pen * 4
                            } else {
                                present_pen * 2
                            };
                        }
                    }

                    // Enforce 1-cell clearance halo around foreign signal vias!
                    let v2_next = ngy * nx + ngx;
                    let via_halo_clash =
                        via_trace_halo[v2_next] > 0 && via_trace_owner[v2_next] != conn.net_id;
                    if hard_planar && !is_dst && via_halo_clash {
                        continue;
                    }
                    if via_halo_clash {
                        diag_pen = diag_pen.saturating_add(present_pen * 2);
                    }

                    if hard_planar && !is_dst && occ_count[v] > 0 && occ_owner[v] != conn.net_id {
                        continue;
                    }
                    // On fine grids (nx >= 330, pitch <= 0.30mm), enforce 1-cell trace-to-trace
                    // clearance (all 8 neighbors on hard_planar -> >= 0.50mm spacing, 0 Track-Track clearance!).
                    if nx >= 330 && !is_dst && near_d > 2 {
                        let lbase = l * n2d;
                        let mut adj_clash = false;
                        for dy_a in -1isize..=1 {
                            for dx_a in -1isize..=1 {
                                if dx_a == 0 && dy_a == 0 {
                                    continue;
                                }
                                if !hard_planar && dx_a != 0 && dy_a != 0 {
                                    continue;
                                }
                                let ax = ngx as isize + dx_a;
                                let ay = ngy as isize + dy_a;
                                if ax >= 0 && ax < nx as isize && ay >= 0 && ay < ny as isize {
                                    let aidx = lbase + (ay as usize) * nx + (ax as usize);
                                    if occ_count[aidx] > 0 && occ_owner[aidx] != conn.net_id {
                                        adj_clash = true;
                                        break;
                                    }
                                }
                            }
                            if adj_clash {
                                break;
                            }
                        }
                        if adj_clash {
                            if hard_planar {
                                continue;
                            }
                            diag_pen = diag_pen.saturating_add(present_pen);
                        }
                    }

                    // Preferred layer direction bias.
                    let step = match hv_mode {
                        0 => {
                            if (l.is_multiple_of(2) && dy == 0) || (!l.is_multiple_of(2) && dx == 0) {
                                base_step.saturating_sub(1)
                            } else {
                                base_step + 1
                            }
                        }
                        1 => {
                            if (l.is_multiple_of(2) && dx == 0) || (!l.is_multiple_of(2) && dy == 0) {
                                base_step.saturating_sub(1)
                            } else {
                                base_step + 1
                            }
                        }
                        _ => base_step,
                    };

                    let mut cong = hist[v] + diag_pen + pad_exit_pen;
                    if occ_count[v] > 0 && occ_owner[v] != conn.net_id {
                        cong += present_pen * (occ_count[v] as u32);
                    }
                    let ng = cur.g.saturating_add(step).saturating_add(cong);
                    if stamp[v] != epoch || ng < g_score[v] {
                        stamp[v] = epoch;
                        g_score[v] = ng;
                        parent[v] = u as u32;
                        let h = octile_h(ngx, ngy, tx, ty);
                        // Weighted A* on fine rescue grids (nx > 320) slices across long detours 20x faster!
                        let wh = if nx > 500 {
                            h.saturating_mul(9) / 5
                        } else if nx > 320 {
                            h.saturating_mul(3) / 2
                        } else {
                            h
                        };
                        heap.push(HeapItem {
                            f: ng.saturating_add(wh),
                            g: ng,
                            idx: v as u32,
                        });
                    }
                }

                // Via layer transition (high unclamped via cost + strict via-pad & via-via halo!).
                if nlayers > 1 {
                    let v2 = gy * nx + gx;
                    let vown = via_static_owner[v2];
                    let mut via_ok = vown == 0 || vown == conn.net_id;
                    if via_ok {
                        // Euclidean circle check for via-to-via halo against ALL placed signal vias.
                        let x_lo = (gx as isize - via_halo_cells).max(0) as usize;
                        let x_hi = (gx as isize + via_halo_cells).min(nx as isize - 1) as usize;
                        let y_lo = (gy as isize - via_halo_cells).max(0) as usize;
                        let y_hi = (gy as isize + via_halo_cells).min(ny as isize - 1) as usize;
                        'halo: for hy in y_lo..=y_hi {
                            let ddy = hy as isize - gy as isize;
                            let hrow = hy * nx;
                            for hx in x_lo..=x_hi {
                                let ddx = hx as isize - gx as isize;
                                if ddx * ddx + ddy * ddy <= via_halo_r2 && via_occ_count[hrow + hx] > 0 {
                                    via_ok = false;
                                    break 'halo;
                                }
                            }
                        }
                    }
                    // Also check Euclidean `via_trace_r` neighbor circle for foreign traces on all layers!
                    if via_ok && hard_planar {
                        'vtrace: for nl in 0..nlayers {
                            let lbase = nl * n2d;
                            for dy in -via_trace_r..=via_trace_r {
                                for dx in -via_trace_r..=via_trace_r {
                                    if dx * dx + dy * dy > via_trace_r2 {
                                        continue;
                                    }
                                    let hx = gx as isize + dx;
                                    let hy = gy as isize + dy;
                                    if hx >= 0 && hx < nx as isize && hy >= 0 && hy < ny as isize {
                                        let idx = lbase + (hy as usize) * nx + (hx as usize);
                                        if occ_count[idx] > 0 && occ_owner[idx] != conn.net_id {
                                            via_ok = false;
                                            break 'vtrace;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if via_ok {
                        for nl in 0..nlayers {
                            if nl == l {
                                continue;
                            }
                            let v = nl * n2d + gy * nx + gx;
                            if hard_planar && occ_count[v] > 0 && occ_owner[v] != conn.net_id {
                                continue;
                            }
                            let mut cong = hist[v];
                            if occ_count[v] > 0 && occ_owner[v] != conn.net_id {
                                cong += present_pen * (occ_count[v] as u32);
                            }
                            let ng = cur.g.saturating_add(via_cost_steps).saturating_add(cong);
                            if stamp[v] != epoch || ng < g_score[v] {
                                stamp[v] = epoch;
                                g_score[v] = ng;
                                parent[v] = u as u32;
                                let h = octile_h(gx, gy, tx, ty);
                                heap.push(HeapItem {
                                    f: ng.saturating_add(h),
                                    g: ng,
                                    idx: v as u32,
                                });
                            }
                        }
                    }
                }
            }

            if let Some(goal) = found {
                let mut rev = Vec::new();
                let mut cur = goal;
                while cur != u32::MAX as usize {
                    let l = cur / n2d;
                    let rem = cur - l * n2d;
                    let gy = rem / nx;
                    let gx = rem - gy * nx;
                    rev.push((gx, gy, l));
                    let p = parent[cur];
                    if p == u32::MAX {
                        break;
                    }
                    cur = p as usize;
                }
                rev.reverse();
                for w in rev.windows(2) {
                    if w[0].2 != w[1].2 {
                        let (vx, vy) = (w[0].0, w[0].1);
                        let v2 = vy * nx + vx;
                        via_occ_count[v2] = via_occ_count[v2].saturating_add(1);
                        if via_occ_count[v2] == 1 {
                            via_occ_owner[v2] = conn.net_id;
                        }
                        for dy in -via_trace_r..=via_trace_r {
                            for dx in -via_trace_r..=via_trace_r {
                                if dx * dx + dy * dy > via_trace_r2 {
                                    continue;
                                }
                                let hx = vx as isize + dx;
                                let hy = vy as isize + dy;
                                if hx >= 0 && hx < nx as isize && hy >= 0 && hy < ny as isize {
                                    let h2 = (hy as usize) * nx + (hx as usize);
                                    via_trace_halo[h2] = via_trace_halo[h2].saturating_add(1);
                                    if via_trace_halo[h2] == 1 {
                                        via_trace_owner[h2] = conn.net_id;
                                    }
                                }
                            }
                        }
                    }
                }
                for &(gx, gy, l) in &rev {
                    let idx = l * n2d + gy * nx + gx;
                    occ_count[idx] = occ_count[idx].saturating_add(1);
                    if occ_count[idx] == 1 {
                        occ_owner[idx] = conn.net_id;
                    } else {
                        any_congested = true;
                    }
                }
                paths[ci] = rev;
            }
        }

        // Update history cost on congested cells.
        let mut congested_cells = 0usize;
        for idx in 0..total {
            if occ_count[idx] > 1 {
                hist[idx] = hist[idx].saturating_add(20 * (occ_count[idx] as u32 - 1));
                congested_cells += 1;
            }
        }
        if !any_congested && congested_cells == 0 {
            break;
        }
    }

    let unrouted = paths.iter().filter(|p| p.len() < 2).count();
    let congested = occ_count.iter().filter(|&&c| c > 1).count();
    let vias: usize = paths
        .iter()
        .map(|p| p.windows(2).filter(|w| w[0].2 != w[1].2).count())
        .sum();
    let length_steps: usize = paths.iter().map(|p| p.len()).sum();

    UniverseResult {
        universe_id,
        paths,
        unrouted,
        congested,
        vias,
        length_steps,
    }
}

#[inline]
fn octile_h(gx: usize, gy: usize, tx: usize, ty: usize) -> u32 {
    let dx = gx.abs_diff(tx) as u32;
    let dy = gy.abs_diff(ty) as u32;
    let dmin = dx.min(dy);
    let dmax = dx.max(dy);
    14 * dmin + 10 * (dmax - dmin)
}

fn run_gpu_shove_pass(
    chains: &mut [OctiChain],
    obstacles: &[StaticObs],
    board: &Board,
    knobs: &Knobs,
    sig_layers: &[String],
    shove_iters: u32,
) -> f64 {
    let eff_clr = knobs.route.clearance_mm + 0.018;
    let mut prob = GpuOctiShoveProblem {
        x0: board.outline.x0 as f32,
        y0: board.outline.y0 as f32,
        x1: board.outline.x1 as f32,
        y1: board.outline.y1 as f32,
        chain_seg_start: Vec::with_capacity(chains.len()),
        chain_seg_count: Vec::with_capacity(chains.len()),
        chain_sx: Vec::with_capacity(chains.len()),
        chain_sy: Vec::with_capacity(chains.len()),
        chain_ex: Vec::with_capacity(chains.len()),
        chain_ey: Vec::with_capacity(chains.len()),
        seg_chain: Vec::new(),
        seg_heading: Vec::new(),
        seg_sign: Vec::new(),
        seg_pinned: Vec::new(),
        seg_layer: Vec::new(),
        seg_net: Vec::new(),
        seg_width: Vec::new(),
        seg_offset: Vec::new(),
        obs_x: obstacles.iter().map(|o| o.x).collect(),
        obs_y: obstacles.iter().map(|o| o.y).collect(),
        obs_hw: obstacles.iter().map(|o| o.hw).collect(),
        obs_hh: obstacles.iter().map(|o| o.hh).collect(),
        obs_layer_mask: obstacles.iter().map(|o| o.layer_mask).collect(),
        obs_net: obstacles.iter().map(|o| o.net_id).collect(),
        clearance: eff_clr as f32,
        edge_clearance: 0.60,
        iterations: shove_iters,
    };

    for (ci, ch) in chains.iter().enumerate() {
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        prob.chain_seg_start.push(prob.seg_offset.len() as u32);
        prob.chain_seg_count.push(ch.segs.len() as u32);
        prob.chain_sx.push(ch.start.0 as f32);
        prob.chain_sy.push(ch.start.1 as f32);
        prob.chain_ex.push(ch.end.0 as f32);
        prob.chain_ey.push(ch.end.1 as f32);
        for s in &ch.segs {
            prob.seg_chain.push(ci as u32);
            prob.seg_heading.push(s.heading as u32);
            prob.seg_sign.push(s.sign as i32);
            prob.seg_pinned.push(u32::from(s.pinned));
            prob.seg_layer.push(li);
            prob.seg_net.push(ch.net_id);
            prob.seg_width.push(ch.width as f32);
            prob.seg_offset.push(s.offset as f32);
        }
    }

    if let Ok(res) = run_gpu_octi_shove(&prob) {
        // Monotonic per-chain acceptance: only commit a chain's GPU-shoved offsets if its
        // exact `rstar` clearance/short violation score does not worsen!
        let before_chains: Vec<OctiChain> = chains.to_vec();
        let before_scores = chain_violation_scores(&before_chains, obstacles, sig_layers, eff_clr);

        let mut cursor = 0usize;
        for ch in chains.iter_mut() {
            for s in &mut ch.segs {
                if !s.pinned {
                    s.offset = res.seg_offset[cursor] as f64;
                }
                cursor += 1;
            }
            ch.cleanup();
        }

        let after_scores = chain_violation_scores(chains, obstacles, sig_layers, eff_clr);
        for (ci, ch) in chains.iter_mut().enumerate() {
            if after_scores[ci] > before_scores[ci] + 1e-4 {
                *ch = before_chains[ci].clone();
            }
        }
        res.kernel_ms
    } else {
        0.0
    }
}

/// Compute per-chain exact `rstar` violation penalty (shorts/crossings weighted 10x).
fn chain_violation_scores(
    chains: &[OctiChain],
    obstacles: &[StaticObs],
    sig_layers: &[String],
    clearance_mm: f64,
) -> Vec<f64> {
    let obs_items: Vec<ObsTreeItem> = obstacles
        .iter()
        .map(|o| ObsTreeItem {
            x0: (o.x - o.hw) as f64,
            y0: (o.y - o.hh) as f64,
            x1: (o.x + o.hw) as f64,
            y1: (o.y + o.hh) as f64,
            layer_mask: o.layer_mask,
            net_id: o.net_id,
        })
        .collect();
    let obs_tree = RTree::bulk_load(obs_items);

    let mut seg_items: Vec<SegTreeItem> = Vec::new();
    for (ci, ch) in chains.iter().enumerate() {
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        let verts = ch.vertices();
        for w in verts.windows(2) {
            seg_items.push(SegTreeItem {
                ax: w[0].0,
                ay: w[0].1,
                bx: w[1].0,
                by: w[1].1,
                half_w: 0.5 * ch.width,
                layer: li,
                net_id: ch.net_id,
                chain_id: ci,
            });
        }
    }
    let seg_tree = RTree::bulk_load(seg_items);

    chains
        .iter()
        .enumerate()
        .map(|(ci, ch)| {
            let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
            let lbit = 1u32 << li;
            let hw = 0.5 * ch.width;
            let obs_req = hw + clearance_mm;
            let mut score = 0.0;
            for w in ch.vertices().windows(2) {
                let (a, b) = (w[0], w[1]);
                let env = AABB::from_corners(
                    [a.0.min(b.0) - obs_req, a.1.min(b.1) - obs_req],
                    [a.0.max(b.0) + obs_req, a.1.max(b.1) + obs_req],
                );
                for o in obs_tree.locate_in_envelope_intersecting(env) {
                    if (o.layer_mask & lbit) == 0 || o.net_id == ch.net_id {
                        continue;
                    }
                    let d = seg_box_dist(a, b, o.x0, o.y0, o.x1, o.y1);
                    if d < obs_req {
                        let pen = obs_req - d;
                        score += if d < hw { 10.0 * pen + 1.0 } else { pen };
                    }
                }
                for s in seg_tree.locate_in_envelope_intersecting(env) {
                    if s.layer != li || s.net_id == ch.net_id || s.chain_id == ci {
                        continue;
                    }
                    let req = hw + s.half_w + clearance_mm;
                    let d = seg_seg_dist(a, b, (s.ax, s.ay), (s.bx, s.by));
                    if d < req {
                        let pen = req - d;
                        score += if d < hw + s.half_w { 10.0 * pen + 1.0 } else { pen };
                    }
                }
            }
            score
        })
        .collect()
}

#[derive(Clone, Copy)]
struct ObsTreeItem {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    layer_mask: u32,
    net_id: u32,
}

impl RTreeObject for ObsTreeItem {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.x0, self.y0], [self.x1, self.y1])
    }
}

#[derive(Clone, Copy)]
struct SegTreeItem {
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    half_w: f64,
    layer: u32,
    net_id: u32,
    chain_id: usize,
}

impl RTreeObject for SegTreeItem {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(
            [self.ax.min(self.bx) - self.half_w, self.ay.min(self.by) - self.half_w],
            [self.ax.max(self.bx) + self.half_w, self.ay.max(self.by) + self.half_w],
        )
    }
}

/// Greedy octilinear pull-tight shortcutting: replaces grid staircases with clean, long
/// 0°/45°/90° doglegs whenever strictly DRC-clean against all static obstacles & other nets.
fn pull_tight_chains(
    chains: &mut [OctiChain],
    obstacles: &[StaticObs],
    sig_layers: &[String],
    clearance_mm: f64,
) {
    let obs_items: Vec<ObsTreeItem> = obstacles
        .iter()
        .map(|o| ObsTreeItem {
            x0: (o.x - o.hw) as f64,
            y0: (o.y - o.hh) as f64,
            x1: (o.x + o.hw) as f64,
            y1: (o.y + o.hh) as f64,
            layer_mask: o.layer_mask,
            net_id: o.net_id,
        })
        .collect();
    let obs_tree = RTree::bulk_load(obs_items);

    let mut seg_items: Vec<SegTreeItem> = Vec::new();
    for (ci, ch) in chains.iter().enumerate() {
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        let verts = ch.vertices();
        for w in verts.windows(2) {
            seg_items.push(SegTreeItem {
                ax: w[0].0,
                ay: w[0].1,
                bx: w[1].0,
                by: w[1].1,
                half_w: 0.5 * ch.width,
                layer: li,
                net_id: ch.net_id,
                chain_id: ci,
            });
        }
    }
    let seg_tree = RTree::bulk_load(seg_items);

    let clr_margin = clearance_mm + 0.055;

    let seg_is_clean = |a: (f64, f64), b: (f64, f64), half_w: f64, li: u32, net_id: u32, ci: usize| -> bool {
        let pad = half_w + clr_margin;
        let env = AABB::from_corners(
            [a.0.min(b.0) - pad, a.1.min(b.1) - pad],
            [a.0.max(b.0) + pad, a.1.max(b.1) + pad],
        );
        let lbit = 1u32 << li;
        for o in obs_tree.locate_in_envelope_intersecting(env) {
            if (o.layer_mask & lbit) == 0 || o.net_id == net_id {
                continue;
            }
            if seg_box_dist(a, b, o.x0, o.y0, o.x1, o.y1) < pad {
                return false;
            }
        }
        for s in seg_tree.locate_in_envelope_intersecting(env) {
            if s.layer != li || s.net_id == net_id || s.chain_id == ci {
                continue;
            }
            if seg_seg_dist(a, b, (s.ax, s.ay), (s.bx, s.by)) < half_w + s.half_w + clr_margin {
                return false;
            }
        }
        true
    };

    for (ci, ch) in chains.iter_mut().enumerate() {
        let verts = ch.vertices();
        if verts.len() <= 3 {
            continue;
        }
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        let hw = 0.5 * ch.width;
        let mut out_pts: Vec<(f64, f64)> = Vec::with_capacity(verts.len());
        let mut i = 0usize;
        out_pts.push(verts[0]);
        while i + 1 < verts.len() {
            let mut jumped = false;
            let max_j = (i + 10).min(verts.len() - 1);
            for j in (i + 2..=max_j).rev() {
                let a = verts[i];
                let b = verts[j];
                let dx = b.0 - a.0;
                let dy = b.1 - a.1;
                let adx = dx.abs();
                let ady = dy.abs();
                let diag = adx.min(ady);
                // Two octilinear 2-segment dogleg candidates (axial-first vs diagonal-first).
                let cand_mids = if adx < 1e-4 || ady < 1e-4 || (adx - ady).abs() < 1e-4 {
                    [None, None]
                } else if adx > ady {
                    [
                        Some((b.0 - diag * dx.signum(), a.1)),
                        Some((a.0 + diag * dx.signum(), b.1)),
                    ]
                } else {
                    [
                        Some((a.0, b.1 - diag * dy.signum())),
                        Some((b.0, a.1 + diag * dy.signum())),
                    ]
                };
                if cand_mids[0].is_none() {
                    if seg_is_clean(a, b, hw, li, ch.net_id, ci) {
                        out_pts.push(b);
                        i = j;
                        jumped = true;
                        break;
                    }
                } else {
                    for mid in cand_mids.into_iter().flatten() {
                        if seg_is_clean(a, mid, hw, li, ch.net_id, ci)
                            && seg_is_clean(mid, b, hw, li, ch.net_id, ci)
                        {
                            out_pts.push(mid);
                            out_pts.push(b);
                            i = j;
                            jumped = true;
                            break;
                        }
                    }
                    if jumped {
                        break;
                    }
                }
            }
            if !jumped {
                out_pts.push(verts[i + 1]);
                i += 1;
            }
        }
        if out_pts.len() < verts.len()
            && let Some(new_ch) =
                OctiChain::from_polyline(ch.net_id, ch.layer.clone(), ch.width, &out_pts, 0.30)
        {
            *ch = new_ch;
        }
    }
}

fn seg_box_dist(a: (f64, f64), b: (f64, f64), x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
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

fn seg_seg_dist(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> f64 {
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

/// Eliminate redundant `L0 -> via1 -> L1 -> via2 -> L0` layer hops whenever a direct
/// 2-segment octilinear shortcut on `L0` is strictly DRC-clean against `rstar`.
fn eliminate_redundant_vias(
    chains: &mut [OctiChain],
    sig_vias: &mut Vec<Via>,
    obstacles: &[StaticObs],
    sig_layers: &[String],
    raw_pad_pts: &[(u32, f64, f64, u32)],
    clearance_mm: f64,
) -> usize {
    if sig_vias.is_empty() || sig_layers.len() < 2 {
        return 0;
    }
    let obs_items: Vec<ObsTreeItem> = obstacles
        .iter()
        .map(|o| ObsTreeItem {
            x0: (o.x - o.hw) as f64,
            y0: (o.y - o.hh) as f64,
            x1: (o.x + o.hw) as f64,
            y1: (o.y + o.hh) as f64,
            layer_mask: o.layer_mask,
            net_id: o.net_id,
        })
        .collect();
    let obs_tree = RTree::bulk_load(obs_items);

    let mut seg_items: Vec<SegTreeItem> = Vec::new();
    for (ci, ch) in chains.iter().enumerate() {
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        let verts = ch.vertices();
        for w in verts.windows(2) {
            seg_items.push(SegTreeItem {
                ax: w[0].0,
                ay: w[0].1,
                bx: w[1].0,
                by: w[1].1,
                half_w: 0.5 * ch.width,
                layer: li,
                net_id: ch.net_id,
                chain_id: ci,
            });
        }
    }
    let seg_tree = RTree::bulk_load(seg_items);
    let clr_margin = clearance_mm + 0.055;

    let seg_is_clean =
        |a: (f64, f64), b: (f64, f64), half_w: f64, li: u32, net_id: u32, ci: usize| -> bool {
            let pad = half_w + clr_margin;
            let env = AABB::from_corners(
                [a.0.min(b.0) - pad, a.1.min(b.1) - pad],
                [a.0.max(b.0) + pad, a.1.max(b.1) + pad],
            );
            let lbit = 1u32 << li;
            for o in obs_tree.locate_in_envelope_intersecting(env) {
                if (o.layer_mask & lbit) == 0 || o.net_id == net_id {
                    continue;
                }
                if seg_box_dist(a, b, o.x0, o.y0, o.x1, o.y1) < pad {
                    return false;
                }
            }
            for s in seg_tree.locate_in_envelope_intersecting(env) {
                if s.layer != li || s.net_id == net_id || s.chain_id == ci {
                    continue;
                }
                if seg_seg_dist(a, b, (s.ax, s.ay), (s.bx, s.by)) < half_w + s.half_w + clr_margin {
                    return false;
                }
            }
            true
        };

    // For every chain whose BOTH endpoints can switch layers (either signal via OR thru-hole pad!),
    // test moving the entire chain onto another signal layer to eliminate redundant vias!
    let mut moved = 0usize;
    let is_th_pad = |nid: u32, pt: (f64, f64)| -> bool {
        raw_pad_pts
            .iter()
            .any(|&(pnid, px, py, pmask)| pnid == nid && pmask.count_ones() >= 2 && (px - pt.0).hypot(py - pt.1) < 0.15)
    };
    for ci in 0..chains.len() {
        let net_id = chains[ci].net_id;
        let start = chains[ci].start;
        let end = chains[ci].end;
        let cur_layer = chains[ci].layer.clone();
        let width = chains[ci].width;
        let has_start_via = sig_vias
            .iter()
            .any(|v| v.net_id == net_id && (v.x - start.0).hypot(v.y - start.1) < 0.08);
        let has_end_via = sig_vias
            .iter()
            .any(|v| v.net_id == net_id && (v.x - end.0).hypot(v.y - end.1) < 0.08);
        let start_th = is_th_pad(net_id, start);
        let end_th = is_th_pad(net_id, end);
        if !(has_start_via || start_th) || !(has_end_via || end_th) || (!has_start_via && !has_end_via) {
            continue;
        }
        // Check if another signal layer connects to every via endpoint of this chain.
        for (li, alt_layer) in sig_layers.iter().enumerate() {
            if alt_layer == &cur_layer {
                continue;
            }
            let start_ok = !has_start_via
                || chains.iter().enumerate().any(|(j, c)| {
                    j != ci
                        && c.net_id == net_id
                        && c.layer == *alt_layer
                        && ((c.start.0 - start.0).hypot(c.start.1 - start.1) < 0.08
                            || (c.end.0 - start.0).hypot(c.end.1 - start.1) < 0.08)
                });
            let end_ok = !has_end_via
                || chains.iter().enumerate().any(|(j, c)| {
                    j != ci
                        && c.net_id == net_id
                        && c.layer == *alt_layer
                        && ((c.start.0 - end.0).hypot(c.start.1 - end.1) < 0.08
                            || (c.end.0 - end.0).hypot(c.end.1 - end.1) < 0.08)
                });
            if !start_ok || !end_ok {
                continue;
            }
            let dx = end.0 - start.0;
            let dy = end.1 - start.1;
            let adx = dx.abs();
            let ady = dy.abs();
            let diag = adx.min(ady);
            let hw = 0.5 * width;
            let cand_pts: Vec<Vec<(f64, f64)>> = if adx < 1e-4 || ady < 1e-4 || (adx - ady).abs() < 1e-4 {
                vec![vec![start, end]]
            } else if adx > ady {
                vec![
                    vec![start, (end.0 - diag * dx.signum(), start.1), end],
                    vec![start, (start.0 + diag * dx.signum(), end.1), end],
                ]
            } else {
                vec![
                    vec![start, (start.0, end.1 - diag * dy.signum()), end],
                    vec![start, (end.0, start.1 + diag * dy.signum()), end],
                ]
            };
            let mut replaced = false;
            for pts in cand_pts {
                let ok = pts
                    .windows(2)
                    .all(|w| seg_is_clean(w[0], w[1], hw, li as u32, net_id, ci));
                if ok
                    && let Some(new_ch) =
                        OctiChain::from_polyline(net_id, alt_layer.clone(), width, &pts, 0.30)
                {
                    chains[ci] = new_ch;
                    moved += 1;
                    replaced = true;
                    break;
                }
            }
            if replaced {
                break;
            }
        }
    }

    // Prune any signal via that no longer connects copper (chains OR same-net pads) on >= 2 distinct layers!
    let before = sig_vias.len();
    sig_vias.retain(|v| {
        let mut layer_mask: u32 = 0;
        for ch in chains.iter() {
            if ch.net_id != v.net_id {
                continue;
            }
            if ((ch.start.0 - v.x).hypot(ch.start.1 - v.y) < 0.08
                || (ch.end.0 - v.x).hypot(ch.end.1 - v.y) < 0.08)
                && let Some(li) = sig_layers.iter().position(|l| l == &ch.layer)
            {
                layer_mask |= 1u32 << li;
            }
        }
        for &(nid, px, py, pmask) in raw_pad_pts {
            if nid == v.net_id && (px - v.x).hypot(py - v.y) < 0.25 {
                layer_mask |= pmask;
            }
        }
        layer_mask.count_ones() >= 2
    });
    let _ = moved;
    before.saturating_sub(sig_vias.len())
}

/// Bounded single-layer `0.25 mm` A* via minimizer: for any chain sitting between two vias
/// (or a via and a through-hole pad), attempts to reroute that single chain on the destination
/// layer around obstacles using exact `rstar` clearance verification. Each successful single-layer
/// detour eliminates 1–2 signal vias with zero DRC risk!
#[allow(clippy::too_many_arguments)]
fn eliminate_vias_single_layer_astar(
    chains: &mut [OctiChain],
    sig_vias: &mut Vec<Via>,
    obstacles: &[StaticObs],
    board: &Board,
    knobs: &Knobs,
    sig_layers: &[String],
    raw_pad_pts: &[(u32, f64, f64, u32)],
    clearance_mm: f64,
) -> usize {
    if sig_vias.is_empty() || sig_layers.len() < 2 {
        return 0;
    }
    let f_pitch = 0.25f64;
    let x0 = board.outline.x0;
    let y0 = board.outline.y0;
    let nx = ((board.outline.width() / f_pitch).ceil() as usize).max(4);
    let ny = ((board.outline.height() / f_pitch).ceil() as usize).max(4);
    let nlayers = sig_layers.len().min(8);
    let n2d = nx * ny;
    let to_grid = |xy: (f64, f64)| -> (usize, usize) {
        let gx = (((xy.0 - x0) / f_pitch).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy = (((xy.1 - y0) / f_pitch).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        (gx, gy)
    };
    let to_world = |gx: usize, gy: usize| -> (f64, f64) {
        (x0 + gx as f64 * f_pitch, y0 + gy as f64 * f_pitch)
    };

    let mut layer_owner = vec![0u32; nlayers * n2d];
    let pad_inf = 0.5 * knobs.route.trace_width_mm + clearance_mm + 0.025;
    for obs in obstacles {
        let ox = obs.x as f64;
        let oy = obs.y as f64;
        let ohw = obs.hw as f64;
        let ohh = obs.hh as f64;
        let rx = ohw + pad_inf;
        let ry = ohh + pad_inf;
        let gx0 = (((ox - rx - x0) / f_pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((ox + rx - x0) / f_pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((oy - ry - y0) / f_pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((oy + ry - y0) / f_pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        for gy in gy0..=gy1 {
            let cy = y0 + gy as f64 * f_pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            for gx in gx0..=gx1 {
                let cx = x0 + gx as f64 * f_pitch;
                let ddx = ((cx - ox).abs() - ohw).max(0.0);
                if ddx.hypot(ddy) >= pad_inf {
                    continue;
                }
                for l in 0..nlayers {
                    if (obs.layer_mask & (1u32 << l)) == 0 {
                        continue;
                    }
                    let idx = l * n2d + gy * nx + gx;
                    let cur = layer_owner[idx];
                    layer_owner[idx] = if obs.net_id == 0 {
                        u32::MAX
                    } else if cur == 0 || cur == obs.net_id {
                        obs.net_id
                    } else {
                        u32::MAX
                    };
                }
            }
        }
    }
    let mark_chain = |ch: &OctiChain, layer_owner: &mut [u32]| {
        let Some(li) = sig_layers.iter().position(|l| l == &ch.layer) else {
            return;
        };
        let base = li * n2d;
        for seg in ch.to_track_segments() {
            let len = (seg.x1 - seg.x0).hypot(seg.y1 - seg.y0);
            let steps = (len / (f_pitch * 0.5)).ceil().max(1.0) as usize;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let (cx, cy) = to_grid((seg.x0 + t * (seg.x1 - seg.x0), seg.y0 + t * (seg.y1 - seg.y0)));
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx * dx + dy * dy > 2 {
                            continue;
                        }
                        let gx = cx as isize + dx;
                        let gy = cy as isize + dy;
                        if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                            let idx = base + (gy as usize) * nx + (gx as usize);
                            let cur = layer_owner[idx];
                            layer_owner[idx] = if cur == 0 || cur == seg.net_id {
                                seg.net_id
                            } else {
                                u32::MAX
                            };
                        }
                    }
                }
            }
        }
    };
    for ch in chains.iter() {
        mark_chain(ch, &mut layer_owner);
    }

    let obs_items: Vec<ObsTreeItem> = obstacles
        .iter()
        .map(|o| ObsTreeItem {
            x0: (o.x - o.hw) as f64,
            y0: (o.y - o.hh) as f64,
            x1: (o.x + o.hw) as f64,
            y1: (o.y + o.hh) as f64,
            layer_mask: o.layer_mask,
            net_id: o.net_id,
        })
        .collect();
    let obs_tree = RTree::bulk_load(obs_items);

    let is_th_pad = |nid: u32, pt: (f64, f64)| -> bool {
        raw_pad_pts
            .iter()
            .any(|&(pnid, px, py, pmask)| pnid == nid && pmask.count_ones() >= 2 && (px - pt.0).hypot(py - pt.1) < 0.15)
    };

    const DIRS8: [(isize, isize, u32); 8] = [
        (1, 0, 10),
        (-1, 0, 10),
        (0, 1, 10),
        (0, -1, 10),
        (1, 1, 14),
        (1, -1, 14),
        (-1, 1, 14),
        (-1, -1, 14),
    ];

    let mut g_cost = vec![u32::MAX; n2d];
    let mut parent = vec![u32::MAX; n2d];
    let mut visited: Vec<usize> = Vec::with_capacity(4096);
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    let clr_check = clearance_mm + 0.005;

    for ci in 0..chains.len() {
        let net_id = chains[ci].net_id;
        let start = chains[ci].start;
        let end = chains[ci].end;
        let cur_layer = chains[ci].layer.clone();
        let width = chains[ci].width;
        let has_start_via = sig_vias
            .iter()
            .any(|v| v.net_id == net_id && (v.x - start.0).hypot(v.y - start.1) < 0.08);
        let has_end_via = sig_vias
            .iter()
            .any(|v| v.net_id == net_id && (v.x - end.0).hypot(v.y - end.1) < 0.08);
        let start_th = is_th_pad(net_id, start);
        let end_th = is_th_pad(net_id, end);
        if !(has_start_via || start_th) || !(has_end_via || end_th) || (!has_start_via && !has_end_via) {
            continue;
        }
        // Only try bounded single-layer reroute for bridges <= 60 mm.
        if (end.0 - start.0).hypot(end.1 - start.1) > 60.0 {
            continue;
        }
        let (sx, sy) = to_grid(start);
        let (tx, ty) = to_grid(end);
        let margin = 24usize;
        let bx0 = sx.min(tx).saturating_sub(margin);
        let by0 = sy.min(ty).saturating_sub(margin);
        let bx1 = (sx.max(tx) + margin).min(nx - 1);
        let by1 = (sy.max(ty) + margin).min(ny - 1);

        'alt_loop: for (li, alt_layer) in sig_layers.iter().enumerate() {
            if alt_layer == &cur_layer {
                continue;
            }
            let start_ok = !has_start_via
                || chains.iter().enumerate().any(|(j, c)| {
                    j != ci
                        && c.net_id == net_id
                        && c.layer == *alt_layer
                        && ((c.start.0 - start.0).hypot(c.start.1 - start.1) < 0.08
                            || (c.end.0 - start.0).hypot(c.end.1 - start.1) < 0.08)
                });
            let end_ok = !has_end_via
                || chains.iter().enumerate().any(|(j, c)| {
                    j != ci
                        && c.net_id == net_id
                        && c.layer == *alt_layer
                        && ((c.start.0 - end.0).hypot(c.start.1 - end.1) < 0.08
                            || (c.end.0 - end.0).hypot(c.end.1 - end.1) < 0.08)
                });
            if !start_ok || !end_ok {
                continue;
            }

            let base = li * n2d;
            let s_idx = sy * nx + sx;
            let t_idx = ty * nx + tx;
            visited.clear();
            heap.clear();
            g_cost[s_idx] = 0;
            parent[s_idx] = u32::MAX;
            visited.push(s_idx);
            let h0 = {
                let dx = sx.abs_diff(tx) as u32;
                let dy = sy.abs_diff(ty) as u32;
                10 * dx.max(dy) + 4 * dx.min(dy)
            };
            heap.push(Reverse((h0, s_idx)));

            let mut found = false;
            let mut pops = 0usize;
            while let Some(Reverse((_, u))) = heap.pop() {
                if u == t_idx {
                    found = true;
                    break;
                }
                pops += 1;
                if pops > 16000 {
                    break;
                }
                let ux = u % nx;
                let uy = u / nx;
                let gu = g_cost[u];
                for &(dx, dy, step) in &DIRS8 {
                    let vx_i = ux as isize + dx;
                    let vy_i = uy as isize + dy;
                    if vx_i < bx0 as isize
                        || vx_i > bx1 as isize
                        || vy_i < by0 as isize
                        || vy_i > by1 as isize
                    {
                        continue;
                    }
                    let vx = vx_i as usize;
                    let vy = vy_i as usize;
                    let v = vy * nx + vx;
                    if v != t_idx {
                        let own = layer_owner[base + v];
                        if own != 0 && own != net_id {
                            continue;
                        }
                    }
                    let ng = gu.saturating_add(step);
                    if ng < g_cost[v] {
                        if g_cost[v] == u32::MAX {
                            visited.push(v);
                        }
                        g_cost[v] = ng;
                        parent[v] = u as u32;
                        let ddx = vx.abs_diff(tx) as u32;
                        let ddy = vy.abs_diff(ty) as u32;
                        let h = 10 * ddx.max(ddy) + 4 * ddx.min(ddy);
                        heap.push(Reverse((ng.saturating_add(h), v)));
                    }
                }
            }

            let mut cand_pts: Vec<(f64, f64)> = Vec::new();
            if found {
                let mut cur = t_idx;
                let mut rev = Vec::new();
                while cur != u32::MAX as usize {
                    rev.push(cur);
                    if cur == s_idx {
                        break;
                    }
                    cur = parent[cur] as usize;
                }
                rev.reverse();
                cand_pts.push(start);
                for &idx in &rev {
                    cand_pts.push(to_world(idx % nx, idx / nx));
                }
                cand_pts.push(end);
            }
            for &idx in &visited {
                g_cost[idx] = u32::MAX;
                parent[idx] = u32::MAX;
            }
            if !found {
                continue;
            }
            let Some(cand) = OctiChain::from_polyline(net_id, alt_layer.clone(), width, &cand_pts, 0.30) else {
                continue;
            };

            // Exact rstar verification against obstacles AND all other chains on `alt_layer`!
            let hw = 0.5 * width;
            let lbit = 1u32 << li;
            let mut clean = true;
            for w in cand.vertices().windows(2) {
                let (a, b) = (w[0], w[1]);
                let pad = hw + clr_check;
                let env = AABB::from_corners(
                    [a.0.min(b.0) - pad, a.1.min(b.1) - pad],
                    [a.0.max(b.0) + pad, a.1.max(b.1) + pad],
                );
                for o in obs_tree.locate_in_envelope_intersecting(env) {
                    if (o.layer_mask & lbit) == 0 || o.net_id == net_id {
                        continue;
                    }
                    if seg_box_dist(a, b, o.x0, o.y0, o.x1, o.y1) < pad {
                        clean = false;
                        break;
                    }
                }
                if !clean {
                    break;
                }
                for (oj, och) in chains.iter().enumerate() {
                    if oj == ci || och.net_id == net_id || och.layer != *alt_layer {
                        continue;
                    }
                    let ohw = 0.5 * och.width;
                    let req = hw + ohw + clr_check;
                    for ow in och.vertices().windows(2) {
                        if seg_seg_dist(a, b, ow[0], ow[1]) < req {
                            clean = false;
                            break;
                        }
                    }
                    if !clean {
                        break;
                    }
                }
                if !clean {
                    break;
                }
            }
            if clean {
                chains[ci] = cand;
                mark_chain(&chains[ci], &mut layer_owner);
                break 'alt_loop;
            }
        }
    }

    // Prune any signal via that no longer connects copper on >= 2 distinct layers!
    let before = sig_vias.len();
    sig_vias.retain(|v| {
        let mut layer_mask: u32 = 0;
        for ch in chains.iter() {
            if ch.net_id != v.net_id {
                continue;
            }
            if ((ch.start.0 - v.x).hypot(ch.start.1 - v.y) < 0.08
                || (ch.end.0 - v.x).hypot(ch.end.1 - v.y) < 0.08)
                && let Some(li) = sig_layers.iter().position(|l| l == &ch.layer)
            {
                layer_mask |= 1u32 << li;
            }
        }
        for &(nid, px, py, pmask) in raw_pad_pts {
            if nid == v.net_id && (px - v.x).hypot(py - v.y) < 0.25 {
                layer_mask |= pmask;
            }
        }
        layer_mask.count_ones() >= 2
    });
    before.saturating_sub(sig_vias.len())
}

/// Priority bucket for Quilter-style Circuit Comprehension net ordering:
/// 0 = differential pairs (USB/ETH/TXP/TXN/DP/DM), 1 = clocks/high-speed buses, 2 = ordinary nets.
fn net_priority(name: &str) -> u8 {
    let u = name.to_uppercase();
    if u.contains("_DP")
        || u.contains("_DM")
        || u.ends_with("_P")
        || u.ends_with("_N")
        || u.contains("TXP")
        || u.contains("TXN")
        || u.contains("RXP")
        || u.contains("RXN")
        || u.contains("D+")
        || u.contains("D-")
    {
        0
    } else if u.contains("CLK")
        || u.contains("XTAL")
        || u.contains("SPI")
        || u.contains("SD_")
        || u.contains("ETH_")
        || u.contains("DQ")
    {
        1
    } else {
        2
    }
}

/// Hard 0-short / 0-crossing guard: iteratively removes any chain that physically shorts
/// or crosses a foreign segment or obstacle (dist < copper half-width sum), then prunes
/// any orphaned signal vias.
fn prune_hard_shorts(
    chains: &mut Vec<OctiChain>,
    sig_vias: &mut Vec<Via>,
    obstacles: &[StaticObs],
    sig_layers: &[String],
    raw_pad_pts: &[(u32, f64, f64, u32)],
) {
    let obs_items: Vec<ObsTreeItem> = obstacles
        .iter()
        .map(|o| ObsTreeItem {
            x0: (o.x - o.hw) as f64,
            y0: (o.y - o.hh) as f64,
            x1: (o.x + o.hw) as f64,
            y1: (o.y + o.hh) as f64,
            layer_mask: o.layer_mask,
            net_id: o.net_id,
        })
        .collect();
    let obs_tree = RTree::bulk_load(obs_items);

    let mut seg_items: Vec<SegTreeItem> = Vec::new();
    for (ci, ch) in chains.iter().enumerate() {
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        for w in ch.vertices().windows(2) {
            seg_items.push(SegTreeItem {
                ax: w[0].0,
                ay: w[0].1,
                bx: w[1].0,
                by: w[1].1,
                half_w: 0.5 * ch.width,
                layer: li,
                net_id: ch.net_id,
                chain_id: ci,
            });
        }
    }
    let seg_tree = RTree::bulk_load(seg_items);

    let mut drop_chain = vec![false; chains.len()];
    for (ci, ch) in chains.iter().enumerate() {
        if drop_chain[ci] {
            continue;
        }
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        let lbit = 1u32 << li;
        let hw = 0.5 * ch.width;
        'check: for w in ch.vertices().windows(2) {
            let (a, b) = (w[0], w[1]);
            let env = AABB::from_corners(
                [a.0.min(b.0) - hw - 0.15, a.1.min(b.1) - hw - 0.15],
                [a.0.max(b.0) + hw + 0.15, a.1.max(b.1) + hw + 0.15],
            );
            for o in obs_tree.locate_in_envelope_intersecting(env) {
                if (o.layer_mask & lbit) == 0 || o.net_id == ch.net_id || o.net_id == 0 {
                    continue;
                }
                if seg_box_dist(a, b, o.x0, o.y0, o.x1, o.y1) < hw - 0.005 {
                    drop_chain[ci] = true;
                    break 'check;
                }
            }
            for s in seg_tree.locate_in_envelope_intersecting(env) {
                if s.layer != li || s.net_id == ch.net_id || s.chain_id == ci || drop_chain[s.chain_id] {
                    continue;
                }
                if seg_seg_dist(a, b, (s.ax, s.ay), (s.bx, s.by)) < hw + s.half_w - 0.005 {
                    // Drop the later (usually Stage 2B rescue) chain to resolve the pair cleanly.
                    let victim = ci.max(s.chain_id);
                    drop_chain[victim] = true;
                    if victim == ci {
                        break 'check;
                    }
                }
            }
        }
    }

    let mut idx = 0usize;
    chains.retain(|_| {
        let keep = !drop_chain[idx];
        idx += 1;
        keep
    });
    // Iteratively prune orphaned signal vias AND any chain left dangling at a deleted via
    // (preserving via-in-pad connections that link a trace on B.Cu to a same-net SMD pad on F.Cu!).
    loop {
        let mut dead_vias: Vec<(u32, f64, f64)> = Vec::new();
        sig_vias.retain(|v| {
            let mut layer_mask: u32 = 0;
            for ch in chains.iter() {
                if ch.net_id != v.net_id {
                    continue;
                }
                if ((ch.start.0 - v.x).hypot(ch.start.1 - v.y) < 0.08
                    || (ch.end.0 - v.x).hypot(ch.end.1 - v.y) < 0.08)
                    && let Some(li) = sig_layers.iter().position(|l| l == &ch.layer)
                {
                    layer_mask |= 1u32 << li;
                }
            }
            for &(nid, px, py, pmask) in raw_pad_pts {
                if nid == v.net_id && (px - v.x).hypot(py - v.y) < 0.25 {
                    layer_mask |= pmask;
                }
            }
            let alive = layer_mask.count_ones() >= 2;
            if !alive {
                dead_vias.push((v.net_id, v.x, v.y));
            }
            alive
        });
        if dead_vias.is_empty() {
            break;
        }
        let before_chains = chains.len();
        chains.retain(|ch| {
            !dead_vias.iter().any(|&(nid, vx, vy)| {
                nid == ch.net_id
                    && ((ch.start.0 - vx).hypot(ch.start.1 - vy) < 0.05
                        || (ch.end.0 - vx).hypot(ch.end.1 - vy) < 0.05)
            })
        });
        if chains.len() == before_chains {
            break;
        }
    }
}

/// Closed-loop exact `rstar` clearance rip-up & reroute: finds the small set of chains
/// still violating clearance after GPU shove, locks all 0-DRC chains onto a fine `0.25 mm`
/// grid with full clearance halos, and reroutes ONLY the offending chains on the RTX 3090
/// (falling back to CPU A* if GPU unavailable), accepting only strictly cleaner routes.
#[allow(clippy::too_many_arguments)]
fn ripup_clearance_violators(
    chains: &mut Vec<OctiChain>,
    sig_vias: &mut Vec<Via>,
    obstacles: &[StaticObs],
    board: &Board,
    knobs: &Knobs,
    sig_layers: &[String],
    all_layers_mask: u32,
    allow_vias: bool,
) {
    let eff_clr = knobs.route.clearance_mm + 0.018;
    let scores = chain_violation_scores(chains, obstacles, sig_layers, eff_clr);
    let mut violators: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &sc)| sc > 0.0005)
        .map(|(i, &sc)| (i, sc))
        .collect();
    if violators.is_empty() {
        return;
    }
    violators.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let violators: Vec<usize> = violators.into_iter().take(48).map(|(i, _)| i).collect();

    let viol_set: HashSet<usize> = violators.iter().copied().collect();
    let f_pitch = 0.125f64;
    let x0 = board.outline.x0;
    let y0 = board.outline.y0;
    let nx = ((board.outline.width() / f_pitch).ceil() as usize).max(4);
    let ny = ((board.outline.height() / f_pitch).ceil() as usize).max(4);
    let nlayers = sig_layers.len().min(8);
    let n2d = nx * ny;
    let total = n2d * nlayers;

    let to_grid = |xy: (f64, f64)| -> (usize, usize) {
        let gx = (((xy.0 - x0) / f_pitch).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy = (((xy.1 - y0) / f_pitch).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        (gx, gy)
    };
    let to_world = |gx: usize, gy: usize| -> (f64, f64) {
        (x0 + gx as f64 * f_pitch, y0 + gy as f64 * f_pitch)
    };

    let mut cell_cost = vec![0u32; total];
    let mut cell_owner = vec![0u32; total];
    let mut via_owner = vec![0u32; n2d];

    // 1. Exact cell-center rounded-box rasterization of static obstacles with full clearance + safety cushion!
    let pad_inf = 0.5 * knobs.route.trace_width_mm + eff_clr + 0.015;
    let via_inf = 0.5 * knobs.route.via_diameter_mm + eff_clr + 0.03;
    for obs in obstacles {
        let ox = obs.x as f64;
        let oy = obs.y as f64;
        let ohw = obs.hw as f64;
        let ohh = obs.hh as f64;
        let rx = ohw + pad_inf;
        let ry = ohh + pad_inf;
        let gx0 = (((ox - rx - x0) / f_pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((ox + rx - x0) / f_pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((oy - ry - y0) / f_pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((oy + ry - y0) / f_pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        for gy in gy0..=gy1 {
            let cy = y0 + gy as f64 * f_pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            for gx in gx0..=gx1 {
                let cx = x0 + gx as f64 * f_pitch;
                let ddx = ((cx - ox).abs() - ohw).max(0.0);
                if ddx.hypot(ddy) >= pad_inf {
                    continue;
                }
                for l in 0..nlayers {
                    if (obs.layer_mask & (1u32 << l)) == 0 {
                        continue;
                    }
                    let idx = l * n2d + gy * nx + gx;
                    let cur_own = cell_owner[idx];
                    cell_cost[idx] = u32::MAX;
                    cell_owner[idx] = if obs.net_id == 0 {
                        0
                    } else if cur_own == 0 || cur_own == obs.net_id {
                        obs.net_id
                    } else {
                        0
                    };
                }
            }
        }
        let vrx = ohw + via_inf;
        let vry = ohh + via_inf;
        let vgx0 = (((ox - vrx - x0) / f_pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let vgx1 = (((ox + vrx - x0) / f_pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let vgy0 = (((oy - vry - y0) / f_pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let vgy1 = (((oy + vry - y0) / f_pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        let is_drill = obs.net_id == 0 || obs.layer_mask == all_layers_mask;
        for gy in vgy0..=vgy1 {
            let cy = y0 + gy as f64 * f_pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            for gx in vgx0..=vgx1 {
                let cx = x0 + gx as f64 * f_pitch;
                let ddx = ((cx - ox).abs() - ohw).max(0.0);
                if ddx.hypot(ddy) >= via_inf {
                    continue;
                }
                let cur = via_owner[gy * nx + gx];
                via_owner[gy * nx + gx] = if is_drill {
                    u32::MAX
                } else if cur == 0 || cur == obs.net_id {
                    obs.net_id
                } else {
                    u32::MAX
                };
            }
        }
    }

    // 2. Rasterize all CLEAN (non-violating) chains into BOTH `cell_cost` (0.43mm) AND `via_owner` (0.63mm)!
    let via_r_cells = ((0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + eff_clr + 0.02) / f_pitch).ceil() as isize;
    let seg_r2 = ((knobs.route.trace_width_mm + eff_clr + 0.015) / f_pitch).powi(2);
    let via_r2 = ((0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + eff_clr + 0.02) / f_pitch).powi(2);
    let rasterize_chain = |ch: &OctiChain, cell_cost: &mut [u32], cell_owner: &mut [u32], via_owner: &mut [u32]| {
        let Some(li) = sig_layers.iter().position(|l| l == &ch.layer) else {
            return;
        };
        let base = li * n2d;
        for seg in ch.to_track_segments() {
            let len = (seg.x1 - seg.x0).hypot(seg.y1 - seg.y0);
            let steps = (len / (f_pitch * 0.5)).ceil().max(1.0) as usize;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let (cx, cy) = to_grid((seg.x0 + t * (seg.x1 - seg.x0), seg.y0 + t * (seg.y1 - seg.y0)));
                for dy in -via_r_cells..=via_r_cells {
                    for dx in -via_r_cells..=via_r_cells {
                        let d2 = (dx * dx + dy * dy) as f64;
                        if d2 > via_r2 {
                            continue;
                        }
                        let gx = cx as isize + dx;
                        let gy = cy as isize + dy;
                        if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                            let v2 = (gy as usize) * nx + (gx as usize);
                            let cur_v = via_owner[v2];
                            via_owner[v2] = if cur_v == 0 || cur_v == seg.net_id {
                                seg.net_id
                            } else {
                                u32::MAX
                            };
                            if d2 <= seg_r2 {
                                let idx = base + v2;
                                cell_cost[idx] = u32::MAX;
                                let cur = cell_owner[idx];
                                cell_owner[idx] = if cur == 0 || cur == seg.net_id {
                                    seg.net_id
                                } else {
                                    0
                                };
                            }
                        }
                    }
                }
            }
        }
    };

    for (ci, ch) in chains.iter().enumerate() {
        if !viol_set.contains(&ci) {
            rasterize_chain(ch, &mut cell_cost, &mut cell_owner, &mut via_owner);
        }
    }

    // 3. Reroute each violating chain (0.125 mm GPU 8-dir wavefront) with STRICT per-chain
    //    monotonic acceptance. When `allow_vias == false`, stays strictly on the same layer.
    if !allow_vias {
        via_owner.fill(u32::MAX);
    }
    let via_cost_steps = if allow_vias {
        ((knobs.route.via_cost.max(32.0) as f64 / f_pitch) * 10.0).round() as u32
    } else {
        500_000u32
    };
    let margin = ((5.0 / f_pitch).ceil() as usize).max(24);
    let mut cur_total: f64 = scores.iter().sum();

    for &ci in &violators {
        let ch = chains[ci].clone();
        let Some(li) = sig_layers.iter().position(|l| l == &ch.layer) else {
            continue;
        };
        let lmask = 1u32 << li;
        let (sx, sy) = to_grid(ch.start);
        let (tx, ty) = to_grid(ch.end);
        let bx0 = sx.min(tx).saturating_sub(margin);
        let by0 = sy.min(ty).saturating_sub(margin);
        let bx1 = (sx.max(tx) + margin).min(nx - 1);
        let by1 = (sy.max(ty) + margin).min(ny - 1);
        let gconn = GpuWaveConn {
            net_id: ch.net_id,
            sx: sx as u32,
            sy: sy as u32,
            src_mask: lmask,
            tx: tx as u32,
            ty: ty as u32,
            dst_mask: lmask,
            bx0: bx0 as u32,
            by0: by0 as u32,
            bx1: bx1 as u32,
            by1: by1 as u32,
        };
        let Ok(res) = run_gpu_octi_wave_batch(
            nx as u32,
            ny as u32,
            nlayers as u32,
            via_cost_steps,
            0,
            &cell_cost,
            &cell_owner,
            &via_owner,
            &[gconn],
            360,
        ) else {
            continue;
        };
        let raw = &res.paths[0];
        if raw.len() < 2 {
            continue;
        }
        let decoded: Vec<(usize, usize, usize)> = raw
            .iter()
            .map(|&gidx| {
                let u = gidx as usize;
                let l = u / n2d;
                let rem = u - l * n2d;
                (rem % nx, rem / nx, l)
            })
            .collect();
        let mut new_parts: Vec<OctiChain> = Vec::new();
        let mut new_vias: Vec<Via> = Vec::new();
        let mut pad_extents: Vec<(u32, f64, f64, f64, f64)> = Vec::new();
        for fp in &board.footprints {
            let rad = fp.rot_deg.to_radians();
            let rc = rad.cos().abs();
            let rs = rad.sin().abs();
            for pad in &fp.pads {
                if pad.thru_hole || pad.net_id != ch.net_id {
                    continue;
                }
                let pw = pad.size_x * rc + pad.size_y * rs;
                let ph = pad.size_x * rs + pad.size_y * rc;
                if (ph - pw).abs() > 0.05 {
                    let (px, py) = fp.pad_world_pos(pad);
                    pad_extents.push((pad.net_id, px, py, 0.5 * pw, 0.5 * ph));
                }
            }
        }
        let mut run_start = 0usize;
        for k in 1..decoded.len() {
            if decoded[k].2 != decoded[k - 1].2 {
                let mut pts = Vec::new();
                if run_start == 0 {
                    pts.push(ch.start);
                }
                for &(gx, gy, _) in &decoded[run_start..k] {
                    pts.push(to_world(gx, gy));
                }
                prepend_append_axial_pad_exits(&mut pts, ch.net_id, &pad_extents);
                if let Some(nc) = OctiChain::from_polyline(
                    ch.net_id,
                    sig_layers[decoded[run_start].2].clone(),
                    ch.width,
                    &pts,
                    0.15,
                ) {
                    new_parts.push(nc);
                }
                let (vx, vy) = to_world(decoded[k - 1].0, decoded[k - 1].1);
                new_vias.push(Via {
                    x: vx,
                    y: vy,
                    size: knobs.route.via_diameter_mm,
                    drill: knobs.route.via_drill_mm,
                    net_id: ch.net_id,
                });
                run_start = k;
            }
        }
        let mut pts = Vec::new();
        if run_start == 0 {
            pts.push(ch.start);
        }
        for &(gx, gy, _) in &decoded[run_start..] {
            pts.push(to_world(gx, gy));
        }
        pts.push(ch.end);
        prepend_append_axial_pad_exits(&mut pts, ch.net_id, &pad_extents);
        if let Some(nc) = OctiChain::from_polyline(
            ch.net_id,
            sig_layers[decoded[run_start].2].clone(),
            ch.width,
            &pts,
            0.15,
        ) {
            new_parts.push(nc);
        }
        if new_parts.is_empty() {
            continue;
        }
        // Verify any new via clears all foreign pads, vias, AND existing traces on ALL layers!
        let via_req_pad = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm;
        let via_req_via = knobs.route.via_diameter_mm + knobs.route.clearance_mm;
        let vias_ok = new_vias.iter().all(|v| {
            let obs_ok = obstacles.iter().all(|o| {
                if o.net_id == v.net_id {
                    return true;
                }
                let ddx = ((v.x - o.x as f64).abs() - o.hw as f64).max(0.0);
                let ddy = ((v.y - o.y as f64).abs() - o.hh as f64).max(0.0);
                ddx.hypot(ddy) >= via_req_pad - 0.005
            });
            let sv_ok = sig_vias.iter().all(|sv| {
                sv.net_id == v.net_id || (v.x - sv.x).hypot(v.y - sv.y) >= via_req_via - 0.005
            });
            let tr_ok = chains.iter().enumerate().all(|(och_i, och)| {
                if och_i == ci || och.net_id == v.net_id {
                    return true;
                }
                let req = 0.5 * v.size + 0.5 * och.width + knobs.route.clearance_mm;
                och.vertices()
                    .windows(2)
                    .all(|w| seg_box_dist(w[0], w[1], v.x, v.y, v.x, v.y) >= req - 0.005)
            });
            obs_ok && sv_ok && tr_ok
        });
        if !vias_ok {
            rasterize_chain(&chains[ci], &mut cell_cost, &mut cell_owner, &mut via_owner);
            continue;
        }
        // Per-chain monotonic acceptance: test replacement before touching `sig_vias`!
        let old_len = chains.len();
        chains[ci] = new_parts[0].clone();
        for np in new_parts.iter().skip(1) {
            chains.push(np.clone());
        }
        let next_total: f64 = chain_violation_scores(chains, obstacles, sig_layers, eff_clr)
            .iter()
            .sum();
        if next_total + 1e-4 < cur_total {
            cur_total = next_total;
            for np in &new_parts {
                rasterize_chain(np, &mut cell_cost, &mut cell_owner, &mut via_owner);
            }
            sig_vias.extend(new_vias);
        } else {
            chains.truncate(old_len);
            chains[ci] = ch;
            rasterize_chain(&chains[ci], &mut cell_cost, &mut cell_owner, &mut via_owner);
        }
    }
}

/// Stage 2C True Connected-Component Soft-Shovable (`0.20 mm`) Rescue:
/// Builds the exact connected components of each net across all `conns` endpoints, `chains`,
/// and `sig_vias`, picks the closest pair of points between disconnected components (Steiner
/// component merge!), and routes them on a `0.20 mm` grid with soft-shovable neighbor halos
/// so GPU Simultaneous 45° Push-and-Shove can open full clearance around them!
#[allow(clippy::too_many_arguments)]
fn rescue_unconnected_conns(
    conns: &[Pin2Pin],
    port_to_raw: &HashMap<(u32, i32, i32), (f64, f64, u32)>,
    chains: &mut Vec<OctiChain>,
    sig_vias: &mut Vec<Via>,
    obstacles: &[StaticObs],
    pad_obs_len: usize,
    base_obs_len: usize,
    board: &Board,
    knobs: &Knobs,
    sig_layers: &[String],
    all_layers_mask: u32,
    f_pitch: f64,
) -> usize {
    // Collect per-net terminals + current chain endpoints and find disconnected components via union-find.
    type NetNode = ((f64, f64), u32);
    let mut nodes_by_net: BTreeMap<u32, Vec<NetNode>> = BTreeMap::new();
    let mut name_by_net: HashMap<u32, String> = HashMap::new();
    let resolve_unrouted_term = |net_id: u32, pt: (f64, f64), mask: u32| -> ((f64, f64), u32) {
        let already_touched = chains.iter().any(|ch| {
            ch.net_id == net_id
                && ((ch.start.0 - pt.0).hypot(ch.start.1 - pt.1) < 0.12
                    || (ch.end.0 - pt.0).hypot(ch.end.1 - pt.1) < 0.12)
        });
        if !already_touched {
            let key = (net_id, (pt.0 * 100.0).round() as i32, (pt.1 * 100.0).round() as i32);
            if let Some(&(rx, ry, rmask)) = port_to_raw.get(&key) {
                // Fall back to RAW pad position so trapped QFP pins can escape INWARD into the QFP belly!
                return ((rx, ry), rmask);
            }
        }
        (pt, mask)
    };
    for c in conns {
        name_by_net
            .entry(c.net_id)
            .or_insert_with(|| c.net_name.clone());
        let list = nodes_by_net.entry(c.net_id).or_default();
        let (s_pt, s_mask) = resolve_unrouted_term(c.net_id, c.src_xy, c.src_layers);
        if !list
            .iter()
            .any(|&(p, _)| (p.0 - s_pt.0).hypot(p.1 - s_pt.1) < 0.10)
        {
            list.push((s_pt, s_mask));
        }
        let (d_pt, d_mask) = resolve_unrouted_term(c.net_id, c.dst_xy, c.dst_layers);
        if !list
            .iter()
            .any(|&(p, _)| (p.0 - d_pt.0).hypot(p.1 - d_pt.1) < 0.10)
        {
            list.push((d_pt, d_mask));
        }
    }

    let mut missing_owned: Vec<Pin2Pin> = Vec::new();
    for (net_id, mut nodes) in nodes_by_net {
        let base_term_count = nodes.len();
        if base_term_count < 2 {
            continue;
        }
        // Add existing chain endpoints & signal vias for this net using exact 0.02mm contact tolerance
        // (prevents near-miss 0.05-0.10mm endpoints from falsely appearing connected!).
        let mut chain_edges: Vec<(usize, usize)> = Vec::new();
        let mut add_pt = |pt: (f64, f64), mask: u32| -> usize {
            if let Some(pos) = nodes
                .iter()
                .position(|&(p, _)| (p.0 - pt.0).hypot(p.1 - pt.1) < 0.025)
            {
                nodes[pos].1 |= mask;
                pos
            } else {
                nodes.push((pt, mask));
                nodes.len() - 1
            }
        };
        for ch in chains.iter().filter(|c| c.net_id == net_id) {
            let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0);
            let m = 1u32 << li;
            let u = add_pt(ch.start, m);
            let v = add_pt(ch.end, m);
            chain_edges.push((u, v));
        }
        for v in sig_vias.iter().filter(|v| v.net_id == net_id) {
            add_pt((v.x, v.y), all_layers_mask);
        }

        // Union-find over `nodes`.
        let mut parent: Vec<usize> = (0..nodes.len()).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for (u, v) in chain_edges {
            let ru = find(&mut parent, u);
            let rv = find(&mut parent, v);
            if ru != rv {
                parent[ru] = rv;
            }
        }

        // Collect distinct components that contain at least one original terminal (`0..base_term_count`).
        let mut comp_roots: Vec<usize> = (0..base_term_count)
            .map(|i| find(&mut parent, i))
            .collect();
        comp_roots.sort_unstable();
        comp_roots.dedup();
        if comp_roots.len() <= 1 {
            continue;
        }

        // Greedily link closest pairs of disconnected components (Steiner component MST).
        let net_name = name_by_net.get(&net_id).cloned().unwrap_or_default();
        while comp_roots.len() > 1 {
            let mut best = (f64::INFINITY, 0usize, 0usize, 0usize, 0usize);
            for a_idx in 0..nodes.len() {
                let ra = find(&mut parent, a_idx);
                if !comp_roots.contains(&ra) {
                    continue;
                }
                for b_idx in (a_idx + 1)..nodes.len() {
                    let rb = find(&mut parent, b_idx);
                    if ra == rb || !comp_roots.contains(&rb) {
                        continue;
                    }
                    let d = (nodes[a_idx].0.0 - nodes[b_idx].0.0)
                        .hypot(nodes[a_idx].0.1 - nodes[b_idx].0.1);
                    if d < best.0 {
                        best = (d, a_idx, b_idx, ra, rb);
                    }
                }
            }
            if !best.0.is_finite() {
                break;
            }
            let (d, a_idx, b_idx, ra, rb) = best;
            parent[ra] = rb;
            comp_roots.retain(|&r| r != ra);
            if d > 0.05 {
                missing_owned.push(Pin2Pin {
                    net_id,
                    net_name: net_name.clone(),
                    src_xy: nodes[a_idx].0,
                    dst_xy: nodes[b_idx].0,
                    src_layers: nodes[a_idx].1,
                    dst_layers: nodes[b_idx].1,
                    hpwl: d,
                });
            }
        }
    }

    if missing_owned.is_empty() {
        return 0;
    }

    // Revert non-atomic bulk blocker rip-up; Stage 2C runs cleanly on missing_owned without breaking existing nets!
    let x0 = board.outline.x0;
    let y0 = board.outline.y0;
    let nx = ((board.outline.width() / f_pitch).ceil() as usize).max(4);
    let ny = ((board.outline.height() / f_pitch).ceil() as usize).max(4);
    let nlayers = sig_layers.len().min(8);
    let n2d = nx * ny;
    let total = n2d * nlayers;

    let to_grid = |xy: (f64, f64)| -> (usize, usize) {
        let gx = (((xy.0 - x0) / f_pitch).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy = (((xy.1 - y0) / f_pitch).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        (gx, gy)
    };
    let to_world = |gx: usize, gy: usize| -> (f64, f64) {
        (x0 + gx as f64 * f_pitch, y0 + gy as f64 * f_pitch)
    };

    let mut f_static = vec![0u32; total];
    let mut f_hard = vec![false; total];
    let mut f_via_static = vec![0u32; n2d];

    // Exact cell-center rounded-box obstacle rasterization:
    // On `0.125 mm` rescue, use `0.225 mm` so off-grid `0.40 mm`-pitch QFN pads (BL616 U1 USB_DP/DM)
    // and `0.50 mm` pads (U5/U8/J7) unblock cleanly; `prepend_append_axial_pad_exits` snaps actual
    // copper to the exact pad centerline (`>= 0.200 mm` legal clearance!).
    let pad_inf = if f_pitch <= 0.15 {
        0.5 * knobs.route.trace_width_mm + 0.625 * knobs.route.clearance_mm
    } else {
        0.5 * knobs.route.trace_width_mm + 0.85 * knobs.route.clearance_mm
    };
    let via_inf = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.06;
    for (o_idx, obs) in obstacles.iter().enumerate() {
        let is_escape = o_idx >= pad_obs_len && o_idx < base_obs_len;
        let cur_inf = if is_escape { 0.04 } else { pad_inf };
        let ox = obs.x as f64;
        let oy = obs.y as f64;
        let ohw = obs.hw as f64;
        let ohh = obs.hh as f64;
        let rx = ohw + cur_inf;
        let ry = ohh + cur_inf;
        let gx0 = (((ox - rx - x0) / f_pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((ox + rx - x0) / f_pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((oy - ry - y0) / f_pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((oy + ry - y0) / f_pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        for gy in gy0..=gy1 {
            let cy = y0 + gy as f64 * f_pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            for gx in gx0..=gx1 {
                let cx = x0 + gx as f64 * f_pitch;
                let ddx = ((cx - ox).abs() - ohw).max(0.0);
                if ddx.hypot(ddy) >= cur_inf {
                    continue;
                }
                for l in 0..nlayers {
                    if (obs.layer_mask & (1u32 << l)) == 0 {
                        continue;
                    }
                    let idx = l * n2d + gy * nx + gx;
                    let cur = f_static[idx];
                    f_static[idx] = if obs.net_id == 0 {
                        f_hard[idx] = true;
                        u32::MAX
                    } else if cur == 0 || cur == obs.net_id {
                        obs.net_id
                    } else {
                        u32::MAX
                    };
                }
            }
        }
        let vrx = ohw + via_inf;
        let vry = ohh + via_inf;
        let vgx0 = (((ox - vrx - x0) / f_pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let vgx1 = (((ox + vrx - x0) / f_pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let vgy0 = (((oy - vry - y0) / f_pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let vgy1 = (((oy + vry - y0) / f_pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        let is_drill = obs.net_id == 0 || obs.layer_mask == all_layers_mask;
        for gy in vgy0..=vgy1 {
            let cy = y0 + gy as f64 * f_pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            for gx in vgx0..=vgx1 {
                let cx = x0 + gx as f64 * f_pitch;
                let ddx = ((cx - ox).abs() - ohw).max(0.0);
                if ddx.hypot(ddy) >= via_inf {
                    continue;
                }
                let cur = f_via_static[gy * nx + gx];
                f_via_static[gy * nx + gx] = if is_drill {
                    u32::MAX
                } else if cur == 0 || cur == obs.net_id {
                    obs.net_id
                } else {
                    u32::MAX
                };
            }
        }
    }

    // Rasterize locked chains into BOTH `f_static` AND `f_via_static` (0.62mm Euclidean).
    // On `0.125 mm` rescue, use soft-shovable `0.24 mm` (> 0.20mm wire width = zero physical short!)
    // so rescued nets can thread through `0.50 mm` ribbons and let the RTX 3090 GPU Octilinear
    // Push-and-Shove spread the ribbon apart cleanly to `0.218 mm` clearance!
    let seg_r_mm = if f_pitch <= 0.15 {
        knobs.route.trace_width_mm + 0.04
    } else {
        knobs.route.trace_width_mm + knobs.route.clearance_mm
    };
    let seg_r_cells = (seg_r_mm / f_pitch).ceil() as isize;
    let seg_r2 = {
        let r = seg_r_mm / f_pitch;
        (r * r).ceil() as isize
    };
    let via_seg_r_cells = ((0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm + 0.02) / f_pitch).ceil() as isize;
    let via_seg_r2 = {
        let r = (0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm + 0.02) / f_pitch;
        (r * r).ceil() as isize
    };
    for ch in chains.iter() {
        let Some(li) = sig_layers.iter().position(|l| l == &ch.layer) else {
            continue;
        };
        let base = li * n2d;
        for seg in ch.to_track_segments() {
            let len = (seg.x1 - seg.x0).hypot(seg.y1 - seg.y0);
            let steps = (len / (f_pitch * 0.5)).ceil().max(1.0) as usize;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let (cx, cy) = to_grid((seg.x0 + t * (seg.x1 - seg.x0), seg.y0 + t * (seg.y1 - seg.y0)));
                for dy in -via_seg_r_cells..=via_seg_r_cells {
                    for dx in -via_seg_r_cells..=via_seg_r_cells {
                        let d2 = dx * dx + dy * dy;
                        if d2 > via_seg_r2 {
                            continue;
                        }
                        let gx = cx as isize + dx;
                        let gy = cy as isize + dy;
                        if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                            let v2 = (gy as usize) * nx + (gx as usize);
                            let cur_v = f_via_static[v2];
                            f_via_static[v2] = if cur_v == 0 || cur_v == seg.net_id {
                                seg.net_id
                            } else {
                                u32::MAX
                            };
                            if d2 <= seg_r2 && dx.abs() <= seg_r_cells && dy.abs() <= seg_r_cells {
                                let idx = base + v2;
                                let cur = f_static[idx];
                                f_static[idx] = if cur == 0 || cur == seg.net_id {
                                    seg.net_id
                                } else {
                                    u32::MAX
                                };
                            }
                        }
                    }
                }
            }
        }
    }
    for v in sig_vias.iter() {
        let r_via = v.size + knobs.route.clearance_mm + 0.10;
        let r_trace = 0.5 * v.size + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm + 0.015;
        let gx0 = (((v.x - r_via - x0) / f_pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((v.x + r_via - x0) / f_pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((v.y - r_via - y0) / f_pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((v.y + r_via - y0) / f_pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        for gy in gy0..=gy1 {
            let cy = y0 + gy as f64 * f_pitch;
            let dy = cy - v.y;
            for gx in gx0..=gx1 {
                let cx = x0 + gx as f64 * f_pitch;
                let dist = (cx - v.x).hypot(dy);
                if dist < r_via {
                    f_via_static[gy * nx + gx] = u32::MAX;
                }
                if dist < r_trace {
                    for l in 0..nlayers {
                        let idx = l * n2d + gy * nx + gx;
                        let cur = f_static[idx];
                        f_static[idx] = if cur == 0 || cur == v.net_id {
                            v.net_id
                        } else {
                            u32::MAX
                        };
                    }
                }
            }
        }
    }
    let edge_c = ((0.60 / f_pitch).ceil() as usize).max(1);
    for l in 0..nlayers {
        let base = l * n2d;
        for gy in 0..ny {
            for gx in 0..nx {
                if gx < edge_c || gx + edge_c >= nx || gy < edge_c || gy + edge_c >= ny {
                    f_static[base + gy * nx + gx] = u32::MAX;
                    f_hard[base + gy * nx + gx] = true;
                    f_via_static[gy * nx + gx] = u32::MAX;
                }
            }
        }
    }

    let f_via_r = (knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.05) / f_pitch;
    let f_via_halo_cells = (f_via_r.ceil() as isize).max(2);
    let f_via_halo_r2 = (f_via_r * f_via_r).ceil() as isize;
    let f_vt_r = ((0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm) / f_pitch).ceil() as isize;
    let f_vt_r2 = {
        let r = (0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm) / f_pitch;
        (r * r).ceil() as isize
    };
    let f_via_mm = if f_pitch <= 0.15 {
        28.0f64
    } else {
        knobs.route.via_cost.max(36.0) as f64
    };
    let f_via_cost = ((f_via_mm / f_pitch) * 10.0).round() as u32;

    let res = run_single_universe(
        2,
        nx,
        ny,
        nlayers,
        &f_static,
        &f_hard,
        &f_via_static,
        f_via_halo_cells,
        f_via_halo_r2,
        f_vt_r,
        f_vt_r2,
        &missing_owned,
        to_grid,
        f_via_cost,
    );

    let mut rescued = 0usize;
    for (mi, path) in res.paths.iter().enumerate() {
        if path.is_empty() {
            continue;
        }
        let conn = &missing_owned[mi];
        if path.len() == 1 {
            if let Some(ch) = OctiChain::from_polyline(
                conn.net_id,
                sig_layers[path[0].2].clone(),
                knobs.route.trace_width_mm,
                &[conn.src_xy, conn.dst_xy],
                0.15,
            ) {
                chains.push(ch);
                rescued += 1;
            }
            continue;
        }
        let mut pad_extents: Vec<(u32, f64, f64, f64, f64)> = Vec::new();
        for fp in &board.footprints {
            let rad = fp.rot_deg.to_radians();
            let rc = rad.cos().abs();
            let rs = rad.sin().abs();
            for pad in &fp.pads {
                if pad.thru_hole || pad.net_id != conn.net_id {
                    continue;
                }
                let pw = pad.size_x * rc + pad.size_y * rs;
                let ph = pad.size_x * rs + pad.size_y * rc;
                if (ph - pw).abs() > 0.05 {
                    let (px, py) = fp.pad_world_pos(pad);
                    pad_extents.push((pad.net_id, px, py, 0.5 * pw, 0.5 * ph));
                }
            }
        }
        let mut cand_chains: Vec<OctiChain> = Vec::new();
        let mut cand_vias: Vec<Via> = Vec::new();
        let mut run_start = 0usize;
        for k in 1..path.len() {
            if path[k].2 != path[k - 1].2 {
                let mut pts = Vec::new();
                if run_start == 0 {
                    pts.push(conn.src_xy);
                }
                for &(gx, gy, _) in &path[run_start..k] {
                    pts.push(to_world(gx, gy));
                }
                prepend_append_axial_pad_exits(&mut pts, conn.net_id, &pad_extents);
                if let Some(ch) = OctiChain::from_polyline(
                    conn.net_id,
                    sig_layers[path[run_start].2].clone(),
                    knobs.route.trace_width_mm,
                    &pts,
                    0.15,
                ) {
                    cand_chains.push(ch);
                }
                let (vx, vy) = to_world(path[k - 1].0, path[k - 1].1);
                cand_vias.push(Via {
                    x: vx,
                    y: vy,
                    size: knobs.route.via_diameter_mm,
                    drill: knobs.route.via_drill_mm,
                    net_id: conn.net_id,
                });
                run_start = k;
            }
        }
        let mut pts = Vec::new();
        if run_start == 0 {
            pts.push(conn.src_xy);
        }
        for &(gx, gy, _) in &path[run_start..] {
            pts.push(to_world(gx, gy));
        }
        pts.push(conn.dst_xy);
        prepend_append_axial_pad_exits(&mut pts, conn.net_id, &pad_extents);
        if let Some(ch) = OctiChain::from_polyline(
            conn.net_id,
            sig_layers[path[run_start].2].clone(),
            knobs.route.trace_width_mm,
            &pts,
            0.15,
        ) {
            cand_chains.push(ch);
        }
        // Reject any rescued path whose new via violates foreign pad, via, or trace clearance!
        let via_req_pad = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm;
        let via_req_via = knobs.route.via_diameter_mm + knobs.route.clearance_mm;
        let vias_ok = cand_vias.iter().all(|v| {
            let obs_ok = obstacles.iter().all(|o| {
                if o.net_id == v.net_id {
                    return true;
                }
                let ddx = ((v.x - o.x as f64).abs() - o.hw as f64).max(0.0);
                let ddy = ((v.y - o.y as f64).abs() - o.hh as f64).max(0.0);
                ddx.hypot(ddy) >= via_req_pad - 0.005
            });
            let sv_ok = sig_vias.iter().all(|sv| {
                sv.net_id == v.net_id || (v.x - sv.x).hypot(v.y - sv.y) >= via_req_via - 0.005
            });
            let tr_ok = chains.iter().all(|och| {
                if och.net_id == v.net_id {
                    return true;
                }
                let req = 0.5 * v.size + 0.5 * och.width + knobs.route.clearance_mm;
                och.vertices()
                    .windows(2)
                    .all(|w| seg_box_dist(w[0], w[1], v.x, v.y, v.x, v.y) >= req - 0.005)
            });
            obs_ok && sv_ok && tr_ok
        });
        if vias_ok && !cand_chains.is_empty() {
            chains.extend(cand_chains);
            sig_vias.extend(cand_vias);
            rescued += 1;
        }
    }
    rescued
}

/// Insert an axial pad-center exit stub past the pad tip (`half_len + 0.22 mm`) whenever a
/// polyline starts or ends at a rectangular SMD pad, preventing off-grid sideways snaps from
/// clipping adjacent `0.50 mm`-pitch pads (U5/U8/J7/U1)!
fn prepend_append_axial_pad_exits(
    pts: &mut Vec<(f64, f64)>,
    net_id: u32,
    pad_extents: &[(u32, f64, f64, f64, f64)],
) {
    if pts.len() < 2 || pad_extents.is_empty() {
        return;
    }
    // Start endpoint
    if let Some(&(_, px, py, hw, hh)) = pad_extents
        .iter()
        .find(|&&(nid, px, py, _, _)| nid == net_id && (px - pts[0].0).hypot(py - pts[0].1) < 0.06)
    {
        let vert = hh > hw;
        let exit_dist = (if vert { hh } else { hw }) + 0.20;
        // Pick the first point beyond `exit_dist` (or the last point) to determine exit direction.
        let target_idx = pts
            .iter()
            .enumerate()
            .skip(1)
            .find(|&(_, &p)| (p.0 - px).hypot(p.1 - py) >= exit_dist)
            .map(|(i, _)| i);
        if let Some(ti) = target_idx {
            let t = pts[ti];
            let sgn = if vert {
                if (t.1 - py).abs() > 1e-3 { (t.1 - py).signum() } else { 0.0 }
            } else if (t.0 - px).abs() > 1e-3 {
                (t.0 - px).signum()
            } else {
                0.0
            };
            if sgn != 0.0 {
                let p_tip = if vert {
                    (px, py + sgn * exit_dist)
                } else {
                    (px + sgn * exit_dist, py)
                };
                // Only insert if the existing path doesn't already travel cleanly along the pad centerline.
                let off_axis = if vert {
                    (pts[1].0 - px).abs() > 0.02
                } else {
                    (pts[1].1 - py).abs() > 0.02
                };
                if off_axis {
                    let mut next = Vec::with_capacity(pts.len() + 2);
                    next.push(pts[0]);
                    next.push(p_tip);
                    next.extend_from_slice(&pts[ti..]);
                    *pts = next;
                }
            }
        }
    }
    // End endpoint
    if pts.len() >= 2 {
        let last = pts.len() - 1;
        if let Some(&(_, px, py, hw, hh)) = pad_extents
            .iter()
            .find(|&&(nid, px, py, _, _)| nid == net_id && (px - pts[last].0).hypot(py - pts[last].1) < 0.06)
        {
            let vert = hh > hw;
            let exit_dist = (if vert { hh } else { hw }) + 0.20;
            let target_idx = pts
                .iter()
                .enumerate()
                .rev()
                .skip(1)
                .find(|&(_, &p)| (p.0 - px).hypot(p.1 - py) >= exit_dist)
                .map(|(i, _)| i);
            if let Some(ti) = target_idx {
                let t = pts[ti];
                let sgn = if vert {
                    if (t.1 - py).abs() > 1e-3 { (t.1 - py).signum() } else { 0.0 }
                } else if (t.0 - px).abs() > 1e-3 {
                    (t.0 - px).signum()
                } else {
                    0.0
                };
                if sgn != 0.0 {
                    let p_tip = if vert {
                        (px, py + sgn * exit_dist)
                    } else {
                        (px + sgn * exit_dist, py)
                    };
                    let off_axis = if vert {
                        (pts[last - 1].0 - px).abs() > 0.02
                    } else {
                        (pts[last - 1].1 - py).abs() > 0.02
                    };
                    if off_axis {
                        let end_pt = pts[last];
                        pts.truncate(ti + 1);
                        pts.push(p_tip);
                        pts.push(end_pt);
                    }
                }
            }
        }
    }
}

/// Straighten off-grid `< 0.30 mm` pad-snap segments along each rectangular SMD pad's exact long axis
/// (`0°` for wide pads, `90°` for tall pads), accepting only strictly cleaner replacements!
fn align_pad_exits(
    chains: &mut [OctiChain],
    board: &Board,
    obstacles: &[StaticObs],
    sig_layers: &[String],
    eff_clr: f64,
) {
    // Collect `(net_id, px, py, hw, hh)` for non-square SMD pads.
    let mut pad_axes: Vec<(u32, f64, f64, f64, f64)> = Vec::new();
    for fp in &board.footprints {
        let rad = fp.rot_deg.to_radians();
        let rc = rad.cos().abs();
        let rs = rad.sin().abs();
        for pad in &fp.pads {
            if pad.thru_hole || pad.net_id == 0 {
                continue;
            }
            let pw = pad.size_x * rc + pad.size_y * rs;
            let ph = pad.size_x * rs + pad.size_y * rc;
            if (ph - pw).abs() > 0.05 {
                let (px, py) = fp.pad_world_pos(pad);
                pad_axes.push((pad.net_id, px, py, 0.5 * pw, 0.5 * ph));
            }
        }
    }
    if pad_axes.is_empty() {
        return;
    }
    let scores = chain_violation_scores(chains, obstacles, sig_layers, eff_clr);
    let mut cur_total: f64 = scores.iter().sum();
    for ci in 0..chains.len() {
        if scores[ci] <= 1e-4 {
            continue;
        }
        let ch = &chains[ci];
        let verts = ch.vertices();
        if verts.len() < 3 {
            continue;
        }
        let mut pts = verts.clone();
        let mut modified = false;
        // Check start pad exit: if `pts[0]` is a rectangular SMD pad, enforce an axial exit
        // all the way past the pad's outer tip (`hw + 0.12` or `hh + 0.12`) before bending off-axis!
        if let Some(&(_, px, py, hw, hh)) = pad_axes
            .iter()
            .find(|&&(nid, px, py, _, _)| nid == ch.net_id && (px - pts[0].0).hypot(py - pts[0].1) < 0.06)
        {
            let vert_axis = hh > hw;
            let tip_reach = (if vert_axis { hh } else { hw }) + 0.5 * ch.width + eff_clr + 0.02;
            // Find first vertex outside the pad's long-axis reach.
            let first_out = pts
                .iter()
                .enumerate()
                .skip(1)
                .find(|&(_, p)| {
                    if vert_axis {
                        (p.1 - py).abs() >= tip_reach
                    } else {
                        (p.0 - px).abs() >= tip_reach
                    }
                })
                .map(|(i, _)| i);
            let bends_inside = pts[1..first_out.unwrap_or(pts.len())].iter().any(|p| {
                if vert_axis {
                    (p.0 - px).abs() > 0.005
                } else {
                    (p.1 - py).abs() > 0.005
                }
            });
            if bends_inside {
                let ref_pt = first_out.map(|i| pts[i]).unwrap_or(*pts.last().unwrap());
                let dir = if vert_axis {
                    if ref_pt.1 >= py { 1.0 } else { -1.0 }
                } else if ref_pt.0 >= px {
                    1.0
                } else {
                    -1.0
                };
                let tip_pt = if vert_axis {
                    (px, py + dir * tip_reach)
                } else {
                    (px + dir * tip_reach, py)
                };
                let mut rebuilt = vec![pts[0], tip_pt];
                if let Some(fi) = first_out {
                    rebuilt.extend_from_slice(&pts[fi..]);
                } else {
                    rebuilt.push(*pts.last().unwrap());
                }
                pts = rebuilt;
                modified = true;
            }
        }
        // Check end pad exit symmetrically.
        let last = pts.len() - 1;
        if let Some(&(_, px, py, hw, hh)) = pad_axes
            .iter()
            .find(|&&(nid, px, py, _, _)| nid == ch.net_id && (px - pts[last].0).hypot(py - pts[last].1) < 0.06)
        {
            let vert_axis = hh > hw;
            let tip_reach = (if vert_axis { hh } else { hw }) + 0.5 * ch.width + eff_clr + 0.02;
            let first_out = pts
                .iter()
                .enumerate()
                .rev()
                .skip(1)
                .find(|&(_, p)| {
                    if vert_axis {
                        (p.1 - py).abs() >= tip_reach
                    } else {
                        (p.0 - px).abs() >= tip_reach
                    }
                })
                .map(|(i, _)| i);
            let start_chk = first_out.map(|i| i + 1).unwrap_or(0);
            let bends_inside = pts[start_chk..last].iter().any(|p| {
                if vert_axis {
                    (p.0 - px).abs() > 0.005
                } else {
                    (p.1 - py).abs() > 0.005
                }
            });
            if bends_inside {
                let ref_pt = first_out.map(|i| pts[i]).unwrap_or(pts[0]);
                let dir = if vert_axis {
                    if ref_pt.1 >= py { 1.0 } else { -1.0 }
                } else if ref_pt.0 >= px {
                    1.0
                } else {
                    -1.0
                };
                let tip_pt = if vert_axis {
                    (px, py + dir * tip_reach)
                } else {
                    (px + dir * tip_reach, py)
                };
                let mut rebuilt = if let Some(fi) = first_out {
                    pts[..=fi].to_vec()
                } else {
                    vec![pts[0]]
                };
                rebuilt.push(tip_pt);
                rebuilt.push(pts[last]);
                pts = rebuilt;
                modified = true;
            }
        }
        if !modified {
            continue;
        }
        if let Some(cand) = OctiChain::from_polyline(ch.net_id, ch.layer.clone(), ch.width, &pts, 0.0) {
            let old_ch = chains[ci].clone();
            chains[ci] = cand;
            let new_total: f64 = chain_violation_scores(chains, obstacles, sig_layers, eff_clr)
                .iter()
                .sum();
            if new_total + 1e-5 < cur_total {
                cur_total = new_total;
            } else {
                chains[ci] = old_ch;
            }
        }
    }
}

/// Insert 45-degree bumps on any chain still violating clearance against a static obstacle (via/pad)
/// so the subsequent RTX 3090 GPU shove pass has an unpinned segment to slide past `eff_clr`!
fn insert_clearance_bumps(
    chains: &mut [OctiChain],
    obstacles: &[StaticObs],
    sig_layers: &[String],
    eff_clr: f64,
) -> usize {
    let obs_items: Vec<ObsTreeItem> = obstacles
        .iter()
        .map(|o| ObsTreeItem {
            x0: (o.x - o.hw) as f64,
            y0: (o.y - o.hh) as f64,
            x1: (o.x + o.hw) as f64,
            y1: (o.y + o.hh) as f64,
            layer_mask: o.layer_mask,
            net_id: o.net_id,
        })
        .collect();
    let obs_tree = RTree::bulk_load(obs_items);
    let mut inserted = 0usize;

    for chain in chains.iter_mut() {
        let li = sig_layers.iter().position(|l| l == &chain.layer).unwrap_or(0) as u32;
        let lbit = 1u32 << li;
        let hw = 0.5 * chain.width;
        let req = hw + eff_clr;
        let mut s_idx = 0usize;
        let mut chain_bumps = 0usize;
        while s_idx < chain.segs.len() && chain_bumps < 4 {
            let verts = chain.vertices();
            if s_idx + 1 >= verts.len() {
                break;
            }
            let a = verts[s_idx];
            let b = verts[s_idx + 1];
            let seg_len = (b.0 - a.0).hypot(b.1 - a.1);
            // Never insert a 45-deg bump on a short pad-exit segment (keeps 0.50mm QFP/QFN exits dead-center!).
            if (s_idx == 0 || s_idx + 1 == chain.segs.len()) && seg_len < 0.85 {
                s_idx += 1;
                continue;
            }
            let env = AABB::from_corners(
                [a.0.min(b.0) - req, a.1.min(b.1) - req],
                [a.0.max(b.0) + req, a.1.max(b.1) + req],
            );
            let mut hit_obs: Option<((f64, f64), f64, f64)> = None;
            for o in obs_tree.locate_in_envelope_intersecting(env) {
                if (o.layer_mask & lbit) == 0 || o.net_id == chain.net_id {
                    continue;
                }
                if seg_box_dist(a, b, o.x0, o.y0, o.x1, o.y1) < req {
                    let ox = 0.5 * (o.x0 + o.x1);
                    let oy = 0.5 * (o.y0 + o.y1);
                    let (nx, ny) = chain.segs[s_idx].heading.normal();
                    let side = if (a.0 - ox) * nx + (a.1 - oy) * ny >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let r = (0.5 * (o.x1 - o.x0)).max(0.5 * (o.y1 - o.y0)) + req;
                    let span = (seg_len * 0.35).min(r).clamp(0.18, 0.55);
                    hit_obs = Some(((ox, oy), span, side));
                    break;
                }
            }
            if let Some((center, span, side)) = hit_obs
                && chain.insert_45_bump(s_idx, center, span, side).is_some()
            {
                inserted += 1;
                chain_bumps += 1;
                s_idx += 4;
                continue;
            }
            s_idx += 1;
        }
    }
    inserted
}

type UnconnectedPair = (u32, (f64, f64), (f64, f64));

/// Find remaining unconnected terminal pairs `(net_id, src_xy, dst_xy)` via exact `0.025 mm` union-find.
fn find_unconnected_pairs(
    conns: &[Pin2Pin],
    port_to_raw: &HashMap<(u32, i32, i32), (f64, f64, u32)>,
    chains: &[OctiChain],
    sig_vias: &[Via],
) -> Vec<UnconnectedPair> {
    let mut net_conns: BTreeMap<u32, Vec<&Pin2Pin>> = BTreeMap::new();
    for c in conns {
        net_conns.entry(c.net_id).or_default().push(c);
    }
    let mut pairs = Vec::new();
    for (net_id, nc) in net_conns {
        let mut nodes: Vec<(f64, f64)> = Vec::new();
        let mut add_term = |pt: (f64, f64)| -> usize {
            if let Some(pos) = nodes.iter().position(|&p| (p.0 - pt.0).hypot(p.1 - pt.1) < 0.06) {
                pos
            } else {
                nodes.push(pt);
                nodes.len() - 1
            }
        };
        for c in &nc {
            let sk = (net_id, (c.src_xy.0 * 100.0).round() as i32, (c.src_xy.1 * 100.0).round() as i32);
            let dk = (net_id, (c.dst_xy.0 * 100.0).round() as i32, (c.dst_xy.1 * 100.0).round() as i32);
            let s_raw = port_to_raw.get(&sk).map(|&(x, y, _)| (x, y)).unwrap_or(c.src_xy);
            let d_raw = port_to_raw.get(&dk).map(|&(x, y, _)| (x, y)).unwrap_or(c.dst_xy);
            let _ = add_term(s_raw);
            let _ = add_term(d_raw);
        }
        let base_terms = nodes.len();
        if base_terms < 2 {
            continue;
        }
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut add_pt = |pt: (f64, f64)| -> usize {
            if let Some(pos) = nodes.iter().position(|&p| (p.0 - pt.0).hypot(p.1 - pt.1) < 0.025) {
                pos
            } else {
                nodes.push(pt);
                nodes.len() - 1
            }
        };
        for ch in chains {
            if ch.net_id == net_id {
                let a = add_pt(ch.start);
                let b = add_pt(ch.end);
                edges.push((a, b));
            }
        }
        for v in sig_vias {
            if v.net_id == net_id {
                let _ = add_pt((v.x, v.y));
            }
        }
        let mut parent: Vec<usize> = (0..nodes.len()).collect();
        let find = |p: &mut [usize], mut x: usize| -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        };
        for (a, b) in edges {
            let ra = find(&mut parent, a);
            let rb = find(&mut parent, b);
            if ra != rb {
                parent[ra] = rb;
            }
        }
        let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..base_terms {
            by_root.entry(find(&mut parent, i)).or_default().push(i);
        }
        if by_root.len() < 2 {
            continue;
        }
        let comps: Vec<Vec<usize>> = by_root.into_values().collect();
        // Emit one closest pair for EVERY disconnected component `comps[c]` (`c >= 1`) so
        // 3+ pin nets (TGT_DP_RAW, ETH_RST, GPIO33, GPIO26) commit partial progress cleanly!
        for c_idx in 1..comps.len() {
            let mut best_d = f64::INFINITY;
            let mut best_ab = (nodes[comps[0][0]], nodes[comps[c_idx][0]]);
            for &a in &comps[0] {
                for &b in &comps[c_idx] {
                    let d = (nodes[a].0 - nodes[b].0).hypot(nodes[a].1 - nodes[b].1);
                    if d < best_d {
                        best_d = d;
                        best_ab = (nodes[a], nodes[b]);
                    }
                }
            }
            pairs.push((net_id, best_ab.0, best_ab.1));
        }
    }
    pairs
}

/// Exact `rstar` signal-via nudger: for any signal via violating clearance against a foreign trace
/// or pad, tries shifting the via by `0.15–0.35 mm` in 8 octilinear directions (re-anchoring its
/// attached chains cleanly) and commits ONLY if total board violation score strictly decreases!
#[allow(clippy::too_many_arguments)]
fn nudge_violating_vias(
    chains: &mut [OctiChain],
    sig_vias: &mut [Via],
    obstacles: &mut Vec<StaticObs>,
    base_obs_len: usize,
    sig_layers: &[String],
    all_layers_mask: u32,
    eff_clr: f64,
) {
    let mut cur_total: f64 = chain_violation_scores(chains, obstacles, sig_layers, eff_clr)
        .iter()
        .sum();
    if cur_total <= 1e-4 {
        return;
    }
    const OFFSETS: [(f64, f64); 16] = [
        (0.20, 0.0),
        (-0.20, 0.0),
        (0.0, 0.20),
        (0.0, -0.20),
        (0.15, 0.15),
        (0.15, -0.15),
        (-0.15, 0.15),
        (-0.15, -0.15),
        (0.32, 0.0),
        (-0.32, 0.0),
        (0.0, 0.32),
        (0.0, -0.32),
        (0.25, 0.25),
        (0.25, -0.25),
        (-0.25, 0.25),
        (-0.25, -0.25),
    ];
    let mut nudged = 0usize;
    for vi in 0..sig_vias.len() {
        let v = sig_vias[vi].clone();
        // Check if this via actually has a foreign trace within `0.5*v.size + 0.5*w + eff_clr`.
        let has_hit = chains.iter().any(|ch| {
            if ch.net_id == v.net_id {
                return false;
            }
            let req = 0.5 * v.size + 0.5 * ch.width + eff_clr;
            ch.vertices()
                .windows(2)
                .any(|w| seg_box_dist(w[0], w[1], v.x, v.y, v.x, v.y) < req)
        });
        if !has_hit {
            continue;
        }
        // Collect chains attached to this via.
        let attached: Vec<(usize, bool, bool)> = chains
            .iter()
            .enumerate()
            .filter_map(|(ci, ch)| {
                if ch.net_id != v.net_id {
                    return None;
                }
                let at_s = (ch.start.0 - v.x).hypot(ch.start.1 - v.y) < 0.08;
                let at_e = (ch.end.0 - v.x).hypot(ch.end.1 - v.y) < 0.08;
                if at_s || at_e {
                    Some((ci, at_s, at_e))
                } else {
                    None
                }
            })
            .collect();
        if attached.is_empty() {
            continue;
        }
        for &(dx, dy) in &OFFSETS {
            let nx = v.x + dx;
            let ny = v.y + dy;
            // Verify new via spot clears all foreign pads/keepouts and all foreign signal vias.
            let pad_ok = obstacles[..base_obs_len].iter().all(|o| {
                if o.net_id == v.net_id {
                    return true;
                }
                let ddx = ((nx - o.x as f64).abs() - o.hw as f64).max(0.0);
                let ddy = ((ny - o.y as f64).abs() - o.hh as f64).max(0.0);
                ddx.hypot(ddy) >= 0.5 * v.size + eff_clr
            });
            let via_ok = sig_vias.iter().enumerate().all(|(oj, ov)| {
                oj == vi || ov.net_id == v.net_id || (nx - ov.x).hypot(ny - ov.y) >= v.size + eff_clr
            });
            if !pad_ok || !via_ok {
                continue;
            }
            let saved_chains: Vec<(usize, OctiChain)> = attached
                .iter()
                .map(|&(ci, _, _)| (ci, chains[ci].clone()))
                .collect();
            let mut rebuild_ok = true;
            for &(ci, at_s, at_e) in &attached {
                let mut pts = chains[ci].vertices();
                if at_s {
                    pts.insert(0, (nx, ny));
                }
                if at_e {
                    pts.push((nx, ny));
                }
                if let Some(nc) = OctiChain::from_polyline(
                    chains[ci].net_id,
                    chains[ci].layer.clone(),
                    chains[ci].width,
                    &pts,
                    0.15,
                ) {
                    chains[ci] = nc;
                } else {
                    rebuild_ok = false;
                    break;
                }
            }
            if rebuild_ok {
                sig_vias[vi].x = nx;
                sig_vias[vi].y = ny;
                obstacles.truncate(base_obs_len);
                for sv in sig_vias.iter() {
                    obstacles.push(StaticObs {
                        x: sv.x as f32,
                        y: sv.y as f32,
                        hw: (0.5 * sv.size) as f32,
                        hh: (0.5 * sv.size) as f32,
                        layer_mask: all_layers_mask,
                        net_id: sv.net_id,
                    });
                }
                let next_total: f64 = chain_violation_scores(chains, obstacles, sig_layers, eff_clr)
                    .iter()
                    .sum();
                if next_total + 1e-4 < cur_total {
                    cur_total = next_total;
                    nudged += 1;
                    break;
                }
            }
            // Rollback.
            sig_vias[vi].x = v.x;
            sig_vias[vi].y = v.y;
            for (ci, old_ch) in saved_chains {
                chains[ci] = old_ch;
            }
            obstacles.truncate(base_obs_len);
            for sv in sig_vias.iter() {
                obstacles.push(StaticObs {
                    x: sv.x as f32,
                    y: sv.y as f32,
                    hw: (0.5 * sv.size) as f32,
                    hh: (0.5 * sv.size) as f32,
                    layer_mask: all_layers_mask,
                    net_id: sv.net_id,
                });
            }
        }
    }
    eprintln!("[ocean] nudge_violating_vias: nudged={} remaining_score={:.3}", nudged, cur_total);
}

/// Exact `rstar` 1D coordinate-descent clearance nudge: for every chain still violating `eff_clr`,
/// tries sliding each unpinned segment by small offsets `[±0.02, ±0.04, ±0.08, ±0.14]` and commits
/// any move that strictly lowers total board violation score without introducing any new conflict!
fn zero_clearance_nudge(
    chains: &mut [OctiChain],
    obstacles: &[StaticObs],
    sig_layers: &[String],
    eff_clr: f64,
) {
    let mut scores = chain_violation_scores(chains, obstacles, sig_layers, eff_clr);
    let mut cur_total: f64 = scores.iter().sum();
    if cur_total <= 1e-4 {
        return;
    }
    let viol_indices: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &s)| s > 1e-4)
        .map(|(i, _)| i)
        .collect();
    const DELTAS: [f64; 8] = [0.02, -0.02, 0.04, -0.04, 0.08, -0.08, 0.14, -0.14];
    for ci in viol_indices {
        if scores[ci] <= 1e-4 {
            continue;
        }
        let n_segs = chains[ci].segs.len();
        for s_idx in 1..n_segs.saturating_sub(1) {
            if chains[ci].segs[s_idx].pinned {
                continue;
            }
            for &dt in &DELTAS {
                let backup = chains[ci].clone();
                if !chains[ci].try_slide_offset(s_idx, dt, 0.04) {
                    chains[ci] = backup;
                    continue;
                }
                let next_scores = chain_violation_scores(chains, obstacles, sig_layers, eff_clr);
                let next_total: f64 = next_scores.iter().sum();
                if next_total + 1e-5 < cur_total {
                    cur_total = next_total;
                    scores = next_scores;
                    if scores[ci] <= 1e-4 {
                        break;
                    }
                } else {
                    chains[ci] = backup;
                }
            }
            if scores[ci] <= 1e-4 {
                break;
            }
        }
    }
}

/// Fast local-window `0.0625 mm` (`62.5 um`, exact 8 cells = `0.50 mm` pitch!) 8-direction
/// octilinear A* micro-router for a single `(src_xy -> dst_xy)` pair.
/// Rasterizes ONLY static obstacles, foreign chains (excluding `skip_chain`), and vias intersecting
/// the local bounding box (`±margin_mm`), so each call takes `~5–25 ms`!
#[allow(clippy::too_many_arguments)]
fn local_micro_astar(
    net_id: u32,
    src_xy: (f64, f64),
    src_mask: u32,
    dst_xy: (f64, f64),
    dst_mask: u32,
    chains: &[OctiChain],
    skip_chain: Option<usize>,
    sig_vias: &[Via],
    obstacles: &[StaticObs],
    board: &Board,
    knobs: &Knobs,
    sig_layers: &[String],
    all_layers_mask: u32,
    pad_extents: &[(u32, f64, f64, f64, f64)],
    pad_inf: f64,
    seg_r_mm: f64,
    allow_vias: bool,
    margin_mm: f64,
) -> Option<(Vec<OctiChain>, Vec<Via>)> {
    let pitch = 0.0625f64;
    let bx0 = (src_xy.0.min(dst_xy.0) - margin_mm).max(board.outline.x0 + 0.55);
    let by0 = (src_xy.1.min(dst_xy.1) - margin_mm).max(board.outline.y0 + 0.55);
    let bx1 = (src_xy.0.max(dst_xy.0) + margin_mm).min(board.outline.x1 - 0.55);
    let by1 = (src_xy.1.max(dst_xy.1) + margin_mm).min(board.outline.y1 - 0.55);
    let nx = ((bx1 - bx0) / pitch).ceil() as usize + 1;
    let ny = ((by1 - by0) / pitch).ceil() as usize + 1;
    if nx < 4 || ny < 4 || nx * ny > 350_000 {
        return None;
    }
    let nlayers = sig_layers.len().min(8);
    let n2d = nx * ny;
    let to_grid = |xy: (f64, f64)| -> (usize, usize) {
        let gx = (((xy.0 - bx0) / pitch).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy = (((xy.1 - by0) / pitch).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        (gx, gy)
    };
    let to_world = |gx: usize, gy: usize| -> (f64, f64) {
        (bx0 + gx as f64 * pitch, by0 + gy as f64 * pitch)
    };

    let mut blocked = vec![false; nlayers * n2d];
    let mut via_blocked = vec![!allow_vias; n2d];

    // 1. Static obstacles (exact cell-center rounded-box).
    let via_inf = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.04;
    for obs in obstacles {
        if obs.net_id == net_id {
            continue;
        }
        let ox = obs.x as f64;
        let oy = obs.y as f64;
        let ohw = obs.hw as f64;
        let ohh = obs.hh as f64;
        let max_r = via_inf.max(pad_inf);
        if ox + ohw + max_r < bx0 || ox - ohw - max_r > bx1 || oy + ohh + max_r < by0 || oy - ohh - max_r > by1 {
            continue;
        }
        let rx = ohw + pad_inf;
        let ry = ohh + pad_inf;
        let gx0 = (((ox - rx - bx0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((ox + rx - bx0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((oy - ry - by0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((oy + ry - by0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        for gy in gy0..=gy1 {
            let cy = by0 + gy as f64 * pitch;
            let ddy = ((cy - oy).abs() - ohh).max(0.0);
            for gx in gx0..=gx1 {
                let cx = bx0 + gx as f64 * pitch;
                let ddx = ((cx - ox).abs() - ohw).max(0.0);
                // Relax pad inflation slightly within 0.85mm of start/end pads so fine-pitch QFP/QFN/BGA
                // pads can exit cleanly along their centerline.
                let near_term = (cx - src_xy.0).hypot(cy - src_xy.1) < 0.85
                    || (cx - dst_xy.0).hypot(cy - dst_xy.1) < 0.85;
                let clr_mode_thresh = 0.5 * knobs.route.trace_width_mm + 0.90 * knobs.route.clearance_mm;
                let near_cap = if pad_inf >= clr_mode_thresh {
                    pad_inf.min(0.275)
                } else {
                    0.5 * knobs.route.trace_width_mm + 0.675 * knobs.route.clearance_mm
                };
                let cur_pad_inf = if near_term { pad_inf.min(near_cap) } else { pad_inf };
                if ddx.hypot(ddy) < cur_pad_inf {
                    for l in 0..nlayers {
                        if (obs.layer_mask & (1u32 << l)) != 0 {
                            blocked[l * n2d + gy * nx + gx] = true;
                        }
                    }
                }
            }
        }
        if allow_vias {
            let vrx = ohw + via_inf;
            let vry = ohh + via_inf;
            let vgx0 = (((ox - vrx - bx0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let vgx1 = (((ox + vrx - bx0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
            let vgy0 = (((oy - vry - by0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            let vgy1 = (((oy + vry - by0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
            for gy in vgy0..=vgy1 {
                let cy = by0 + gy as f64 * pitch;
                let ddy = ((cy - oy).abs() - ohh).max(0.0);
                for gx in vgx0..=vgx1 {
                    let cx = bx0 + gx as f64 * pitch;
                    let ddx = ((cx - ox).abs() - ohw).max(0.0);
                    if ddx.hypot(ddy) < via_inf {
                        via_blocked[gy * nx + gx] = true;
                    }
                }
            }
        }
    }
    // Also prevent same-net via hole_to_hole collisions against existing signal vias!
    if allow_vias {
        let same_via_r = knobs.route.via_drill_mm + 0.25;
        for sv in sig_vias {
            if sv.net_id != net_id {
                continue;
            }
            if sv.x + same_via_r < bx0 || sv.x - same_via_r > bx1 || sv.y + same_via_r < by0 || sv.y - same_via_r > by1 {
                continue;
            }
            let vgx0 = (((sv.x - same_via_r - bx0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let vgx1 = (((sv.x + same_via_r - bx0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
            let vgy0 = (((sv.y - same_via_r - by0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            let vgy1 = (((sv.y + same_via_r - by0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
            for gy in vgy0..=vgy1 {
                let cy = by0 + gy as f64 * pitch;
                for gx in vgx0..=vgx1 {
                    let cx = bx0 + gx as f64 * pitch;
                    if (cx - sv.x).hypot(cy - sv.y) < same_via_r {
                        via_blocked[gy * nx + gx] = true;
                    }
                }
            }
        }
    }

    // 2. Foreign chains (exact Euclidean distance to segment).
    let via_seg_r = 0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm + 0.02;
    let max_sr = if allow_vias { via_seg_r.max(seg_r_mm) } else { seg_r_mm };
    for (ci, ch) in chains.iter().enumerate() {
        if Some(ci) == skip_chain || ch.net_id == net_id {
            continue;
        }
        let Some(li) = sig_layers.iter().position(|l| l == &ch.layer) else {
            continue;
        };
        let base = li * n2d;
        for w in ch.vertices().windows(2) {
            let (a, b) = (w[0], w[1]);
            if a.0.max(b.0) + max_sr < bx0
                || a.0.min(b.0) - max_sr > bx1
                || a.1.max(b.1) + max_sr < by0
                || a.1.min(b.1) - max_sr > by1
            {
                continue;
            }
            let gx0 = (((a.0.min(b.0) - max_sr - bx0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let gx1 = (((a.0.max(b.0) + max_sr - bx0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
            let gy0 = (((a.1.min(b.1) - max_sr - by0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            let gy1 = (((a.1.max(b.1) + max_sr - by0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
            for gy in gy0..=gy1 {
                let cy = by0 + gy as f64 * pitch;
                for gx in gx0..=gx1 {
                    let cx = bx0 + gx as f64 * pitch;
                    let d = seg_box_dist(a, b, cx, cy, cx, cy);
                    if d < seg_r_mm {
                        blocked[base + gy * nx + gx] = true;
                    }
                    if allow_vias && d < via_seg_r {
                        via_blocked[gy * nx + gx] = true;
                    }
                }
            }
        }
    }

    // 3. Foreign signal vias.
    let r_v2v = knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.05;
    let r_v2t = 0.5 * knobs.route.via_diameter_mm + 0.5 * knobs.route.trace_width_mm + knobs.route.clearance_mm + 0.02;
    for v in sig_vias {
        if v.net_id == net_id {
            continue;
        }
        if v.x + r_v2v < bx0 || v.x - r_v2v > bx1 || v.y + r_v2v < by0 || v.y - r_v2v > by1 {
            continue;
        }
        let gx0 = (((v.x - r_v2v - bx0) / pitch).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gx1 = (((v.x + r_v2v - bx0) / pitch).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy0 = (((v.y - r_v2v - by0) / pitch).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let gy1 = (((v.y + r_v2v - by0) / pitch).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
        for gy in gy0..=gy1 {
            let cy = by0 + gy as f64 * pitch;
            for gx in gx0..=gx1 {
                let cx = bx0 + gx as f64 * pitch;
                let d = (cx - v.x).hypot(cy - v.y);
                if d < r_v2t {
                    for l in 0..nlayers {
                        blocked[l * n2d + gy * nx + gx] = true;
                    }
                }
                if allow_vias && d < r_v2v {
                    via_blocked[gy * nx + gx] = true;
                }
            }
        }
    }

    let (sx, sy) = to_grid(src_xy);
    let (tx, ty) = to_grid(dst_xy);
    let total = nlayers * n2d;
    let mut g_cost = vec![u32::MAX; total];
    let mut parent = vec![u32::MAX; total];
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();

    for l in 0..nlayers {
        if (src_mask & (1u32 << l)) != 0 {
            let s = l * n2d + sy * nx + sx;
            g_cost[s] = 0;
            let dx = sx.abs_diff(tx) as u32;
            let dy = sy.abs_diff(ty) as u32;
            let h = (10 * dx.max(dy) + 4 * dx.min(dy)) * 8 / 5;
            heap.push(Reverse((h, s)));
        }
    }

    const DIRS8: [(isize, isize, u32); 8] = [
        (1, 0, 10),
        (-1, 0, 10),
        (0, 1, 10),
        (0, -1, 10),
        (1, 1, 14),
        (1, -1, 14),
        (-1, 1, 14),
        (-1, -1, 14),
    ];
    let via_steps = ((18.0 / pitch) * 10.0).round() as u32;
    let mut goal_idx: Option<usize> = None;
    let mut pops = 0usize;

    while let Some(Reverse((_, u))) = heap.pop() {
        let l = u / n2d;
        let rem = u - l * n2d;
        let gx = rem % nx;
        let gy = rem / nx;
        if gx == tx && gy == ty && (dst_mask & (1u32 << l)) != 0 {
            goal_idx = Some(u);
            break;
        }
        pops += 1;
        if pops > 250_000 {
            break;
        }
        let gu = g_cost[u];
        let base = l * n2d;
        for &(dx, dy, step) in &DIRS8 {
            let ngx = gx as isize + dx;
            let ngy = gy as isize + dy;
            if ngx < 0 || ngx >= nx as isize || ngy < 0 || ngy >= ny as isize {
                continue;
            }
            let (ngx, ngy) = (ngx as usize, ngy as usize);
            let v = base + ngy * nx + ngx;
            let is_end = (ngx == tx && ngy == ty) || (ngx == sx && ngy == sy);
            if !is_end && blocked[v] {
                continue;
            }
            let ng = gu.saturating_add(step);
            if ng < g_cost[v] {
                g_cost[v] = ng;
                parent[v] = u as u32;
                let ddx = ngx.abs_diff(tx) as u32;
                let ddy = ngy.abs_diff(ty) as u32;
                let h = (10 * ddx.max(ddy) + 4 * ddx.min(ddy)) * 8 / 5;
                heap.push(Reverse((ng.saturating_add(h), v)));
            }
        }
        if allow_vias && nlayers > 1 && !via_blocked[gy * nx + gx] {
            for nl in 0..nlayers {
                if nl == l {
                    continue;
                }
                let v = nl * n2d + gy * nx + gx;
                let ng = gu.saturating_add(via_steps);
                if ng < g_cost[v] {
                    g_cost[v] = ng;
                    parent[v] = u as u32;
                    let ddx = gx.abs_diff(tx) as u32;
                    let ddy = gy.abs_diff(ty) as u32;
                    let h = (10 * ddx.max(ddy) + 4 * ddx.min(ddy)) * 8 / 5;
                    heap.push(Reverse((ng.saturating_add(h), v)));
                }
            }
        }
    }

    let g_end = goal_idx?;
    let mut path: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur = g_end;
    while cur != u32::MAX as usize {
        let l = cur / n2d;
        let rem = cur - l * n2d;
        path.push((rem % nx, rem / nx, l));
        if parent[cur] == u32::MAX {
            break;
        }
        cur = parent[cur] as usize;
    }
    path.reverse();
    if path.len() < 2 {
        return None;
    }

    let mut out_chains = Vec::new();
    let mut out_vias = Vec::new();
    let mut run_start = 0usize;
    let clr_mode_thresh = 0.5 * knobs.route.trace_width_mm + 0.90 * knobs.route.clearance_mm;
    let micro_chamfer = if pad_inf >= clr_mode_thresh { 0.0 } else { 0.15 };
    for k in 1..path.len() {
        if path[k].2 != path[k - 1].2 {
            let mut pts = Vec::new();
            if run_start == 0 {
                pts.push(src_xy);
            }
            for &(gx, gy, _) in &path[run_start..k] {
                pts.push(to_world(gx, gy));
            }
            if pad_inf < clr_mode_thresh {
                prepend_append_axial_pad_exits(&mut pts, net_id, pad_extents);
            }
            if let Some(ch) = OctiChain::from_polyline(
                net_id,
                sig_layers[path[run_start].2].clone(),
                knobs.route.trace_width_mm,
                &pts,
                micro_chamfer,
            ) {
                out_chains.push(ch);
            }
            let (vx, vy) = to_world(path[k - 1].0, path[k - 1].1);
            out_vias.push(Via {
                x: vx,
                y: vy,
                size: knobs.route.via_diameter_mm,
                drill: knobs.route.via_drill_mm,
                net_id,
            });
            run_start = k;
        }
    }
    let mut pts = Vec::new();
    if run_start == 0 {
        pts.push(src_xy);
    }
    for &(gx, gy, _) in &path[run_start..] {
        pts.push(to_world(gx, gy));
    }
    pts.push(dst_xy);
    if pad_inf < clr_mode_thresh {
        prepend_append_axial_pad_exits(&mut pts, net_id, pad_extents);
    }
    if let Some(ch) = OctiChain::from_polyline(
        net_id,
        sig_layers[path[run_start].2].clone(),
        knobs.route.trace_width_mm,
        &pts,
        micro_chamfer,
    ) {
        out_chains.push(ch);
    }
    let _ = all_layers_mask;
    if out_chains.is_empty() {
        None
    } else {
        Some((out_chains, out_vias))
    }
}

/// Final `0.0625 mm` local-window micro-rescue with built-in atomic 1-2 blocker rip-up & reroute!
#[allow(clippy::too_many_arguments)]
fn micro_rescue_unconnected(
    conns: &[Pin2Pin],
    port_to_raw: &HashMap<(u32, i32, i32), (f64, f64, u32)>,
    chains: &mut Vec<OctiChain>,
    sig_vias: &mut Vec<Via>,
    obstacles: &[StaticObs],
    base_obs_len: usize,
    board: &Board,
    knobs: &Knobs,
    sig_layers: &[String],
    all_layers_mask: u32,
    pad_extents: &[(u32, f64, f64, f64, f64)],
) -> usize {
    let mut pairs = find_unconnected_pairs(conns, port_to_raw, chains, sig_vias);
    pairs.sort_by(|a, b| {
        (a.1.0 - a.2.0)
            .hypot(a.1.1 - a.2.1)
            .total_cmp(&(b.1.0 - b.2.0).hypot(b.1.1 - b.2.1))
    });
    pairs.truncate(90);
    let mut rescued = 0usize;
    let mut local_obs: Vec<StaticObs> = obstacles.to_vec();

    let rebuild_obs = |local_obs: &mut Vec<StaticObs>, sig_vias: &[Via]| {
        local_obs.truncate(base_obs_len);
        for v in sig_vias.iter() {
            local_obs.push(StaticObs {
                x: v.x as f32,
                y: v.y as f32,
                hw: (0.5 * v.size) as f32,
                hh: (0.5 * v.size) as f32,
                layer_mask: all_layers_mask,
                net_id: v.net_id,
            });
        }
    };

    let rescue_pad_inf = 0.5 * knobs.route.trace_width_mm + 0.575 * knobs.route.clearance_mm;
    for (net_id, src_xy, dst_xy) in pairs {
        if (src_xy.0 - dst_xy.0).hypot(src_xy.1 - dst_xy.1) > 26.0 {
            continue;
        }
        let mut s_mask = 1u32;
        let mut d_mask = 1u32;
        for c in conns.iter().filter(|c| c.net_id == net_id) {
            if (c.src_xy.0 - src_xy.0).hypot(c.src_xy.1 - src_xy.1) < 0.12 {
                s_mask |= c.src_layers;
            }
            if (c.dst_xy.0 - src_xy.0).hypot(c.dst_xy.1 - src_xy.1) < 0.12 {
                s_mask |= c.dst_layers;
            }
            if (c.src_xy.0 - dst_xy.0).hypot(c.src_xy.1 - dst_xy.1) < 0.12 {
                d_mask |= c.src_layers;
            }
            if (c.dst_xy.0 - dst_xy.0).hypot(c.dst_xy.1 - dst_xy.1) < 0.12 {
                d_mask |= c.dst_layers;
            }
        }
        // 1. Direct 0.0625mm micro-route (no rip-up).
        if let Some((new_ch, new_v)) = local_micro_astar(
            net_id,
            src_xy,
            s_mask,
            dst_xy,
            d_mask,
            chains,
            None,
            sig_vias,
            &local_obs,
            board,
            knobs,
            sig_layers,
            all_layers_mask,
            pad_extents,
            rescue_pad_inf,
            knobs.route.trace_width_mm + 0.04,
            true,
            4.5,
        ) {
            chains.extend(new_ch);
            sig_vias.extend(new_v);
            rebuild_obs(&mut local_obs, sig_vias);
            rescued += 1;
            continue;
        }

        // 2. Atomic 1-2 blocker chain/via rip-up & reroute at 0.0625mm (~20-40ms per attempt!).
        let mut cands: Vec<(usize, f64)> = Vec::new();
        for (ci, ch) in chains.iter().enumerate() {
            if ch.net_id == net_id {
                continue;
            }
            let mut min_d = f64::INFINITY;
            for w in ch.vertices().windows(2) {
                let d1 = seg_box_dist(w[0], w[1], src_xy.0, src_xy.1, src_xy.0, src_xy.1);
                let d2 = seg_box_dist(w[0], w[1], dst_xy.0, dst_xy.1, dst_xy.0, dst_xy.1);
                min_d = min_d.min(d1).min(d2);
            }
            if min_d < 1.80 {
                cands.push((ci, min_d));
            }
        }
        cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        let max_k = cands.len().min(3);
        for k in 1..=max_k {
            let mut victim_set: HashSet<usize> = cands.iter().take(k).map(|&(ci, _)| ci).collect();
            // Also include chains attached to a 2-way blocking foreign signal via within 1.5mm of src/dst
            // (skip >=3-way T-junction vias so merging never leaves a dangling branch!).
            for v in sig_vias.iter() {
                if v.net_id == net_id {
                    continue;
                }
                let d = (v.x - src_xy.0)
                    .hypot(v.y - src_xy.1)
                    .min((v.x - dst_xy.0).hypot(v.y - dst_xy.1));
                if d < 1.50 && victim_set.iter().any(|&vi| chains[vi].net_id == v.net_id) {
                    let attached: Vec<usize> = chains
                        .iter()
                        .enumerate()
                        .filter(|(_, ch)| {
                            ch.net_id == v.net_id
                                && ((ch.start.0 - v.x).hypot(ch.start.1 - v.y) < 0.08
                                    || (ch.end.0 - v.x).hypot(ch.end.1 - v.y) < 0.08)
                        })
                        .map(|(ci, _)| ci)
                        .collect();
                    if attached.len() <= 2 {
                        for ci in attached {
                            victim_set.insert(ci);
                        }
                    }
                }
            }
            let mut victims: Vec<usize> = victim_set.into_iter().collect();
            victims.sort_unstable_by(|a, b| b.cmp(a));

            let saved_chains = chains.clone();
            let saved_vias = sig_vias.clone();
            let mut ripped: Vec<OctiChain> = Vec::with_capacity(victims.len());
            for vi in victims {
                ripped.push(chains.remove(vi));
            }
            // ONLY prune vias belonging to the ripped chains' nets (NEVER touch unrelated nets' vias!).
            let ripped_nets: HashSet<u32> = ripped.iter().map(|r| r.net_id).collect();
            sig_vias.retain(|v| {
                if !ripped_nets.contains(&v.net_id) {
                    return true;
                }
                let mut lmask = 0u32;
                for ch in chains.iter() {
                    if ch.net_id == v.net_id
                        && ((ch.start.0 - v.x).hypot(ch.start.1 - v.y) < 0.08
                            || (ch.end.0 - v.x).hypot(ch.end.1 - v.y) < 0.08)
                        && let Some(li) = sig_layers.iter().position(|l| l == &ch.layer)
                    {
                        lmask |= 1u32 << li;
                    }
                }
                lmask.count_ones() >= 2
            });
            rebuild_obs(&mut local_obs, sig_vias);

            if let Some((new_ch, new_v)) = local_micro_astar(
                net_id,
                src_xy,
                s_mask,
                dst_xy,
                d_mask,
                chains,
                None,
                sig_vias,
                &local_obs,
                board,
                knobs,
                sig_layers,
                all_layers_mask,
                pad_extents,
                rescue_pad_inf,
                knobs.route.trace_width_mm + 0.04,
                true,
                4.5,
            ) {
                chains.extend(new_ch);
                sig_vias.extend(new_v);
                rebuild_obs(&mut local_obs, sig_vias);

                // Merge any pair of ripped chains of the same net that met at a deleted via so
                // rerouting goes end-to-end instead of trying to land on the deleted via's old spot!
                type RerouteTask = (u32, (f64, f64), u32, (f64, f64), u32);
                let mut reroute_tasks: Vec<RerouteTask> = ripped
                    .iter()
                    .map(|b| {
                        let bli = sig_layers.iter().position(|l| l == &b.layer).unwrap_or(0);
                        let bm = 1u32 << bli;
                        (b.net_id, b.start, bm, b.end, bm)
                    })
                    .collect();
                let mut merged = true;
                while merged {
                    merged = false;
                    'merge_loop: for i in 0..reroute_tasks.len() {
                        for j in (i + 1)..reroute_tasks.len() {
                            if reroute_tasks[i].0 != reroute_tasks[j].0 {
                                continue;
                            }
                            let (nid, a0, am0, a1, am1) = reroute_tasks[i];
                            let (_, b0, bm0, b1, bm1) = reroute_tasks[j];
                            let joined = if (a1.0 - b0.0).hypot(a1.1 - b0.1) < 0.08 {
                                Some((nid, a0, am0, b1, bm1))
                            } else if (a1.0 - b1.0).hypot(a1.1 - b1.1) < 0.08 {
                                Some((nid, a0, am0, b0, bm0))
                            } else if (a0.0 - b0.0).hypot(a0.1 - b0.1) < 0.08 {
                                Some((nid, a1, am1, b1, bm1))
                            } else if (a0.0 - b1.0).hypot(a0.1 - b1.1) < 0.08 {
                                Some((nid, a1, am1, b0, bm0))
                            } else {
                                None
                            };
                            if let Some(nt) = joined {
                                reroute_tasks[i] = nt;
                                reroute_tasks.remove(j);
                                merged = true;
                                break 'merge_loop;
                            }
                        }
                    }
                }

                let mut all_blockers_ok = true;
                for (bnid, bs, bsm, be, bem) in reroute_tasks {
                    if let Some((b_ch, b_v)) = local_micro_astar(
                        bnid,
                        bs,
                        bsm,
                        be,
                        bem,
                        chains,
                        None,
                        sig_vias,
                        &local_obs,
                        board,
                        knobs,
                        sig_layers,
                        all_layers_mask,
                        pad_extents,
                        rescue_pad_inf,
                        knobs.route.trace_width_mm + 0.04,
                        true,
                        5.0,
                    ) {
                        chains.extend(b_ch);
                        sig_vias.extend(b_v);
                        rebuild_obs(&mut local_obs, sig_vias);
                    } else {
                        all_blockers_ok = false;
                        break;
                    }
                }
                if all_blockers_ok {
                    rescued += 1;
                    break;
                }
            }
            // Rollback atomically!
            *chains = saved_chains;
            *sig_vias = saved_vias;
            rebuild_obs(&mut local_obs, sig_vias);
        }
    }
    eprintln!("[ocean] micro_rescue_unconnected (0.0625mm): rescued={}", rescued);
    rescued
}

/// Fast O(local) violation score of a small set of candidate chains (`cands`) plus optional `new_vias`
/// against static `obstacles` and all foreign `chains` (excluding `skip_ci`), matching `chain_violation_scores`.
fn local_candidate_violation_score(
    cands: &[OctiChain],
    new_vias: &[Via],
    skip_ci: usize,
    chains: &[OctiChain],
    obstacles: &[StaticObs],
    sig_layers: &[String],
    eff_clr: f64,
) -> f64 {
    let mut score = 0.0;
    for ch in cands {
        let li = sig_layers.iter().position(|l| l == &ch.layer).unwrap_or(0) as u32;
        let lbit = 1u32 << li;
        let hw = 0.5 * ch.width;
        let obs_req = hw + eff_clr;
        let verts = ch.vertices();
        let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &(x, y) in &verts {
            bx0 = bx0.min(x);
            by0 = by0.min(y);
            bx1 = bx1.max(x);
            by1 = by1.max(y);
        }
        let pad_m = obs_req + 0.05;
        for o in obstacles {
            if (o.layer_mask & lbit) == 0 || o.net_id == ch.net_id {
                continue;
            }
            let (ox0, oy0, ox1, oy1) = ((o.x - o.hw) as f64, (o.y - o.hh) as f64, (o.x + o.hw) as f64, (o.y + o.hh) as f64);
            if ox1 + pad_m < bx0 || ox0 - pad_m > bx1 || oy1 + pad_m < by0 || oy0 - pad_m > by1 {
                continue;
            }
            for w in verts.windows(2) {
                let d = seg_box_dist(w[0], w[1], ox0, oy0, ox1, oy1);
                if d < obs_req {
                    let pen = obs_req - d;
                    score += if d < hw { 10.0 * pen + 1.0 } else { pen };
                }
            }
        }
        for (oci, och) in chains.iter().enumerate() {
            if oci == skip_ci || och.net_id == ch.net_id || och.layer != ch.layer {
                continue;
            }
            let req = hw + 0.5 * och.width + eff_clr;
            let overts = och.vertices();
            let mut obx0 = f64::INFINITY;
            let mut oby0 = f64::INFINITY;
            let mut obx1 = f64::NEG_INFINITY;
            let mut oby1 = f64::NEG_INFINITY;
            for &(x, y) in &overts {
                obx0 = obx0.min(x);
                oby0 = oby0.min(y);
                obx1 = obx1.max(x);
                oby1 = oby1.max(y);
            }
            if obx1 + req < bx0 || obx0 - req > bx1 || oby1 + req < by0 || oby0 - req > by1 {
                continue;
            }
            for w in verts.windows(2) {
                for ow in overts.windows(2) {
                    let d = seg_seg_dist(w[0], w[1], ow[0], ow[1]);
                    if d < req {
                        let pen = req - d;
                        // Factor 2.0 matches symmetric counting in `chain_violation_scores`.
                        score += 2.0 * if d < hw + 0.5 * och.width { 10.0 * pen + 1.0 } else { pen };
                    }
                }
            }
        }
    }
    // Also penalize any newly added vias that infringe on foreign chains!
    for v in new_vias {
        let vr = 0.5 * v.size;
        for (oci, och) in chains.iter().enumerate() {
            if oci == skip_ci || och.net_id == v.net_id {
                continue;
            }
            let req = vr + 0.5 * och.width + eff_clr;
            for ow in och.vertices().windows(2) {
                let d = seg_box_dist(ow[0], ow[1], v.x - vr, v.y - vr, v.x + vr, v.y + vr);
                if d < req {
                    let pen = req - d;
                    score += if d < vr + 0.5 * och.width { 10.0 * pen + 1.0 } else { pen };
                }
            }
        }
    }
    score
}

/// Final `0.0625 mm` local-window clearance zeroing: reroutes each remaining chain that violates
/// `eff_clr` on an exact `62.5 um` grid (same-layer first, then 2-layer fallback), committing ONLY
/// if local board violation score strictly improves!
#[allow(clippy::too_many_arguments)]
fn micro_zero_clearance(
    chains: &mut Vec<OctiChain>,
    sig_vias: &mut Vec<Via>,
    obstacles: &[StaticObs],
    board: &Board,
    knobs: &Knobs,
    sig_layers: &[String],
    all_layers_mask: u32,
    pad_extents: &[(u32, f64, f64, f64, f64)],
    eff_clr: f64,
) -> usize {
    let scores = chain_violation_scores(chains, obstacles, sig_layers, eff_clr);
    let init_total: f64 = scores.iter().sum();
    if init_total <= 1e-4 {
        return 0;
    }
    let viols: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &s)| s > 1e-4)
        .map(|(i, _)| i)
        .collect();
    let mut fixed = 0usize;
    let tries = [
        (eff_clr + 0.005, false),
        (eff_clr + 0.005, true),
        (knobs.route.clearance_mm + 0.004, false),
        (knobs.route.clearance_mm + 0.004, true),
    ];

    let mut local_obs: Vec<StaticObs> = obstacles.to_vec();
    for ci in viols {
        let ch = chains[ci].clone();
        let Some(li) = sig_layers.iter().position(|l| l == &ch.layer) else {
            continue;
        };
        let old_local = local_candidate_violation_score(
            std::slice::from_ref(&ch),
            &[],
            ci,
            chains,
            &local_obs,
            sig_layers,
            eff_clr,
        );
        if old_local <= 1e-4 {
            continue;
        }
        let lmask = 1u32 << li;
        for &(clr_try, allow_vias) in &tries {
            let pad_inf = 0.5 * knobs.route.trace_width_mm + clr_try;
            let seg_r = knobs.route.trace_width_mm + clr_try;
            if let Some((new_ch, new_v)) = local_micro_astar(
                ch.net_id,
                ch.start,
                lmask,
                ch.end,
                lmask,
                chains,
                Some(ci),
                sig_vias,
                &local_obs,
                board,
                knobs,
                sig_layers,
                all_layers_mask,
                pad_extents,
                pad_inf,
                seg_r,
                allow_vias,
                4.0,
            ) {
                let new_local = local_candidate_violation_score(
                    &new_ch,
                    &new_v,
                    ci,
                    chains,
                    &local_obs,
                    sig_layers,
                    eff_clr,
                );
                if new_local + 1e-4 < old_local {
                    chains[ci] = new_ch[0].clone();
                    for extra in new_ch.iter().skip(1) {
                        chains.push(extra.clone());
                    }
                    for v in &new_v {
                        local_obs.push(StaticObs {
                            x: v.x as f32,
                            y: v.y as f32,
                            hw: (0.5 * v.size) as f32,
                            hh: (0.5 * v.size) as f32,
                            layer_mask: all_layers_mask,
                            net_id: v.net_id,
                        });
                    }
                    sig_vias.extend(new_v);
                    fixed += 1;
                    break;
                }
            }
        }
    }
    let final_total: f64 = chain_violation_scores(chains, &local_obs, sig_layers, eff_clr)
        .iter()
        .sum();
    eprintln!("[ocean] micro_zero_clearance (0.0625mm): fixed={} remaining_score={:.3}", fixed, final_total);
    fixed
}
