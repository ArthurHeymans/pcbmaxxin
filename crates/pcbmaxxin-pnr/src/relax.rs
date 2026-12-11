use std::collections::HashMap;

use pcbmaxxin_core::{Board, Knobs, Side, TrackSegment, Via};
use pcbmaxxin_gpu::{GpuRelaxProblem, run_gpu_relax};
use serde::{Deserialize, Serialize};

use crate::PnrError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelaxSummary {
    pub vertices: usize,
    pub segments_in: usize,
    pub segments_out: usize,
    pub vias: usize,
    pub obstacles: usize,
    pub iterations: u32,
    pub crossings_before_bridge: usize,
    pub bridges_inserted: usize,
    pub crossings_after: usize,
    pub kernel_ms: f64,
}

/// Run GPU continuous SDF + PBD trace relaxation (parallel push-and-shove) on all routed
/// segments and vias currently in `board`, followed by automated layer-bridge crossing
/// untangling and a quick post-bridge GPU polish pass.
pub fn run_trace_relaxation(
    board: &mut Board,
    knobs: &Knobs,
    iterations: u32,
) -> Result<RelaxSummary, PnrError> {
    let mut summary = run_trace_relaxation_inner(board, knobs, iterations, true)?;
    if summary.bridges_inserted > 0 {
        let polish = run_trace_relaxation_inner(board, knobs, 350, false)?;
        summary.segments_out = polish.segments_out;
        summary.vias = polish.vias;
        summary.crossings_after = polish.crossings_after;
        summary.kernel_ms += polish.kernel_ms;
    }
    Ok(summary)
}

fn run_trace_relaxation_inner(
    board: &mut Board,
    knobs: &Knobs,
    iterations: u32,
    allow_bridges: bool,
) -> Result<RelaxSummary, PnrError> {
    let segments_in = board.segments.len();
    if segments_in == 0 {
        return Ok(RelaxSummary {
            vertices: 0,
            segments_in: 0,
            segments_out: 0,
            vias: board.vias.len(),
            obstacles: 0,
            iterations,
            crossings_before_bridge: 0,
            bridges_inserted: 0,
            crossings_after: 0,
            kernel_ms: 0.0,
        });
    }

    let layer_names: Vec<String> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
    let layer_idx_by_name: HashMap<&str, u32> = layer_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as u32))
        .collect();
    let nlayers = layer_names.len().max(1);
    let all_layers_mask: u32 = if nlayers >= 32 {
        u32::MAX
    } else {
        (1u32 << nlayers) - 1
    };

    // Build exact rotated pad obstacles.
    let mut obs_x = Vec::new();
    let mut obs_y = Vec::new();
    let mut obs_hw = Vec::new();
    let mut obs_hh = Vec::new();
    let mut obs_layer_mask = Vec::new();
    let mut obs_net = Vec::new();

    for fp in &board.footprints {
        let fp_layer = match fp.side {
            Side::Front => 0u32,
            Side::Back => (nlayers - 1) as u32,
        };
        let rad = fp.rot_deg.to_radians();
        let c_rot = rad.cos().abs();
        let s_rot = rad.sin().abs();

        for pad in &fp.pads {
            let (wx, wy) = fp.pad_world_pos(pad);
            let hw = 0.5 * (pad.size_x * c_rot + pad.size_y * s_rot);
            let hh = 0.5 * (pad.size_x * s_rot + pad.size_y * c_rot);
            let mask = if pad.thru_hole {
                all_layers_mask
            } else {
                1u32 << (fp_layer & 31)
            };
            obs_x.push(wx as f32);
            obs_y.push(wy as f32);
            obs_hw.push(hw as f32);
            obs_hh.push(hh as f32);
            obs_layer_mask.push(mask);
            obs_net.push(pad.net_id);
        }
    }

    // Also treat board/footprint track/via keepout zones as static SDF obstacles.
    for ko in &board.keepouts {
        if !ko.no_tracks && !ko.no_vias {
            continue;
        }
        let mut mask = 0u32;
        if ko.layers.is_empty() || ko.layers.iter().any(|l| l == "*.Cu") {
            mask = all_layers_mask;
        } else {
            for l in &ko.layers {
                if let Some(&li) = layer_idx_by_name.get(l.as_str()) {
                    mask |= 1u32 << (li & 31);
                }
            }
        }
        if mask == 0 {
            continue;
        }
        let (cx, cy) = ko.rect.center();
        obs_x.push(cx as f32);
        obs_y.push(cy as f32);
        obs_hw.push((0.5 * ko.rect.width()) as f32);
        obs_hh.push((0.5 * ko.rect.height()) as f32);
        obs_layer_mask.push(mask);
        obs_net.push(u32::MAX);
    }

    // Subdivide long segments (~0.8 mm max length) so traces can flex around obstacles.
    let max_sub_len = 0.85f64;
    let mut sub_segs: Vec<TrackSegment> = Vec::with_capacity(segments_in * 2);
    for seg in &board.segments {
        let len = (seg.x1 - seg.x0).hypot(seg.y1 - seg.y0);
        if len < 1e-4 {
            continue;
        }
        let steps = ((len / max_sub_len).ceil() as usize).clamp(1, 24);
        for k in 0..steps {
            let t0 = k as f64 / steps as f64;
            let t1 = (k + 1) as f64 / steps as f64;
            sub_segs.push(TrackSegment {
                x0: seg.x0 + (seg.x1 - seg.x0) * t0,
                y0: seg.y0 + (seg.y1 - seg.y0) * t0,
                x1: seg.x0 + (seg.x1 - seg.x0) * t1,
                y1: seg.y0 + (seg.y1 - seg.y0) * t1,
                width: seg.width,
                layer: seg.layer.clone(),
                net_id: seg.net_id,
            });
        }
    }

    // Weld vertices sharing (net_id, layer, quantized x/y at 0.01 mm).
    let mut vx = Vec::new();
    let mut vy = Vec::new();
    let mut v_layer = Vec::new();
    let mut v_net = Vec::new();
    let mut v_pinned = Vec::new();
    let mut v_via_pair = Vec::new();
    let mut vert_map: HashMap<(u32, u32, i32, i32), u32> = HashMap::new();

    let mut get_or_add_vert = |net: u32, layer: u32, x: f64, y: f64| -> u32 {
        let qx = (x * 100.0).round() as i32;
        let qy = (y * 100.0).round() as i32;
        if let Some(&id) = vert_map.get(&(net, layer, qx, qy)) {
            return id;
        }
        let id = vx.len() as u32;
        vx.push(x as f32);
        vy.push(y as f32);
        v_layer.push(layer);
        v_net.push(net);
        v_pinned.push(0u32);
        v_via_pair.push(u32::MAX);
        vert_map.insert((net, layer, qx, qy), id);
        id
    };

    let mut seg_a = Vec::with_capacity(sub_segs.len());
    let mut seg_b = Vec::with_capacity(sub_segs.len());
    let mut seg_layer = Vec::with_capacity(sub_segs.len());
    let mut seg_net = Vec::with_capacity(sub_segs.len());
    let mut seg_width = Vec::with_capacity(sub_segs.len());

    for seg in &sub_segs {
        let l = *layer_idx_by_name.get(seg.layer.as_str()).unwrap_or(&0);
        let a = get_or_add_vert(seg.net_id, l, seg.x0, seg.y0);
        let b = get_or_add_vert(seg.net_id, l, seg.x1, seg.y1);
        if a == b {
            continue;
        }
        seg_a.push(a);
        seg_b.push(b);
        seg_layer.push(l);
        seg_net.push(seg.net_id);
        seg_width.push(seg.width);
    }

    // Build adjacency to find degree-2 interior polyline neighbors (`v_prev`, `v_next`)
    // and pin pad endpoints (degree 1 or lying inside a pad of the same net).
    let nverts = vx.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nverts];
    for (&a, &b) in seg_a.iter().zip(seg_b.iter()) {
        adj[a as usize].push(b);
        adj[b as usize].push(a);
    }

    let mut v_prev = vec![u32::MAX; nverts];
    let mut v_next = vec![u32::MAX; nverts];
    for i in 0..nverts {
        if adj[i].len() == 2 {
            v_prev[i] = adj[i][0];
            v_next[i] = adj[i][1];
        }
        // Pin any vertex sitting on a pad of its own net.
        let px = vx[i];
        let py = vy[i];
        let net = v_net[i];
        let lbit = 1u32 << (v_layer[i] & 31);
        let on_own_pad = (0..obs_x.len()).any(|o| {
            obs_net[o] == net
                && (obs_layer_mask[o] & lbit) != 0
                && (px - obs_x[o]).abs() <= obs_hw[o] + 0.05
                && (py - obs_y[o]).abs() <= obs_hh[o] + 0.05
        });
        if on_own_pad {
            v_pinned[i] = 1;
        }
    }

    // Couple via vertices across layers so vias stay vertical and repel each other.
    let mut via_vert_idx: Vec<Option<u32>> = Vec::with_capacity(board.vias.len());
    for via in &board.vias {
        let qx = (via.x * 100.0).round() as i32;
        let qy = (via.y * 100.0).round() as i32;
        let matching: Vec<u32> = (0..nlayers as u32)
            .filter_map(|l| vert_map.get(&(via.net_id, l, qx, qy)).copied())
            .collect();
        if matching.len() >= 2 {
            let a = matching[0];
            let b = matching[1];
            v_via_pair[a as usize] = b;
            v_via_pair[b as usize] = a;
            via_vert_idx.push(Some(a));
        } else if let Some(&a) = matching.first() {
            // Single-endpoint stitching via: self-pair so GPU treats it as a full through-hole via.
            v_via_pair[a as usize] = a;
            via_vert_idx.push(Some(a));
        } else {
            via_vert_idx.push(None);
        }
    }

    let problem = GpuRelaxProblem {
        x0: board.outline.x0 as f32,
        y0: board.outline.y0 as f32,
        x1: board.outline.x1 as f32,
        y1: board.outline.y1 as f32,
        vx,
        vy,
        v_layer,
        v_net,
        v_pinned,
        v_prev,
        v_next,
        v_via_pair,
        seg_a: seg_a.clone(),
        seg_b: seg_b.clone(),
        seg_layer: seg_layer.clone(),
        seg_net: seg_net.clone(),
        obs_x,
        obs_y,
        obs_hw,
        obs_hh,
        obs_layer_mask,
        obs_net,
        trace_width: knobs.route.trace_width_mm as f32,
        clearance: knobs.route.clearance_mm as f32,
        via_diameter: knobs.route.via_diameter_mm as f32,
        edge_clearance: 0.55,
        iterations,
    };

    let res = run_gpu_relax(&problem)?;

    // Rebuild relaxed segments and merge nearly-collinear interior degree-2 vertices.
    let mut alive_segs: Vec<(usize, usize, u32, u32, f64)> = (0..seg_a.len())
        .filter_map(|i| {
            let a = seg_a[i] as usize;
            let b = seg_b[i] as usize;
            if (res.vx[b] - res.vx[a]).hypot(res.vy[b] - res.vy[a]) < 1e-4 {
                return None;
            }
            Some((a, b, seg_layer[i], seg_net[i], seg_width[i]))
        })
        .collect();

    // Merge consecutive degree-2 collinear segments (deviation < 0.025 mm) to cut segment bloat.
    let mut seg_adj: Vec<Vec<usize>> = vec![Vec::new(); nverts];
    for (si, &(a, b, _, _, _)) in alive_segs.iter().enumerate() {
        seg_adj[a].push(si);
        seg_adj[b].push(si);
    }
    let mut removed = vec![false; alive_segs.len()];
    for v in 0..nverts {
        if problem.v_pinned[v] != 0 || problem.v_via_pair[v] != u32::MAX || seg_adj[v].len() != 2 {
            continue;
        }
        let s0 = seg_adj[v][0];
        let s1 = seg_adj[v][1];
        if removed[s0] || removed[s1] {
            continue;
        }
        let (a0, b0, l0, n0, w0) = alive_segs[s0];
        let (a1, b1, l1, n1, w1) = alive_segs[s1];
        if l0 != l1 || n0 != n1 || (w0 - w1).abs() > 1e-4 {
            continue;
        }
        let other0 = if a0 == v { b0 } else { a0 };
        let other1 = if a1 == v { b1 } else { a1 };
        if other0 == other1 {
            continue;
        }
        // Perpendicular distance of `v` from chord `(other0 -> other1)`.
        let ax = res.vx[other0] as f64;
        let ay = res.vy[other0] as f64;
        let bx = res.vx[other1] as f64;
        let by = res.vy[other1] as f64;
        let px = res.vx[v] as f64;
        let py = res.vy[v] as f64;
        let chord = (bx - ax).hypot(by - ay);
        if chord < 1e-4 {
            continue;
        }
        let dev = ((bx - ax) * (ay - py) - (ax - px) * (by - ay)).abs() / chord;
        if dev < 0.025 {
            // Only merge if the new chord does not introduce a crossing with any foreign segment.
            let min_x = ax.min(bx);
            let max_x = ax.max(bx);
            let min_y = ay.min(by);
            let max_y = ay.max(by);
            let creates_crossing = alive_segs.iter().enumerate().any(|(oi, &(oa, ob, ol, onet, _))| {
                if removed[oi] || oi == s0 || oi == s1 || ol != l0 || onet == n0 {
                    return false;
                }
                let cx = res.vx[oa] as f64;
                let cy = res.vy[oa] as f64;
                let dx = res.vx[ob] as f64;
                let dy = res.vy[ob] as f64;
                if cx.max(dx) < min_x || cx.min(dx) > max_x || cy.max(dy) < min_y || cy.min(dy) > max_y {
                    return false;
                }
                segs_intersect((ax, ay), (bx, by), (cx, cy), (dx, dy))
            });
            if !creates_crossing {
                alive_segs[s0] = (other0, other1, l0, n0, w0);
                removed[s1] = true;
                for slot in &mut seg_adj[other1] {
                    if *slot == s1 {
                        *slot = s0;
                    }
                }
            }
        }
    }

    let mut new_segs: Vec<TrackSegment> = alive_segs
        .into_iter()
        .enumerate()
        .filter_map(|(si, (a, b, l, net, width))| {
            if removed[si] {
                return None;
            }
            let x0 = res.vx[a] as f64;
            let y0 = res.vy[a] as f64;
            let x1 = res.vx[b] as f64;
            let y1 = res.vy[b] as f64;
            if (x1 - x0).hypot(y1 - y0) < 1e-4 {
                return None;
            }
            Some(TrackSegment {
                x0,
                y0,
                x1,
                y1,
                width,
                layer: layer_names
                    .get(l as usize)
                    .cloned()
                    .unwrap_or_else(|| "F.Cu".into()),
                net_id: net,
            })
        })
        .collect();

    let mut new_vias: Vec<Via> = board
        .vias
        .iter()
        .zip(via_vert_idx.iter())
        .map(|(via, v_opt)| {
            let mut v = via.clone();
            if let Some(vid) = v_opt {
                v.x = res.vx[*vid as usize] as f64;
                v.y = res.vy[*vid as usize] as f64;
            }
            v
        })
        .collect();

    // Local layer-bridge crossing untangler: move crossing segments onto an alternate signal layer
    // with cleared vias when doing so strictly reduces crossings.
    let signal_layers: Vec<String> = board
        .copper_layers
        .iter()
        .filter(|l| l.kind != "power")
        .map(|l| l.name.clone())
        .collect();
    let crossings_before_bridge = count_crossings(&new_segs);
    let bridges_inserted = if allow_bridges && signal_layers.len() >= 2 && crossings_before_bridge > 0
    {
        untangle_crossings_with_bridges(
            &mut new_segs,
            &mut new_vias,
            &signal_layers,
            &problem,
            knobs,
        )
    } else {
        0
    };
    let crossings_after = count_crossings(&new_segs);

    // Deduplicate vias within 0.05 mm and prune dangling non-plane vias (< 2 attached copper layers).
    let mut seen_vias: std::collections::HashSet<(i32, i32)> = std::collections::HashSet::new();
    let mut seg_layers_at: HashMap<(u32, i32, i32), std::collections::HashSet<String>> =
        HashMap::new();
    for s in &new_segs {
        for (px, py) in [(s.x0, s.y0), (s.x1, s.y1)] {
            let qx = (px * 20.0).round() as i32;
            let qy = (py * 20.0).round() as i32;
            seg_layers_at
                .entry((s.net_id, qx, qy))
                .or_default()
                .insert(s.layer.clone());
        }
    }
    new_vias.retain(|v| {
        let qx = (v.x * 20.0).round() as i32;
        let qy = (v.y * 20.0).round() as i32;
        if !seen_vias.insert((qx, qy)) {
            return false;
        }
        // Keep if net has a copper zone pour, OR if segments attach on >= 2 layers nearby.
        if board.zone_layers_by_net.contains_key(&v.net_id) {
            return true;
        }
        let mut attached_layers: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(ls) = seg_layers_at.get(&(v.net_id, qx + dx, qy + dy)) {
                    for l in ls {
                        attached_layers.insert(l.as_str());
                    }
                }
            }
        }
        attached_layers.len() >= 2
    });

    let segments_out = new_segs.len();
    let vias_count = new_vias.len();
    board.strip_routes();
    board.append_routes(new_segs, new_vias);

    Ok(RelaxSummary {
        vertices: nverts,
        segments_in,
        segments_out,
        vias: vias_count,
        obstacles: problem.obs_x.len(),
        iterations,
        crossings_before_bridge,
        bridges_inserted,
        crossings_after,
        kernel_ms: res.kernel_ms,
    })
}

fn orient2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn segs_intersect(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    (o1 * o2 < -1e-9) && (o3 * o4 < -1e-9)
}

/// Parameter `t in (0, 1)` along `a -> b` where `a -> b` intersects `c -> d`.
fn seg_intersection_t(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> Option<f64> {
    if !segs_intersect(a, b, c, d) {
        return None;
    }
    let rx = b.0 - a.0;
    let ry = b.1 - a.1;
    let sx = d.0 - c.0;
    let sy = d.1 - c.1;
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = ((c.0 - a.0) * sy - (c.1 - a.1) * sx) / denom;
    (0.0..=1.0).contains(&t).then_some(t)
}

fn count_crossings(segs: &[TrackSegment]) -> usize {
    let mut cnt = 0usize;
    for i in 0..segs.len() {
        let s1 = &segs[i];
        let x0 = s1.x0.min(s1.x1);
        let x1 = s1.x0.max(s1.x1);
        let y0 = s1.y0.min(s1.y1);
        let y1 = s1.y0.max(s1.y1);
        for s2 in &segs[(i + 1)..] {
            if s1.layer != s2.layer || s1.net_id == s2.net_id {
                continue;
            }
            if s2.x0.max(s2.x1) < x0
                || s2.x0.min(s2.x1) > x1
                || s2.y0.max(s2.y1) < y0
                || s2.y0.min(s2.y1) > y1
            {
                continue;
            }
            if segs_intersect((s1.x0, s1.y0), (s1.x1, s1.y1), (s2.x0, s2.y0), (s2.x1, s2.y1)) {
                cnt += 1;
            }
        }
    }
    cnt
}

fn via_spot_clear(
    x: f64,
    y: f64,
    net_id: u32,
    vias: &[Via],
    problem: &GpuRelaxProblem,
    knobs: &Knobs,
) -> bool {
    let via_pad_req = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.04;
    let via_via_req = knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.10;
    if x < problem.x0 as f64 + 0.5
        || x > problem.x1 as f64 - 0.5
        || y < problem.y0 as f64 + 0.5
        || y > problem.y1 as f64 - 0.5
    {
        return false;
    }
    for v in vias {
        if (x - v.x).hypot(y - v.y) < via_via_req {
            return false;
        }
    }
    for o in 0..problem.obs_x.len() {
        if problem.obs_net[o] == net_id {
            continue;
        }
        let dx = (x - problem.obs_x[o] as f64).abs() - problem.obs_hw[o] as f64;
        let dy = (y - problem.obs_y[o] as f64).abs() - problem.obs_hh[o] as f64;
        if dx.max(0.0).hypot(dy.max(0.0)) < via_pad_req && dx < via_pad_req && dy < via_pad_req {
            return false;
        }
    }
    true
}

fn untangle_crossings_with_bridges(
    segs: &mut Vec<TrackSegment>,
    vias: &mut Vec<Via>,
    signal_layers: &[String],
    problem: &GpuRelaxProblem,
    knobs: &Knobs,
) -> usize {
    let mut bridges = 0usize;
    for _pass in 0..4 {
        let n = segs.len();
        let mut xing_deg = vec![0usize; n];
        for i in 0..n {
            let s1 = &segs[i];
            for j in (i + 1)..n {
                let s2 = &segs[j];
                if s1.layer != s2.layer || s1.net_id == s2.net_id {
                    continue;
                }
                if segs_intersect((s1.x0, s1.y0), (s1.x1, s1.y1), (s2.x0, s2.y0), (s2.x1, s2.y1)) {
                    xing_deg[i] += 1;
                    xing_deg[j] += 1;
                }
            }
        }
        let mut order: Vec<usize> = (0..n).filter(|&i| xing_deg[i] > 0).collect();
        if order.is_empty() {
            break;
        }
        order.sort_by(|&a, &b| xing_deg[b].cmp(&xing_deg[a]));

        let mut changed = false;
        let mut appended_segs: Vec<TrackSegment> = Vec::new();
        for idx in order {
            let s = segs[idx].clone();
            let mut ts: Vec<f64> = Vec::new();
            for (j, other) in segs.iter().enumerate() {
                if j == idx || other.layer != s.layer || other.net_id == s.net_id {
                    continue;
                }
                if let Some(t) = seg_intersection_t(
                    (s.x0, s.y0),
                    (s.x1, s.y1),
                    (other.x0, other.y0),
                    (other.x1, other.y1),
                ) {
                    ts.push(t);
                }
            }
            let cur_xings = ts.len();
            if cur_xings == 0 {
                continue;
            }

            let count_on_layer = |p0: (f64, f64), p1: (f64, f64), layer: &str, segs_ref: &[TrackSegment]| -> usize {
                segs_ref
                    .iter()
                    .enumerate()
                    .filter(|&(j, other)| {
                        j != idx
                            && other.layer == layer
                            && other.net_id != s.net_id
                            && segs_intersect(p0, p1, (other.x0, other.y0), (other.x1, other.y1))
                    })
                    .count()
            };

            // Option A: full-segment layer flip if both endpoints can host clean vias.
            if via_spot_clear(s.x0, s.y0, s.net_id, vias, problem, knobs)
                && via_spot_clear(s.x1, s.y1, s.net_id, vias, problem, knobs)
            {
                let best_alt = signal_layers
                    .iter()
                    .filter(|l| **l != s.layer)
                    .map(|alt_layer| (count_on_layer((s.x0, s.y0), (s.x1, s.y1), alt_layer, segs), alt_layer))
                    .min_by_key(|&(x, _)| x);
                if let Some((alt_xings, alt_layer)) = best_alt
                    && alt_xings < cur_xings
                {
                    segs[idx].layer = alt_layer.clone();
                    vias.push(Via {
                        x: s.x0,
                        y: s.y0,
                        size: knobs.route.via_diameter_mm,
                        drill: knobs.route.via_drill_mm,
                        net_id: s.net_id,
                    });
                    vias.push(Via {
                        x: s.x1,
                        y: s.y1,
                        size: knobs.route.via_diameter_mm,
                        drill: knobs.route.via_drill_mm,
                        net_id: s.net_id,
                    });
                    bridges += 1;
                    changed = true;
                    continue;
                }
            }

            // Option B: mid-segment split bridge around `[t_min, t_max]` (works even for pad-connected segments!).
            let len = (s.x1 - s.x0).hypot(s.y1 - s.y0);
            if len >= 0.80 {
                let t_min = ts.iter().copied().fold(f64::INFINITY, f64::min);
                let t_max = ts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let dt = (0.38 / len).min(0.35);
                let tb0 = (t_min - dt).clamp(0.05, 0.90);
                let tb1 = (t_max + dt).clamp(0.10, 0.95);
                if tb1 > tb0 + 0.05 {
                    let b0 = (s.x0 + (s.x1 - s.x0) * tb0, s.y0 + (s.y1 - s.y0) * tb0);
                    let b1 = (s.x0 + (s.x1 - s.x0) * tb1, s.y0 + (s.y1 - s.y0) * tb1);
                    if via_spot_clear(b0.0, b0.1, s.net_id, vias, problem, knobs)
                        && via_spot_clear(b1.0, b1.1, s.net_id, vias, problem, knobs)
                    {
                        let best_alt = signal_layers
                            .iter()
                            .filter(|l| **l != s.layer)
                            .map(|alt_layer| (count_on_layer(b0, b1, alt_layer, segs), alt_layer))
                            .min_by_key(|&(x, _)| x);
                        if let Some((alt_xings, alt_layer)) = best_alt
                            && alt_xings < cur_xings
                        {
                            segs[idx].x1 = b0.0;
                            segs[idx].y1 = b0.1;
                            appended_segs.push(TrackSegment {
                                x0: b0.0,
                                y0: b0.1,
                                x1: b1.0,
                                y1: b1.1,
                                width: s.width,
                                layer: alt_layer.clone(),
                                net_id: s.net_id,
                            });
                            appended_segs.push(TrackSegment {
                                x0: b1.0,
                                y0: b1.1,
                                x1: s.x1,
                                y1: s.y1,
                                width: s.width,
                                layer: s.layer.clone(),
                                net_id: s.net_id,
                            });
                            vias.push(Via {
                                x: b0.0,
                                y: b0.1,
                                size: knobs.route.via_diameter_mm,
                                drill: knobs.route.via_drill_mm,
                                net_id: s.net_id,
                            });
                            vias.push(Via {
                                x: b1.0,
                                y: b1.1,
                                size: knobs.route.via_diameter_mm,
                                drill: knobs.route.via_drill_mm,
                                net_id: s.net_id,
                            });
                            bridges += 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // Option C: extend 1 segment outward on either side along the same net/layer
            // until both outer endpoints are clear for vias, then flip the short chain (2-3 segs).
            let mut chain = vec![idx];
            let mut end0 = (s.x0, s.y0);
            let mut end1 = (s.x1, s.y1);
            let find_ext = |pt: (f64, f64), exclude: &[usize], segs_ref: &[TrackSegment]| -> Option<(usize, (f64, f64))> {
                segs_ref.iter().enumerate().find_map(|(j, o)| {
                    if exclude.contains(&j) || o.net_id != s.net_id || o.layer != s.layer {
                        return None;
                    }
                    if (o.x0 - pt.0).hypot(o.y0 - pt.1) < 0.03 {
                        Some((j, (o.x1, o.y1)))
                    } else if (o.x1 - pt.0).hypot(o.y1 - pt.1) < 0.03 {
                        Some((j, (o.x0, o.y0)))
                    } else {
                        None
                    }
                })
            };
            for _ in 0..2 {
                if !via_spot_clear(end0.0, end0.1, s.net_id, vias, problem, knobs)
                    && let Some((j, next_pt)) = find_ext(end0, &chain, segs)
                {
                    chain.push(j);
                    end0 = next_pt;
                }
                if !via_spot_clear(end1.0, end1.1, s.net_id, vias, problem, knobs)
                    && let Some((j, next_pt)) = find_ext(end1, &chain, segs)
                {
                    chain.push(j);
                    end1 = next_pt;
                }
            }
            if chain.len() >= 2
                && via_spot_clear(end0.0, end0.1, s.net_id, vias, problem, knobs)
                && via_spot_clear(end1.0, end1.1, s.net_id, vias, problem, knobs)
            {
                let chain_cur_xings: usize = chain
                    .iter()
                    .map(|&ci| {
                        let cs = &segs[ci];
                        count_on_layer((cs.x0, cs.y0), (cs.x1, cs.y1), &s.layer, segs)
                    })
                    .sum();
                let best_alt = signal_layers
                    .iter()
                    .filter(|l| **l != s.layer)
                    .map(|alt_layer| {
                        let ax: usize = chain
                            .iter()
                            .map(|&ci| {
                                let cs = &segs[ci];
                                count_on_layer((cs.x0, cs.y0), (cs.x1, cs.y1), alt_layer, segs)
                            })
                            .sum();
                        (ax, alt_layer)
                    })
                    .min_by_key(|&(x, _)| x);
                if let Some((alt_xings, alt_layer)) = best_alt
                    && alt_xings < chain_cur_xings
                {
                    for &ci in &chain {
                        segs[ci].layer = alt_layer.clone();
                    }
                    vias.push(Via {
                        x: end0.0,
                        y: end0.1,
                        size: knobs.route.via_diameter_mm,
                        drill: knobs.route.via_drill_mm,
                        net_id: s.net_id,
                    });
                    vias.push(Via {
                        x: end1.0,
                        y: end1.1,
                        size: knobs.route.via_diameter_mm,
                        drill: knobs.route.via_drill_mm,
                        net_id: s.net_id,
                    });
                    bridges += 1;
                    changed = true;
                }
            }
        }
        segs.extend(appended_segs);
        if !changed {
            break;
        }
    }
    bridges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_intersection_predicates() {
        assert!(segs_intersect((0.0, 0.0), (2.0, 2.0), (0.0, 2.0), (2.0, 0.0)));
        assert!(!segs_intersect((0.0, 0.0), (2.0, 0.0), (0.0, 1.0), (2.0, 1.0)));
        // Shared endpoint should not count as an interior crossing.
        assert!(!segs_intersect((0.0, 0.0), (2.0, 0.0), (0.0, 0.0), (0.0, 2.0)));
    }
}
