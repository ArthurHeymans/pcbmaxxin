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
    pub kernel_ms: f64,
}

/// Run GPU continuous SDF + PBD trace relaxation (parallel push-and-shove) on all routed
/// segments and vias currently in `board`.
pub fn run_trace_relaxation(
    board: &mut Board,
    knobs: &Knobs,
    iterations: u32,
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
        edge_clearance: 0.45,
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
            alive_segs[s0] = (other0, other1, l0, n0, w0);
            removed[s1] = true;
            for slot in &mut seg_adj[other1] {
                if *slot == s1 {
                    *slot = s0;
                }
            }
        }
    }

    let new_segs: Vec<TrackSegment> = alive_segs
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

    let new_vias: Vec<Via> = board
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
        kernel_ms: res.kernel_ms,
    })
}
