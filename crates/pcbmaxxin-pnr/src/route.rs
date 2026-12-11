use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::time::Instant;

use pcbmaxxin_core::{Board, Knobs, Side, TrackSegment, Via};
use pcbmaxxin_gpu::{GpuWaveProblem, run_gpu_wavefront};
use serde::{Deserialize, Serialize};

use crate::PnrError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteSummary {
    pub backend: String,
    pub grid_dims: [usize; 3],
    pub total_connections: usize,
    pub routed_connections: usize,
    pub iterations: usize,
    pub remaining_overuse: usize,
    pub segments_added: usize,
    pub vias_added: usize,
    pub route_ms: f64,
}

#[derive(Debug, Clone)]
struct Connection {
    net_id: u32,
    src_cell: usize,
    dst_cell: usize,
    src_world: (f64, f64),
    dst_world: (f64, f64),
}

/// 3D grid PathFinder router supporting both CPU 8-way (45 deg) A* and GPU wavefront propagation,
/// with all-layer via occupancy and pad/trace clearance enforcement.
pub fn run_routing(
    board: &mut Board,
    knobs: &Knobs,
    use_gpu: bool,
) -> Result<RouteSummary, PnrError> {
    let t0 = Instant::now();
    // Ensure grid pitch respects at least trace_width + clearance so adjacent grid tracks are DRC-clean.
    let min_clean_pitch = knobs.route.trace_width_mm + knobs.route.clearance_mm;
    let pitch = knobs.route.grid_pitch_mm.max(0.05);
    let halo_r: isize = if pitch < min_clean_pitch - 1e-4 {
        ((min_clean_pitch / pitch).ceil() as isize - 1).clamp(1, 2)
    } else {
        0
    };

    let signal_layers: Vec<String> = board
        .copper_layers
        .iter()
        .filter(|l| l.kind != "power")
        .map(|l| l.name.clone())
        .collect();
    let layers = if signal_layers.is_empty() {
        vec!["F.Cu".to_owned(), "B.Cu".to_owned()]
    } else {
        signal_layers
    };
    let nlayers = layers.len();
    let nx = ((board.outline.width() / pitch).ceil() as usize).clamp(8, 512);
    let ny = ((board.outline.height() / pitch).ceil() as usize).clamp(8, 512);
    let plane = nx * ny;
    let ncells = plane * nlayers;

    let to_cell = |x: f64, y: f64, layer: usize| -> usize {
        let gx = (((x - board.outline.x0) / pitch).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let gy = (((y - board.outline.y0) / pitch).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        layer * plane + gy * nx + gx
    };
    let cell_to_world = |cell: usize| -> (f64, f64, usize) {
        let l = cell / plane;
        let rem = cell - l * plane;
        let gy = rem / nx;
        let gx = rem - gy * nx;
        (
            board.outline.x0 + gx as f64 * pitch,
            board.outline.y0 + gy as f64 * pitch,
            l,
        )
    };

    // Build pad obstacle map (accounting for footprint rotation + trace clearance).
    let mut pad_owner = vec![0u32; ncells];
    let pad_clr = knobs.route.clearance_mm + 0.5 * knobs.route.trace_width_mm;
    for fp in &board.footprints {
        let fp_layer = match fp.side {
            Side::Front => 0,
            Side::Back => nlayers - 1,
        };
        let rad = fp.rot_deg.to_radians();
        let c_rot = rad.cos().abs();
        let s_rot = rad.sin().abs();

        for pad in &fp.pads {
            let (wx, wy) = fp.pad_world_pos(pad);
            let half_px = 0.5 * (pad.size_x * c_rot + pad.size_y * s_rot) + pad_clr;
            let half_py = 0.5 * (pad.size_x * s_rot + pad.size_y * c_rot) + pad_clr;
            let gx0 = (((wx - half_px - board.outline.x0) / pitch).floor() as isize).max(0);
            let gx1 = (((wx + half_px - board.outline.x0) / pitch).ceil() as isize).min(nx as isize - 1);
            let gy0 = (((wy - half_py - board.outline.y0) / pitch).floor() as isize).max(0);
            let gy1 = (((wy + half_py - board.outline.y0) / pitch).ceil() as isize).min(ny as isize - 1);
            let layer_range = if pad.thru_hole {
                0..nlayers
            } else {
                fp_layer..(fp_layer + 1)
            };
            let owner = if pad.net_id == 0 { u32::MAX } else { pad.net_id };
            for l in layer_range {
                for gy in gy0..=gy1 {
                    for gx in gx0..=gx1 {
                        let c = l * plane + (gy as usize) * nx + (gx as usize);
                        // If two different nets' clearance halos touch, mark contested (u32::MAX).
                        pad_owner[c] = if pad_owner[c] == 0 || pad_owner[c] == owner {
                            owner
                        } else {
                            u32::MAX
                        };
                    }
                }
            }
        }
    }

    // Build Prim MST 2-pin connections per signal net.
    let ignored: HashSet<&str> = knobs.route.ignore_nets.iter().map(String::as_str).collect();
    let mut net_pads: HashMap<u32, Vec<(f64, f64, usize)>> = HashMap::new();
    for fp in &board.footprints {
        let fp_layer = match fp.side {
            Side::Front => 0,
            Side::Back => nlayers - 1,
        };
        for pad in &fp.pads {
            if pad.net_id == 0 {
                continue;
            }
            if let Some(name) = board.net_name_by_id.get(&pad.net_id)
                && ignored.contains(name.as_str())
            {
                continue;
            }
            let (wx, wy) = fp.pad_world_pos(pad);
            net_pads.entry(pad.net_id).or_default().push((wx, wy, fp_layer));
        }
    }

    let mut connections: Vec<Connection> = Vec::new();
    for (net_id, pts) in net_pads {
        if pts.len() < 2 {
            continue;
        }
        let mut in_tree = vec![false; pts.len()];
        in_tree[0] = true;
        for _ in 1..pts.len() {
            let mut best = (f64::INFINITY, 0usize, 0usize);
            for i in 0..pts.len() {
                if !in_tree[i] {
                    continue;
                }
                for j in 0..pts.len() {
                    if in_tree[j] {
                        continue;
                    }
                    let d = (pts[i].0 - pts[j].0).abs() + (pts[i].1 - pts[j].1).abs();
                    if d < best.0 {
                        best = (d, i, j);
                    }
                }
            }
            in_tree[best.2] = true;
            let a = pts[best.1];
            let b = pts[best.2];
            connections.push(Connection {
                net_id,
                src_cell: to_cell(a.0, a.1, a.2),
                dst_cell: to_cell(b.0, b.1, b.2),
                src_world: (a.0, a.1),
                dst_world: (b.0, b.1),
            });
        }
    }

    connections.sort_by(|a, b| {
        let da = (a.src_world.0 - a.dst_world.0).abs() + (a.src_world.1 - a.dst_world.1).abs();
        let db = (b.src_world.0 - b.dst_world.0).abs() + (b.src_world.1 - b.dst_world.1).abs();
        da.total_cmp(&db)
    });

    let mut occ = vec![0u16; ncells];
    let mut occ_net = vec![0u32; ncells];
    let mut hist = vec![0u32; ncells];
    let mut paths: Vec<Vec<usize>> = vec![Vec::new(); connections.len()];
    let mut path_cells: Vec<Vec<usize>> = vec![Vec::new(); connections.len()];
    let via_cost = (knobs.route.via_cost * 10.0).round() as u32;
    let via_halo: isize = ((0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm) / pitch)
        .ceil()
        .clamp(0.0, 2.0) as isize;
    let max_iters = knobs.route.max_iterations.max(1);
    let mut iterations = 0usize;
    let mut remaining_overuse = 0usize;
    let mut used_gpu = false;

    let expand_footprint = |path: &[usize]| -> Vec<usize> {
        let mut cells = Vec::with_capacity(path.len() * 2);
        for (idx, &c) in path.iter().enumerate() {
            let l = c / plane;
            let rem = c - l * plane;
            let gy = (rem / nx) as isize;
            let gx = (rem - (gy as usize) * nx) as isize;
            let is_via = idx > 0 && (path[idx - 1] / plane) != l;
            if is_via {
                // Through-hole via occupies all layers + annular halo.
                for vl in 0..nlayers {
                    for dy in -via_halo..=via_halo {
                        for dx in -via_halo..=via_halo {
                            let x = gx + dx;
                            let y = gy + dy;
                            if x >= 0 && y >= 0 && x < nx as isize && y < ny as isize {
                                cells.push(vl * plane + (y as usize) * nx + (x as usize));
                            }
                        }
                    }
                }
            } else if halo_r > 0 {
                for dy in -halo_r..=halo_r {
                    for dx in -halo_r..=halo_r {
                        let x = gx + dx;
                        let y = gy + dy;
                        if x >= 0 && y >= 0 && x < nx as isize && y < ny as isize {
                            cells.push(l * plane + (y as usize) * nx + (x as usize));
                        }
                    }
                }
            } else {
                cells.push(c);
            }
        }
        cells.sort_unstable();
        cells.dedup();
        cells
    };

    // Optional GPU iter-0 wavefront pass on batches of connections.
    if use_gpu && !connections.is_empty() && ncells <= 500_000 {
        let batch_size = 64usize;
        let mut cell_cost = vec![10u32; ncells];
        for (c, &owner) in pad_owner.iter().enumerate() {
            if owner != 0 {
                cell_cost[c] = 120;
            }
        }
        let mut gpu_ok = true;
        for chunk_start in (0..connections.len()).step_by(batch_size) {
            let chunk_end = (chunk_start + batch_size).min(connections.len());
            let wave = GpuWaveProblem {
                nx: nx as u32,
                ny: ny as u32,
                nlayers: nlayers as u32,
                via_cost,
                cell_cost: cell_cost.clone(),
                src_cells: connections[chunk_start..chunk_end]
                    .iter()
                    .map(|c| c.src_cell as u32)
                    .collect(),
                dst_cells: connections[chunk_start..chunk_end]
                    .iter()
                    .map(|c| c.dst_cell as u32)
                    .collect(),
            };
            match run_gpu_wavefront(&wave) {
                Ok(res) => {
                    used_gpu = true;
                    for (offset, path) in res.paths.into_iter().enumerate() {
                        let idx = chunk_start + offset;
                        let net_id = connections[idx].net_id;
                        let usize_path: Vec<usize> = path.into_iter().map(|c| c as usize).collect();
                        let expanded = expand_footprint(&usize_path);
                        for &c in &expanded {
                            occ[c] = occ[c].saturating_add(1);
                            occ_net[c] = net_id;
                            cell_cost[c] = cell_cost[c].saturating_add(50);
                        }
                        paths[idx] = usize_path;
                        path_cells[idx] = expanded;
                    }
                }
                Err(_) => {
                    gpu_ok = false;
                    break;
                }
            }
        }
        if !gpu_ok {
            occ.fill(0);
            paths.iter_mut().for_each(Vec::clear);
            path_cells.iter_mut().for_each(Vec::clear);
        }
    }

    let mut astar_scratch = AstarScratch::new(ncells);

    // Negotiated-congestion PathFinder loop (CPU 8-way A* resolves overuse & pad clearance).
    for iter in 0..max_iters {
        iterations = iter + 1;
        let pres_fac = 30u32 + (iter as u32) * 45u32;

        for idx in 0..connections.len() {
            let conn = &connections[idx];
            let needs_route = paths[idx].is_empty()
                || path_cells[idx].iter().any(|&c| {
                    (occ[c] > 1 && occ_net[c] != conn.net_id)
                        || (c != conn.src_cell
                            && c != conn.dst_cell
                            && pad_owner[c] != 0
                            && pad_owner[c] != conn.net_id)
                });
            if !needs_route {
                continue;
            }
            for &c in &path_cells[idx] {
                occ[c] = occ[c].saturating_sub(1);
            }
            paths[idx].clear();
            path_cells[idx].clear();

            if let Some(p) = astar_3d_octilinear(
                &mut astar_scratch,
                nx,
                ny,
                nlayers,
                via_cost,
                pres_fac,
                conn.net_id,
                conn.src_cell,
                conn.dst_cell,
                &occ,
                &occ_net,
                &hist,
                &pad_owner,
            ) {
                let expanded = expand_footprint(&p);
                for &c in &expanded {
                    occ[c] = occ[c].saturating_add(1);
                    occ_net[c] = conn.net_id;
                }
                paths[idx] = p;
                path_cells[idx] = expanded;
            }
        }

        remaining_overuse = occ.iter().filter(|&&o| o > 1).count();
        let unrouted = paths.iter().filter(|p| p.is_empty()).count();
        if remaining_overuse == 0 && unrouted == 0 {
            break;
        }
        for (c, &o) in occ.iter().enumerate() {
            if o > 1 {
                hist[c] = hist[c].saturating_add(35 * (o as u32 - 1));
            }
        }
    }

    // Emit merged KiCad segments and vias.
    let mut segments = Vec::new();
    let mut vias = Vec::new();
    let mut routed_connections = 0usize;

    for (conn, path) in connections.iter().zip(paths.iter()) {
        if path.is_empty() {
            continue;
        }
        routed_connections += 1;

        let (sx, sy, sl) = cell_to_world(path[0]);
        if (conn.src_world.0 - sx).hypot(conn.src_world.1 - sy) > 1e-3 {
            segments.push(TrackSegment {
                x0: conn.src_world.0,
                y0: conn.src_world.1,
                x1: sx,
                y1: sy,
                width: knobs.route.trace_width_mm,
                layer: layers[sl].clone(),
                net_id: conn.net_id,
            });
        }

        let mut run_start = cell_to_world(path[0]);
        let mut prev = run_start;
        let mut prev_dir: Option<(i32, i32)> = None;

        for &cell in &path[1..] {
            let cur = cell_to_world(cell);
            if cur.2 != prev.2 {
                if (run_start.0 - prev.0).hypot(run_start.1 - prev.1) > 1e-4 {
                    segments.push(TrackSegment {
                        x0: run_start.0,
                        y0: run_start.1,
                        x1: prev.0,
                        y1: prev.1,
                        width: knobs.route.trace_width_mm,
                        layer: layers[prev.2].clone(),
                        net_id: conn.net_id,
                    });
                }
                vias.push(Via {
                    x: prev.0,
                    y: prev.1,
                    size: knobs.route.via_diameter_mm,
                    drill: knobs.route.via_drill_mm,
                    net_id: conn.net_id,
                });
                run_start = cur;
                prev = cur;
                prev_dir = None;
            } else {
                let dir = (
                    (cur.0 - prev.0).signum() as i32,
                    (cur.1 - prev.1).signum() as i32,
                );
                if prev_dir.is_some() && prev_dir != Some(dir) {
                    segments.push(TrackSegment {
                        x0: run_start.0,
                        y0: run_start.1,
                        x1: prev.0,
                        y1: prev.1,
                        width: knobs.route.trace_width_mm,
                        layer: layers[prev.2].clone(),
                        net_id: conn.net_id,
                    });
                    run_start = prev;
                }
                prev_dir = Some(dir);
                prev = cur;
            }
        }
        if (run_start.0 - prev.0).hypot(run_start.1 - prev.1) > 1e-4 {
            segments.push(TrackSegment {
                x0: run_start.0,
                y0: run_start.1,
                x1: prev.0,
                y1: prev.1,
                width: knobs.route.trace_width_mm,
                layer: layers[prev.2].clone(),
                net_id: conn.net_id,
            });
        }
        if (conn.dst_world.0 - prev.0).hypot(conn.dst_world.1 - prev.1) > 1e-3 {
            segments.push(TrackSegment {
                x0: prev.0,
                y0: prev.1,
                x1: conn.dst_world.0,
                y1: conn.dst_world.1,
                width: knobs.route.trace_width_mm,
                layer: layers[prev.2].clone(),
                net_id: conn.net_id,
            });
        }
    }

    let segments_added = segments.len();
    let vias_added = vias.len();
    board.append_routes(segments, vias);

    Ok(RouteSummary {
        backend: if used_gpu {
            "cuda-wavefront+pathfinder".into()
        } else {
            "cpu-pathfinder".into()
        },
        grid_dims: [nx, ny, nlayers],
        total_connections: connections.len(),
        routed_connections,
        iterations,
        remaining_overuse,
        segments_added,
        vias_added,
        route_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

struct AstarScratch {
    seen_epoch: Vec<u32>,
    g_score: Vec<u32>,
    parent: Vec<u32>,
    epoch: u32,
    heap: BinaryHeap<Reverse<(u32, usize)>>,
}

impl AstarScratch {
    fn new(ncells: usize) -> Self {
        Self {
            seen_epoch: vec![0; ncells],
            g_score: vec![u32::MAX; ncells],
            parent: vec![u32::MAX; ncells],
            epoch: 0,
            heap: BinaryHeap::with_capacity(4096),
        }
    }

    fn reset(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        self.heap.clear();
        self.epoch
    }
}

#[allow(clippy::too_many_arguments)]
fn astar_3d_octilinear(
    scratch: &mut AstarScratch,
    nx: usize,
    ny: usize,
    nlayers: usize,
    via_cost: u32,
    pres_fac: u32,
    net_id: u32,
    src: usize,
    dst: usize,
    occ: &[u16],
    occ_net: &[u32],
    hist: &[u32],
    pad_owner: &[u32],
) -> Option<Vec<usize>> {
    let plane = nx * ny;
    let dst_l = dst / plane;
    let dst_rem = dst - dst_l * plane;
    let dst_y = (dst_rem / nx) as i32;
    let dst_x = (dst_rem - (dst_y as usize) * nx) as i32;

    let heuristic = |c: usize| -> u32 {
        let l = c / plane;
        let rem = c - l * plane;
        let y = (rem / nx) as i32;
        let x = (rem - (y as usize) * nx) as i32;
        let dx = (x - dst_x).unsigned_abs();
        let dy = (y - dst_y).unsigned_abs();
        let diag = dx.min(dy);
        let straight = dx.max(dy) - diag;
        diag * 14 + straight * 10 + (l.abs_diff(dst_l) as u32) * via_cost
    };

    let epoch = scratch.reset();
    scratch.seen_epoch[src] = epoch;
    scratch.g_score[src] = 0;
    scratch.heap.push(Reverse((heuristic(src), src)));

    let mut pops = 0usize;
    const MAX_POPS: usize = 35_000;

    while let Some(Reverse((_f, u))) = scratch.heap.pop() {
        if u == dst {
            let mut path = Vec::new();
            let mut cur = dst;
            while cur != src {
                path.push(cur);
                cur = scratch.parent[cur] as usize;
            }
            path.push(src);
            path.reverse();
            return Some(path);
        }
        pops += 1;
        if pops > MAX_POPS {
            return None;
        }

        let gu = scratch.g_score[u];
        let l = u / plane;
        let rem = u - l * plane;
        let y = rem / nx;
        let x = rem - y * nx;

        // 8 planar octilinear neighbors + 2 layer via transitions.
        let mut nbrs = [(0usize, 0u32); 10];
        let mut cnt = 0usize;
        if x > 0 {
            nbrs[cnt] = (u - 1, 10);
            cnt += 1;
        }
        if x + 1 < nx {
            nbrs[cnt] = (u + 1, 10);
            cnt += 1;
        }
        if y > 0 {
            nbrs[cnt] = (u - nx, 10);
            cnt += 1;
        }
        if y + 1 < ny {
            nbrs[cnt] = (u + nx, 10);
            cnt += 1;
        }
        if x > 0 && y > 0 {
            nbrs[cnt] = (u - nx - 1, 14);
            cnt += 1;
        }
        if x + 1 < nx && y > 0 {
            nbrs[cnt] = (u - nx + 1, 14);
            cnt += 1;
        }
        if x > 0 && y + 1 < ny {
            nbrs[cnt] = (u + nx - 1, 14);
            cnt += 1;
        }
        if x + 1 < nx && y + 1 < ny {
            nbrs[cnt] = (u + nx + 1, 14);
            cnt += 1;
        }
        if l > 0 {
            nbrs[cnt] = (u - plane, via_cost);
            cnt += 1;
        }
        if l + 1 < nlayers {
            nbrs[cnt] = (u + plane, via_cost);
            cnt += 1;
        }

        for &(v, step) in &nbrs[..cnt] {
            // Allow escaping from src or entering dst even on dense fine-pitch pads;
            // penalize foreign pad halos heavily instead of hard-blocking dead-ends.
            let pad_pen = if v == dst || u == src || pad_owner[v] == 0 || pad_owner[v] == net_id {
                0
            } else {
                2_000
            };
            let pres_pen = if occ[v] > 0 && occ_net[v] != net_id {
                pres_fac * (occ[v] as u32)
            } else {
                0
            };
            let ng = gu
                .saturating_add(step)
                .saturating_add(hist[v])
                .saturating_add(pres_pen)
                .saturating_add(pad_pen);
            let prev_g = if scratch.seen_epoch[v] == epoch {
                scratch.g_score[v]
            } else {
                u32::MAX
            };
            if ng < prev_g {
                scratch.seen_epoch[v] = epoch;
                scratch.g_score[v] = ng;
                scratch.parent[v] = u as u32;
                scratch.heap.push(Reverse((ng.saturating_add(heuristic(v)), v)));
            }
        }
    }
    None
}
