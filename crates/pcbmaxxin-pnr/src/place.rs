use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use pcbmaxxin_core::{Board, BoardEdge, Knobs, Side};
use pcbmaxxin_gpu::{GpuPlaceProblem, run_gpu_place};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::PnrError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaceSummary {
    pub backend: String,
    pub seeds: usize,
    pub best_seed: usize,
    pub best_loss: f32,
    pub solver_ms: f64,
    pub legalize_ms: f64,
}

/// Run multi-seed knob-steered analytical placement (GPU or Rayon CPU) followed by
/// deterministic courtyard overlap legalization.
pub fn run_placement(
    board: &mut Board,
    knobs: &Knobs,
    seeds: usize,
    use_gpu: bool,
) -> Result<PlaceSummary, PnrError> {
    let seeds = seeds.max(1);

    // Apply explicit anchor rotations and fixed coordinates before building the
    // solver problem so footprint extents and edge anchors reflect the final
    // orientation and fixed poses never lose precision through an `f32` round-trip.
    // KiCad-locked footprints are never moved or rotated by anchors.
    let anchor_indices: Vec<(usize, usize)> = {
        let by_ref = board.footprint_index_by_refdes();
        knobs
            .anchors
            .iter()
            .enumerate()
            .filter_map(|(ai, anchor)| by_ref.get(anchor.refdes.as_str()).map(|&idx| (ai, idx)))
            .collect()
    };
    let margin = knobs.place.courtyard_margin_mm;
    for (ai, idx) in anchor_indices {
        let anchor = &knobs.anchors[ai];
        let fp = &mut board.footprints[idx];
        if fp.locked {
            continue;
        }
        if let Some(rot) = anchor.rot_deg {
            fp.set_rotation(rot);
        }
        if let Some(x) = anchor.x_mm {
            fp.x = x;
        }
        if let Some(y) = anchor.y_mm {
            fp.y = y;
        }
        if let Some(edge) = anchor.edge {
            let bbox = fp.world_bbox(margin);
            let hw = 0.5 * bbox.width();
            let hh = 0.5 * bbox.height();
            match edge {
                BoardEdge::Left => fp.x = board.outline.x0 + hw,
                BoardEdge::Right => fp.x = board.outline.x1 - hw,
                BoardEdge::Top => fp.y = board.outline.y0 + hh,
                BoardEdge::Bottom => fp.y = board.outline.y1 - hh,
            }
        }
    }

    let problem = build_place_problem(board, knobs);

    let (backend, best_seed, best_loss, xs, ys, solver_ms) = if use_gpu {
        let res = run_gpu_place(&problem, seeds)?;
        (
            "cuda-gpu".to_owned(),
            res.best_seed,
            res.best_loss,
            res.xs,
            res.ys,
            res.kernel_ms,
        )
    } else {
        let t0 = Instant::now();
        let (best_seed, best_loss, xs, ys) = run_cpu_place(&problem, seeds);
        (
            "rayon-cpu".to_owned(),
            best_seed,
            best_loss,
            xs,
            ys,
            t0.elapsed().as_secs_f64() * 1000.0,
        )
    };

    for ((fp, &is_fixed), (&x, &y)) in board
        .footprints
        .iter_mut()
        .zip(problem.fixed.iter())
        .zip(xs.iter().zip(ys.iter()))
    {
        if is_fixed == 0 {
            fp.x = x as f64;
            fp.y = y as f64;
        }
    }

    let t_leg = Instant::now();
    legalize_overlaps(board, &problem.fixed, &knobs.keepouts, margin);
    let legalize_ms = t_leg.elapsed().as_secs_f64() * 1000.0;

    Ok(PlaceSummary {
        backend,
        seeds,
        best_seed,
        best_loss,
        solver_ms,
        legalize_ms,
    })
}

fn build_place_problem(board: &Board, knobs: &Knobs) -> GpuPlaceProblem {
    let num_fp = board.footprints.len();
    let margin = knobs.place.courtyard_margin_mm;
    let by_ref = board.footprint_index_by_refdes();

    let init_x: Vec<f32> = board.footprints.iter().map(|f| f.x as f32).collect();
    let init_y: Vec<f32> = board.footprints.iter().map(|f| f.y as f32).collect();
    let half_w: Vec<f32> = board
        .footprints
        .iter()
        .map(|f| (0.5 * f.world_bbox(margin).width()) as f32)
        .collect();
    let half_h: Vec<f32> = board
        .footprints
        .iter()
        .map(|f| (0.5 * f.world_bbox(margin).height()) as f32)
        .collect();
    let side: Vec<u32> = board
        .footprints
        .iter()
        .map(|f| match f.side {
            Side::Front => 0,
            Side::Back => 1,
        })
        .collect();
    let mut fixed: Vec<u32> = board
        .footprints
        .iter()
        .map(|f| u32::from(f.locked))
        .collect();

    for anchor in &knobs.anchors {
        if let Some(&idx) = by_ref.get(anchor.refdes.as_str()) {
            fixed[idx] = 1;
        }
    }

    let ignored: HashSet<&str> = knobs.route.ignore_nets.iter().map(String::as_str).collect();
    let mut net_fps: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (fp_idx, fp) in board.footprints.iter().enumerate() {
        for pad in &fp.pads {
            if pad.net_id == 0 {
                continue;
            }
            if let Some(name) = board.net_name_by_id.get(&pad.net_id)
                && ignored.contains(name.as_str())
            {
                continue;
            }
            let entry = net_fps.entry(pad.net_id).or_default();
            if !entry.contains(&fp_idx) {
                entry.push(fp_idx);
            }
        }
    }

    let mut attract_a = Vec::new();
    let mut attract_b = Vec::new();
    let mut attract_w = Vec::new();
    let mut attract_max_dist = Vec::new();

    // 1. Netlist wirelength clique edges (weighted by 1 / (deg - 1)).
    let wl_w = knobs.place.wirelength_weight as f32;
    for fps in net_fps.values() {
        let deg = fps.len();
        if !(2..=24).contains(&deg) {
            continue;
        }
        let w = wl_w / (deg as f32 - 1.0);
        for i in 0..deg {
            for j in (i + 1)..deg {
                attract_a.push(fps[i] as u32);
                attract_b.push(fps[j] as u32);
                attract_w.push(w);
                attract_max_dist.push(0.0);
            }
        }
    }

    // 2. Functional cluster attraction edges.
    for cluster in &knobs.clusters {
        let idxs: Vec<usize> = cluster
            .members
            .iter()
            .filter_map(|r| by_ref.get(r.as_str()).copied())
            .collect();
        if idxs.len() < 2 {
            continue;
        }
        let w = (cluster.weight as f32) / (idxs.len() as f32 - 1.0).max(1.0);
        for i in 0..idxs.len() {
            for j in (i + 1)..idxs.len() {
                attract_a.push(idxs[i] as u32);
                attract_b.push(idxs[j] as u32);
                attract_w.push(w);
                attract_max_dist.push(0.0);
            }
        }
    }

    // 3. Pin-binding proximity edges (e.g. decoupling caps / crystals).
    for pb in &knobs.pin_bindings {
        if let (Some(&ia), Some(&ib)) = (
            by_ref.get(pb.part.as_str()),
            by_ref.get(pb.target_part.as_str()),
        ) {
            attract_a.push(ia as u32);
            attract_b.push(ib as u32);
            attract_w.push(pb.weight as f32);
            attract_max_dist.push(pb.max_dist_mm as f32);
        }
    }

    // 4. Domain repulsion edges.
    let mut repel_a = Vec::new();
    let mut repel_b = Vec::new();
    let mut repel_w = Vec::new();
    let mut repel_min_dist = Vec::new();
    let clusters_map: HashMap<&str, &[String]> = knobs
        .clusters
        .iter()
        .map(|c| (c.name.as_str(), c.members.as_slice()))
        .collect();
    for rep in &knobs.repulsions {
        let (Some(ga), Some(gb)) = (
            clusters_map.get(rep.group_a.as_str()),
            clusters_map.get(rep.group_b.as_str()),
        ) else {
            continue;
        };
        for ra in *ga {
            for rb in *gb {
                if let (Some(&ia), Some(&ib)) = (by_ref.get(ra.as_str()), by_ref.get(rb.as_str())) {
                    repel_a.push(ia as u32);
                    repel_b.push(ib as u32);
                    repel_w.push(rep.weight as f32);
                    repel_min_dist.push(rep.min_dist_mm as f32);
                }
            }
        }
    }

    let keepouts: Vec<f32> = knobs
        .keepouts
        .iter()
        .flat_map(|k| {
            [
                k.x0_mm as f32,
                k.y0_mm as f32,
                k.x1_mm as f32,
                k.y1_mm as f32,
            ]
        })
        .collect();

    GpuPlaceProblem {
        num_fp,
        x0: board.outline.x0 as f32,
        y0: board.outline.y0 as f32,
        x1: board.outline.x1 as f32,
        y1: board.outline.y1 as f32,
        init_x,
        init_y,
        half_w,
        half_h,
        side,
        fixed,
        attract_a,
        attract_b,
        attract_w,
        attract_max_dist,
        repel_a,
        repel_b,
        repel_w,
        repel_min_dist,
        keepouts,
        iterations: knobs.place.iterations as u32,
        overlap_weight: knobs.place.overlap_weight as f32,
        boundary_weight: knobs.place.boundary_weight as f32,
        learning_rate: knobs.place.learning_rate as f32,
    }
}

fn run_cpu_place(problem: &GpuPlaceProblem, seeds: usize) -> (usize, f32, Vec<f32>, Vec<f32>) {
    let bw = (problem.x1 - problem.x0).max(1.0);
    let bh = (problem.y1 - problem.y0).max(1.0);
    let n = problem.num_fp;

    (0..seeds)
        .into_par_iter()
        .map(|seed| {
            let mut px = problem.init_x.clone();
            let mut py = problem.init_y.clone();
            if seed > 0 {
                for i in 0..n {
                    if problem.fixed[i] != 0 {
                        continue;
                    }
                    let u = hash_u01(
                        (seed as u32)
                            .wrapping_mul(747_796_405)
                            .wrapping_add((i as u32).wrapping_mul(2_891_336_453))
                            .wrapping_add(17),
                    );
                    let v = hash_u01(
                        (seed as u32)
                            .wrapping_mul(1_664_525)
                            .wrapping_add((i as u32).wrapping_mul(1_013_904_223))
                            .wrapping_add(31),
                    );
                    let hw = problem.half_w[i];
                    let hh = problem.half_h[i];
                    if seed % 2 == 1 {
                        px[i] = clamp_in_bounds(
                            px[i] + (u - 0.5) * 0.35 * bw,
                            problem.x0 + hw,
                            problem.x1 - hw,
                        );
                        py[i] = clamp_in_bounds(
                            py[i] + (v - 0.5) * 0.35 * bh,
                            problem.y0 + hh,
                            problem.y1 - hh,
                        );
                    } else {
                        px[i] = clamp_in_bounds(
                            problem.x0 + hw + u * (bw - 2.0 * hw).max(0.1),
                            problem.x0 + hw,
                            problem.x1 - hw,
                        );
                        py[i] = clamp_in_bounds(
                            problem.y0 + hh + v * (bh - 2.0 * hh).max(0.1),
                            problem.y0 + hh,
                            problem.y1 - hh,
                        );
                    }
                }
            }

            let mut vx = vec![0.0f32; n];
            let mut vy = vec![0.0f32; n];
            let iters = problem.iterations.max(1);

            for iter in 0..iters {
                let progress = iter as f32 / (iters.saturating_sub(1).max(1) as f32);
                let lr = problem.learning_rate * (1.0 - 0.75 * progress);
                let ov_scale = problem.overlap_weight * (0.25 + 0.75 * progress);

                let mut gx = vec![0.0f32; n];
                let mut gy = vec![0.0f32; n];

                for e in 0..problem.attract_a.len() {
                    let a = problem.attract_a[e] as usize;
                    let b = problem.attract_b[e] as usize;
                    let dx = px[a] - px[b];
                    let dy = py[a] - py[b];
                    let dist = (dx * dx + dy * dy + 0.04).sqrt();
                    let md = problem.attract_max_dist[e];
                    if md <= 0.0 || dist > md {
                        let w = problem.attract_w[e] / dist;
                        gx[a] += w * dx;
                        gy[a] += w * dy;
                        gx[b] -= w * dx;
                        gy[b] -= w * dy;
                    }
                }

                for i in 0..n {
                    for j in (i + 1)..n {
                        if problem.side[i] != problem.side[j] {
                            continue;
                        }
                        let dx = px[i] - px[j];
                        let dy = py[i] - py[j];
                        let ox = (problem.half_w[i] + problem.half_w[j]) - dx.abs();
                        let oy = (problem.half_h[i] + problem.half_h[j]) - dy.abs();
                        if ox > 0.0 && oy > 0.0 {
                            if ox < oy {
                                let f = ov_scale * ox * if dx >= 0.0 { 1.0 } else { -1.0 };
                                gx[i] -= f;
                                gx[j] += f;
                            } else {
                                let f = ov_scale * oy * if dy >= 0.0 { 1.0 } else { -1.0 };
                                gy[i] -= f;
                                gy[j] += f;
                            }
                        }
                    }
                }

                for e in 0..problem.repel_a.len() {
                    let a = problem.repel_a[e] as usize;
                    let b = problem.repel_b[e] as usize;
                    let dx = px[a] - px[b];
                    let dy = py[a] - py[b];
                    let dist = (dx * dx + dy * dy + 0.04).sqrt();
                    let md = problem.repel_min_dist[e];
                    if dist < md {
                        let w = problem.repel_w[e] * (md - dist) / dist;
                        gx[a] -= w * dx;
                        gy[a] -= w * dy;
                        gx[b] += w * dx;
                        gy[b] += w * dy;
                    }
                }

                for i in 0..n {
                    if problem.fixed[i] != 0 {
                        continue;
                    }
                    let hw = problem.half_w[i];
                    let hh = problem.half_h[i];
                    for &[kx0, ky0, kx1, ky1] in problem.keepouts.as_chunks::<4>().0 {
                        let kcx = 0.5 * (kx0 + kx1);
                        let kcy = 0.5 * (ky0 + ky1);
                        let khw = 0.5 * (kx1 - kx0);
                        let khh = 0.5 * (ky1 - ky0);
                        let dx = px[i] - kcx;
                        let dy = py[i] - kcy;
                        let ox = (hw + khw) - dx.abs();
                        let oy = (hh + khh) - dy.abs();
                        if ox > 0.0 && oy > 0.0 {
                            if ox < oy {
                                gx[i] -= problem.boundary_weight
                                    * ox
                                    * if dx >= 0.0 { 1.0 } else { -1.0 };
                            } else {
                                gy[i] -= problem.boundary_weight
                                    * oy
                                    * if dy >= 0.0 { 1.0 } else { -1.0 };
                            }
                        }
                    }
                    if px[i] - hw < problem.x0 {
                        gx[i] -= problem.boundary_weight * (problem.x0 - (px[i] - hw));
                    }
                    if px[i] + hw > problem.x1 {
                        gx[i] += problem.boundary_weight * ((px[i] + hw) - problem.x1);
                    }
                    if py[i] - hh < problem.y0 {
                        gy[i] -= problem.boundary_weight * (problem.y0 - (py[i] - hh));
                    }
                    if py[i] + hh > problem.y1 {
                        gy[i] += problem.boundary_weight * ((py[i] + hh) - problem.y1);
                    }
                    let gnorm = gx[i].hypot(gy[i]);
                    if gnorm > 20.0 {
                        let s = 20.0 / gnorm;
                        gx[i] *= s;
                        gy[i] *= s;
                    }
                    vx[i] = 0.80 * vx[i] - lr * gx[i];
                    vy[i] = 0.80 * vy[i] - lr * gy[i];
                    px[i] = clamp_in_bounds(px[i] + vx[i], problem.x0 + hw, problem.x1 - hw);
                    py[i] = clamp_in_bounds(py[i] + vy[i], problem.y0 + hh, problem.y1 - hh);
                }
            }

            let mut loss = 0.0f32;
            for e in 0..problem.attract_a.len() {
                let a = problem.attract_a[e] as usize;
                let b = problem.attract_b[e] as usize;
                let dx = px[a] - px[b];
                let dy = py[a] - py[b];
                let md = problem.attract_max_dist[e];
                if md <= 0.0 {
                    loss += problem.attract_w[e] * (dx.abs() + dy.abs());
                } else {
                    let d = dx.hypot(dy);
                    if d > md {
                        loss += problem.attract_w[e] * (d - md) * 4.0;
                    }
                }
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    if problem.side[i] != problem.side[j] {
                        continue;
                    }
                    let ox = (problem.half_w[i] + problem.half_w[j]) - (px[i] - px[j]).abs();
                    let oy = (problem.half_h[i] + problem.half_h[j]) - (py[i] - py[j]).abs();
                    if ox > 0.0 && oy > 0.0 {
                        loss += problem.overlap_weight * ox * oy * 8.0;
                    }
                }
            }
            for e in 0..problem.repel_a.len() {
                let a = problem.repel_a[e] as usize;
                let b = problem.repel_b[e] as usize;
                let dist = (px[a] - px[b]).hypot(py[a] - py[b]);
                if dist < problem.repel_min_dist[e] {
                    loss += problem.repel_w[e] * (problem.repel_min_dist[e] - dist) * 4.0;
                }
            }
            for i in 0..n {
                if problem.fixed[i] != 0 {
                    continue;
                }
                let hw = problem.half_w[i];
                let hh = problem.half_h[i];
                for &[kx0, ky0, kx1, ky1] in problem.keepouts.as_chunks::<4>().0 {
                    let kcx = 0.5 * (kx0 + kx1);
                    let kcy = 0.5 * (ky0 + ky1);
                    let khw = 0.5 * (kx1 - kx0);
                    let khh = 0.5 * (ky1 - ky0);
                    let ox = (hw + khw) - (px[i] - kcx).abs();
                    let oy = (hh + khh) - (py[i] - kcy).abs();
                    if ox > 0.0 && oy > 0.0 {
                        loss += problem.boundary_weight * ox * oy * 8.0;
                    }
                }
            }
            (seed, loss, px, py)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

fn clamp_in_bounds(val: f32, lo: f32, hi: f32) -> f32 {
    if lo <= hi {
        val.clamp(lo, hi)
    } else {
        0.5 * (lo + hi)
    }
}

fn clamp_in_bounds_f64(val: f64, lo: f64, hi: f64) -> f64 {
    if lo <= hi {
        val.clamp(lo, hi)
    } else {
        0.5 * (lo + hi)
    }
}

fn hash_u01(mut h: u32) -> f32 {
    h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    h ^= h >> 22;
    (h & 0xFFFF) as f32 / 65535.0
}

/// Deterministic iterative minimum-penetration overlap legalizer respecting anchors, keepouts, and outline.
fn legalize_overlaps(
    board: &mut Board,
    fixed: &[u32],
    keepouts: &[pcbmaxxin_core::Keepout],
    margin: f64,
) {
    let n = board.footprints.len();
    for _ in 0..120 {
        let mut moved = false;
        for i in 0..n {
            for j in (i + 1)..n {
                if board.footprints[i].side != board.footprints[j].side {
                    continue;
                }
                let bi = board.footprints[i].world_bbox(margin);
                let bj = board.footprints[j].world_bbox(margin);
                let ox = bi.x1.min(bj.x1) - bi.x0.max(bj.x0);
                let oy = bi.y1.min(bj.y1) - bi.y0.max(bj.y0);
                if ox <= 1e-3 || oy <= 1e-3 {
                    continue;
                }
                moved = true;
                let fi = fixed[i] != 0;
                let fj = fixed[j] != 0;
                if fi && fj {
                    continue;
                }
                let (wi, wj) = match (fi, fj) {
                    (true, false) => (0.0, 1.0),
                    (false, true) => (1.0, 0.0),
                    _ => (0.5, 0.5),
                };
                if ox < oy {
                    let sgn = if board.footprints[i].x <= board.footprints[j].x {
                        -1.0
                    } else {
                        1.0
                    };
                    let push = ox + 0.02;
                    board.footprints[i].x += sgn * push * wi;
                    board.footprints[j].x -= sgn * push * wj;
                } else {
                    let sgn = if board.footprints[i].y <= board.footprints[j].y {
                        -1.0
                    } else {
                        1.0
                    };
                    let push = oy + 0.02;
                    board.footprints[i].y += sgn * push * wi;
                    board.footprints[j].y -= sgn * push * wj;
                }
            }
        }
        // Expel movable footprints from keepouts along the shortest feasible exit
        // inside the board outline, then clamp inside the outline.
        for (fp, &is_fixed) in board.footprints.iter_mut().zip(fixed.iter()) {
            if is_fixed != 0 {
                continue;
            }
            for ko in keepouts {
                let b = fp.world_bbox(margin);
                let ox = b.x1.min(ko.x1_mm) - b.x0.max(ko.x0_mm);
                let oy = b.y1.min(ko.y1_mm) - b.y0.max(ko.y0_mm);
                if ox > 1e-3 && oy > 1e-3 {
                    let hw = 0.5 * b.width();
                    let hh = 0.5 * b.height();
                    let min_x = board.outline.x0 + hw;
                    let max_x = board.outline.x1 - hw;
                    let min_y = board.outline.y0 + hh;
                    let max_y = board.outline.y1 - hh;
                    let candidates = [
                        (ko.x0_mm - hw - 0.02, fp.y),
                        (ko.x1_mm + hw + 0.02, fp.y),
                        (fp.x, ko.y0_mm - hh - 0.02),
                        (fp.x, ko.y1_mm + hh + 0.02),
                    ];
                    if let Some((nx, ny)) = candidates
                        .into_iter()
                        .filter(|&(x, y)| x >= min_x && x <= max_x && y >= min_y && y <= max_y)
                        .min_by(|&(ax, ay), &(bx, by)| {
                            (ax - fp.x)
                                .hypot(ay - fp.y)
                                .total_cmp(&(bx - fp.x).hypot(by - fp.y))
                        })
                    {
                        fp.x = nx;
                        fp.y = ny;
                        moved = true;
                    }
                }
            }
            let b = fp.world_bbox(margin);
            let hw = 0.5 * b.width();
            let hh = 0.5 * b.height();
            fp.x = clamp_in_bounds_f64(fp.x, board.outline.x0 + hw, board.outline.x1 - hw);
            fp.y = clamp_in_bounds_f64(fp.y, board.outline.y0 + hh, board.outline.y1 - hh);
        }
        if !moved {
            break;
        }
    }
}
