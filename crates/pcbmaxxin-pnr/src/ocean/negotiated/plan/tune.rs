//! Add a chamfered tuning section to a short member without changing its
//! endpoints, branches, layers or drills. Recheck skew on exported copper.
use super::super::{Edges, Grid};
use super::{Net, Solver};
use std::collections::HashSet;

fn length(solver: &Solver<'_>, n: &Net) -> f64 {
    let mut tracks = Vec::new();
    let mut vias = Vec::new();
    let mut edges = Edges::new(&n.route.paths);
    for path in &n.route.paths {
        path.emit(
            n.id,
            &solver.grid,
            solver.rules,
            &mut tracks,
            &mut vias,
            &mut edges,
        );
    }
    tracks
        .iter()
        .map(|s| (s.x1 - s.x0).hypot(s.y1 - s.y0))
        .sum()
}

struct Excursion {
    path: usize,
    start: usize,
    end: usize,
    nodes: Vec<usize>,
}

fn candidates(
    grid: &Grid,
    n: &Net,
    target: Target,
    spacing: usize,
    limit: usize,
    placement: Placement,
) -> Vec<Excursion> {
    let mut edits = Vec::new();
    let mut seen = HashSet::new();
    let mut junctions = HashSet::new();
    for path in &n.route.paths {
        for &id in &path.nodes {
            if !seen.insert(id) {
                junctions.insert(id);
            }
        }
    }
    // Each of four 45-degree chamfers replaces one axial step. Two
    // perpendicular runs of height h provide the remaining planar length.
    let mut sizes = Vec::new();
    let max_lobes = if placement == Placement::First { 1 } else { 6 };
    for lobes in 1..=max_lobes {
        let pitch = grid.pitch * lobes as f64;
        for bevel in 1..=8 {
            let extra = 4. * bevel as f64 * (std::f64::consts::SQRT_2 - 1.);
            let h = ((target.deficit / pitch - extra) / 2.).round().max(0.) as usize;
            let error = ((extra + 2. * h as f64) * pitch - target.deficit).abs();
            if error <= target.tolerance && h <= 64 {
                sizes.push((error, bevel, h, lobes));
            }
        }
    }
    match placement {
        Placement::First => sizes.sort_by(|a, b| a.0.total_cmp(&b.0)),
        Placement::Opposite => sizes.sort_by_key(|&(_, bevel, h, lobes)| (2 * bevel + h, lobes)),
    }
    for (_, bevel, h, lobes) in sizes {
        let span = (4 * bevel + 2 * spacing) * lobes - spacing;
        for i in 0..n.route.paths.len() {
            let path = match placement {
                Placement::First => i,
                Placement::Opposite => n.route.paths.len() - 1 - i,
            };
            let p = &n.route.paths[path];
            let count = p.nodes.len().saturating_sub(span + 2);
            for i in 0..count {
                let offset = match placement {
                    Placement::First => i,
                    Placement::Opposite => count - 1 - i,
                };
                let window = &p.nodes[offset..offset + span + 3];
                let a = window[0];
                let step = window[1] as isize - a as isize;
                if target.layer.is_some_and(|l| l != a / grid.area)
                    || !(step.unsigned_abs() == 1 || step.unsigned_abs() == grid.nx)
                    || window
                        .windows(2)
                        .any(|w| w[1] as isize - w[0] as isize != step)
                    || window.iter().any(|id| junctions.contains(id))
                {
                    continue;
                }
                let start = offset + 1;
                let end = start + span;
                let (dx, dy) = if step.unsigned_abs() == 1 {
                    (step, 0)
                } else {
                    (0, step.signum())
                };
                let sides = match placement {
                    Placement::First => [-1, 1],
                    Placement::Opposite => [1, -1],
                };
                'side: for s in sides {
                    let mut nodes = Vec::new();
                    let mut at = p.nodes[start];
                    for lobe in 0..lobes {
                        for (forward, side, count) in [
                            (1, s, bevel),
                            (0, s, h),
                            (1, s, bevel),
                            (1, 0, spacing),
                            (1, -s, bevel),
                            (0, -s, h),
                            (1, -s, bevel),
                            (1, 0, if lobe + 1 < lobes { spacing } else { 0 }),
                        ] {
                            let (u, v) = (forward * dx - side * dy, forward * dy + side * dx);
                            for _ in 0..count {
                                let xy = at % grid.area;
                                let x = (xy % grid.nx).wrapping_add_signed(u);
                                let y = (xy / grid.nx).wrapping_add_signed(v);
                                if x >= grid.nx || y >= grid.ny {
                                    continue 'side;
                                }
                                let next = at - xy + y * grid.nx + x;
                                if !grid.free_for_wire(next, n.id)
                                    || (u != 0
                                        && v != 0
                                        && !grid.permits_diagonal(at, next, u, v, n.id))
                                    || (next != p.nodes[end]
                                        && (grid.cells[next].owner != 0
                                            || (seen.contains(&next) && !window.contains(&next))))
                                {
                                    continue 'side;
                                }
                                nodes.push(next);
                                at = next;
                            }
                        }
                    }
                    if at == p.nodes[end] {
                        edits.push(Excursion {
                            path,
                            start,
                            end,
                            nodes,
                        });
                        if edits.len() == limit {
                            return edits;
                        }
                    }
                }
            }
        }
    }
    edits
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Placement {
    First,
    Opposite,
}

struct Target {
    deficit: f64,
    tolerance: f64,
    layer: Option<usize>,
}

/// Pick the best attainable delay correction across the layers already
/// used by the member. Never add a transition to make a meander fit.
pub(super) fn match_delay(
    solver: &mut Solver<'_>,
    nets: &mut [Net],
    timing: &super::timing::Timing,
    placement: Placement,
) -> super::Result<()> {
    let times = nets
        .iter()
        .map(|n| timing.routed(solver, n))
        .collect::<super::Result<Vec<_>>>()?;
    let longest = times.iter().copied().fold(0., f64::max);
    let spacing =
        ((solver.rules.width + solver.rules.clearance) / solver.grid.pitch).ceil() as usize;
    for (n, time) in nets.iter_mut().zip(times) {
        let delta = longest - time;
        if delta <= timing.max_skew_ps {
            continue;
        }
        n.route.occupy(&mut solver.grid, false);
        let g = solver.grid.for_net(n.id);
        let mut best = None;
        let mut error = delta;
        for (i, layer) in g.layers.iter().enumerate() {
            let Ok(rate) = timing.rate(layer) else {
                continue;
            };
            let target = Target {
                deficit: delta / rate,
                tolerance: timing.max_skew_ps / rate,
                layer: Some(i),
            };
            let Some(edit) = candidates(g, n, target, spacing, 1, placement).pop() else {
                continue;
            };
            let nodes = &mut n.route.paths[edit.path].nodes;
            let mut trial = nodes.clone();
            trial.splice(edit.start + 1..=edit.end, edit.nodes);
            std::mem::swap(nodes, &mut trial);
            let residual = (longest - timing.routed(solver, n)?).abs();
            std::mem::swap(&mut n.route.paths[edit.path].nodes, &mut trial);
            if residual < error {
                best = Some(trial);
                error = residual;
            }
        }
        if let Some(nodes) = best {
            let mut paths = std::mem::take(&mut n.route.paths);
            paths[0].nodes = nodes;
            n.route = solver.stamp_paths(n.id, paths);
        }
        n.route.occupy(&mut solver.grid, true);
    }
    Ok(())
}

pub(super) fn match_lengths(
    solver: &mut Solver<'_>,
    nets: &mut [Net],
    tolerance: f64,
    coupled: bool,
    placement: Placement,
) {
    let lengths: Vec<_> = nets.iter().map(|n| length(solver, n)).collect();
    let target = lengths.iter().copied().fold(0., f64::max);
    let spacing =
        ((solver.rules.width + solver.rules.clearance) / solver.grid.pitch).ceil() as usize;
    for (index, len) in lengths.into_iter().enumerate() {
        if target - len <= tolerance {
            continue;
        }
        let n = &nets[index];
        n.route.occupy(&mut solver.grid, false);
        let edits = candidates(
            solver.grid.for_net(n.id),
            n,
            Target {
                deficit: target - len,
                tolerance,
                layer: None,
            },
            spacing,
            if coupled && placement == Placement::First {
                128
            } else {
                1
            },
            placement,
        );
        // Multiple excursions can meet skew. Prefer one that leaves a
        // parallel run intact over shortening the coupled part of the bus.
        let mut best = None;
        let mut parallel = -1.;
        let mut skew = f64::INFINITY;
        for edit in edits {
            if !coupled || placement == Placement::Opposite {
                best = Some(edit);
                break;
            }
            let mut trial = nets[index].route.paths[edit.path].nodes.clone();
            trial.splice(edit.start + 1..=edit.end, edit.nodes.iter().copied());
            std::mem::swap(&mut nets[index].route.paths[edit.path].nodes, &mut trial);
            let score = solver.pair_score([&nets[0], &nets[1]]);
            std::mem::swap(&mut nets[index].route.paths[edit.path].nodes, &mut trial);
            if score.mismatch <= tolerance + 1e-6
                && (score.mismatch + 1e-6 < skew
                    || ((skew - score.mismatch).abs() <= 1e-6 && score.parallel > parallel + 1e-6))
            {
                best = Some(edit);
                parallel = score.parallel;
                skew = score.mismatch;
            }
        }
        let n = &mut nets[index];
        if let Some(edit) = best {
            let mut paths = std::mem::take(&mut n.route.paths);
            paths[edit.path]
                .nodes
                .splice(edit.start + 1..=edit.end, edit.nodes);
            n.route = solver.stamp_paths(n.id, paths);
            eprintln!(
                "[tune] {}: {:.3} -> {:.3} mm",
                solver.board.net_name_by_id[&n.id],
                len,
                length(solver, n)
            );
        }
        n.route.occupy(&mut solver.grid, true);
    }
}
