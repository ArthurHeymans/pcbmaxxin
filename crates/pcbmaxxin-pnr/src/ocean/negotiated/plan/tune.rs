//! Add a chamfered tuning section to a short member without changing its
//! endpoints, branches, layers or drills. Recheck skew on exported copper.
use super::super::{Edges, Grid};
use super::{Net, Solver};
use std::collections::HashSet;

#[derive(Clone, Copy)]
pub(super) enum SkewMetric<'a> {
    Length(f64),
    Delay(&'a super::timing::Timing),
}

impl SkewMetric<'_> {
    fn tolerance(self) -> f64 {
        match self {
            Self::Length(mm) => mm,
            Self::Delay(t) => t.max_skew_ps,
        }
    }

    fn measure(self, solver: &Solver<'_>, n: &Net) -> super::Result<f64> {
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
        match self {
            Self::Length(_) => Ok(tracks
                .iter()
                .map(|s| (s.x1 - s.x0).hypot(s.y1 - s.y0))
                .sum()),
            Self::Delay(timing) => timing.delay(
                &solver.board.net_name_by_id[&n.id],
                vias.len(),
                tracks.iter(),
            ),
        }
    }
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
    selection: Selection,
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
            let height = |distance: f64| (distance / pitch - extra) * 0.5;
            let min = height(target.high - target.tolerance).ceil().max(0.) as usize;
            let max = height(target.low + target.tolerance).floor().min(64.);
            if max < 0. {
                continue;
            }
            for h in min..=max as usize {
                let add = (extra + 2. * h as f64) * pitch;
                let spread = target.high.max(add) - target.low.min(add);
                sizes.push((spread, (add - target.deficit).abs(), bevel, h, lobes));
            }
        }
    }
    match placement {
        Placement::First => {
            sizes.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)))
        }
        Placement::Opposite => sizes.sort_by_key(|&(_, _, bevel, h, lobes)| (2 * bevel + h, lobes)),
    }
    'size: for (_, _, bevel, h, lobes) in sizes {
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
                        match selection {
                            Selection::DistinctSizes if edits.len() < 16 => continue 'size,
                            Selection::CompareOverlap if edits.len() < 128 => {}
                            _ => return edits,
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

enum Selection {
    DistinctSizes,
    CompareOverlap,
}

struct Target {
    deficit: f64,
    // Difference from this member, converted to mm on the candidate layer.
    low: f64,
    high: f64,
    tolerance: f64,
    layer: Option<usize>,
}

/// Every accepted correction must fit the interval shared by the members
/// left unchanged and those already tuned. Score actual emitted edges, not
/// grid steps: a leg that retraces a branch contributes copper only once.
pub(super) fn tune(
    solver: &mut Solver<'_>,
    nets: &mut [Net],
    metric: SkewMetric<'_>,
    coupled: bool,
    placement: Placement,
) -> super::Result<()> {
    let values = nets
        .iter()
        .map(|n| metric.measure(solver, n))
        .collect::<super::Result<Vec<_>>>()?;
    let target = values.iter().copied().fold(0., f64::max);
    let tolerance = metric.tolerance();
    let mut low = values
        .iter()
        .copied()
        .filter(|&v| target - v <= tolerance)
        .fold(target, f64::min);
    let mut high = target;
    let spacing =
        ((solver.rules.width + solver.rules.clearance) / solver.grid.pitch).ceil() as usize;
    for (index, len) in values.into_iter().enumerate() {
        if target - len <= tolerance {
            continue;
        }
        let n = &nets[index];
        n.route.occupy(&mut solver.grid, false);
        let grid = solver.grid.for_net(n.id);

        let options = match metric {
            SkewMetric::Length(_) => vec![(None, 1.)],
            SkewMetric::Delay(timing) => grid
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| timing.rate(l).ok().map(|r| (Some(i), r)))
                .collect(),
        };
        let mut edits = Vec::new();
        for (layer, rate) in options {
            let budget = Target {
                deficit: (target - len) / rate,
                low: (low - len) / rate,
                high: (high - len) / rate,
                tolerance: (tolerance + 1e-6) / rate,
                layer,
            };
            let selection = if coupled && placement == Placement::First {
                Selection::CompareOverlap
            } else {
                Selection::DistinctSizes
            };
            edits.extend(candidates(grid, n, budget, spacing, selection, placement));
        }
        // Multiple excursions can meet skew. Prefer one that leaves a
        // parallel run intact over shortening the coupled part of the bus.
        let mut best = None;
        let mut parallel = -1.;
        let mut skew = f64::INFINITY;
        for edit in edits {
            let mut trial = nets[index].route.paths[edit.path].nodes.clone();
            trial.splice(edit.start + 1..=edit.end, edit.nodes.iter().copied());
            std::mem::swap(&mut nets[index].route.paths[edit.path].nodes, &mut trial);
            let measured = metric.measure(solver, &nets[index]);
            let overlap = if coupled {
                solver.pair_score([&nets[0], &nets[1]]).parallel
            } else {
                0.
            };
            std::mem::swap(&mut nets[index].route.paths[edit.path].nodes, &mut trial);
            let value = measured?;
            let spread = high.max(value) - low.min(value);
            if spread <= tolerance + 1e-6
                && (spread + 1e-6 < skew
                    || ((skew - spread).abs() <= 1e-6 && overlap > parallel + 1e-6))
            {
                best = Some((edit, value));
                parallel = overlap;
                skew = spread;
                // The refill retry deliberately prefers the shallowest
                // legal footprint, not another copy of the nominal winner.
                if placement == Placement::Opposite && nets.len() == 2 {
                    break;
                }
            }
        }
        let n = &mut nets[index];
        if let Some((edit, value)) = best {
            low = low.min(value);
            high = high.max(value);
            let mut paths = std::mem::take(&mut n.route.paths);
            paths[edit.path]
                .nodes
                .splice(edit.start + 1..=edit.end, edit.nodes);
            n.route = solver.stamp_paths(n.id, paths);
            eprintln!(
                "[tune] {}: {len:.3} -> {value:.3} {}",
                solver.board.net_name_by_id[&n.id],
                match metric {
                    SkewMetric::Length(_) => "mm",
                    SkewMetric::Delay(_) => "ps",
                }
            );
        }
        n.route.occupy(&mut solver.grid, true);
    }
    Ok(())
}
