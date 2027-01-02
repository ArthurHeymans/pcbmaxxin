//! Joint search on two trace tips. Both move together on the trunk; one
//! tip may wait at a launch or bend. Layer changes always move both tips.
use super::super::{Grid, Path, Pin, Rules, grid};
use super::{Goal, Net, Result, Solver};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

type Tips = [usize; 2];

struct Step {
    tips: Tips,
    cost: u32,
    parent: Option<usize>,
}

fn ends(j: &super::super::Job) -> Result<[Pin; 2]> {
    let Goal::Pin(other) = j.goal else {
        return Err("a pair cannot terminate on a plane".into());
    };
    Ok([j.start, other])
}

fn dist(grid: &Grid, a: usize, b: usize) -> f64 {
    let (x, y) = grid.xy(a);
    let (u, v) = grid.xy(b);
    (x - u).hypot(y - v)
}

// Check the local swept clearance against the other tip's trail, including
// the larger lands at transitions. The full route halos are checked again
// before committing, including distant portions of a hairpin.
fn separated(
    grid: &Grid,
    r: &Rules,
    steps: &[Step],
    mut last: usize,
    next: Tips,
    via: bool,
) -> bool {
    let mut land = false;
    let xy = |id: usize| (id % grid.area % grid.nx, id % grid.area / grid.nx);
    for _ in 0..16 {
        let step = &steps[last];
        let dropped = step
            .parent
            .is_some_and(|p| steps[p].tips[0] / grid.area != step.tips[0] / grid.area);
        #[derive(Clone, Copy)]
        enum Contact {
            Wire,
            Via,
        }
        let next_contact = if via { Contact::Via } else { Contact::Wire };
        let old_contact = if land || dropped {
            Contact::Via
        } else {
            Contact::Wire
        };
        let radius = match (next_contact, old_contact) {
            (Contact::Via, Contact::Via) => r.via_via(),
            (Contact::Wire, Contact::Wire) => {
                (r.width + r.clearance).hypot(grid.pitch * std::f64::consts::FRAC_1_SQRT_2)
            }
            (Contact::Via, Contact::Wire) | (Contact::Wire, Contact::Via) => r.trace_via(),
        };
        if matches!(next_contact, Contact::Via)
            || matches!(old_contact, Contact::Via)
            || step.tips[0] / grid.area == next[0] / grid.area
        {
            for (i, &tip) in next.iter().enumerate() {
                let (x, y) = xy(tip);
                let (u, v) = xy(step.tips[1 - i]);
                let d2 = x.abs_diff(u).pow(2) + y.abs_diff(v).pow(2);
                if d2 as f64 * grid.pitch.powi(2) + 1e-9 < radius.powi(2) {
                    return false;
                }
            }
        }
        let Some(p) = step.parent else {
            break;
        };
        land = dropped;
        last = p;
    }
    true
}

const STRIDES: [(isize, isize); 8] = [
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

// A straight-line estimate drives both tips into the backs of pads. Compute
// independent reverse maze distances, ignoring only the partner's copper.
// This also rejects blocked launches before exploring the product graph.
fn potential(g: &Grid, r: &Rules, net: u32, dst: Pin, src: Pin) -> Option<Vec<u32>> {
    let mut costs = vec![u32::MAX; g.holes];
    let mut queue = BinaryHeap::new();
    for layer in 0..g.layers.len() {
        let t = dst.cell + layer * g.area;
        if dst.mask & (1 << layer) != 0 && g.free_for_wire(t, net) {
            costs[t] = 0;
            queue.push(Reverse((0u32, t)));
        }
    }
    let mut limit = u32::MAX;
    while let Some(Reverse((d, t))) = queue.pop() {
        if d != costs[t] {
            continue;
        }
        if d > limit {
            break;
        }
        let xy = t % g.area;
        let layer = t / g.area;
        if src.cell == xy && src.mask & (1 << layer) != 0 {
            limit = limit.min(d.saturating_mul(2).saturating_add(500));
        }
        let mut relax = |n: usize, price: u32| {
            if d + price < costs[n] && g.free_for_wire(n, net) {
                costs[n] = d + price;
                queue.push(Reverse((d + price, n)));
            }
        };
        for (dx, dy) in STRIDES {
            let x = (xy % g.nx).wrapping_add_signed(dx);
            let y = (xy / g.nx).wrapping_add_signed(dy);
            if x >= g.nx || y >= g.ny {
                continue;
            }
            let n = layer * g.area + y * g.nx + x;
            let diagonal = dx != 0 && dy != 0;
            if g.permits_step(t, n, dx, dy, net) {
                relax(n, if diagonal { 14 } else { 10 });
            }
        }
        let c = g.cells[g.holes + xy];
        if c.demand == 0 && (c.owner == 0 || c.owner == net) {
            for l in 0..g.layers.len() {
                if l != layer {
                    relax(l * g.area + xy, r.via_steps());
                }
            }
        }
    }
    (limit != u32::MAX).then_some(costs)
}

enum Heuristic {
    Maze,
    Octile,
}

/// Joint states one pair search may create on a grid of `holes`. A long pair
/// on a large board visits far more than a small board holds: up to 6 million
/// at `MAX_HOLES`, at roughly 100 bytes each.
fn state_limit(holes: usize) -> usize {
    (holes.saturating_sub(grid::LARGE_HOLES) / 4 * 3).max(350_000)
}

fn search(
    solver: &Solver<'_>,
    ids: [u32; 2],
    src: [Pin; 2],
    dst: [Pin; 2],
    gap: f64,
    heuristic: Heuristic,
) -> Option<[Path; 2]> {
    // Both legs share one net class profile; route() checks that.
    let g = solver.grid.for_net(ids[0]);
    let own = g.profile;
    let r = &Rules {
        width: own.width,
        diameter: own.diameter,
        drill: own.drill,
        clearance: own.gap,
        ..solver.rules.clone()
    };
    let center = gap + r.width;
    let max_span = (center + 0.6)
        .max(r.via_via() + g.pitch * 2.)
        .max(dist(g, src[0].cell, src[1].cell))
        .max(dist(g, dst[0].cell, dst[1].cell))
        + g.pitch;
    let target = dst.map(|p| p.cell);
    let layers = dst[0].mask & dst[1].mask;
    if layers == 0 {
        return None;
    }
    let costs = if matches!(heuristic, Heuristic::Maze) {
        Some([
            potential(g, r, ids[0], dst[0], src[0])?,
            potential(g, r, ids[1], dst[1], src[1])?,
        ])
    } else {
        None
    };
    let estimate = |tips: Tips| {
        if let Some(costs) = &costs {
            return costs[0][tips[0]]
                .saturating_add(costs[1][tips[1]])
                .saturating_mul(2);
        }
        // Independent shortest paths can send the two legs around opposite
        // sides of an obstacle. Retry with only the common destination bias.
        let mut d = 0;
        for (t, dest) in tips.into_iter().zip(target) {
            let xy = t % g.area;
            let dx = (xy % g.nx).abs_diff(dest % g.nx);
            let dy = (xy / g.nx).abs_diff(dest / g.nx);
            d += 10 * dx.max(dy) + 4 * dx.min(dy);
        }
        d as u32 * 3 / 2
            + if layers & (1 << (tips[0] / g.area)) == 0 {
                2 * r.via_steps()
            } else {
                0
            }
    };
    let limit = state_limit(g.holes);
    let mut steps = Vec::new();
    let mut best = HashMap::new();
    let mut open = BinaryHeap::new();
    for l in 0..g.layers.len() {
        let tips = src.map(|p| p.cell + l * g.area);
        if src[0].mask & src[1].mask & (1 << l) != 0
            && (0..2).all(|i| g.free_for_wire(tips[i], ids[i]))
        {
            best.insert(tips, 0u32);
            open.push(Reverse((estimate(tips), steps.len())));
            steps.push(Step {
                tips,
                cost: 0,
                parent: None,
            });
        }
    }
    while let Some(Reverse((_, idx))) = open.pop() {
        let Step { tips, cost, parent } = steps[idx];
        if best[&tips] != cost {
            continue;
        }
        let layer = tips[0] / g.area;
        if tips.map(|t| t % g.area) == target && layers & (1 << layer) != 0 {
            let mut paths = [Path::default(), Path::default()];
            let mut back = Some(idx);
            while let Some(j) = back {
                for (i, p) in paths.iter_mut().enumerate() {
                    let t = steps[j].tips[i];
                    if p.nodes.last() != Some(&t) {
                        if p.nodes
                            .last()
                            .is_some_and(|&prev| prev / g.area != t / g.area)
                        {
                            let v = g.holes + t % g.area;
                            if p.drills.iter().any(|&old| {
                                dist(g, v, old) < r.diameter.max(r.drill + r.drill_spacing)
                            }) {
                                return None;
                            }
                            p.drills.push(v);
                        }
                        p.nodes.push(t);
                    }
                }
                back = steps[j].parent;
            }
            for path in &mut paths {
                path.nodes.reverse();
            }
            eprintln!("[pair] found after {} states", steps.len());
            return Some(paths);
        }
        if steps.len() >= limit {
            break;
        }
        let previous = parent.map(|p| steps[p].tips);
        let mut push = |next: Tips, extra: u32, via: bool| {
            let history = next
                .iter()
                .map(|&id| u32::from(g.cells[id].history))
                .sum::<u32>();
            let total = cost + extra + history;
            if best.get(&next).is_some_and(|&b| b <= total) {
                return;
            }
            let d = dist(g, next[0], next[1]);
            if d > max_span
                || d + 1e-7
                    < if via {
                        r.via_via()
                    } else {
                        r.width + r.clearance
                    }
            {
                return;
            }
            let penalty = ((d - center).abs() / g.pitch * 2.).min(18.) as u32;
            let total = total + penalty;
            if best.get(&next).is_some_and(|&b| b <= total)
                || !separated(g, r, &steps, idx, next, via)
            {
                return;
            }
            let Some(priority) = total.checked_add(estimate(next)) else {
                return;
            };
            best.insert(next, total);
            open.push(Reverse((priority, steps.len())));
            steps.push(Step {
                tips: next,
                cost: total,
                parent: Some(idx),
            });
        };
        for (dx, dy) in STRIDES {
            let mut both = tips;
            let mut costs = [0; 2];
            for i in 0..2 {
                let xy = tips[i] % g.area;
                let (x, y) = (
                    (xy % g.nx).wrapping_add_signed(dx),
                    (xy / g.nx).wrapping_add_signed(dy),
                );
                if x >= g.nx || y >= g.ny {
                    continue;
                }
                let n = layer * g.area + y * g.nx + x;
                let diag = dx != 0 && dy != 0;
                if !g.free_for_wire(n, ids[i]) || !g.permits_step(tips[i], n, dx, dy, ids[i]) {
                    continue;
                }
                let bend = previous.is_some_and(|p| p[i] + n != 2 * tips[i]);
                both[i] = n;
                costs[i] =
                    if diag { 14 } else { 10 } + if bend { 5 } else { 0 } + g.plane_cost[layer];
                let mut single = tips;
                single[i] = n;
                push(single, costs[i] + 9, false);
            }
            if both[0] != tips[0] && both[1] != tips[1] {
                push(both, costs[0] + costs[1], false);
            }
        }
        if (0..2).all(|i| {
            let c = g.cells[g.holes + tips[i] % g.area];
            c.demand == 0 && (c.owner == 0 || c.owner == ids[i])
        }) {
            // The step below charges the landing cells, not the drills.
            let necks = tips
                .iter()
                .map(|t| g.holes + t % g.area)
                .filter(|&hole| g.is_reserved(hole))
                .map(|hole| u32::from(g.cells[hole].history))
                .sum::<u32>();
            for l in 0..g.layers.len() {
                if l == layer {
                    continue;
                }
                let next = tips.map(|t| l * g.area + t % g.area);
                if (0..2).all(|i| g.free_for_wire(next[i], ids[i])) {
                    push(next, 2 * r.via_steps() + necks, true);
                }
            }
        }
    }
    eprintln!(
        "[pair] exhausted {} states, closest estimate {:?}",
        steps.len(),
        steps.iter().map(|s| estimate(s.tips)).min()
    );
    None
}

// Give the other nets a short demand negotiation against the entire pair.
// A persistent contest can move the pair as a unit. The trial has to reduce
// contested resources without sacrificing the measured pair geometry.
pub(super) fn negotiate(
    solver: &mut Solver<'_>,
    nets: &mut [Net],
    gap: f64,
    skew: f64,
    rounds: usize,
) {
    let fixed = solver
        .board
        .segments
        .iter()
        .map(|s| s.net_id)
        .chain(solver.board.vias.iter().map(|v| v.net_id))
        .chain(nets.iter().map(|n| n.id))
        .collect::<std::collections::HashSet<_>>();
    let mut others =
        super::super::selected_requests(&solver.grid, solver.board, solver.rules, |id| {
            !fixed.contains(&id)
        });
    if others.is_empty() {
        return;
    }
    let saved = solver.compete(&mut others, rounds, super::super::Phase::Initial);
    solver.restore(&mut others, &saved);
    let conflicts = |grid: &Grid, nets: &[Net]| {
        nets.iter()
            .map(|n| n.conflicts(grid).count())
            .sum::<usize>()
    };
    let old_count = conflicts(&solver.grid, nets);
    for n in &others {
        n.route.occupy(&mut solver.grid, false);
    }
    if old_count == 0 {
        return;
    }
    let old_score = solver.pair_score([&nets[0], &nets[1]]);
    let old: Vec<_> = nets
        .iter_mut()
        .map(|net| {
            net.route.occupy(&mut solver.grid, false);
            std::mem::take(&mut net.route)
        })
        .collect();
    if route(solver, nets, gap).is_ok() {
        super::tune::tune(
            solver,
            nets,
            super::tune::SkewMetric::Length(skew),
            true,
            super::tune::Placement::First,
        )
        .expect("planar length needs no layer rates");
        let score = solver.pair_score([&nets[0], &nets[1]]);
        for n in &others {
            n.route.occupy(&mut solver.grid, true);
        }
        let count = conflicts(&solver.grid, nets);
        for n in &others {
            n.route.occupy(&mut solver.grid, false);
        }
        if count < old_count
            && score.mismatch <= skew
            && score.parallel + 1e-6 >= old_score.parallel
            && score.vias <= old_score.vias
            && score.imbalance <= old_score.imbalance
            && score.length + score.mismatch <= old_score.length + old_score.mismatch + 1e-6
        {
            eprintln!("[pair] contested resources {old_count} -> {count}");
            return;
        }
        for n in nets.iter() {
            n.route.occupy(&mut solver.grid, false);
        }
    }
    for (n, route) in nets.iter_mut().zip(old) {
        n.route = route;
        n.route.occupy(&mut solver.grid, true);
    }
}

#[derive(Debug, thiserror::Error)]
#[error("no joint path for {0} and {1}")]
pub(super) struct NoJointPath(String, String);

pub(super) fn route(solver: &mut Solver<'_>, nets: &mut [Net], gap: f64) -> Result<()> {
    let floor = solver.rules.coupled_floor(nets[0].id, nets[1].id);
    if !(floor..=2.).contains(&gap) {
        return Err(format!("pair gap must be between {floor} and 2 mm").into());
    }
    // The grid reserves ordinary clearance around each leg. Search there and
    // let the continuous fit close the last step to a tighter declared gap.
    let gap = gap.max(solver.rules.net_gap(nets[0].id));
    if solver.grid.emitted_profile(nets[0].id) != solver.grid.emitted_profile(nets[1].id) {
        return Err("pair nets have different net class dimensions".into());
    }
    let g = solver.grid.for_net(nets[0].id);
    // A protection diode or test point can split the tree. Match the
    // longest common span and leave the local stubs for legal maze search.
    let mut trunk = None;
    let mut best = f64::NEG_INFINITY;
    for (ia, ja) in nets[0].tasks.iter().enumerate() {
        let a = ends(ja)?;
        for (ib, jb) in nets[1].tasks.iter().enumerate() {
            let b = ends(jb)?;
            for b in [b, [b[1], b[0]]] {
                if (0..2).any(|i| a[i].mask & b[i].mask == 0) {
                    continue;
                }
                let span = dist(g, a[0].cell, a[1].cell).min(dist(g, b[0].cell, b[1].cell));
                let score = span - dist(g, a[0].cell, b[0].cell) - dist(g, a[1].cell, b[1].cell);
                if score > best {
                    best = score;
                    trunk = Some((a, b, [ia, ib]));
                }
            }
        }
    }
    let (a, b, indices) = trunk.ok_or("no compatible pair terminals")?;
    eprintln!(
        "[pair] trunk {:?} {:?} -> {:?} {:?}",
        a[0].center, b[0].center, a[1].center, b[1].center
    );
    let ids = [nets[0].id, nets[1].id];
    // A retained layout can force the independent distance fields onto
    // opposite sides of a via field. For a required layer change launch
    // together from the tighter pad pair before building both fields.
    use Heuristic::{Maze, Octile};
    let fixed = !solver.board.segments.is_empty() || !solver.board.vias.is_empty();
    let changes_layer = a[0].mask & a[1].mask & b[0].mask & b[1].mask == 0;
    let attempts = if fixed && changes_layer {
        let tight = usize::from(dist(g, a[1].cell, b[1].cell) < dist(g, a[0].cell, b[0].cell));
        [(Octile, tight), (Maze, 0), (Maze, 1), (Octile, 1 - tight)]
    } else {
        [(Maze, 0), (Maze, 1), (Octile, 0), (Octile, 1)]
    };
    for (heuristic, i) in attempts {
        let Some(paths) = search(
            solver,
            ids,
            [a[i], b[i]],
            [a[1 - i], b[1 - i]],
            gap,
            heuristic,
        ) else {
            continue;
        };
        for ((net, mut path), task) in nets.iter_mut().zip(paths).zip(indices) {
            path.task = task;
            net.route = solver.stamp_paths(net.id, vec![path]);
            net.route.occupy(&mut solver.grid, true);
        }
        for (net, trunk) in nets.iter_mut().zip(indices) {
            if net.tasks.len() == 1 {
                continue;
            }
            net.route.occupy(&mut solver.grid, false);
            let mut paths = std::mem::take(&mut net.route.paths);
            solver
                .search
                .reserve(solver.grid.for_net(net.id), &paths[0], true);
            for (j, job) in net.tasks.iter().enumerate() {
                if j == trunk {
                    continue;
                }
                let mut job = *job;
                job.crossover = None;
                let Some(mut stub) = solver.search.route(
                    solver.grid.for_net(net.id),
                    solver.board,
                    solver.rules,
                    &job,
                    super::super::Mode::Legal,
                    false,
                ) else {
                    break;
                };
                stub.task = j;
                solver
                    .search
                    .reserve(solver.grid.for_net(net.id), &stub, true);
                paths.push(stub);
            }
            for p in &paths {
                solver.search.reserve(solver.grid.for_net(net.id), p, false);
            }
            net.route = solver.stamp_paths(net.id, paths);
            net.route.occupy(&mut solver.grid, true);
        }
        if nets.iter().all(|n| {
            n.route.paths.len() == n.tasks.len() && n.conflicts(&solver.grid).next().is_none()
        }) {
            return Ok(());
        }
        for n in nets.iter() {
            eprintln!(
                "[pair] {} paths {}/{} conflicts {}",
                n.id,
                n.route.paths.len(),
                n.tasks.len(),
                n.conflicts(&solver.grid).count()
            );
            n.route.occupy(&mut solver.grid, false);
        }
    }
    let [a, b] = ids.map(|id| solver.board.net_name_by_id[&id].clone());
    Err(NoJointPath(a, b).into())
}
