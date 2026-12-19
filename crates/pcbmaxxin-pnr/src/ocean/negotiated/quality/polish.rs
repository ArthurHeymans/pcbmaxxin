//! Revisit legal nets after congestion settles. An alternative owns its
//! entire net, including all branches sharing a via or a section of track.
use super::*;

#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct Cost {
    vias: usize,
    mm: f64,
}

impl Cost {
    fn of(g: &Grid, id: u32, paths: &[Path]) -> Self {
        let mut edges = Edges::new(paths);
        let mut tracks = Vec::new();
        let mut vias = Vec::new();
        for path in paths {
            path.emit(id, g, &mut tracks, &mut vias, &mut edges);
        }
        Self {
            vias: vias.len(),
            mm: length(&tracks),
        }
    }
}

fn eligible(board: &Board, n: &Net, watched: &HashSet<u32>) -> bool {
    let name = board.net_name_by_id[&n.id].to_ascii_uppercase();
    let leaf = name.rsplit('/').next().unwrap_or(&name);
    !watched.contains(&n.id)
        && !leaf.starts_with(['+', '-'])
        && ![
            "GND", "VCC", "VSS", "VDD", "VBUS", "VBAT", "EARTH", "POWER", "PWR", "SHIELD", "VRAW",
            "VCHG", "VADJ", "VPREBIAS",
        ]
        .iter()
        .any(|key| name.contains(key))
        && !matches!(leaf, "G" | "R")
        && !(leaf.starts_with(|c: char| c.is_ascii_digit()) && leaf.contains('V'))
        && n.tasks.len() <= 128
        && n.tasks.len() == n.routable.len()
        && n.tasks
            .iter()
            .all(|t| t.crossover.is_none() && matches!(t.goal, Goal::Pin(_)))
}

// requests() adds one terminal at a time in Prim order. The first pair
// starts a tree. Every subsequent start must belong to its connected prefix.
fn tree(solver: &mut Solver, n: &Net, rules: &Rules, mode: Mode) -> Vec<Path> {
    let grid = solver.grid.for_net(n.id);
    let mut seeds = Vec::new();
    let mut paths = Vec::new();
    let mut pins = HashSet::new();
    for (task, job) in n.tasks.iter().enumerate() {
        if task != 0 && !pins.contains(&(job.start.cell, job.start.mask)) {
            break;
        }
        let Goal::Pin(other) = job.goal else { break };
        let Some(mut path) =
            solver
                .search
                .route_from(grid, solver.board, rules, job, mode, false, &seeds)
        else {
            break;
        };
        path.task = task;
        solver.search.reserve(grid, &path, true);
        seeds.extend_from_slice(&path.nodes);
        for &d in &path.drills {
            for layer in 0..grid.layers.len() {
                seeds.push(d - grid.holes + layer * grid.area);
            }
        }
        for pin in [job.start, other] {
            if pins.insert((pin.cell, pin.mask)) {
                for layer in 0..grid.layers.len() {
                    if pin.mask & (1 << layer) != 0 {
                        seeds.push(pin.cell + layer * grid.area);
                    }
                }
            }
        }
        paths.push(path);
    }
    for path in &paths {
        solver.search.reserve(grid, path, false);
    }
    paths
}

#[derive(Clone, Copy)]
enum Order {
    Forward,
    Reverse,
    Tree,
}

fn candidate(
    solver: &mut Solver,
    n: &Net,
    rules: &Rules,
    mode: Mode,
    order: Order,
) -> Option<(Cost, NetRoute)> {
    let mut paths = match order {
        Order::Tree if n.tasks.len() > 1 => tree(solver, n, rules, mode),
        Order::Tree => return None,
        _ => solver.route_tasks(n, &n.routable, mode, matches!(order, Order::Reverse), rules),
    };
    if paths.len() != n.tasks.len() {
        return None;
    }
    let grid = solver.grid.for_net(n.id);
    if paths.len() == 1 && matches!(mode, Mode::Legal) {
        paths[0].straighten(grid, n.id);
    }
    if paths.iter().any(|p| grid.path_clips(&p.nodes)) {
        return None;
    }
    let cost = Cost::of(&solver.grid, n.id, &paths);
    Some((cost, solver.stamp_paths(n.id, paths)))
}

struct Entry<'a> {
    net: &'a mut Net,
    cost: Cost,
    movable: bool,
}

// Release the target, then at most three intersecting nets. Every changed
// demand stamp is rolled back together unless the entire group improves.
fn exchange(
    solver: &mut Solver,
    rules: &Rules,
    entries: &mut [Entry],
    i: usize,
    order: Order,
    room: f64,
) -> Option<f64> {
    let target = &entries[i];
    let (cost, route) = candidate(solver, target.net, rules, Mode::Rescue(10), order)?;
    if cost.vias >= target.cost.vias || cost.mm > target.cost.mm * 1.25 {
        return None;
    }
    route.occupy(&mut solver.grid, true);
    let blockers: Vec<_> = entries
        .iter()
        .enumerate()
        .filter(|(j, e)| *j != i && e.net.conflicts(&solver.grid).next().is_some())
        .map(|(j, _)| j)
        .collect();
    if blockers.len() > 3 || blockers.iter().any(|&j| !entries[j].movable) {
        route.occupy(&mut solver.grid, false);
        return None;
    }
    for &j in &blockers {
        entries[j].net.route.occupy(&mut solver.grid, false);
    }
    let mut pending = vec![(i, cost, route)];
    let mut delta = cost.mm - target.cost.mm;
    let mut saved = target.cost.vias - cost.vias;
    for &j in &blockers {
        let e = &entries[j];
        let order = if e.net.tasks.len() > 1 {
            Order::Tree
        } else if matches!(order, Order::Reverse) {
            Order::Reverse
        } else {
            Order::Forward
        };
        let Some((cost, route)) = candidate(solver, e.net, rules, Mode::Legal, order) else {
            break;
        };
        if cost.vias > e.cost.vias || cost.mm > 1.25 * e.cost.mm {
            break;
        }
        route.occupy(&mut solver.grid, true);
        delta += cost.mm - e.cost.mm;
        saved += e.cost.vias - cost.vias;
        pending.push((j, cost, route));
    }
    if pending.len() == blockers.len() + 1
        && delta <= room
        && delta <= 5. * saved as f64
        && pending.iter().all(|(j, _, r)| {
            let g = solver.grid.for_net(entries[*j].net.id);
            r.used().all(|id| g.cells[id].demand == 1)
        })
    {
        for (j, cost, route) in pending {
            entries[j].net.route = route;
            entries[j].cost = cost;
        }
        Some(delta)
    } else {
        for (_, _, route) in pending {
            route.occupy(&mut solver.grid, false);
        }
        for j in blockers {
            entries[j].net.route.occupy(&mut solver.grid, true);
        }
        None
    }
}

// `limit` is the verified baseline length. The caller rejects anything
// over 1.05 times that, so spend at most 4.9% of it, not of this route.
pub(super) fn optimize(
    solver: &mut Solver,
    nets: &mut [Net],
    watched: &HashSet<u32>,
    limit: Option<f64>,
) {
    let mut rules = solver.rules.clone();
    rules.via_steps = (100. / rules.pitch).round() as u32;
    rules.expansions = 100_000;
    solver.search.remaining = 100_000_000;
    // Negotiation history describes old congestion. Exchanges should price
    // only actual blockers. Freeze protected copper in every observing view.
    for cell in solver.grid.banks_mut().flatten() {
        cell.history = 0;
    }
    let mut entries: Vec<_> = nets
        .iter_mut()
        .map(|n| {
            let movable = eligible(solver.board, n, watched);
            if !movable {
                for (cells, halo) in solver.grid.banks_mut().zip(&n.route.halos) {
                    for &id in halo {
                        cells[id as usize].owner = grid::WALL;
                    }
                }
            }
            Entry {
                movable,
                cost: Cost::of(&solver.grid, n.id, &n.route.paths),
                net: n,
            }
        })
        .collect();
    let total = entries.iter().map(|e| e.cost.mm).sum::<f64>();
    let mut room = limit.unwrap_or(total).mul_add(1.049, -total).min(total * 0.049).max(0.);
    for pass in 0..2 {
        entries.sort_by_key(|e| std::cmp::Reverse(e.cost.vias));
        let mut changed = false;
        for e in &mut entries {
            if solver.search.remaining == 0
                || solver
                    .search
                    .deadline
                    .is_some_and(|d| Instant::now() >= d)
            {
                return;
            }
            if !e.movable || (e.cost.vias == 0 && (pass != 0 || e.net.tasks.len() == 1)) {
                continue;
            }
            e.net.route.occupy(&mut solver.grid, false);
            let old = e.cost;
            for order in [Order::Forward, Order::Reverse, Order::Tree] {
                let Some((cost, route)) = candidate(solver, e.net, &rules, Mode::Legal, order)
                else {
                    continue;
                };
                if cost < e.cost
                    && (cost.vias < old.vias || cost.mm + 1. < old.mm)
                    && cost.mm - old.mm
                        <= room
                            .min(0.25 * old.mm)
                            .min(5. * (old.vias - cost.vias) as f64)
                {
                    e.net.route = route;
                    e.cost = cost;
                }
            }
            room -= e.cost.mm - old.mm;
            changed |= e.cost != old;
            e.net.route.occupy(&mut solver.grid, true);
        }
        if !changed {
            break;
        }
    }
    for i in 0..entries.len() {
        if solver.search.remaining == 0
            || solver
                .search
                .deadline
                .is_some_and(|d| Instant::now() >= d)
        {
            break;
        }
        if !entries[i].movable || entries[i].cost.vias == 0 {
            continue;
        }
        let first = if entries[i].net.tasks.len() > 1 {
            Order::Tree
        } else {
            Order::Forward
        };
        entries[i].net.route.occupy(&mut solver.grid, false);
        if let Some(delta) = [first, Order::Reverse]
            .into_iter()
            .find_map(|order| exchange(solver, &rules, &mut entries, i, order, room))
        {
            room -= delta;
        } else {
            entries[i].net.route.occupy(&mut solver.grid, true);
        }
    }
}
