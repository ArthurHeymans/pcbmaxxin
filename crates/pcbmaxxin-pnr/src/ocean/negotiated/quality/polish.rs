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

/// Which nets post-route via reduction may revisit.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::ocean::negotiated) enum Scope {
    /// Whole-board polish: skip power/supply nets by name as well as watched nets.
    SignalsOnly,
    /// Selective task polish: allow every explicitly selected non-plane signal net.
    AllSelected,
}

/// Whether multi-branch nets may form planar T-junctions (`Order::Tree`).
/// Branch-level legalization and rescue partition paths by shared drills only,
/// so callers that repair routes later must keep branches pin-anchored.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::ocean::negotiated) enum Topology {
    BranchIndependent,
    ExportOnly,
}

/// Wire-length and search budget for post-route via reduction.
#[derive(Clone, Copy)]
pub(in crate::ocean::negotiated) enum Policy {
    /// Whole-board `--quality` polish: keep total wire within 4.9% of `limit`.
    WholeBoard { limit: Option<f64> },
    /// Per-net via reduction: trade up to `mm_per_via` extra wire (bounded
    /// relative to net length) per eliminated via at `via_mm` search cost.
    PerVia { mm_per_via: f64, via_mm: f64 },
}

struct State {
    policy: Policy,
    room: f64,
    allow_tree: bool,
}

impl State {
    fn new(policy: Policy, topology: Topology, total: f64) -> Self {
        let room = match policy {
            Policy::WholeBoard { limit } => limit
                .unwrap_or(total)
                .mul_add(1.049, -total)
                .min(total * 0.049)
                .max(0.),
            Policy::PerVia { .. } => 0.,
        };
        Self {
            policy,
            room,
            allow_tree: topology == Topology::ExportOnly,
        }
    }

    fn max_growth(&self, old: Cost, saved: usize) -> f64 {
        let saved = saved as f64;
        match self.policy {
            Policy::WholeBoard { .. } => self.room.min(0.25 * old.mm).min(5. * saved),
            Policy::PerVia { mm_per_via, .. } => (mm_per_via * saved).min(old.mm * 2. + 10.),
        }
    }

    fn exchange_target_limit(&self, old: Cost, saved: usize) -> f64 {
        match self.policy {
            Policy::WholeBoard { .. } => 0.25 * old.mm,
            Policy::PerVia { .. } => self.max_growth(old, saved),
        }
    }

    fn blocker_ok(&self, old: Cost, new: Cost) -> bool {
        let limit = match self.policy {
            Policy::WholeBoard { .. } => 1.25 * old.mm,
            Policy::PerVia { mm_per_via, .. } => (1.25 * old.mm).max(old.mm + mm_per_via),
        };
        new.vias <= old.vias && new.mm <= limit
    }

    fn exchange_limit(&self, base_mm: f64, saved: usize) -> f64 {
        match self.policy {
            Policy::WholeBoard { .. } => self.room.min(5. * saved as f64),
            Policy::PerVia { mm_per_via, .. } => (mm_per_via * saved as f64).min(base_mm * 2. + 10.),
        }
    }

    fn should_skip(&self, e: &Entry, pass: usize) -> bool {
        !e.movable
            || match self.policy {
                Policy::WholeBoard { .. } => {
                    e.cost.vias == 0 && (pass != 0 || e.net.tasks.len() == 1)
                }
                Policy::PerVia { .. } => e.cost.vias <= e.min_vias,
            }
    }

    fn accepts(&self, old: Cost, new: Cost) -> bool {
        let improves = match self.policy {
            Policy::WholeBoard { .. } => new.vias < old.vias || new.mm + 1. < old.mm,
            Policy::PerVia { .. } => new.vias < old.vias,
        };
        improves && new.mm - old.mm <= self.max_growth(old, old.vias.saturating_sub(new.vias))
    }

    fn spend(&mut self, delta: f64) {
        if matches!(self.policy, Policy::WholeBoard { .. }) {
            self.room -= delta;
        }
    }

    fn allows_pullback(&self, delta: f64, freed: usize) -> bool {
        delta <= 2.5 * freed as f64
            && (!matches!(self.policy, Policy::WholeBoard { .. }) || delta <= self.room)
    }
}

pub(in crate::ocean::negotiated) fn is_power_net(raw: &str) -> bool {
    let name = raw.to_ascii_uppercase();
    let leaf = name.rsplit('/').next().unwrap_or(&name);
    leaf.starts_with(['+', '-'])
        || [
            "GND", "VCC", "VSS", "VDD", "VBUS", "VBAT", "VSYS", "EARTH", "POWER", "PWR", "SHIELD",
            "VRAW", "VCHG", "VADJ", "VPREBIAS",
        ]
        .iter()
        .any(|key| leaf.contains(key))
        || matches!(leaf, "G" | "R")
        || (leaf.starts_with(|c: char| c.is_ascii_digit()) && leaf.contains('V'))
}

fn eligible(board: &Board, n: &Net, watched: &HashSet<u32>, scope: Scope) -> bool {
    if watched.contains(&n.id)
        || n.tasks.len() > 128
        || n.tasks.len() != n.routable.len()
        || !n
            .tasks
            .iter()
            .all(|t| t.crossover.is_none() && matches!(t.goal, Goal::Pin(_)))
    {
        return false;
    }
    if scope == Scope::AllSelected {
        return true;
    }
    !is_power_net(&board.net_name_by_id[&n.id])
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
    if paths
        .iter()
        .any(|p| grid.path_clips(&p.nodes) || p.used().any(|id| grid.is_reserved(id)))
    {
        return None;
    }
    let cost = Cost::of(&solver.grid, n.id, &paths);
    Some((cost, solver.stamp_paths(n.id, paths)))
}

/// True when every terminal of `net` is confined to a single copper layer,
/// terminals span at least two distinct layers, and no fixed via can be reused.
/// Such a net needs at least one new via under every legal routing.
fn unavoidable_via(net: &Net, has_reuse: bool) -> bool {
    if has_reuse || net.tasks.is_empty() {
        return false;
    }
    let mut layers = 0u32;
    for job in &net.tasks {
        let Goal::Pin(other) = job.goal else {
            return false;
        };
        if job.start.mask.count_ones() != 1 || other.mask.count_ones() != 1 {
            return false;
        }
        layers |= job.start.mask | other.mask;
    }
    layers.count_ones() > 1
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RouteTopology {
    PinAnchored,
    Tree,
}

struct Entry<'a> {
    net: &'a mut Net,
    cost: Cost,
    min_vias: usize,
    movable: bool,
    topology: RouteTopology,
}

// Release the target, then at most three intersecting nets. Every changed
// demand stamp is rolled back together unless the entire group improves.
fn exchange(
    solver: &mut Solver,
    rules: &Rules,
    entries: &mut [Entry],
    i: usize,
    order: Order,
    state: &State,
) -> Option<f64> {
    let target = &entries[i];
    let (cost, route) = candidate(solver, target.net, rules, Mode::Rescue(10), order)?;
    if cost.vias >= target.cost.vias
        || cost.mm - target.cost.mm
            > state.exchange_target_limit(target.cost, target.cost.vias - cost.vias)
    {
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
    let topo_of = |ord: Order| match ord {
        Order::Tree => RouteTopology::Tree,
        Order::Forward | Order::Reverse => RouteTopology::PinAnchored,
    };
    let mut pending = vec![(i, cost, route, topo_of(order))];
    let mut delta = cost.mm - target.cost.mm;
    let mut saved = target.cost.vias - cost.vias;
    for &j in &blockers {
        let e = &entries[j];
        let order = if state.allow_tree && e.net.tasks.len() > 1 {
            Order::Tree
        } else if matches!(order, Order::Reverse) {
            Order::Reverse
        } else {
            Order::Forward
        };
        let Some((cost, route)) = candidate(solver, e.net, rules, Mode::Legal, order) else {
            break;
        };
        if !state.blocker_ok(e.cost, cost) {
            break;
        }
        route.occupy(&mut solver.grid, true);
        delta += cost.mm - e.cost.mm;
        saved += e.cost.vias - cost.vias;
        pending.push((j, cost, route, topo_of(order)));
    }
    let base_mm: f64 = pending.iter().map(|&(j, _, _, _)| entries[j].cost.mm).sum();
    if pending.len() == blockers.len() + 1
        && delta <= state.exchange_limit(base_mm, saved)
        && pending.iter().all(|(j, _, r, _)| {
            let g = solver.grid.for_net(entries[*j].net.id);
            r.used().all(|id| g.cells[id].demand == 1)
        })
    {
        for (j, cost, route, topology) in pending {
            entries[j].net.route = route;
            entries[j].cost = cost;
            entries[j].topology = topology;
        }
        Some(delta)
    } else {
        for (_, _, route, _) in pending {
            route.occupy(&mut solver.grid, false);
        }
        for j in blockers {
            entries[j].net.route.occupy(&mut solver.grid, true);
        }
        None
    }
}

fn search_exhausted(solver: &Solver) -> bool {
    solver.search.remaining == 0
        || solver
            .search
            .deadline
            .is_some_and(|d| Instant::now() >= d)
}

fn run_passes(solver: &mut Solver, rules: &Rules, entries: &mut [Entry], state: &mut State) -> bool {
    let mut any_changed = false;
    let orders: &[Order] = if state.allow_tree {
        &[Order::Forward, Order::Reverse, Order::Tree]
    } else {
        &[Order::Forward, Order::Reverse]
    };
    for pass in 0..2 {
        entries.sort_by_key(|e| std::cmp::Reverse(e.cost.vias));
        let mut changed = false;
        for e in entries.iter_mut() {
            if search_exhausted(solver) {
                return any_changed;
            }
            if state.should_skip(e, pass) {
                continue;
            }
            e.net.route.occupy(&mut solver.grid, false);
            let old = e.cost;
            for &order in orders {
                let Some((cost, route)) = candidate(solver, e.net, rules, Mode::Legal, order)
                else {
                    continue;
                };
                if cost < e.cost && state.accepts(old, cost) {
                    e.net.route = route;
                    e.cost = cost;
                    e.topology = match order {
                        Order::Tree => RouteTopology::Tree,
                        Order::Forward | Order::Reverse => RouteTopology::PinAnchored,
                    };
                }
            }
            state.spend(e.cost.mm - old.mm);
            changed |= e.cost != old;
            any_changed |= e.cost != old;
            e.net.route.occupy(&mut solver.grid, true);
        }
        if !changed {
            break;
        }
    }
    for i in 0..entries.len() {
        if search_exhausted(solver) {
            return any_changed;
        }
        if !entries[i].movable || entries[i].cost.vias <= entries[i].min_vias {
            continue;
        }
        let first = if state.allow_tree && entries[i].net.tasks.len() > 1 {
            Order::Tree
        } else {
            Order::Forward
        };
        entries[i].net.route.occupy(&mut solver.grid, false);
        if let Some(delta) = [first, Order::Reverse]
            .into_iter()
            .find_map(|order| exchange(solver, rules, entries, i, order, state))
        {
            state.spend(delta);
            any_changed = true;
        } else {
            entries[i].net.route.occupy(&mut solver.grid, true);
        }
    }
    any_changed
}

#[derive(Clone, Copy)]
struct PullbackScore {
    smd_near: usize,
    cost: Cost,
    plane_weight: f64,
}

impl PullbackScore {
    fn of(grid: &Grid, id: u32, paths: &[Path]) -> Self {
        let g = grid.for_net(id);
        let mut edges = Edges::new(paths);
        let mut tracks = Vec::new();
        let mut vias = Vec::new();
        for path in paths {
            path.emit(id, g, &mut tracks, &mut vias, &mut edges);
        }
        let plane_weight = tracks
            .iter()
            .map(|t| {
                let w = g
                    .layers
                    .iter()
                    .position(|l| l == &t.layer)
                    .map_or(0, |l| g.plane_cost[l]);
                (t.x1 - t.x0).hypot(t.y1 - t.y0) * w as f64
            })
            .sum();
        let mut drills = HashSet::new();
        for p in paths {
            for &d in &p.drills {
                let xy = d - g.holes;
                if g.smd_via_near[xy] {
                    drills.insert(xy);
                }
            }
        }
        Self {
            smd_near: drills.len(),
            cost: Cost {
                vias: vias.len(),
                mm: length(&tracks),
            },
            plane_weight,
        }
    }

    fn improves(self, old: Self, state: &State) -> bool {
        self.smd_near < old.smd_near
            && self.cost.vias <= old.cost.vias
            && self.plane_weight <= old.plane_weight + 0.1
            && state.allows_pullback(self.cost.mm - old.cost.mm, old.smd_near - self.smd_near)
    }
}

// Pull vias off non-heatsink SMD pad edges where nearby free space allows a
// solder-mask dam, without adding vias, inner-plane copper, or large detours.
fn pull_back_smd_vias(
    solver: &mut Solver,
    entries: &mut [Entry],
    watched: &HashSet<u32>,
    state: &mut State,
) -> bool {
    let mut rules = solver.rules.clone();
    rules.search.smd_via_penalty = 500;
    rules.expansions = 100_000;
    let mut any_changed = false;
    for e in entries.iter_mut() {
        if search_exhausted(solver) {
            break;
        }
        let n = &mut *e.net;
        if watched.contains(&n.id)
            || n.tasks.is_empty()
            || n.route.paths.len() != n.routable.len()
        {
            continue;
        }
        let initial = PullbackScore::of(&solver.grid, n.id, &n.route.paths);
        if initial.smd_near == 0 {
            continue;
        }
        if e.topology == RouteTopology::Tree {
            if n.tasks.len() != n.routable.len() {
                continue;
            }
            n.route.occupy(&mut solver.grid, false);
            let orders = if n.tasks.len() > 1 {
                &[Order::Tree, Order::Forward][..]
            } else {
                &[Order::Forward][..]
            };
            let mut best: Option<(PullbackScore, NetRoute)> = None;
            for &order in orders {
                let Some((_, route)) = candidate(solver, n, &rules, Mode::Legal, order) else {
                    continue;
                };
                let score = PullbackScore::of(&solver.grid, n.id, &route.paths);
                if score.improves(initial, state)
                    && best.as_ref().is_none_or(|(b, _)| {
                        (score.smd_near, score.cost) < (b.smd_near, b.cost)
                    })
                {
                    best = Some((score, route));
                }
            }
            if let Some((score, route)) = best {
                state.spend(score.cost.mm - initial.cost.mm);
                n.route = route;
                any_changed = true;
            }
            n.route.occupy(&mut solver.grid, true);
            continue;
        }
        let target_tasks: Vec<usize> = {
            let g = solver.grid.for_net(n.id);
            n.route
                .paths
                .iter()
                .filter(|p| {
                    n.tasks[p.task].crossover.is_none()
                        && p.drills.iter().any(|&d| g.smd_via_near[d - g.holes])
                })
                .map(|p| p.task)
                .collect()
        };
        for ti in target_tasks {
            if search_exhausted(solver) {
                break;
            }
            let still_near = {
                let g = solver.grid.for_net(n.id);
                n.route.paths.iter().any(|p| {
                    p.task == ti && p.drills.iter().any(|&d| g.smd_via_near[d - g.holes])
                })
            };
            if !still_near {
                continue;
            }
            let (replace, kept) = {
                let g = solver.grid.for_net(n.id);
                n.route.partition(g, |p| p.task == ti)
            };
            if replace.is_empty() || replace.iter().any(|&t| n.tasks[t].crossover.is_some()) {
                continue;
            }
            let old = PullbackScore::of(&solver.grid, n.id, &n.route.paths);
            n.route.occupy(&mut solver.grid, false);
            if let Some(route) =
                solver.replace_branches(n, &replace, &kept, Mode::Legal, false, &rules)
            {
                let g = solver.grid.for_net(n.id);
                let legal = !route
                    .paths
                    .iter()
                    .any(|p| g.path_clips(&p.nodes) || p.used().any(|id| g.is_reserved(id)));
                if legal {
                    let score = PullbackScore::of(&solver.grid, n.id, &route.paths);
                    if score.improves(old, state) {
                        state.spend(score.cost.mm - old.cost.mm);
                        n.route = route;
                        any_changed = true;
                    }
                }
            }
            n.route.occupy(&mut solver.grid, true);
        }
    }
    any_changed
}

pub(in crate::ocean::negotiated) fn optimize(
    solver: &mut Solver,
    nets: &mut [Net],
    watched: &HashSet<u32>,
    scope: Scope,
    topology: Topology,
    policy: Policy,
) -> bool {
    let (via_mm, search_budget) = match policy {
        Policy::WholeBoard { .. } => (10., 100_000_000),
        Policy::PerVia { via_mm, .. } => (via_mm, 30_000_000),
    };
    let mut rules = solver.rules.clone();
    rules.via_cost = ViaCost::Length(via_mm);
    rules.expansions = 100_000;
    let saved_remaining = solver.search.remaining;
    solver.search.remaining = search_budget;
    // Negotiation history describes old congestion. Keep reserved pour necks,
    // and temporarily wall off immovable nets so Rescue exchanges cannot cross them.
    solver.grid.clear_unreserved_history();
    let mut saved_owners: Vec<(usize, usize, u32)> = Vec::new();
    let mut entries: Vec<_> = nets
        .iter_mut()
        .map(|n| {
            let movable = eligible(solver.board, n, watched, scope);
            if !movable {
                for (bank, (cells, halo)) in
                    solver.grid.banks_mut().zip(&n.route.halos).enumerate()
                {
                    for &id in halo {
                        let cell = &mut cells[id as usize];
                        if cell.owner != grid::WALL {
                            saved_owners.push((bank, id as usize, cell.owner));
                            cell.owner = grid::WALL;
                        }
                    }
                }
            }
            let min_vias = usize::from(unavoidable_via(n, solver.search.has_any_reuse(n.id)));
            Entry {
                movable,
                cost: Cost::of(&solver.grid, n.id, &n.route.paths),
                min_vias,
                net: n,
                topology: RouteTopology::PinAnchored,
            }
        })
        .collect();
    let total = entries.iter().map(|e| e.cost.mm).sum::<f64>();
    let mut state = State::new(policy, topology, total);
    let mut changed = run_passes(solver, &rules, &mut entries, &mut state);
    let mut banks: Vec<_> = solver.grid.banks_mut().collect();
    for (bank, id, owner) in saved_owners {
        banks[bank][id].owner = owner;
    }
    solver.search.remaining = solver.search.remaining.max(15_000_000);
    changed |= pull_back_smd_vias(solver, &mut entries, watched, &mut state);
    solver.search.remaining = saved_remaining;
    changed
}
