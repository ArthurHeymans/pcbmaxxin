use super::grid::{Cell, Resource, Step};
use super::{Goal, Grid, Job, Net, NetRoute, Path, Pin, Rules, SearchOrder};
use pcbmaxxin_core::Board;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::num::NonZeroU32;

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

// Reject dominated steps before checking obstacles, clearance and demand.
// Bend and routing penalties are nonnegative, so the bare step is a lower
// bound. Keep DIRS order for equal-cost paths and leave edges to the bounds
// checks in the ordinary expansion loop.
#[inline]
fn promising(cost: &[u32], id: usize, nx: usize, base: u32) -> u8 {
    let rows = &cost[id - nx - 1..=id + nx + 1];
    let mut mask = 0;
    for (i, (dx, dy, step)) in DIRS.into_iter().enumerate() {
        let col = (dx + 1) as usize;
        let row = (dy + 1) as usize;
        mask |= u8::from(rows[row * nx + col] > base.saturating_add(step)) << i;
    }
    mask
}

pub(super) struct ProbeCosts {
    cells: Vec<bool>,
    steps: Vec<[bool; 4]>,
}

impl ProbeCosts {
    pub(super) fn new(grid: &Grid) -> Self {
        Self {
            cells: vec![false; grid.cells.len()],
            steps: vec![[false; 4]; grid.holes],
        }
    }

    pub(super) fn clear(&mut self) {
        self.cells.fill(false);
        self.steps.fill([false; 4]);
    }

    pub(super) fn mark(&mut self, resource: Resource) {
        match resource {
            Resource::Wire(id) | Resource::Drill(id) => self.cells[id] = true,
            Resource::Step(s) => self.steps[s.from][s.direction as usize] = true,
        }
    }

    pub(super) fn contains(&self, resource: Resource) -> bool {
        match resource {
            Resource::Wire(id) | Resource::Drill(id) => self.cells[id],
            Resource::Step(s) => self.steps[s.from][s.direction as usize],
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum ProbePolicy {
    Avoid,
    CrossAt(NonZeroU32),
}

#[derive(Clone, Copy)]
pub(super) enum Mode<'a> {
    Negotiate(u32),
    Guided(&'a super::plan::guide::Corridor),
    // Rescue tries both directions explicitly, even on dense boards.
    Rescue(u32),
    Legal,
    // Same demand and owner checks as Legal plus the project's class rules.
    Restricted(&'a ProbeCosts),
    // Same hard constraints as Legal, plus a cost for leaving the
    // same-layer corridor of a previously routed complementary net.
    Follow {
        field: &'a [u8],
        weight: u8,
    },
    // Diagnostic search against a soft copper overlay (cells and steps).
    Probe {
        costs: &'a ProbeCosts,
        policy: ProbePolicy,
    },
}

impl Mode<'_> {
    fn price(self, id: usize, cell: Cell, net: u32) -> Option<u32> {
        if cell.owner != 0 && cell.owner != net {
            return None;
        }
        match self {
            Self::Legal | Self::Follow { .. } => (cell.demand == 0).then_some(0),
            Self::Restricted(mask) => (cell.demand == 0 && !mask.cells[id]).then_some(0),
            Self::Guided(_) => Some(6 * u32::from(cell.demand.min(4))),
            Self::Negotiate(price) | Self::Rescue(price) => Some(
                price
                    .saturating_mul((cell.demand as u32).min(4))
                    .saturating_add(cell.history as u32),
            ),
            Self::Probe { costs, policy } => {
                if !costs.cells[id] {
                    Some(0)
                } else {
                    match policy {
                        ProbePolicy::Avoid => None,
                        ProbePolicy::CrossAt(price) => {
                            Some((cell.history as u32).saturating_add(price.get()))
                        }
                    }
                }
            }
        }
    }

    fn step_price(self, step: Step) -> Option<u32> {
        match self {
            Self::Restricted(mask) if mask.contains(Resource::Step(step)) => None,
            Self::Probe { costs, policy } if costs.steps[step.from][step.direction as usize] => {
                match policy {
                    ProbePolicy::Avoid => None,
                    ProbePolicy::CrossAt(price) => Some(price.get()),
                }
            }
            _ => Some(0),
        }
    }
}

// Many frontier cells share an integer f-score. Keep the primary heap
// small and preserve the original (f, g, cell) tie order within each bin.
// Weighted A* can move backwards in f, so this is not a monotone queue.
#[derive(Default)]
struct Frontier {
    scores: BinaryHeap<Reverse<u32>>,
    bins: Vec<BinaryHeap<Reverse<u64>>>,
    // Never allocate an array proportional to a high congestion penalty.
    overflow: BinaryHeap<Reverse<(u32, u32, u32)>>,
}

#[inline]
fn pack_frontier_key(g: u32, id: u32) -> u64 {
    (u64::from(g) << 32) | u64::from(id)
}

#[inline]
fn unpack_frontier_key(key: u64) -> (u32, u32) {
    ((key >> 32) as u32, key as u32)
}

impl Frontier {
    fn clear(&mut self) {
        self.overflow.clear();
        for Reverse(score) in self.scores.drain() {
            self.bins[score as usize].clear();
        }
    }

    fn push(&mut self, f: u32, g: u32, id: usize) {
        debug_assert!(u32::try_from(id).is_ok());
        if f >= 32_768 {
            self.overflow.push(Reverse((f, g, id as u32)));
            return;
        }
        if f as usize >= self.bins.len() {
            self.bins.resize_with(f as usize + 512, BinaryHeap::new);
        }
        let bin = &mut self.bins[f as usize];
        if bin.is_empty() {
            self.scores.push(Reverse(f));
        }
        // One unsigned comparison gives the original (g, id) order.
        // Grid::new bounds ids well below u32::MAX.
        bin.push(Reverse(pack_frontier_key(g, id as u32)));
    }

    fn pop(&mut self) -> Option<(u32, u32, usize)> {
        let Some(&Reverse(f)) = self.scores.peek() else {
            let Reverse((f, g, id)) = self.overflow.pop()?;
            return Some((f, g, id as usize));
        };
        let bin = &mut self.bins[f as usize];
        let Reverse(key) = bin.pop().expect("only nonempty bins have a score");
        let (g, id) = unpack_frontier_key(key);
        if bin.is_empty() {
            self.scores.pop();
        }
        Some((f, g, id as usize))
    }
}

#[derive(Default, Clone)]
pub(super) struct FixedCenters(BTreeMap<u32, Vec<usize>>);

impl FixedCenters {
    pub(super) fn set(&mut self, net: u32, mut centers: Vec<usize>) {
        centers.sort_unstable();
        centers.dedup();
        if centers.is_empty() {
            self.0.remove(&net);
        } else {
            self.0.insert(net, centers);
        }
    }

    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    fn contains(&self, net: u32, xy: usize) -> bool {
        self.0
            .get(&net)
            .is_some_and(|centers| centers.binary_search(&xy).is_ok())
    }
}

/// Structured reason a single branch search produced no path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RouteFailure {
    BudgetZero,
    BudgetExhausted,
    NoStartCell,
    Deadline,
    ExpansionCap,
    Unreachable,
    DrillSpacing,
    KeepoutDrop,
}

impl RouteFailure {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::BudgetZero => "budget_zero",
            Self::BudgetExhausted => "budget_exhausted",
            Self::NoStartCell => "no_start",
            Self::Deadline => "deadline",
            Self::ExpansionCap => "expansion_cap",
            Self::Unreachable => "unreachable",
            Self::DrillSpacing => "drill_spacing",
            Self::KeepoutDrop => "keepout_drop",
        }
    }
}

pub(super) struct Search {
    pub(super) deadline: Option<std::time::Instant>,
    // Shared across speculative paths and every blocker they displace.
    pub(super) remaining: usize,
    cost: Vec<u32>,
    parent: Vec<u32>,
    touched: Vec<u32>,
    heap: Frontier,
    // Indexed by XY only, for the current net. Through vias are reusable,
    // but no new hole may touch the drill clearance of a previous branch.
    own_holes: Vec<u16>,
    own_centers: Vec<bool>,
    own_center_count: usize,
    // Fixed barrels are already reserved on the grid. Unlike temporary
    // branch reservations they survive the entire local negotiation.
    fixed_centers: FixedCenters,
    // Existing same-net through-hole pads inside inner planes. Stored
    // separately so per-pass `set_fixed_centers` clears never drop them.
    plane_anchors: FixedCenters,
    // The outline and zone priorities are immutable during negotiation.
    // Remember one net per XY, not one full grid per supply. Drill and
    // clearance prices still come from the current round.
    plane_at: Vec<Option<(u32, bool)>>,
    // Stamps of one net's previous route, one bit per cell. Searches that
    // share a grid leave out their own old copper this way.
    hidden: Vec<u64>,
    // Rival pair tolls on the current net's view, gated by a 1-bit mask so
    // non-toll cells never touch the full u16 table during A*. `toll_touched`
    // tracks charged cells so reset never replays rival halos.
    toll_touched: Vec<usize>,
    toll_mask: Vec<u64>,
    toll: Vec<u16>,
    // Marks cells while collecting a halo. All false between calls.
    pub(super) stamp: Vec<bool>,
}

impl Search {
    pub fn new(grid: &Grid) -> Self {
        Self {
            deadline: None,
            remaining: usize::MAX,
            cost: vec![u32::MAX; grid.holes],
            parent: vec![u32::MAX; grid.holes],
            touched: vec![],
            heap: Frontier::default(),
            own_holes: vec![0; grid.area],
            own_centers: vec![false; grid.area],
            own_center_count: 0,
            fixed_centers: FixedCenters::default(),
            plane_anchors: FixedCenters::default(),
            plane_at: vec![None; grid.area],
            hidden: vec![0; grid.cells.len().div_ceil(64)],
            toll_touched: Vec::new(),
            toll_mask: Vec::new(),
            toll: Vec::new(),
            stamp: vec![false; grid.cells.len()],
        }
    }

    // Preserve constraints, not the previous path's frontier or caches.
    pub(super) fn fork(&self, grid: &Grid) -> Self {
        let mut worker = Self::new(grid);
        worker.deadline = self.deadline;
        worker.remaining = self.remaining;
        worker.fixed_centers.clone_from(&self.fixed_centers);
        worker.plane_anchors.clone_from(&self.plane_anchors);
        worker.own_centers.clone_from(&self.own_centers);
        worker.own_center_count = self.own_center_count;
        worker.own_holes.clone_from(&self.own_holes);
        worker
    }

    pub(super) fn fixed_centers_mut(&mut self) -> &mut FixedCenters {
        &mut self.fixed_centers
    }

    pub(super) fn plane_anchors_mut(&mut self) -> &mut FixedCenters {
        &mut self.plane_anchors
    }

    pub(in crate::ocean::negotiated) fn has_any_reuse(&self, net: u32) -> bool {
        self.own_center_count > 0
            || self.fixed_centers.0.contains_key(&net)
            || self.plane_anchors.0.contains_key(&net)
    }

    fn reuses(&self, net: u32, xy: usize) -> bool {
        self.own_centers[xy]
            || self.fixed_centers.contains(net, xy)
            || self.plane_anchors.contains(net, xy)
    }

    pub(super) fn set_fixed_centers(&mut self, grid: &Grid, net: &super::Net) {
        let centers = net
            .route
            .paths
            .iter()
            .flat_map(|p| &p.drills)
            .map(|&id| id - grid.holes)
            .collect();
        self.fixed_centers.clear();
        self.fixed_centers.set(net.id, centers);
    }

    pub fn reserve(&mut self, grid: &Grid, path: &Path, enable: bool) {
        for &id in &path.drills {
            let slot = &mut self.own_centers[id - grid.holes];
            if *slot != enable {
                *slot = enable;
                if enable {
                    self.own_center_count += 1;
                } else {
                    self.own_center_count -= 1;
                }
            }
            grid.halo(id, |i| {
                if i >= grid.holes {
                    let c = &mut self.own_holes[i - grid.holes];
                    if enable {
                        *c += 1;
                    } else {
                        *c -= 1;
                    }
                }
            });
        }
    }
    pub(super) fn hide(&mut self, halo: &[u32], hide: bool) {
        for &id in halo {
            let bit = 1 << (id % 64);
            let word = &mut self.hidden[id as usize / 64];
            if hide {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }

    /// Run `f` with per-rival halo tolls applied, then clear every touched cell.
    pub(super) fn with_tolls<'a, R>(
        &mut self,
        rivals: impl IntoIterator<Item = (&'a [u32], u16)>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        for (halo, toll) in rivals {
            if halo.is_empty() || toll == 0 {
                continue;
            }
            if self.toll.is_empty() {
                self.toll.resize(self.stamp.len(), 0);
                self.toll_mask.resize(self.hidden.len(), 0);
            }
            for &id in halo {
                let idx = id as usize;
                let slot = &mut self.toll[idx];
                if *slot == 0 {
                    self.toll_touched.push(idx);
                    self.toll_mask[idx / 64] |= 1 << (idx % 64);
                }
                *slot = slot.saturating_add(toll).min(super::grid::MAX_HISTORY);
            }
        }
        let result = f(self);
        for idx in self.toll_touched.drain(..) {
            self.toll_mask[idx / 64] &= !(1 << (idx % 64));
            self.toll[idx] = 0;
        }
        result
    }

    /// The cell without the hidden route, plus any rival pair tolls.
    #[inline]
    pub(super) fn cell(&self, grid: &Grid, id: usize) -> Cell {
        let mut cell = grid.cells[id];
        cell.demand -= (self.hidden[id / 64] >> (id % 64) & 1) as u16;
        if !self.toll_touched.is_empty() && ((self.toll_mask[id / 64] >> (id % 64)) & 1) != 0 {
            // Never let rival tolls outbid fixed pour-neck reservations above MAX_HISTORY.
            let cap = super::grid::MAX_HISTORY.max(cell.history);
            cell.history = cell.history.saturating_add(self.toll[id]).min(cap);
        }
        cell
    }

    // Entering an expensive ring of BGA escapes late in a search can flood
    // the open side of the board first. Start inside the more costly ring.
    // This score orders searches only; legality still comes from Mode::price.
    fn pin_pressure(&self, grid: &Grid, net: u32, pin: Pin) -> u32 {
        if !pin.mask.is_power_of_two() {
            return 0;
        }
        let layer = pin.mask.trailing_zeros() as usize * grid.area;
        let (x, y) = (pin.cell % grid.nx, pin.cell / grid.nx);
        let mut score = 0;
        // Sample one via diameter in each direction on the dense grid.
        for row in y.saturating_sub(5)..=(y + 5).min(grid.ny - 1) {
            for col in x.saturating_sub(5)..=(x + 5).min(grid.nx - 1) {
                let c = self.cell(grid, layer + row * grid.nx + col);
                // Weight a fixed obstruction half as much as an occupied cell
                // at the initial negotiation price. History dominates later.
                score += 3 * u32::from(c.owner != 0 && c.owner != net)
                    + 6 * u32::from(c.demand)
                    + u32::from(c.history);
            }
        }
        score
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_tasks(
        &mut self,
        grid: &Grid,
        board: &Board,
        rules: &Rules,
        net: &Net,
        tasks: &[usize],
        mode: Mode,
        reverse: bool,
    ) -> (Vec<Path>, Vec<(usize, RouteFailure)>) {
        let grid = grid.for_net(net.id);
        let mut paths = Vec::new();
        let mut failures = Vec::new();
        for &index in tasks {
            let mut task = net.tasks[index];
            let mut attempt =
                |job: &Job| self.route_from_checked(grid, board, rules, job, mode, reverse, &[]);
            let result = attempt(&task).or_else(|err| {
                if task.crossover.take().is_some() {
                    attempt(&task)
                } else {
                    Err(err)
                }
            });
            match result {
                Ok(mut path) => {
                    path.task = index;
                    // Within one net only drill separation matters, at the
                    // size of the net's own via.
                    self.reserve(grid, &path, true);
                    paths.push(path);
                }
                Err(err) => failures.push((index, err)),
            }
        }
        for p in &paths {
            self.reserve(grid, p, false);
        }
        (paths, failures)
    }

    pub(super) fn stamp_paths(&mut self, grid: &Grid, net: u32, paths: Vec<Path>) -> NetRoute {
        // Each observer sees the net's own width and via with the larger
        // of the two clearances.
        let source = grid.view_of(net);
        let halos = grid
            .views()
            .map(|observer| self.stamp(observer, source, &paths))
            .collect();
        NetRoute {
            paths,
            halos,
            failures: Vec::new(),
        }
    }

    pub(super) fn stamp(&mut self, grid: &Grid, source: usize, paths: &[Path]) -> Vec<u32> {
        let mut halo = Vec::new();
        for p in paths {
            let mut previous = None;
            for cell in p.used() {
                grid.source_halo(source, cell, previous.replace(cell), |i| {
                    if !self.stamp[i] {
                        self.stamp[i] = true;
                        halo.push(i as u32);
                    }
                });
            }
        }
        for &i in &halo {
            self.stamp[i as usize] = false;
        }
        halo
    }

    #[inline]
    fn step(&mut self, from: usize, to: usize, cost: u32, heuristic: u32) {
        // `u32::MAX` is the unseen sentinel, so saturated intermediate costs
        // are intentionally treated as unreachable and never enter the frontier.
        if cost < self.cost[to] {
            if self.cost[to] == u32::MAX {
                self.touched.push(to as u32);
            }
            self.cost[to] = cost;
            self.parent[to] = from as u32;
            self.heap.push(cost.saturating_add(heuristic), cost, to);
        }
    }
    pub fn route(
        &mut self,
        grid: &Grid,
        board: &Board,
        rules: &Rules,
        job: &Job,
        mode: Mode,
        reverse: bool,
    ) -> Option<Path> {
        self.route_from_checked(grid, board, rules, job, mode, reverse, &[])
            .ok()
    }

    // Additional starts must already belong to the same connected net.
    // The caller reserves its drills and owns the entire tree until export.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_from(
        &mut self,
        grid: &Grid,
        board: &Board,
        rules: &Rules,
        job: &Job,
        mode: Mode,
        reverse: bool,
        connected: &[usize],
    ) -> Option<Path> {
        self.route_from_checked(grid, board, rules, job, mode, reverse, connected)
            .ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_from_checked(
        &mut self,
        grid: &Grid,
        board: &Board,
        rules: &Rules,
        job: &Job,
        mode: Mode,
        reverse: bool,
        connected: &[usize],
    ) -> Result<Path, RouteFailure> {
        let limit = rules.expansions.min(self.remaining);
        if limit == 0 {
            return Err(if self.remaining == 0 {
                RouteFailure::BudgetExhausted
            } else {
                RouteFailure::BudgetZero
            });
        }
        self.heap.clear();
        for i in self.touched.drain(..) {
            self.cost[i as usize] = u32::MAX;
        }
        let reverse = match (rules.order, mode, job.goal) {
            (SearchOrder::EscapeDenseArray, Mode::Negotiate(_), Goal::Pin(other)) => {
                let a = self.pin_pressure(grid, job.net, job.start);
                let b = self.pin_pressure(grid, job.net, other);
                // Preserve both directions when the difference is smaller
                // than five orthogonal steps.
                if a.abs_diff(b) > 50 { b > a } else { reverse }
            }
            _ => reverse,
        };
        let (start, goal) = match job.goal {
            Goal::Pin(other) if reverse => (other, Goal::Pin(job.start)),
            _ => (job.start, job.goal),
        };
        let net = job.net;
        let (nx, area) = (grid.nx, grid.area);
        let target = match goal {
            Goal::Pin(p) => Some((p.cell % nx, p.cell / nx)),
            Goal::Plane => None,
        };
        // Late proposals trade optimality for reach. Keep the legal
        // reroute of a displaced neighbor less directional than the probe.
        let weight = rules.search.weight;
        let via_penalty = rules.search.via_pressure;
        let blocked = |layer: usize| rules.search.blocked_layers & (1 << layer) != 0;
        let via_steps = rules.via_steps();
        let min_via = if self.has_any_reuse(net) {
            0
        } else if matches!(mode, Mode::Follow { .. }) {
            via_steps.saturating_mul(2)
        } else {
            via_steps
        };
        let estimate = |layer: usize, x: usize, y: usize| {
            target.map_or(0, |(tx, ty)| {
                let (dx, dy) = (tx.abs_diff(x) as u32, ty.abs_diff(y) as u32);
                let dist = 10u32
                    .saturating_mul(dx.max(dy))
                    .saturating_add(4u32.saturating_mul(dx.min(dy)))
                    .saturating_mul(weight)
                    / 10;
                let via = match goal {
                    Goal::Pin(p) if p.mask & (1 << layer) == 0 => min_via,
                    _ => 0,
                };
                dist.saturating_add(via)
            })
        };
        let mut seeded = false;
        let (sx, sy) = (start.cell % nx, start.cell / nx);
        for layer in 0..grid.layers.len() {
            let id = start.cell + area * layer;
            if start.mask & (1 << layer) != 0
                && !grid.solid[start.cell]
                && mode.price(id, self.cell(grid, id), net).is_some()
            {
                self.step(u32::MAX as usize, id, 0, estimate(layer, sx, sy));
                seeded = true;
            }
        }
        for &id in connected {
            let xy = id % area;
            if !blocked(id / area) && mode.price(id, self.cell(grid, id), net).is_some() {
                self.step(
                    u32::MAX as usize,
                    id,
                    0,
                    estimate(id / area, xy % nx, xy / nx),
                );
                seeded = true;
            }
        }
        if !seeded {
            return Err(RouteFailure::NoStartCell);
        }
        // A neighbouring escape can occupy the only legal landing cell.
        // Every step, drill and seed must pass the same ownership check.
        if let Goal::Pin(pin) = goal
            && !(0..grid.layers.len()).any(|layer| {
                let id = pin.cell + area * layer;
                pin.mask & (1 << layer) != 0 && mode.price(id, self.cell(grid, id), net).is_some()
            })
        {
            return Err(RouteFailure::Unreachable);
        }
        let mut end = None;
        let mut best: Option<u32> = None;
        let mut expanded = 0;
        let mut timed_out = false;
        while let Some((f, g, id)) = self.heap.pop() {
            if best.is_some_and(|b| f >= b) {
                break;
            }
            if self.cost[id] != g {
                continue;
            }
            if expanded % 1024 == 0
                && self
                    .deadline
                    .is_some_and(|end| std::time::Instant::now() >= end)
            {
                timed_out = true;
                break;
            }
            if expanded == limit {
                break;
            }
            expanded += 1;
            let xy = id % area;
            let layer = id / area;
            let (x, y) = (xy % nx, xy / nx);
            if let Goal::Pin(pin) = goal
                && xy == pin.cell
                && pin.mask & (1 << layer) != 0
            {
                end = Some((id, false));
                break;
            }
            let prev = self.parent[id] as usize;
            let base = id - xy;
            let same_layer = prev.wrapping_sub(base) < area;
            let reuse = self.reuses(net, xy);
            // Arrival through a via already relaxed every reachable layer
            // at this XY directly. A second paid transition cannot improve it.
            let via_price = if job.crossover.is_some_and(|c| !c.vias.contains(&xy))
                || (!same_layer && prev != u32::MAX as usize)
            {
                None
            } else if reuse {
                Some(0)
            } else if self.own_holes[xy] == 0 {
                let smd_extra = if grid.smd_via_near[xy] {
                    rules.search.smd_via_penalty
                } else {
                    0
                };
                mode.price(grid.holes + xy, self.cell(grid, grid.holes + xy), net)
                    .map(|p| p.saturating_mul(via_penalty).saturating_add(smd_extra))
            } else {
                None
            };
            if let Some(price) = via_price {
                match goal {
                    Goal::Plane => {
                        let score = g.saturating_add(price).saturating_add(if reuse {
                            0
                        } else {
                            rules.via_steps()
                        });
                        if best.is_none_or(|b| score < b) {
                            let inside = match self.plane_at[xy] {
                                Some((owner, value)) if owner == net => value,
                                _ => {
                                    let value = rules.in_plane(board, net, grid.xy(xy));
                                    self.plane_at[xy] = Some((net, value));
                                    value
                                }
                            };
                            if inside {
                                end = Some((id, !reuse));
                                best = Some(score);
                            }
                        }
                    }
                    Goal::Pin(_) => {
                        let via_cost = if reuse {
                            1
                        } else if matches!(mode, Mode::Follow { .. }) {
                            via_steps.saturating_mul(2)
                        } else {
                            via_steps
                        };
                        for other in 0..grid.layers.len() {
                            if other == layer || blocked(other) {
                                continue;
                            }
                            let v = other * area + xy;
                            let cost = g.saturating_add(price).saturating_add(via_cost);
                            if cost < self.cost[v]
                                && let Some(extra) = mode.price(v, self.cell(grid, v), net)
                            {
                                self.step(id, v, cost.saturating_add(extra), estimate(other, x, y));
                            }
                        }
                    }
                }
            }
            if blocked(layer) {
                continue;
            }
            let layer_cost = g.saturating_add(grid.plane_cost[layer]);
            let mut candidates = if x > 0 && x + 1 < nx && y > 0 && y + 1 < grid.ny {
                promising(&self.cost, id, nx, layer_cost)
            } else {
                u8::MAX
            };
            while candidates != 0 {
                let (dx, dy, step) = DIRS[candidates.trailing_zeros() as usize];
                candidates &= candidates - 1;
                let (u, v) = ((x as isize + dx) as usize, (y as isize + dy) as usize);
                if u >= nx || v >= grid.ny {
                    continue;
                }
                let pos = v * nx + u;
                if let Some(c) = job.crossover {
                    let (along, across) = if c.vertical { (v, u) } else { (u, v) };
                    let offset = along.abs_diff(c.middle);
                    if (layer == c.layer && offset < c.lane)
                        || offset > c.span
                        || across.abs_diff(c.row) > 2 * c.span
                    {
                        continue;
                    }
                }
                let next = base + pos;
                let bend = if same_layer && prev + next != 2 * id {
                    6
                } else {
                    0
                };
                let cost = layer_cost.saturating_add(step).saturating_add(bend);
                if cost >= self.cost[next] || grid.solid[pos] {
                    continue;
                }
                if !grid.permits_step(id, next, dx, dy, net) {
                    continue;
                }
                let step_penalty = if matches!(mode, Mode::Probe { .. } | Mode::Restricted(_)) {
                    match Step::canonical(id, next, dx, dy) {
                        Some(s) => match mode.step_price(s) {
                            Some(p) => p,
                            None => continue,
                        },
                        None => 0,
                    }
                } else {
                    0
                };
                let Some(price) = mode.price(next, self.cell(grid, next), net) else {
                    continue;
                };
                let separation = match mode {
                    Mode::Guided(corridor) => corridor.cost(u, v, layer),
                    Mode::Follow { field, weight } => {
                        u32::from(field[next]) * u32::from(weight) / 10
                    }
                    _ => 0,
                };
                self.step(
                    id,
                    next,
                    cost.saturating_add(price)
                        .saturating_add(step_penalty)
                        .saturating_add(separation),
                    estimate(layer, u, v),
                );
            }
        }
        self.remaining -= expanded;
        if timed_out {
            return Err(RouteFailure::Deadline);
        }
        let Some((mut id, plane)) = end else {
            return Err(if self.remaining == 0 {
                RouteFailure::BudgetExhausted
            } else if expanded == limit {
                RouteFailure::ExpansionCap
            } else {
                RouteFailure::Unreachable
            });
        };
        let mut path = Path::default();
        if plane {
            path.drills.push(grid.holes + id % area);
        }
        while id != u32::MAX as usize {
            path.nodes.push(id);
            let prev = self.parent[id] as usize;
            if prev != u32::MAX as usize && prev / area != id / area && !self.reuses(net, id % area)
            {
                let xy = id % area;
                let p = grid.xy(xy);
                if path.drills.iter().any(|&v| {
                    let q = grid.xy(v);
                    // A small annulus can make the drill-spacing rule
                    // stricter than separation of same-net copper lands.
                    (p.0 - q.0).hypot(p.1 - q.1) + 1e-7
                        < grid
                            .profile
                            .diameter
                            .max(grid.profile.drill + rules.drill_spacing)
                }) {
                    return Err(RouteFailure::DrillSpacing);
                }
                path.drills.push(grid.holes + xy);
            }
            id = prev;
        }
        path.nodes.reverse();
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_matches_binary_heap_across_overflow_threshold() {
        let mut frontier = Frontier::default();
        let mut oracle = BinaryHeap::<Reverse<(u32, u32, usize)>>::new();
        let inputs = [
            (32_768, 10, 9),
            (32_768, 10, 1),
            (32_767, 10, 2),
            (32_767, 5, 9),
            (32_767, 5, 3),
            (40_000, 0, 0),
            (32_768, 0, 5),
            (u32::MAX, u32::MAX, 11),
        ];
        for (f, g, id) in inputs {
            frontier.push(f, g, id);
            oracle.push(Reverse((f, g, id)));
        }
        // Drain past 32_767 into overflow, then push a lower-score entry back.
        for _ in 0..4 {
            assert_eq!(frontier.pop(), oracle.pop().map(|Reverse(x)| x));
        }
        for (f, g, id) in [(12, 1, 8), (32_767, 1, 1), (32_768, 1, 2), (5, 2, 0)] {
            frontier.push(f, g, id);
            oracle.push(Reverse((f, g, id)));
        }
        while let Some(Reverse(expected)) = oracle.pop() {
            assert_eq!(frontier.pop(), Some(expected));
        }
        assert_eq!(frontier.pop(), None);

        frontier.push(32_767, 1, 1);
        frontier.push(32_768, 1, 2);
        frontier.clear();
        assert_eq!(frontier.pop(), None);
        // Verify reuse after clear() on both binned and overflow entries.
        frontier.push(32_768, 2, 7);
        frontier.push(32_767, 3, 4);
        assert_eq!(frontier.pop(), Some((32_767, 3, 4)));
        assert_eq!(frontier.pop(), Some((32_768, 2, 7)));
        assert_eq!(frontier.pop(), None);
    }

    #[test]
    fn reserve_and_release_restore_overlapping_halos_and_centers() {
        use pcbmaxxin_core::Knobs;
        let file = std::path::Path::new("tests/fixtures/rectangle.kicad_pcb");
        let board = Board::load(file).unwrap();
        let rules = Rules::for_project(&board, &Knobs::default(), file, 0.08, false).unwrap();
        let grid = Grid::routing_in(
            &board,
            &super::super::RoutingScope::full(&board, rules.clone()),
            None,
        )
        .unwrap();
        let mut search = Search::new(&grid);
        let (ox, oy) = grid.xy(0);
        let c0 = grid.at((ox + 1.6, oy + 1.6));
        let c1 = c0 + 1;
        let p0 = Path {
            drills: vec![grid.holes + c0],
            ..Default::default()
        };
        let p1 = Path {
            drills: vec![grid.holes + c1],
            ..Default::default()
        };
        search.reserve(&grid, &p0, true);
        search.reserve(&grid, &p1, true);
        assert!(search.own_centers[c0]);
        assert!(search.own_centers[c1]);
        assert_eq!(search.own_holes[c0], 2);
        assert_eq!(search.own_holes[c1], 2);
        search.reserve(&grid, &p1, false);
        assert!(search.own_centers[c0]);
        assert!(!search.own_centers[c1]);
        assert_eq!(search.own_holes[c0], 1);
        assert_eq!(search.own_holes[c1], 1);
        search.reserve(&grid, &p0, false);
        assert!(search.own_centers.iter().all(|&c| !c));
        assert!(search.own_holes.iter().all(|&h| h == 0));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn frontier_key_roundtrip_and_order() {
        let g1: u32 = kani::any();
        let g2: u32 = kani::any();
        let id1: u32 = kani::any();
        let id2: u32 = kani::any();
        let k1 = pack_frontier_key(g1, id1);
        let k2 = pack_frontier_key(g2, id2);
        assert_eq!(unpack_frontier_key(k1), (g1, id1));
        assert_eq!(unpack_frontier_key(k2), (g2, id2));
        assert_eq!(k1.cmp(&k2), (g1, id1).cmp(&(g2, id2)));
    }

    #[kani::proof]
    fn promising_never_prunes_improving_step_or_panics() {
        const NX: usize = 5;
        let mut cost = [0u32; 13];
        for c in &mut cost {
            *c = kani::any();
        }
        let base: u32 = kani::any();
        let penalty: u32 = kani::any();
        let id = 6; // interior cell for NX = 5: id - nx - 1 == 0, id + nx + 1 == 12
        let mask = promising(&cost, id, NX, base);
        for (i, (dx, dy, step)) in DIRS.into_iter().enumerate() {
            let next = (id as isize + dy * NX as isize + dx) as usize;
            let kept = (mask & (1 << i)) != 0;
            if !kept {
                let candidate = base.saturating_add(step).saturating_add(penalty);
                assert!(candidate >= cost[next]);
            }
        }
    }

    #[kani::proof]
    fn mode_price_enforces_owner_and_hard_exclusions() {
        let owner: u32 = kani::any();
        let demand: u16 = kani::any();
        let history: u16 = kani::any();
        let cell = Cell {
            owner,
            demand,
            history,
        };
        let net: u32 = kani::any();
        let price: u32 = kani::any();
        let blocked_cell: bool = kani::any();
        let blocked_step: bool = kani::any();
        kani::assume(net != 0 && net != super::super::grid::WALL);

        let foreign = owner != 0 && owner != net;
        let mask = ProbeCosts {
            cells: vec![blocked_cell],
            steps: vec![[blocked_step; 4]],
        };
        let step = Step {
            from: 0,
            direction: super::super::grid::Direction::East,
        };
        let cross_price = NonZeroU32::new(price).unwrap_or(NonZeroU32::MIN);
        let avoid = Mode::Probe {
            costs: &mask,
            policy: ProbePolicy::Avoid,
        };
        let cross = Mode::Probe {
            costs: &mask,
            policy: ProbePolicy::CrossAt(cross_price),
        };
        if foreign {
            assert_eq!(Mode::Legal.price(0, cell, net), None);
            assert_eq!(Mode::Negotiate(price).price(0, cell, net), None);
            assert_eq!(Mode::Rescue(price).price(0, cell, net), None);
            assert_eq!(
                Mode::Follow {
                    field: &[],
                    weight: 0
                }
                .price(0, cell, net),
                None
            );
            assert_eq!(avoid.price(0, cell, net), None);
            assert_eq!(cross.price(0, cell, net), None);
        }
        if demand > 0 {
            assert_eq!(Mode::Legal.price(0, cell, net), None);
            assert_eq!(
                Mode::Follow {
                    field: &[],
                    weight: 0
                }
                .price(0, cell, net),
                None
            );
        }
        for mode in [Mode::Negotiate(price), Mode::Rescue(price)] {
            if !foreign {
                let total = mode
                    .price(0, cell, net)
                    .expect("non-foreign cell must be priced");
                assert!(total >= u32::from(history));
                if demand > 0 {
                    assert!(total >= price);
                }
            }
        }
        if blocked_cell || demand > 0 || foreign {
            assert_eq!(Mode::Restricted(&mask).price(0, cell, net), None);
        }
        if blocked_step {
            assert_eq!(Mode::Restricted(&mask).step_price(step), None);
            assert_eq!(avoid.step_price(step), None);
            assert_eq!(cross.step_price(step), Some(cross_price.get()));
        } else {
            assert_eq!(cross.step_price(step), Some(0));
        }
        if blocked_cell {
            assert_eq!(avoid.price(0, cell, net), None);
            if !foreign {
                let total = cross
                    .price(0, cell, net)
                    .expect("CrossAt must price non-foreign cell");
                assert!(total >= u32::from(history));
                assert!(total >= cross_price.get());
            }
        } else if !foreign {
            assert_eq!(cross.price(0, cell, net), Some(0));
        }
    }
}
