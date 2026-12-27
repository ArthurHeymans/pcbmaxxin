//! Repair an explicit signal gap on the currently selected board. Keep every
//! target via, locked record, and record touching the boundary. The result is
//! still a preview: only session verification can authorize publication.
use super::super::{
    Circuit, CopperRef, Edges, Grid, Job, Mode, Phase, Pin, Pin2Pin, Point, ProbeCosts,
    ProbePolicy, Search,
};
use super::{
    Board, Goal, Knobs, Net, Path, Result, Rules, Solver, Value, json, resolve, selected_requests,
};
mod explore;
mod zones;
pub use explore::Explore;

use pcbmaxxin_core::{CopperSelection, Rect, TrackSegment};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    num::NonZeroU32,
    time::{Duration, Instant},
};

#[derive(Debug, thiserror::Error, serde::Serialize)]
#[error("no regional repair for {net}: {reason}")]
pub struct RepairFailure {
    net: String,
    reason: &'static str,
    attempts: Vec<Value>,
}

pub(super) fn check_plan(plan: Option<&super::Plan>, board: &Board) -> Result<()> {
    for task in plan.into_iter().flat_map(|plan| &plan.tasks) {
        task.geometry(board)?;
    }
    Ok(())
}

pub(super) struct Candidate {
    pub export: tempfile::NamedTempFile,
    pub board: Board,
    pub report: Value,
    pub patch: Patch,
    missing: usize,
}

// Keep the displaced records, not another copy of the input board. Undo
// can discard the earlier preview without invalidating this repair.
pub(super) struct Patch {
    region: Rect,
    rules: Rules,
    goals: Vec<Pin2Pin>,
    retained_tracks: usize,
    retained_vias: usize,
    old_tracks: Vec<TrackSegment>,
    old_vias: Vec<super::super::Via>,
}

enum Trial {
    Connected(Vec<TrackSegment>, Vec<super::super::Via>),
    Blocked(Vec<Value>),
}

#[derive(Clone, Copy, PartialEq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Strategy {
    Fixed,
    Blockers,
    Window,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Repair {
    net: String,
    region_mm: [f64; 4],
    #[serde(default)]
    movable_nets: Vec<String>,
    preserve_outside: bool,
    budget_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    via_cost: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    strategy: Option<Strategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) revision: Option<u64>,
}

fn inside(r: Rect, (x, y): Point, radius: f64) -> bool {
    x - radius >= r.x0 && x + radius <= r.x1 && y - radius >= r.y0 && y + radius <= r.y1
}
fn contained(r: Rect, s: &TrackSegment) -> bool {
    inside(r, (s.x0, s.y0), s.width / 2.) && inside(r, (s.x1, s.y1), s.width / 2.)
}

type PinKey = (u32, [i64; 2], u32);

fn pin_key(net: u32, p: Point, mask: u32) -> PinKey {
    (
        net,
        [(p.0 * 1e6).round() as i64, (p.1 * 1e6).round() as i64],
        mask,
    )
}

fn pin(grid: &Grid, pads: &HashMap<PinKey, Pin>, net: u32, center: Point, mask: u32) -> Pin {
    if let Some(&pad) = pads.get(&pin_key(net, center, mask)) {
        return pad;
    }
    Pin {
        center,
        cell: grid.at(center),
        mask,
        terminal_mask: mask,
    }
}

fn job(grid: &Grid, pads: &HashMap<PinKey, Pin>, edge: &Pin2Pin) -> Job {
    Job {
        net: edge.net_id,
        start: pin(grid, pads, edge.net_id, edge.src_xy, edge.src_layers),
        goal: Goal::Pin(pin(grid, pads, edge.net_id, edge.dst_xy, edge.dst_layers)),
        crossover: None,
    }
}

// Immutable inputs shared by trials. Only the search price, movable set
// and selected strategy vary between requests on this site.
struct Site<'a> {
    board: &'a Board,
    grid: Grid,
    scope: super::super::RoutingScope,
    region: Rect,
    target: u32,
    deadline: Instant,
    rounds: usize,
}

struct Window<'a> {
    original: &'a Board,
    base: &'a Grid,
    scope: super::super::RoutingScope,
    region: Rect,
    target: u32,
    movable: HashSet<u32>,
    goals: Vec<Pin2Pin>,
    pads: HashMap<PinKey, Pin>,
    deadline: Instant,
    rounds: usize,
}

impl Repair {
    pub(super) fn deadline(&self, start: Instant) -> Result<Instant> {
        if !self.preserve_outside {
            return Err("repair requires preserve_outside: true".into());
        }
        if !(1..=60000).contains(&self.budget_ms) {
            return Err("budget_ms must be 1..60000".into());
        }
        Ok(start + Duration::from_millis(self.budget_ms))
    }

    pub(super) fn run(
        &self,
        board: &Board,
        input: &Path,
        rounds: usize,
        deadline: Instant,
        plan: Option<&super::Plan>,
    ) -> Result<Candidate> {
        self.prepare(board, input, rounds, deadline, plan)?
            .window(self)?
            .solve(self.strategy)
    }

    fn prepare<'a>(
        &self,
        board: &'a Board,
        input: &Path,
        rounds: usize,
        deadline: Instant,
        plan: Option<&super::Plan>,
    ) -> Result<Site<'a>> {
        if let Some(plan) = plan {
            let preserved = plan.remaining.preserved();
            for name in std::iter::once(&self.net).chain(&self.movable_nets) {
                if preserved.contains(name) {
                    return Err(format!("net {name} is preserved by route_except").into());
                }
            }
        }
        let [x0, y0, x1, y1] = self.region_mm;
        if x0 >= x1 || y0 >= y1 {
            return Err("region_mm needs [left, top, right, bottom] with positive area".into());
        }
        let region = Rect { x0, y0, x1, y1 };
        let target = resolve(board, &self.net)?;
        // The explicit circuit treats each drill as a through connection.
        if !crate::ocean::planes::through_vias(board) {
            return Err("repair requires through vias".into());
        }
        if Instant::now() >= deadline {
            return Err("repair budget exhausted".into());
        }
        let mut knobs = Knobs::default();
        knobs.infer_from_board(board, input);
        let rules = Rules::for_routed(board, &knobs, input)?;
        let mut active = HashSet::from([target]);
        for name in &self.movable_nets {
            if let Ok(id) = resolve(board, name) {
                active.insert(id);
            }
        }
        for s in &board.segments {
            if s.net_id != 0
                && s.x0.max(s.x1) >= region.x0
                && s.x0.min(s.x1) <= region.x1
                && s.y0.max(s.y1) >= region.y0
                && s.y0.min(s.y1) <= region.y1
            {
                active.insert(s.net_id);
            }
        }
        for v in &board.vias {
            let r = v.size * 0.5;
            if v.net_id != 0
                && v.x + r >= region.x0
                && v.x - r <= region.x1
                && v.y + r >= region.y0
                && v.y - r <= region.y1
            {
                active.insert(v.net_id);
            }
        }
        let scope = super::super::RoutingScope::for_region(board, &rules, region, active)
            .ok_or("unsupported layer stack or grid too large")?;
        let grid = Grid::routing_in(board, &scope, Some(deadline)).ok_or_else(|| {
            if Instant::now() >= deadline {
                "repair budget exhausted"
            } else {
                "unsupported layer stack or grid too large"
            }
        })?;
        Ok(Site {
            board,
            grid,
            scope,
            region,
            target,
            deadline,
            rounds,
        })
    }
}

impl Site<'_> {
    fn window(&self, request: &Repair) -> Result<Window<'_>> {
        let board = self.board;
        let target = self.target;
        let mut movable = HashSet::new();
        for name in &request.movable_nets {
            let id = resolve(board, name)?;
            if id == target || !movable.insert(id) {
                return Err("name each movable neighbor once and omit the target".into());
            }
        }
        if movable.len() > 32 {
            return Err("at most 32 movable neighbors".into());
        }
        let scope = if let Some(cost) = request.via_cost {
            if !(1..=10000).contains(&cost) {
                return Err("via_cost must be 1..10000".into());
            }
            self.scope.with_via_cost(super::super::ViaCost::Length(
                f64::from(cost) * self.scope.rules().pitch / 10.,
            ))
        } else {
            self.scope.clone()
        };
        super::check_class_widths(
            board,
            &self.grid,
            scope.rules(),
            std::iter::once(target).chain(movable.iter().copied()),
        )?;
        let requests = selected_requests(&self.grid, board, scope.rules(), |n| {
            n == target || movable.contains(&n)
        });
        if requests.len() != movable.len() + 1 {
            return Err("repair requires signal nets with terminal pairs".into());
        }
        let mut goals = Vec::new();
        let mut pads = HashMap::new();
        for n in requests {
            for task in n.tasks {
                let Goal::Pin(other) = task.goal else {
                    return Err("plane nets cannot be repaired as signals".into());
                };
                pads.insert(
                    pin_key(n.id, task.start.center, task.start.terminal_mask),
                    task.start,
                );
                pads.insert(pin_key(n.id, other.center, other.terminal_mask), other);
                if n.id != target {
                    continue;
                }
                goals.push(Pin2Pin {
                    net_id: n.id,
                    src_xy: task.start.center,
                    src_layers: task.start.terminal_mask,
                    dst_xy: other.center,
                    dst_layers: other.terminal_mask,
                    hpwl: 0.,
                });
            }
        }
        Ok(Window {
            original: board,
            base: &self.grid,
            scope,
            region: self.region,
            target,
            movable,
            goals,
            pads,
            deadline: self.deadline,
            rounds: self.rounds,
        })
    }
}

impl Window<'_> {
    fn time(&self) -> Result<()> {
        if Instant::now() >= self.deadline {
            return Err("repair budget exhausted".into());
        }
        Ok(())
    }

    fn solver<'a>(&'a self, board: &'a Board) -> Result<Solver<'a>> {
        self.time()?;
        let mut grid = self.base.clone();
        if !grid.freeze_region(board, self.scope.rules(), self.region, self.deadline) {
            return Err("repair budget exhausted".into());
        }
        let mut search = Search::new(&grid);
        search.deadline = Some(self.deadline);
        let mut by_net = BTreeMap::<u32, Vec<usize>>::new();
        for v in &board.vias {
            if v.net_id != self.target && !self.movable.contains(&v.net_id) {
                continue;
            }
            let cell = grid.at((v.x, v.y));
            let (gx, gy) = grid.xy(cell);
            if (gx - v.x).hypot(gy - v.y) + 1e-4 < v.size * 0.5 {
                by_net.entry(v.net_id).or_default().push(cell);
            }
        }
        for (net, centers) in by_net {
            search.fixed_centers_mut().set(net, centers);
        }
        Ok(Solver::from_parts(grid, search, board, &self.scope))
    }

    fn available(&self, p: Point) -> bool {
        let cell = self.base.at(p);
        let margin = self.scope.rules().width / 2.;
        inside(self.region, p, margin)
            && !self.base.solid[cell]
            && inside(self.region, self.base.xy(cell), margin)
    }

    fn eligible(&self, include: impl Fn(u32) -> bool) -> Result<CopperSelection> {
        let board = self.original;
        let rules = self.scope.rules();
        let layers = &self.base.layers;
        let locked = board.locked_segments();
        let locked_vias = board.locked_vias();
        let mut cut = CopperSelection::default();
        for (i, s) in board.segments.iter().enumerate() {
            if include(s.net_id)
                && !locked.contains(&i)
                && contained(self.region, s)
                && (s.width - rules.width).abs() < 1e-6
                && layers.contains(&s.layer)
            {
                cut.segments.insert(i);
            }
        }
        for (i, v) in board.vias.iter().enumerate() {
            self.time()?;
            if include(v.net_id)
                && !locked_vias.contains(&i)
                && inside(self.region, (v.x, v.y), v.size / 2.)
                && (v.size - rules.diameter).abs() < 1e-6
                && (v.drill - rules.drill).abs() < 1e-6
                && !board.segments.iter().any(|s| {
                    s.net_id == v.net_id
                        && !layers.contains(&s.layer)
                        && crate::ocean::pt_seg_dist((v.x, v.y), (s.x0, s.y0), (s.x1, s.y1))
                            <= (v.size + s.width) * 0.5 + 1e-6
                })
            {
                cut.vias.insert(i);
            }
        }
        Ok(cut)
    }

    fn solve(&self, only: Option<Strategy>) -> Result<Candidate> {
        self.time()?;
        // Only actual copper is evidence of contact. The solver separately
        // represents arcs as inflated chords when it freezes the obstacles.
        let fixed = self.original;
        let layers: Vec<_> = Grid::routing_layers(fixed)
            .map(|i| fixed.copper_layers[i].name.clone())
            .collect();
        let circuit = Circuit::for_preview(fixed, &layers, &self.goals, self.scope.rules());
        let before = circuit.measure(&fixed.segments, &fixed.vias);
        let available = |p| self.available(p);
        let gaps = before.region_links(available, self.deadline);
        self.time()?;
        let gaps = gaps.ok_or("too many target components; narrow the region")?;
        if gaps.is_empty() {
            return Err("no explicit target gap with both contacts in region".into());
        }
        self.time()?;
        // First try a bridge without ripping anything up. Only spend the
        // remaining budget on displacement if that attempt could not fit.
        let mut attempts = Vec::new();
        let empty = CopperSelection::default();
        let eligible = self.eligible(|id| self.movable.contains(&id))?;
        let mut focused = CopperSelection::default();
        for strategy in [Strategy::Fixed, Strategy::Blockers, Strategy::Window] {
            if only.is_some_and(|s| s != strategy) {
                continue;
            }
            if Instant::now() >= self.deadline {
                break;
            }
            let cut = match strategy {
                Strategy::Fixed => &empty,
                _ if eligible.is_empty() => break,
                Strategy::Blockers => {
                    focused = self.blockers(&eligible, &gaps)?;
                    if focused.is_empty() {
                        continue;
                    }
                    &focused
                }
                _ if focused == eligible => continue,
                _ => &eligible,
            };
            let mut board = self.original.clone();
            board.strip_copper(cut)?;
            let remaining = fixed.segments.len() - cut.segments.len();
            if board.segments[remaining..]
                .iter()
                .any(|s| s.net_id == self.target || self.movable.contains(&s.net_id))
            {
                return Err("repair does not support arcs on participating nets".into());
            }
            let mut jobs = gaps.clone();
            let mut retained = None;
            if !cut.is_empty() {
                let partial = circuit.measure(&board.segments[..remaining], &board.vias);
                let Some(links) =
                    partial.reconnect(&before, &self.movable, available, self.deadline)
                else {
                    attempts.push(json!({"strategy":strategy,"cut_segments":cut.segments.len(),"cut_vias":cut.vias.len(),"status":"unsupported_cut"}));
                    continue;
                };
                retained = Some(partial);
                jobs.extend(links);
            }
            if jobs.len() > 96 {
                attempts.push(json!({"strategy":strategy,"cut_segments":cut.segments.len(),"cut_vias":cut.vias.len(),"status":"too_many_branches"}));
                continue;
            }
            let (tracks, vias) = match self.negotiate(&board, &jobs)? {
                Trial::Connected(tracks, vias) => (tracks, vias),
                Trial::Blocked(blocked) => {
                    attempts.push(json!({"strategy":strategy,"cut_segments":cut.segments.len(),"cut_vias":cut.vias.len(),"branches":jobs.len(),"status":"blocked","blocked":blocked}));
                    continue;
                }
            };
            if Instant::now() >= self.deadline {
                break;
            }
            let counts = (tracks.len(), vias.len());
            board.append_routes(tracks, vias);
            let export = tempfile::Builder::new().suffix(".kicad_pcb").tempfile()?;
            board.save(export.path())?;
            let board = Board::load(export.path())?;
            // The writer appends new records after the retained CST. Check
            // their final coordinates, including nanometre rounding.
            let keep = fixed.segments.len() - cut.segments.len();
            let keep_vias = fixed.vias.len() - cut.vias.len();
            if board.net_name_by_id != fixed.net_name_by_id
                || board.segments.len() != keep + counts.0
                || board.vias.len() != keep_vias + counts.1
                || !board.segments[keep..]
                    .iter()
                    .all(|s| contained(self.region, s))
                || !board.vias[keep_vias..]
                    .iter()
                    .all(|v| inside(self.region, (v.x, v.y), v.size / 2.))
            {
                return Err("generated copper exceeds region or cannot be mapped".into());
            }
            let after = circuit.measure(&board.segments, &board.vias);
            if after.target_gaps() >= before.target_gaps()
                || !after.preserves(&before)
                || !after.preserves_retained(&before, retained.as_ref().unwrap_or(&before))
                || !after.no_new_conflicts(&before)
            {
                attempts.push(json!({"strategy":strategy,"cut_segments":cut.segments.len(),"cut_vias":cut.vias.len(),"branches":jobs.len(),"status":"geometry_rejected"}));
                continue;
            }
            attempts
                .push(json!({"strategy":strategy,"cut_segments":cut.segments.len(),"cut_vias":cut.vias.len(),"branches":jobs.len(),"status":"connected"}));
            return Ok(Candidate {
                board,
                export,
                missing: after.target_gaps(),
                patch: Patch {
                    region: self.region,
                    rules: self.scope.rules().clone(),
                    goals: self.goals.clone(),
                    retained_tracks: keep,
                    retained_vias: keep_vias,
                    old_tracks: fixed
                        .segments
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| cut.segments.contains(i))
                        .map(|(_, s)| s.clone())
                        .collect(),
                    old_vias: fixed
                        .vias
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| cut.vias.contains(i))
                        .map(|(_, v)| v.clone())
                        .collect(),
                },
                report: json!({"verified":false,"net":self.original.net_name_by_id[&self.target],"preserve_outside":true,
                "attempts":attempts,"missing_before":before.target_gaps(),"missing_after":after.target_gaps()}),
            });
        }
        let reason = if Instant::now() >= self.deadline {
            "budget exhausted"
        } else {
            "no legal candidate"
        };
        Err(RepairFailure {
            net: self.original.net_name_by_id[&self.target].clone(),
            reason,
            attempts,
        }
        .into())
    }

    // Both discovery and focused repair price the same crossing resources.
    // Only the latter freezes every unselected neighbor as a hard obstacle.
    fn guide(
        &self,
        grid: &Grid,
        search: &mut Search,
        board: &Board,
        gaps: &[Pin2Pin],
        probe: &ProbeCosts,
    ) -> Result<HashSet<super::super::Resource>> {
        let mode = Mode::Probe {
            costs: probe,
            policy: ProbePolicy::CrossAt(NonZeroU32::new(10).unwrap()),
        };
        let mut used = HashSet::new();
        for edge in gaps {
            self.time()?;
            let task = job(grid, &self.pads, edge);
            if let Some(path) = search.route(grid, board, self.scope.rules(), &task, mode, false) {
                used.extend(path.resources(grid).filter(|&r| probe.contains(r)));
            }
        }
        self.time()?;
        Ok(used)
    }

    // Price eligible neighbors in a soft probe overlay rather than as fixed
    // obstacles for a guide only. The actual solve starts from a fresh grid.
    fn blockers(&self, eligible: &CopperSelection, gaps: &[Pin2Pin]) -> Result<CopperSelection> {
        let mut board = self.original.clone();
        board.strip_copper(eligible)?;
        let mut solver = self.solver(&board)?;
        let grid = solver.grid.for_net(self.target);
        let mut probe = ProbeCosts::new(grid);
        let seg_indices: Vec<_> = eligible.segments.iter().copied().collect();
        let via_indices: Vec<_> = eligible.vias.iter().copied().collect();
        let segs: Vec<_> = seg_indices
            .iter()
            .map(|&i| self.original.segments[i].clone())
            .collect();
        let vias: Vec<_> = via_indices
            .iter()
            .map(|&i| self.original.vias[i].clone())
            .collect();
        const CHUNK: usize = 64;
        for chunk in segs.chunks(CHUNK) {
            self.time()?;
            grid.visit_copper(self.scope.rules(), chunk, &[], |res, _| probe.mark(res));
        }
        for chunk in vias.chunks(CHUNK) {
            self.time()?;
            grid.visit_copper(self.scope.rules(), &[], chunk, |res, _| probe.mark(res));
        }
        let used = self.guide(grid, &mut solver.search, &board, gaps, &probe)?;
        let mut segments = HashSet::new();
        let mut vias_hit = HashSet::new();
        if !used.is_empty() {
            for (offset, chunk) in segs.chunks(CHUNK).enumerate() {
                self.time()?;
                let base = offset * CHUNK;
                grid.visit_copper(self.scope.rules(), chunk, &[], |res, copper| {
                    if used.contains(&res)
                        && let CopperRef::Segment(local) = copper
                    {
                        segments.insert(seg_indices[base + local]);
                    }
                });
            }
            for (offset, chunk) in vias.chunks(CHUNK).enumerate() {
                self.time()?;
                let base = offset * CHUNK;
                grid.visit_copper(self.scope.rules(), &[], chunk, |res, copper| {
                    if used.contains(&res)
                        && let CopperRef::Via(local) = copper
                    {
                        vias_hit.insert(via_indices[base + local]);
                    }
                });
            }
        }
        // Cutting a via without its incident segments leaves same-XY cross-layer
        // stubs whose retained copper blocks the drill site. Expand to incident
        // eligible segments so the transition can relocate cleanly.
        for &vidx in &vias_hit {
            let v = &self.original.vias[vidx];
            for &sidx in &eligible.segments {
                let s = &self.original.segments[sidx];
                if s.net_id == v.net_id
                    && crate::ocean::pt_seg_dist((v.x, v.y), (s.x0, s.y0), (s.x1, s.y1))
                        <= (v.size + s.width) * 0.5 + 1e-4
                {
                    segments.insert(sidx);
                }
            }
        }
        Ok(CopperSelection {
            segments,
            vias: vias_hit,
        })
    }

    fn negotiate(&self, board: &Board, jobs: &[Pin2Pin]) -> Result<Trial> {
        let mut solver = self.solver(board)?;
        let mut by_net = BTreeMap::<_, Vec<_>>::new();
        for edge in jobs {
            by_net.entry(edge.net_id).or_default().push(job(
                solver.grid.for_net(edge.net_id),
                &self.pads,
                edge,
            ));
        }
        let mut nets: Vec<_> = by_net
            .into_iter()
            .map(|(id, tasks)| Net {
                id,
                routable: (0..tasks.len()).collect(),
                tasks,
                leads: Vec::new(),
                route: Default::default(),
                contested: 0,
            })
            .collect();
        self.time()?;
        let saved = solver.compete(&mut nets, self.rounds, Phase::Initial);
        solver.legalize_best(&mut nets, &saved);
        let mut blocked = Vec::new();
        for n in &nets {
            let missing = n.tasks.len() - n.route.paths.len();
            let conflicts = n.conflicts(&solver.grid).count();
            if missing > 0 || conflicts > 0 {
                blocked.push(json!({"net":board.net_name_by_id[&n.id],"missing_branches":missing,"conflicts":conflicts}));
            }
        }
        if !blocked.is_empty() {
            return Ok(Trial::Blocked(blocked));
        }
        let (mut tracks, mut vias) = (vec![], vec![]);
        for n in nets {
            let mut edges = Edges::new(&n.route.paths);
            for path in n.route.paths {
                path.emit(
                    n.id,
                    &solver.grid,
                    &mut tracks,
                    &mut vias,
                    &mut edges,
                );
            }
        }
        Ok(Trial::Connected(tracks, vias))
    }
}
