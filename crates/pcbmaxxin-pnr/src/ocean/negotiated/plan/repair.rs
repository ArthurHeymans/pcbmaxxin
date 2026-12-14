//! Repair an explicit signal gap on the currently selected board. Keep every
//! original via and every record touching the boundary. The result is still a
//! preview: only session verification can authorize publication.
use super::super::{Circuit, Edges, Grid, Job, Mode, Phase, Pin, Pin2Pin, Point, Search};
use super::{
    Board, Goal, Knobs, Net, Path, Result, Rules, Solver, Value, json, resolve, selected_requests,
};
use pcbmaxxin_core::{Rect, TrackSegment};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet},
    time::{Duration, Instant},
};

#[derive(Debug, thiserror::Error, serde::Serialize)]
#[error("no regional repair for {net}: {reason}")]
pub struct RepairFailure {
    net: String,
    reason: &'static str,
    attempts: Vec<Value>,
}

pub(super) struct Candidate {
    pub export: tempfile::NamedTempFile,
    pub board: Board,
    pub report: Value,
}

enum Trial {
    Connected(Vec<TrackSegment>, Vec<super::super::Via>),
    Blocked(Vec<Value>),
}

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Strategy {
    Fixed,
    Blockers,
    Window,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Repair {
    net: String,
    region_mm: [f64; 4],
    #[serde(default)]
    movable_nets: Vec<String>,
    preserve_outside: bool,
    budget_ms: u64,
}

fn inside(r: Rect, (x, y): Point, radius: f64) -> bool {
    x - radius >= r.x0 && x + radius <= r.x1 && y - radius >= r.y0 && y + radius <= r.y1
}
fn contained(r: Rect, s: &TrackSegment) -> bool {
    inside(r, (s.x0, s.y0), s.width / 2.) && inside(r, (s.x1, s.y1), s.width / 2.)
}

fn pin(grid: &Grid, center: Point, mask: u32) -> Pin {
    Pin {
        center,
        cell: grid.at(center),
        mask,
        terminal_mask: mask,
    }
}

fn job(grid: &Grid, edge: &Pin2Pin) -> Job {
    Job {
        net: edge.net_id,
        start: pin(grid, edge.src_xy, edge.src_layers),
        goal: Goal::Pin(pin(grid, edge.dst_xy, edge.dst_layers)),
        crossover: None,
    }
}

struct Window<'a> {
    original: &'a Board,
    base: Grid,
    rules: Rules,
    region: Rect,
    target: u32,
    movable: HashSet<u32>,
    goals: Vec<Pin2Pin>,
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
    ) -> Result<Candidate> {
        let [x0, y0, x1, y1] = self.region_mm;
        if x0 >= x1 || y0 >= y1 {
            return Err("region_mm needs [left, top, right, bottom] with positive area".into());
        }
        let region = Rect { x0, y0, x1, y1 };
        let target = resolve(board, &self.net)?;
        let mut movable = HashSet::new();
        for name in &self.movable_nets {
            let id = resolve(board, name)?;
            if id == target || !movable.insert(id) {
                return Err("name each movable neighbor once and omit the target".into());
            }
        }
        if movable.len() > 32 {
            return Err("at most 32 movable neighbors".into());
        }
        // The explicit circuit treats each drill as a through connection.
        if board.doc.ast().vias.iter().any(|v| !matches!(v.via_type.as_deref(),None|Some("through")) || !matches!(v.layers.as_slice(),[a,b] if (a=="F.Cu"&&b=="B.Cu") || (a=="B.Cu"&&b=="F.Cu"))) {
            return Err("repair requires through vias".into());
        }
        if Instant::now() >= deadline {
            return Err("repair budget exhausted".into());
        }
        let mut knobs = Knobs::default();
        knobs.infer_from_board(board, input);
        let rules = Rules::for_project(board, &knobs, input, 0.25, false)?;
        let grid = Grid::routing_until(board, &rules, Some(deadline)).ok_or_else(|| {
            if Instant::now() >= deadline {
                "repair budget exhausted"
            } else {
                "unsupported layer stack or grid too large"
            }
        })?;
        let requests = selected_requests(&grid, board, &rules, |n| {
            n == target || movable.contains(&n)
        });
        if requests.len() != movable.len() + 1 {
            return Err("repair requires signal nets with terminal pairs".into());
        }
        let mut goals = Vec::new();
        for n in requests {
            for task in n.tasks {
                let Goal::Pin(other) = task.goal else {
                    return Err("plane nets cannot be repaired as signals".into());
                };
                if n.id != target {
                    continue;
                }
                goals.push(Pin2Pin {
                    net_id: n.id,
                    net_name: String::new(),
                    src_xy: task.start.center,
                    src_layers: task.start.terminal_mask,
                    dst_xy: other.center,
                    dst_layers: other.terminal_mask,
                    hpwl: 0.,
                });
            }
        }
        let window = Window {
            original: board,
            base: grid,
            rules,
            region,
            target,
            movable,
            goals,
            deadline,
            rounds,
        };
        window.solve()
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
        if !grid.freeze_region(board, &self.rules, self.region, self.deadline) {
            return Err("repair budget exhausted".into());
        }
        let mut search = Search::new(&grid);
        search.deadline = Some(self.deadline);
        Ok(Solver {
            stamp: vec![false; grid.cells.len()],
            grid,
            search,
            board,
            rules: &self.rules,
        })
    }

    fn solve(&self) -> Result<Candidate> {
        self.time()?;
        // Only actual copper is evidence of contact. The solver separately
        // represents arcs as inflated chords when it freezes the obstacles.
        let fixed = self.original;
        let layers: Vec<_> = Grid::routing_layers(fixed)
            .map(|i| fixed.copper_layers[i].name.clone())
            .collect();
        let mut circuit = Circuit::new(fixed, &layers, &self.goals, &Default::default(), &[], &[]);
        circuit.set_clearance(self.rules.clearance);
        let before = circuit.measure(&fixed.segments, &fixed.vias);
        let available = |p| inside(self.region, p, self.rules.width / 2.);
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
        let empty = HashSet::new();
        let locked = fixed.locked_segments();
        let eligible: HashSet<_> = self
            .original
            .segments
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                !locked.contains(i)
                    && self.movable.contains(&s.net_id)
                    && contained(self.region, s)
                    && (s.width - self.rules.width).abs() < 1e-6
                    && layers.contains(&s.layer)
            })
            .map(|(i, _)| i)
            .collect();
        let mut focused = HashSet::new();
        for strategy in [Strategy::Fixed, Strategy::Blockers, Strategy::Window] {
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
            board.strip_segments(cut)?;
            let remaining = fixed.segments.len() - cut.len();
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
                    attempts.push(json!({"strategy":strategy,"cut_segments":cut.len(),"status":"unsupported_cut"}));
                    continue;
                };
                retained = Some(partial);
                jobs.extend(links);
            }
            if jobs.len() > 96 {
                attempts.push(json!({"strategy":strategy,"cut_segments":cut.len(),"status":"too_many_branches"}));
                continue;
            }
            let (tracks, vias) = match self.negotiate(&board, &jobs)? {
                Trial::Connected(tracks, vias) => (tracks, vias),
                Trial::Blocked(blocked) => {
                    attempts.push(json!({"strategy":strategy,"cut_segments":cut.len(),"branches":jobs.len(),"status":"blocked","blocked":blocked}));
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
            let keep = fixed.segments.len() - cut.len();
            if board.net_name_by_id != fixed.net_name_by_id
                || board.segments.len() != keep + counts.0
                || board.vias.len() != fixed.vias.len() + counts.1
                || !board.segments[keep..]
                    .iter()
                    .all(|s| contained(self.region, s))
                || !board.vias[fixed.vias.len()..]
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
                attempts.push(json!({"strategy":strategy,"cut_segments":cut.len(),"branches":jobs.len(),"status":"geometry_rejected"}));
                continue;
            }
            attempts
                .push(json!({"strategy":strategy,"cut_segments":cut.len(),"branches":jobs.len(),"status":"connected"}));
            return Ok(Candidate {
                board,
                export,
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

    // Price eligible neighbors as demand rather than fixed obstacles for a
    // guide only. The actual solve below starts from a fresh, hard grid.
    fn blockers(&self, eligible: &HashSet<usize>, gaps: &[Pin2Pin]) -> Result<HashSet<usize>> {
        let mut board = self.original.clone();
        board.strip_segments(eligible)?;
        let mut solver = self.solver(&board)?;
        let mut demand = vec![false; solver.grid.cells.len()];
        let grid = solver.grid.for_net(self.target);
        for &idx in eligible {
            self.time()?;
            grid.copper_cells(
                &self.rules,
                std::slice::from_ref(&self.original.segments[idx]),
                &[],
                |i, _| demand[i] = true,
            );
        }
        for cells in solver.grid.banks_mut() {
            for (cell, &occupied) in cells.iter_mut().zip(&demand) {
                cell.demand = u16::from(occupied);
            }
        }
        let grid = solver.grid.for_net(self.target);
        let mut used = HashSet::new();
        for edge in gaps {
            self.time()?;
            let task = job(grid, edge);
            if let Some(path) =
                solver
                    .search
                    .route(grid, &board, &self.rules, &task, Mode::Rescue(10), false)
            {
                used.extend(path.used());
            }
        }
        let mut hits = HashSet::new();
        for &idx in eligible {
            self.time()?;
            grid.copper_cells(
                &self.rules,
                std::slice::from_ref(&self.original.segments[idx]),
                &[],
                |i, _| {
                    if used.contains(&i) {
                        hits.insert(idx);
                    }
                },
            );
        }
        Ok(hits)
    }

    fn negotiate(&self, board: &Board, jobs: &[Pin2Pin]) -> Result<Trial> {
        let mut solver = self.solver(board)?;
        let mut by_net = BTreeMap::<_, Vec<_>>::new();
        for edge in jobs {
            by_net
                .entry(edge.net_id)
                .or_default()
                .push(job(solver.grid.for_net(edge.net_id), edge));
        }
        let mut nets: Vec<_> = by_net
            .into_iter()
            .map(|(id, tasks)| Net {
                id,
                routable: (0..tasks.len()).collect(),
                tasks,
                route: Default::default(),
                contested: 0,
            })
            .collect();
        self.time()?;
        solver.compete(&mut nets, self.rounds, Phase::Initial);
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
                    &self.rules,
                    &mut tracks,
                    &mut vias,
                    &mut edges,
                );
            }
        }
        Ok(Trial::Connected(tracks, vias))
    }
}
