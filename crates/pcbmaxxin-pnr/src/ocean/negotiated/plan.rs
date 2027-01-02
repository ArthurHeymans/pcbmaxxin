//! Ordered, explicit routing contracts. Previously accepted groups become
//! fixed copper. Nothing is published until the exported board passes KiCad.
use super::{Board, Goal, Knobs, Net, OnStall, PlaneFeedback, Rules, Solver, selected_requests};
use pcbmaxxin_core::{Via, metrics::PairMetrics};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

mod couple;
pub use couple::{Coupled, PairRoute, Resolved, couple, route_pairs};
mod explain;
pub use explain::explain;
pub(super) mod guide;
mod score;
pub use score::{diff, score};
mod pair;
mod reference;
mod repair;
pub use repair::{Explore, Repair, RepairFailure};
mod ribbon;
mod session;
pub use session::PreviewSession;
mod timing;
mod tune;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    remaining: Remaining,
    tasks: Vec<Task>,
    #[serde(default)]
    stitch_nets: Vec<String>,
    shift_mm: Option<f64>,
    #[serde(default)]
    guide: guide::Guide,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Remaining {
    Keep,
    Route,
    RouteExcept(Vec<String>),
}

impl Remaining {
    fn preserved(&self) -> &[String] {
        match self {
            Self::RouteExcept(names) => names,
            Self::Keep | Self::Route => &[],
        }
    }
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Task {
    route: Route,
    width_mm: Option<f64>,
    via: Option<[f64; 2]>,
    #[serde(default)]
    layers: Vec<String>,
    reference: Option<Reference>,
    microstrip: Option<Impedance>,
    timing: Option<timing::Timing>,
    max_vias: Option<usize>,
    #[serde(default)]
    priority: i32,
    #[serde(default)]
    prefer_layers: Vec<String>,
    via_cost: Option<u32>,
    corridor_mm: Option<[f64; 4]>,
}

impl Plan {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let mut plan: Self = serde_json::from_slice(bytes)?;
        plan.tasks.sort_by_key(|t| std::cmp::Reverse(t.priority));
        Ok(plan)
    }
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Impedance {
    min_layer_reference_percent: f64,
    target_ohm: f64,
    tolerance_percent: f64,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Reference {
    net: String,
    min_percent: f64,
    #[serde(default)]
    anchored: bool,
    max_unbacked_segment_mm: Option<f64>,
    max_unbacked_region_mm: Option<f64>,
    max_return_via_mm: Option<f64>,
}

#[derive(Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Route {
    Signal {
        net: String,
    },
    Group {
        nets: Vec<String>,
    },
    Pair {
        nets: [String; 2],
        gap_mm: f64,
        max_skew_mm: f64,
        #[serde(default)]
        min_parallel_percent: f64,
        ribbon: Option<ribbon::Ribbon>,
        #[serde(default)]
        equal_vias: bool,
    },
    Bus {
        nets: Vec<String>,
        max_skew_mm: f64,
    },
    Power {
        net: String,
        max_track_squares: Option<f64>,
    },
}

impl Route {
    fn names(&self) -> &[String] {
        match self {
            Self::Signal { net } | Self::Power { net, .. } => std::slice::from_ref(net),
            Self::Pair { nets, .. } => nets,
            Self::Bus { nets, .. } | Self::Group { nets } => nets,
        }
    }
}

pub(super) fn resolve(board: &Board, name: &str) -> Result<u32> {
    let mut ids = board.nets.iter().filter(|n| n.name == name && n.id != 0);
    let id = ids
        .next()
        .ok_or_else(|| format!("unknown net {name:?}"))?
        .id;
    if ids.next().is_some() || name.is_empty() {
        return Err(format!("ambiguous net {name:?}").into());
    }
    Ok(id)
}

impl Task {
    fn rules(&self, board: &Board, base: &Rules, project: &Path) -> Result<Rules> {
        // Pair dimensions belong to a declared pair, never to an unrelated
        // signal or a group whose names happen to have matching suffixes.
        let width = match (&self.route, self.width_mm) {
            (Route::Pair { nets: [a, b], .. }, None) => {
                base.pair_class(resolve(board, a)?, resolve(board, b)?).and_then(|c| c.width)
            }
            _ => self.width_mm,
        };
        let mut rules = base.with_task_overrides(project, width, self.via)?;
        if let Some(cost) = self.via_cost {
            if !(1..=10_000).contains(&cost) {
                return Err("via_cost must be 1..10000".into());
            }
            rules.via_cost = super::ViaCost::Length(f64::from(cost) * rules.pitch / 10.);
        }
        Ok(rules)
    }

    fn geometry(&self, board: &Board) -> Result<Value> {
        let names = self.route.names();
        let mut lengths = vec![];
        let mut vias = vec![];
        for name in names {
            let id = resolve(board, name)?;
            let off_spec = board.segments.iter().filter(|s| s.net_id == id).any(|s| {
                self.width_mm
                    .is_some_and(|w| (w - s.width).abs() > 0.000001)
                    || (!self.layers.is_empty() && !self.layers.contains(&s.layer))
            }) || board.vias.iter().filter(|v| v.net_id == id).any(|v| {
                self.via.is_some_and(|[size, drill]| {
                    (size - v.size).abs() > 0.000001 || (drill - v.drill).abs() > 0.000001
                })
            });
            if off_spec {
                return Err(format!(
                    "{name}: exported copper differs from requested dimensions or layers"
                )
                .into());
            }
            let length = board
                .segments
                .iter()
                .filter(|s| s.net_id == id)
                .map(|s| (s.x0 - s.x1).hypot(s.y0 - s.y1))
                .sum::<f64>();
            if length <= 0. && !matches!(self.route, Route::Power { .. }) {
                return Err(format!("{name}: no measurable routed track").into());
            }
            let count = board.vias.iter().filter(|v| v.net_id == id).count();
            if self.max_vias.is_some_and(|max| count > max) {
                return Err(format!("{name} requires {count} vias, above limit").into());
            }
            lengths.push(length);
            vias.push(count);
        }
        let mut out = json!({"nets": names, "trace_mm": lengths, "vias": vias});
        if let Route::Power {
            net,
            max_track_squares: Some(limit),
        } = &self.route
        {
            // Sum the actual exported widths, including neck-downs. This is a
            // trace budget, not the resistance of a via, pad or parallel plane.
            let id = resolve(board, net)?;
            let squares: f64 = board
                .segments
                .iter()
                .filter(|s| s.net_id == id)
                .map(|s| (s.x0 - s.x1).hypot(s.y0 - s.y1) / s.width)
                .sum();
            if !squares.is_finite() || squares <= 0. || squares > *limit {
                return Err(format!("{net}: {squares:.4} track squares, need (0, {limit}]").into());
            }
            out["track_squares"] = json!(squares);
        }
        if let Some(timing) = &self.timing {
            let (times, skew) = timing.measure(board, names)?;
            out["delay_ps"] = json!(times);
            out["delay_skew_ps"] = json!(skew);
        }
        if let Route::Pair { max_skew_mm, .. } | Route::Bus { max_skew_mm, .. } = self.route {
            let skew = lengths.iter().copied().fold(0., f64::max)
                - lengths.iter().copied().fold(f64::INFINITY, f64::min);
            if max_skew_mm < 0. || skew > max_skew_mm + 1e-6 {
                return Err(
                    format!("{names:?}: planar skew {skew:.4} exceeds {max_skew_mm} mm").into(),
                );
            }
            out["skew_mm"] = json!(skew);
        }
        if let Route::Pair {
            nets,
            min_parallel_percent,
            gap_mm,
            ribbon,
            equal_vias,
            ..
        } = &self.route
        {
            let ids = [resolve(board, &nets[0])?, resolve(board, &nets[1])?];
            let metrics = PairMetrics::measure(board, ids, &board.segments, &board.vias);
            let pct = 100. * metrics.parallel_mm.iter().sum::<f64>() / lengths.iter().sum::<f64>();
            if pct < *min_parallel_percent {
                return Err(
                    format!("{names:?}: {pct:.2}% parallel, need {min_parallel_percent}%").into(),
                );
            }
            out["parallel_mm"] = json!(metrics.parallel_mm);
            out["parallel_percent"] = json!(pct);
            if *equal_vias && metrics.vias[0] != metrics.vias[1] {
                return Err(format!("{names:?}: unequal via counts {:?}", metrics.vias).into());
            }
            if let Some(ribbon) = ribbon {
                let m = PairMetrics::in_band(
                    board,
                    ids,
                    &board.segments,
                    &board.vias,
                    ribbon.band(*gap_mm),
                );
                let coupled =
                    100. * m.parallel_mm.iter().sum::<f64>() / lengths.iter().sum::<f64>();
                if coupled < ribbon.min_percent {
                    return Err(format!(
                        "{names:?}: {coupled:.2}% at requested gap, need {}%",
                        ribbon.min_percent
                    )
                    .into());
                }
                out["coupled_percent"] = json!(coupled);
                let uncoupled = [0, 1].map(|i| (lengths[i] - m.parallel_mm[i]).max(0.));
                if let Some(max) = ribbon.max_uncoupled_mm
                    && uncoupled.iter().any(|&v| v > max + 1e-6)
                {
                    return Err(format!(
                        "{names:?}: uncoupled lengths {uncoupled:?} exceed {max} mm"
                    )
                    .into());
                }
                out["uncoupled_mm"] = json!(uncoupled);
            }
        }
        if let Some(budget) = &self.microstrip {
            let gap = match &self.route {
                Route::Pair { gap_mm, .. } => Some(*gap_mm),
                _ => None,
            };
            let mut profiles = std::collections::BTreeMap::<String, (f64, Value)>::new();
            for name in names {
                let id = resolve(board, name)?;
                for s in board.segments.iter().filter(|s| s.net_id == id) {
                    if let Some((width, _)) = profiles.get(&s.layer) {
                        if (s.width - *width).abs() > 1e-7 {
                            return Err(format!(
                                "{}: mixed trace widths cannot share a nominal microstrip model",
                                s.layer
                            )
                            .into());
                        }
                        continue;
                    }
                    let stack = board.microstrip(&s.layer).ok_or_else(|| {
                        format!("{}: missing or unsupported outer microstrip stack", s.layer)
                    })?;
                    let model = stack.estimate(s.width, gap)?;
                    let error = (model.ohm / budget.target_ohm - 1.).abs() * 100.;
                    if error > budget.tolerance_percent {
                        return Err(format!(
                            "{}: nominal {:.2} ohm outside {} ohm +/- {}%",
                            s.layer, model.ohm, budget.target_ohm, budget.tolerance_percent
                        )
                        .into());
                    }
                    profiles.insert(
                        s.layer.clone(),
                        (
                            s.width,
                            json!({"estimate":model,"stack":stack,"width_mm":s.width,"gap_mm":gap}),
                        ),
                    );
                }
            }
            out["nominal_microstrip"] =
                Value::Object(profiles.into_iter().map(|(k, (_, v))| (k, v)).collect());
        }
        Ok(out)
    }

    fn measure(&self, board: &Board) -> Result<Value> {
        let mut out = self.geometry(board)?;
        if let Some(reference) = &self.reference {
            reference.check(
                board,
                self.route.names(),
                self.microstrip
                    .as_ref()
                    .map(|m| m.min_layer_reference_percent),
                &mut out,
            )?;
        }
        Ok(out)
    }
}

#[derive(Debug, thiserror::Error, serde::Serialize)]
#[error("no complete, legal route for {net}")]
pub struct Blocked {
    pub net: String,
    pub missing_branches: Vec<usize>,
    pub conflicting_cells: usize,
    pub layers: Vec<String>,
    pub width_mm: f64,
    pub via: [f64; 2],
    pub probe: Option<Value>,
}

impl Blocked {
    fn new(n: &Net, group: &[Net], solver: Solver<'_>, task: Option<&Task>) -> Self {
        let board = solver.board;
        let scope = solver.scope;
        // The copper this net tried, with its class dimensions.
        let own = solver.grid.for_net(n.id).profile;
        let mut failure = Self {
            net: solver.board.net_name_by_id[&n.id].clone(),
            missing_branches: (0..n.tasks.len())
                .filter(|&i| !n.route.paths.iter().any(|p| p.task == i))
                .collect(),
            conflicting_cells: n.conflicts(&solver.grid).collect::<HashSet<_>>().len(),
            layers: task.map_or_else(Vec::new, |t| t.layers.clone()),
            width_mm: own.width,
            via: [own.diameter, own.drill],
            probe: None,
        };
        if !failure.missing_branches.is_empty() {
            // Include the other members' last legal paths, even though none
            // of this group's copper will survive the failed transaction.
            let mut context = board.clone();
            for other in group.iter().filter(|other| other.id != n.id) {
                let mut edges = super::Edges::new(&other.route.paths);
                for path in &other.route.paths {
                    path.emit(
                        other.id,
                        &solver.grid,
                        &mut context.segments,
                        &mut context.vias,
                        &mut edges,
                    );
                }
            }
            drop(solver);
            failure.probe = explain::failure(&context, scope, task, n);
        }
        failure
    }
}

#[derive(Default, serde::Serialize)]
struct Stages {
    build: f64,
    freeze: f64,
    search: f64,
    emit: f64,
    local_check: f64,
    kicad: f64,
    repair: f64,
}

/// How one candidate for the whole plan is routed.
#[derive(Clone, Copy, PartialEq)]
enum Attempt {
    First,
    /// Tune pairs and buses at the other end.
    Retune,
    /// Route the unlisted nets in reverse order.
    ReverseRemainder,
}

/// Rejected refills that may each reserve more necks for cut pours.
const POUR_RETRIES: usize = 8;

struct Pass<'a> {
    rounds: usize,
    plan: &'a Plan,
    attempt: Attempt,
    stages: &'a mut Stages,
    mode: Mode,
    /// Whether post-route via reduction may run on this attempt.
    polish: bool,
    /// Kept clear for pours that earlier attempts cut apart.
    necks: &'a [super::islands::Neck],
}

/// What routing one group achieved.
struct Routed {
    /// Coarse guide seeds in the accepted attempt.
    seeded: usize,
    connected: usize,
    /// Only `Mode::Remainder` can leave any.
    missing: usize,
    /// Whether post-route via reduction modified any net.
    polished: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Every branch of every group must route.
    Complete,
    /// In-process pour-split retry before KiCad: skips expensive lane alignment.
    PreScreen,
    /// One pair on a board whose other nets are still to come.
    LayPair,
    /// The nets around laid pairs. Missing branches are left out, and KiCad
    /// must judge the opens.
    Remainder,
}

fn check_class_widths(
    board: &Board,
    grid: &super::Grid,
    rules: &Rules,
    ids: impl IntoIterator<Item = u32>,
) -> Result<()> {
    let Some(classes) = &rules.classes else {
        return Ok(());
    };
    for id in ids {
        let requested = classes.profile(id).width;
        let actual = grid.for_net(id).profile.width;
        if actual != requested {
            return Err(format!(
                "{}: grid budget would change class width from {requested} to {actual} mm",
                board.net_name_by_id[&id]
            )
            .into());
        }
    }
    Ok(())
}

fn strict_plane_for(board: &Board, rules: &Rules, task: Option<&Task>) -> bool {
    rules.plane_policy == super::PlanePolicy::Strict
        && super::Grid::routing_layers(board).any(|i| {
            let name = &board.copper_layers[i].name;
            rules.layer_plane_cost(board, name) > 9
                && task.is_none_or(|t| {
                    (t.layers.is_empty() || t.layers.contains(name))
                        && !t.prefer_layers.contains(name)
                })
        })
}

fn group(
    board: &mut Board,
    rules: &Rules,
    task: Option<&Task>,
    ids: &HashSet<u32>,
    pass: &mut Pass<'_>,
) -> Result<Routed> {
    let high_cost = strict_plane_for(board, rules, task);
    let saved = (high_cost && pass.mode == Mode::Remainder).then(|| board.clone());
    match group_once(board, rules, task, ids, pass) {
        Ok(routed) if high_cost && routed.missing > 0 => {
            let mut relaxed_board = saved.unwrap();
            let mut relaxed = rules.clone();
            relaxed.plane_policy = super::PlanePolicy::Relaxed;
            if let Ok(alt) = group_once(&mut relaxed_board, &relaxed, task, ids, pass)
                && alt.missing < routed.missing
            {
                *board = relaxed_board;
                return Ok(alt);
            }
            Ok(routed)
        }
        Ok(routed) => Ok(routed),
        Err(err) if high_cost && err.downcast_ref::<Blocked>().is_some() => {
            let mut relaxed = rules.clone();
            relaxed.plane_policy = super::PlanePolicy::Relaxed;
            group_once(board, &relaxed, task, ids, pass)
        }
        Err(err) => Err(err),
    }
}

fn group_once(
    board: &mut Board,
    rules: &Rules,
    task: Option<&Task>,
    ids: &HashSet<u32>,
    pass: &mut Pass<'_>,
) -> Result<Routed> {
    let (rounds, plan) = (pass.rounds, pass.plan);
    let placement = match pass.attempt {
        Attempt::First | Attempt::ReverseRemainder => tune::Placement::First,
        Attempt::Retune => tune::Placement::Opposite,
    };
    if let Some(t) = task
        && let Some([x0, y0, x1, y1]) = t.corridor_mm
    {
        if x0 >= x1 || y0 >= y1 {
            return Err("corridor_mm needs [left, top, right, bottom] with positive area".into());
        }
        if matches!(t.route, Route::Pair { .. }) || plan.guide != guide::Guide::Direct {
            return Err("corridor_mm needs direct guidance and a non-pair task".into());
        }
    }
    let build = Instant::now();
    let scope = if let Some(t) = task {
        let extra = t
            .corridor_mm
            .map(|[x0, y0, x1, y1]| pcbmaxxin_core::Rect { x0, y0, x1, y1 });
        super::RoutingScope::for_task(board, rules, ids.clone(), extra)
    } else {
        // Remainder groups keep the full-board pitch and lead_phase whenever
        // the board fits MAX_HOLES, matching whole-board class merging.
        super::RoutingScope::for_board(board, rules).or_else(|| {
            let active: HashSet<u32> = board
                .nets
                .iter()
                .filter_map(|n| (n.id != 0 && !ids.contains(&n.id)).then_some(n.id))
                .collect();
            super::RoutingScope::for_task(board, rules, active, None)
        })
    }
    .ok_or("unsupported layer stack or grid too large")?;
    let rules = scope.rules();
    let mut solver = Solver::new_in(board, &scope, None)
        .ok_or("unsupported layer stack or grid too large")?;
    let layers = task.map_or(&[][..], |t| &t.layers[..]);
    for layer in layers {
        if !solver.grid.layers.contains(layer) {
            return Err(format!("unavailable signal layer {layer}").into());
        }
    }
    pass.stages.build += build.elapsed().as_secs_f64();
    let freeze = Instant::now();
    solver.grid.freeze(board, rules, layers);
    if let Some(t) = task {
        for name in &t.prefer_layers {
            if !solver.grid.layers.contains(name) || (!layers.is_empty() && !layers.contains(name))
            {
                return Err(format!("unavailable preferred layer {name}").into());
            }
        }
        solver.grid.prefer(&t.prefer_layers, t.corridor_mm);
    }
    for neck in pass.necks.iter().filter(|n| n.held) {
        solver.grid.reserve_neck(neck);
    }
    pass.stages.freeze += freeze.elapsed().as_secs_f64();
    let search = Instant::now();
    let mut nets = selected_requests(&solver.grid, board, rules, |id| {
        ids.contains(&id) == task.is_some()
    });
    let may_lead = task.is_none_or(|t| {
        t.width_mm.is_none()
            && t.microstrip.is_none()
            && matches!(
                t.route,
                Route::Signal { .. } | Route::Group { .. } | Route::Power { .. }
            )
    });
    if may_lead {
        super::quality::access::leads(
            &mut solver,
            &mut nets,
            super::quality::access::LeadMode::TrappedOnly,
            super::quality::access::CopperScope::RetainInput,
        );
    }
    if task.is_none() && pass.attempt == Attempt::ReverseRemainder {
        nets.reverse();
    }
    if let Some(t) = task {
        if nets.len() != ids.len() {
            let missing: Vec<_> = t
                .route
                .names()
                .iter()
                .filter(|name| !nets.iter().any(|n| &board.net_name_by_id[&n.id] == *name))
                .collect();
            return Err(format!("{missing:?}: no routable terminal pair").into());
        }
        check_class_widths(board, &solver.grid, rules, nets.iter().map(|n| n.id))?;
        for n in &nets {
            if !matches!(t.route, Route::Power { .. })
                && n.tasks.iter().any(|j| matches!(j.goal, Goal::Plane))
            {
                return Err("use a power task for plane connections".into());
            }
            if (matches!(t.route, Route::Bus { .. }) || t.timing.is_some()) && n.tasks.len() != 1 {
                return Err("bus and timed members must each have two terminals".into());
            }
        }
    }
    let mut seeded = 0;
    let mut polished = false;
    if let Some(Task {
        route: Route::Pair { gap_mm, .. },
        ..
    }) = task
    {
        pair::route(&mut solver, &mut nets, *gap_mm)?;
    } else {
        if plan.remaining == Remaining::Keep && strict_plane_for(board, rules, task) {
            // group() retries with relaxed plane costs.
            solver.on_stall = OnStall::Stop;
        }
        // Necks are priced before the search and must survive a retry.
        let prices = (plan.guide != guide::Guide::Direct).then(|| {
            solver.grid.banks_mut().map(|cells| cells.iter().map(|c| c.history).collect()).collect::<Vec<Vec<_>>>()
        });
        seeded = guide::seed(&mut solver, &mut nets, plan.guide)?;
        solver.negotiate(&mut nets, rounds, &PlaneFeedback::default(), None);
        if seeded > 0 && nets.iter().any(|n| n.tasks.len() != n.route.paths.len()) {
            eprintln!(
                "[guide] incomplete with {seeded} seeds; retrying the group without guidance"
            );
            // No topology, history or demand from the guided attempt may
            // affect the control. Static copper and pad access are identical.
            for (cells, prices) in solver.grid.banks_mut().zip(prices.iter().flatten()) {
                for (c, &price) in cells.iter_mut().zip(prices) {
                    c.demand = 0;
                    c.history = price;
                }
            }
            for n in &mut nets {
                n.route = Default::default();
                n.contested = usize::MAX;
            }
            seeded = 0;
            solver.negotiate(&mut nets, rounds, &PlaneFeedback::default(), None);
        }
        solver.straighten(&mut nets);
        let may_polish = pass.polish
            && rules.via_cost == super::ViaCost::Default
            && pass.mode != Mode::LayPair
            && task.is_none_or(|t| {
                matches!(t.route, Route::Signal { .. } | Route::Group { .. })
                    && t.timing.is_none()
                    && t.reference.is_none()
                    && t.microstrip.is_none()
                    && t.corridor_mm.is_none()
            })
            && nets.iter().all(|n| n.conflicts(&solver.grid).next().is_none());
        if may_polish {
            let (scope, watched) = if task.is_some() {
                (
                    super::quality::polish::Scope::AllSelected,
                    super::quality::pair_nets(board, rules),
                )
            } else {
                (
                    super::quality::polish::Scope::SignalsOnly,
                    super::quality::watched(board, rules, &[]),
                )
            };
            polished = super::quality::polish::optimize(
                &mut solver,
                &mut nets,
                &watched,
                scope,
                super::quality::polish::Topology::ExportOnly,
                super::quality::polish::Policy::PerVia {
                    mm_per_via: 20.,
                    via_mm: 25.,
                },
            );
        }
    }
    if let Some(t) = task
        && let Route::Pair { max_skew_mm, .. } | Route::Bus { max_skew_mm, .. } = &t.route
    {
        if let Some(n) = nets.iter().find(|n| n.route.paths.len() != n.tasks.len()) {
            return Err(Blocked::new(n, &nets, solver, task).into());
        }
        let metric = t.timing.as_ref().map_or(
            tune::SkewMetric::Length(*max_skew_mm),
            tune::SkewMetric::Delay,
        );
        tune::tune(
            &mut solver,
            &mut nets,
            metric,
            matches!(t.route, Route::Pair { .. }),
            placement,
        )?;
    }
    if plan.remaining != Remaining::Keep
        && pass.mode != Mode::LayPair
        && task.is_some_and(|t| t.timing.is_none())
        && let Some(Route::Pair {
            gap_mm,
            max_skew_mm,
            ..
        }) = task.map(|t| &t.route)
        && layers.is_empty()
        && rounds > 1
    {
        pair::negotiate(&mut solver, &mut nets, *gap_mm, *max_skew_mm, rounds.min(6));
    }
    pass.stages.search += search.elapsed().as_secs_f64();
    let emit = Instant::now();
    let mut tracks = Vec::new();
    let mut vias = Vec::new();
    for n in &nets {
        let missing = n.tasks.len() - n.route.paths.len();
        if n.conflicts(&solver.grid).next().is_some() || (missing != 0 && pass.mode != Mode::Remainder) {
            return Err(Blocked::new(n, &nets, solver, task).into());
        }
        if missing != 0 {
            eprintln!("[plan] {}: {missing} branches left to pours and repair", board.net_name_by_id[&n.id]);
        }
        n.extend_used_leads(&mut tracks);
        let mut edges = super::Edges::new(&n.route.paths);
        for path in &n.route.paths {
            path.emit(n.id, &solver.grid, &mut tracks, &mut vias, &mut edges);
        }
    }
    let connected = nets.iter().map(|n| n.route.paths.len()).sum();
    let missing = nets.iter().map(|n| n.tasks.len()).sum::<usize>() - connected;
    if let Some(task) = task {
        ribbon::fit(board, &solver.grid, rules, &mut tracks, &vias, task);
    }
    pass.stages.emit += emit.elapsed().as_secs_f64();
    let check = Instant::now();
    if let Some(t) = task {
        let mut goals = Vec::new();
        for net in &nets {
            for (i, job) in net.tasks.iter().enumerate() {
                let (dst_xy, dst_layers) = match job.goal {
                    Goal::Pin(other) => (other.center, other.terminal_mask),
                    Goal::Plane => {
                        let end = *net
                            .route
                            .paths
                            .iter()
                            .find(|p| p.task == i)
                            .and_then(|p| p.nodes.last())
                            .ok_or("missing plane contact")?;
                        let opposite = if end < solver.grid.area {
                            1 << (solver.grid.layers.len() - 1)
                        } else {
                            1
                        };
                        (solver.grid.xy(end), opposite)
                    }
                };
                goals.push(super::Pin2Pin {
                    net_id: job.net,
                    src_xy: job.start.center,
                    dst_xy,
                    src_layers: job.start.terminal_mask,
                    dst_layers,
                    hpwl: 0.,
                });
            }
        }
        let mut circuit = super::Circuit::for_preview(board, &solver.grid.layers, &goals, rules);
        if let (Route::Pair { gap_mm, .. }, [a, b]) = (&t.route, &nets[..]) {
            circuit.couple([a.id, b.id], *gap_mm);
        }
        circuit.lock(&board.segments, &board.vias);
        let state = circuit.measure(&tracks, &vias);
        let conflicts = state.conflicting_nets();
        if !conflicts.is_empty() {
            return Err(format!(
                "{:?}: local copper conflicts with nets {conflicts:?}",
                t.route.names()
            )
            .into());
        }
        if state.failed != 0 {
            return Err(format!(
                "{:?}: {} disconnected explicit routes",
                t.route.names(),
                state.failed
            )
            .into());
        }
    }
    board.append_routes(tracks, vias);
    if let Some(t) = task {
        t.geometry(board)?;
    }
    pass.stages.local_check += check.elapsed().as_secs_f64();
    Ok(Routed { seeded, connected, missing, polished })
}

/// Route a named task, looking between the usual grid lines when its nets
/// find no way through, or when they only did by cutting off a pour.
fn named(
    board: &mut Board,
    rules: &Rules,
    task: &Task,
    ids: &HashSet<u32>,
    pass: &mut Pass<'_>,
) -> Result<Routed> {
    let lanes = |board: &mut Board, pass: &mut Pass<'_>| {
        super::escape::align_lanes(board, rules, ids, &task.layers).iter().find_map(|rules| {
            // A constraint can fail after the copper is on the board.
            let mut trial = board.clone();
            let routed = group(&mut trial, rules, Some(task), ids, pass).ok()?;
            *board = trial;
            Some(routed)
        })
    };
    let cut = pass.mode != Mode::PreScreen && pass.necks.iter().any(|n| !n.held);
    if cut && let Some(routed) = lanes(board, pass) {
        return Ok(routed);
    }
    match group(board, rules, Some(task), ids, pass) {
        Err(blocked)
            if pass.mode != Mode::PreScreen
                && !cut
                && (blocked.is::<Blocked>() || blocked.is::<pair::NoJointPath>()) =>
        {
            lanes(board, pass).ok_or(blocked)
        }
        result => result,
    }
}

struct Prepared<'a> {
    board: Board,
    knobs: Knobs,
    base: Rules,
    selected: HashSet<u32>,
    groups: Vec<(&'a Task, HashSet<u32>, Rules)>,
}

impl Prepared<'_> {
    fn has_strict_planes(&self) -> bool {
        self.groups
            .iter()
            .any(|(task, _, rules)| strict_plane_for(&self.board, rules, Some(task)))
    }

    fn set_plane_policy(&mut self, policy: super::PlanePolicy) {
        self.base.plane_policy = policy;
        for (_, _, rules) in &mut self.groups {
            rules.plane_policy = policy;
        }
    }
}

fn prepare<'a>(
    input: &Path,
    board: Board,
    plan: &'a Plan,
    rounds: usize,
) -> Result<Prepared<'a>> {
    let mut knobs = Knobs::default();
    knobs.infer_from_board(&board, input);
    let base = match plan.remaining {
        Remaining::Route | Remaining::RouteExcept(_) => {
            Rules::for_project(&board, &knobs, input, 0.25, false)?
        }
        Remaining::Keep => Rules::for_routed(&board, &knobs, input)?,
    };
    prepare_with(input, board, plan, rounds, knobs, base)
}

fn prepare_with<'a>(
    input: &Path,
    mut board: Board,
    plan: &'a Plan,
    rounds: usize,
    knobs: Knobs,
    base: Rules,
) -> Result<Prepared<'a>> {
    if !(1..=1000).contains(&rounds) || (plan.tasks.is_empty() && plan.remaining == Remaining::Keep)
    {
        return Err("need 1..1000 rounds and at least one routing target".into());
    }
    let mut selected = HashSet::new();
    let mut groups = Vec::new();
    for t in &plan.tasks {
        if let Route::Pair {
            min_parallel_percent,
            ..
        } = t.route
            && !(0.0..=100.0).contains(&min_parallel_percent)
        {
            return Err("min_parallel_percent must be in [0, 100]".into());
        }
        if let Route::Pair {
            ribbon: Some(ribbon),
            gap_mm,
            ..
        } = &t.route
            && (!(0.000001..=*gap_mm).contains(&ribbon.tolerance_mm)
                || !(0.0..=100.).contains(&ribbon.min_percent))
        {
            return Err(
                "ribbon tolerance must be between 1 nm and gap_mm, min_percent in [0,100]".into(),
            );
        }
        if matches!(&t.route, Route::Group { nets } if nets.len() < 2) {
            return Err("a group requires at least two signal nets".into());
        }
        if matches!(&t.route, Route::Bus { nets, .. } if nets.len() < 2) {
            return Err("a bus requires at least two members".into());
        }
        if let Route::Pair { max_skew_mm, .. } | Route::Bus { max_skew_mm, .. } = t.route
            && max_skew_mm < 0.
        {
            return Err("max_skew_mm must be non-negative".into());
        }
        if let Some(budget) = &t.microstrip {
            if !(budget.min_layer_reference_percent > 0.
                && budget.min_layer_reference_percent <= 100.)
            {
                return Err("min_layer_reference_percent must be in (0,100]".into());
            }
            if budget.target_ohm <= 0. || !(0.0..100.0).contains(&budget.tolerance_percent) {
                return Err("invalid nominal impedance or tolerance".into());
            }
            if !t.reference.as_ref().is_some_and(|r| {
                (r.anchored || r.max_return_via_mm.is_some()) && r.min_percent > 0.
            }) {
                return Err("microstrip requires anchored reference coverage".into());
            }
            match &t.route {
                Route::Pair {
                    ribbon: Some(r), ..
                } if r.min_percent > 0. => {}
                Route::Signal { .. } => {}
                _ => {
                    return Err(
                        "microstrip requires a signal or a pair with positive ribbon coverage"
                            .into(),
                    );
                }
            }
        }
        if let Some(timing) = &t.timing {
            if !matches!(t.route, Route::Bus { .. } | Route::Pair { .. }) {
                return Err("timing requires a pair or bus".into());
            }
            timing.validate(&board, t.route.names())?;
        }
        if let Some(reference) = &t.reference {
            resolve(&board, &reference.net)?;
            if !(0.0..=100.0).contains(&reference.min_percent)
                || reference.max_unbacked_segment_mm.is_some_and(|x| x < 0.)
                || reference.max_unbacked_region_mm.is_some_and(|x| x < 0.)
                || reference
                    .max_return_via_mm
                    .is_some_and(|x| !(0.0..=100.).contains(&x) || x == 0.)
                || t.route.names().contains(&reference.net)
            {
                return Err("invalid reference net or coverage percentage".into());
            }
        }
        let mut ids = HashSet::new();
        for name in t.route.names() {
            let id = resolve(&board, name)?;
            if !selected.insert(id) {
                return Err(format!("net {name} specified twice").into());
            }
            ids.insert(id);
        }
        if let Route::Power {
            net,
            max_track_squares: Some(limit),
        } = &t.route
        {
            if *limit <= 0. || !limit.is_finite() {
                return Err("max_track_squares must be positive".into());
            }
            let pads = board.footprints.iter().flat_map(|f| &f.pads);
            if !board.copper_zone_nets.is_disjoint(&ids)
                || pads.filter(|p| ids.contains(&p.net_id)).count() != 2
            {
                return Err(format!("{net}: max_track_squares requires two pads and no pours").into());
            }
        }
        groups.push((t, ids, t.rules(&board, &base, input)?));
    }
    if let Some(mm) = plan.shift_mm
        && !(mm > 0. && mm <= 1.)
    {
        return Err("shift_mm must be in (0, 1]".into());
    }
    if plan.shift_mm.is_some() && plan.remaining != Remaining::Route {
        return Err("cannot move parts with retained copper".into());
    }
    match &plan.remaining {
        Remaining::Keep => board.strip_nets(&selected)?,
        Remaining::Route => board.strip_nets(&board.nets.iter().map(|n| n.id).collect())?,
        Remaining::RouteExcept(names) => {
            if names.is_empty() {
                return Err("route_except requires at least one retained net".into());
            }
            let mut strip: HashSet<_> = board.nets.iter().map(|n| n.id).collect();
            let mut retained = Vec::new();
            for name in names {
                let id = resolve(&board, name)?;
                // The remainder excludes both prior tasks and retained nets.
                if !selected.insert(id) {
                    return Err(format!("net {name} specified twice").into());
                }
                strip.remove(&id);
                retained.push((id, name));
            }
            // group() freezes these records before pad access. Retained arcs
            // are represented by chords for search only, not for export.
            board.strip_nets(&strip)?;
            let copper: HashSet<_> = board.segments.iter().map(|s| s.net_id)
                .chain(board.vias.iter().map(|v| v.net_id)).collect();
            for (id, name) in retained {
                if !copper.contains(&id) {
                    return Err(format!("{name}: no routed copper to preserve").into());
                }
            }
        }
    }
    if !plan.stitch_nets.is_empty() {
        if !matches!(plan.remaining, Remaining::RouteExcept(_)) {
            return Err("stitch_nets requires route_except".into());
        }
        if !super::super::planes::through_vias(&board) {
            return Err("stitch_nets requires through vias on the input board".into());
        }
        let mut seen = HashSet::new();
        for name in &plan.stitch_nets {
            let id = resolve(&board, name)?;
            if selected.contains(&id) || !seen.insert(id) {
                return Err(format!("{name}: stitch_nets must name unlisted nets once").into());
            }
        }
    }
    Ok(Prepared {
        board,
        knobs,
        base,
        selected,
        groups,
    })
}

impl Prepared<'_> {
    fn route(
        &mut self,
        pass: &mut Pass<'_>,
        mut cache: Option<&mut session::Prefix>,
    ) -> Result<(usize, bool)> {
        let board = &mut self.board;
        let mut seeded = 0;
        let mut polished = false;
        let initial = (board.segments.len(), board.vias.len());
        for (i, (task, ids, rules)) in self.groups.iter().enumerate() {
            if let Some(done) = cache.as_ref().and_then(|c| c.get(i)) {
                board.append_routes(done.tracks.clone(), done.vias.clone());
                seeded += done.seeded;
                continue;
            }
            let (s, v) = (board.segments.len(), board.vias.len());
            let routed = named(board, rules, task, ids, pass)?;
            seeded += routed.seeded;
            polished |= routed.polished;
            if let Some(ref mut c) = cache {
                c.push(std::sync::Arc::new(session::Delta {
                    tracks: board.segments[s..].to_vec(),
                    vias: board.vias[v..].to_vec(),
                    seeded: routed.seeded,
                }));
            }
        }
        if pass.plan.remaining != Remaining::Keep {
            let routed = group(board, &self.base, None, &self.selected, pass)?;
            seeded += routed.seeded;
            polished |= routed.polished;
        }
        if (board.segments.len(), board.vias.len()) == initial {
            return Err("no copper routed".into());
        }
        Ok((seeded, polished))
    }
}

/// No output board or verified state can escape a local preview.
pub fn preview(input: &Path, spec: &Path, rounds: usize) -> Result<Value> {
    let start = Instant::now();
    let plan = Plan::parse(&fs::read(spec)?)?;
    let mut prepared = prepare(input, Board::load(input)?, &plan, rounds)?;
    local(&mut prepared, &plan, rounds, None, start)
}

fn local(
    prepared: &mut Prepared<'_>,
    plan: &Plan,
    rounds: usize,
    mut cache: Option<&mut session::Prefix>,
    start: Instant,
) -> Result<Value> {
    if !plan.stitch_nets.is_empty() {
        return Err("stitch_nets requires a KiCad refill; use plan instead of preview".into());
    }
    let mut reused = cache.as_ref().map_or(0, |c| c.len());
    let mut stages = Stages::default();
    let original = prepared.board.clone();
    let seeded = match prepared.route(
        &mut Pass {
            rounds,
            plan,
            attempt: Attempt::First,
            stages: &mut stages,
            mode: Mode::Complete,
            polish: true,
            necks: &[],
        },
        cache.as_deref_mut(),
    ) {
        Ok((seeded, _)) => seeded,
        Err(_) => {
            prepared.board = original;
            if let Some(prefix) = cache.as_deref_mut() {
                prefix.clear();
            }
            reused = 0;
            prepared
                .route(
                    &mut Pass {
                        rounds,
                        plan,
                        attempt: Attempt::First,
                        stages: &mut stages,
                        mode: Mode::Complete,
                        polish: false,
                        necks: &[],
                    },
                    cache,
                )?
                .0
        }
    };
    let tasks = plan
        .tasks
        .iter()
        .map(|t| t.geometry(&prepared.board))
        .collect::<Result<Vec<_>>>()?;
    Ok(
        json!({"verified":false,"preserved_nets":plan.remaining.preserved(),"reused_groups":reused,"tasks":tasks,"guided_routes":seeded,"stages_seconds":stages,"preview_seconds":start.elapsed().as_secs_f64()}),
    )
}

/// One unverified routed board proposal before KiCad refill and judgement.
struct Proposal {
    board: Board,
    fingerprint: u64,
    seeded: usize,
    polished: bool,
    route_seconds: f64,
    necks: Vec<super::islands::Neck>,
}

/// Verified board ready to publish.
struct Accepted {
    board: Board,
    seeded: usize,
    route_seconds: f64,
    stitches: usize,
    checked: crate::drc::Checked,
    fills: Option<Vec<(String, pcbmaxxin_core::board::Pour)>>,
    tasks: Vec<Value>,
}

/// Immutable KiCad verification evidence for a rejected pre-repair copper
/// fingerprint within one placement. Never stores mutable retry queues.
struct RejectedEvidence {
    checked: crate::drc::Checked,
    fills: Vec<(String, pcbmaxxin_core::board::Pour)>,
    reason: String,
    stitch_vias: Vec<Via>,
}

/// One rejected candidate paired with freshly computed neck requests for its
/// active neck set.
struct Rejected {
    board: Board,
    fingerprint: u64,
    route_seconds: f64,
    evidence: Rc<RejectedEvidence>,
    necks: Vec<super::islands::Neck>,
    wanted: Vec<super::islands::Neck>,
}

enum Outcome {
    Accepted(Box<Accepted>),
    Rejected(Box<Rejected>),
}

enum StageResult {
    Accepted(Box<Accepted>),
    Rejected(Box<Rejected>),
    Failed(f64),
}

/// Owned background baseline job. Dropping without joining cancels the child
/// `kicad-cli` process and joins the thread so scratch files are always
/// cleaned up on early exit.
struct RunningBaseline {
    cancel: Arc<AtomicBool>,
    handle: Option<
        std::thread::JoinHandle<std::result::Result<crate::drc::Checked, crate::PnrError>>,
    >,
}

impl RunningBaseline {
    fn spawn(input: &Path) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let path = input.to_path_buf();
        let handle = std::thread::spawn(move || {
            crate::drc::isolated_check(&path, true, Some(&flag))
        });
        Self {
            cancel,
            handle: Some(handle),
        }
    }

    fn join(mut self) -> std::result::Result<crate::drc::Checked, Option<crate::PnrError>> {
        match self.handle.take().expect("joined once").join() {
            Ok(Ok(checked)) => Ok(checked),
            Ok(Err(err)) => Err(Some(err)),
            Err(_) => Err(None),
        }
    }
}

impl Drop for RunningBaseline {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            self.cancel.store(true, Ordering::Relaxed);
            let _ = h.join();
        }
    }
}

/// Lifecycle of the input-board baseline KiCad check.
enum Baseline {
    Running(RunningBaseline),
    Pending,
    Ready(Rc<crate::drc::Checked>),
}

impl Baseline {
    fn resolve(
        &mut self,
        input: &Path,
        scratch: &Path,
        board: &Board,
    ) -> Result<Rc<crate::drc::Checked>> {
        match std::mem::replace(self, Self::Pending) {
            Self::Ready(checked) => {
                *self = Self::Ready(Rc::clone(&checked));
                Ok(checked)
            }
            Self::Running(job) => match job.join() {
                Ok(raw) => {
                    let checked = Rc::new(super::super::planes::canonical_layers(raw, board));
                    *self = Self::Ready(Rc::clone(&checked));
                    Ok(checked)
                }
                Err(err) => {
                    // The background baseline competed with routing for CPU;
                    // retry once synchronously before failing the plan.
                    match err {
                        Some(e) => eprintln!(
                            "[plan] background baseline check failed ({e}); retrying synchronously"
                        ),
                        None => eprintln!(
                            "[plan] background baseline check panicked; retrying synchronously"
                        ),
                    }
                    self.resolve(input, scratch, board)
                }
            },
            Self::Pending => {
                fs::copy(input, scratch)?;
                let raw = crate::drc::check(scratch)?;
                let checked = Rc::new(super::super::planes::canonical_layers(raw, board));
                *self = Self::Ready(Rc::clone(&checked));
                Ok(checked)
            }
        }
    }
}

/// Shared KiCad retry budget and verified rejection evidence for one placement.
struct PlacementState {
    retries_left: usize,
    rejected: HashMap<u64, Rc<RejectedEvidence>>,
}

impl PlacementState {
    fn new() -> Self {
        Self {
            retries_left: POUR_RETRIES,
            rejected: HashMap::new(),
        }
    }
}

struct Runner<'a> {
    input: &'a Path,
    scratch: &'a Path,
    rounds: usize,
    plan: &'a Plan,
    baseline_kind: crate::drc::PlanInput,
    input_fills: super::islands::InputFills<'a>,
    baseline: Baseline,
    stages: Stages,
}

impl<'a> Runner<'a> {
    const PRESCREEN_RETRIES: usize = 3;
    const POLISHED_RETRIES: usize = 2;

    /// Route without modifying `prepared.board`, whether or not a route is found.
    fn route_only(
        &mut self,
        prepared: &mut Prepared<'_>,
        attempt: Attempt,
        mode: Mode,
        polish: bool,
        necks: &[super::islands::Neck],
    ) -> Result<Proposal> {
        let base_segs = prepared.board.segments.len();
        let base_vias = prepared.board.vias.len();
        let fixed = prepared.board.clone();
        let routing = Instant::now();
        let routed = prepared.route(
            &mut Pass {
                rounds: self.rounds,
                plan: self.plan,
                attempt,
                stages: &mut self.stages,
                mode,
                polish,
                necks,
            },
            None,
        );
        let board = std::mem::replace(&mut prepared.board, fixed);
        let (seeded, polished) = routed?;
        let fingerprint = score::copper_fingerprint(&board, base_segs, base_vias);
        Ok(Proposal {
            board,
            fingerprint,
            seeded,
            polished,
            route_seconds: routing.elapsed().as_secs_f64(),
            necks: necks.to_vec(),
        })
    }

    /// Speculatively avoid obvious pour splits before KiCad runs, returning
    /// `(final_proposal, Some(original))` if screening replaced the initial route.
    /// The returned `original` has `route_seconds == 0.0` because its routing
    /// time is already accounted for in `final_proposal.route_seconds`.
    /// Drops the raster screen before returning so no grid or baseline survives
    /// into KiCad verification or retries.
    fn prescreen(
        &mut self,
        prepared: &mut Prepared<'_>,
        mut current: Proposal,
    ) -> (Proposal, Option<Proposal>) {
        let Some(mut screen) = super::islands::PourScreen::new(
            &prepared.board,
            &prepared.base,
            self.input_fills,
            &self.plan.stitch_nets,
        ) else {
            return (current, None);
        };
        let mut unscreened: Option<Proposal> = None;
        for _ in 0..Self::PRESCREEN_RETRIES {
            let screen_t0 = Instant::now();
            let tracks = &current.board.segments[prepared.board.segments.len()..];
            let vias = &current.board.vias[prepared.board.vias.len()..];
            let split_necks = screen.necks(&prepared.board, tracks, vias, &current.necks);
            current.route_seconds += screen_t0.elapsed().as_secs_f64();
            if split_necks.is_empty() {
                break;
            }
            eprintln!(
                "[plan] pre-screen detected {} split pour necks; rerouting before KiCad",
                split_necks.len()
            );
            let mut next_necks = current.necks.clone();
            for neck in &mut next_necks {
                neck.held &= !neck.crossed(tracks, vias, &prepared.base);
            }
            next_necks.extend(split_necks);
            let retry_t0 = Instant::now();
            match self.route_only(prepared, Attempt::First, Mode::PreScreen, true, &next_necks) {
                Ok(mut next) => {
                    let prior_seconds = current.route_seconds;
                    if unscreened.is_none() {
                        current.route_seconds = 0.;
                        unscreened = Some(current);
                    }
                    next.route_seconds += prior_seconds;
                    current = next;
                }
                Err(error) => {
                    current.route_seconds += retry_t0.elapsed().as_secs_f64();
                    eprintln!("[plan] pre-screen reroute failed ({error}); checking prior candidate");
                    break;
                }
            }
        }
        (current, unscreened)
    }

    fn resolve_baseline(&mut self, board: &Board) -> Result<Rc<crate::drc::Checked>> {
        let was_ready = matches!(self.baseline, Baseline::Ready(_));
        let t0 = Instant::now();
        let reference = self.baseline.resolve(self.input, self.scratch, board)?;
        if !was_ready {
            self.stages.kicad += t0.elapsed().as_secs_f64();
        }
        Ok(reference)
    }

    fn rejected_from_evidence(
        &self,
        mut proposal: Proposal,
        evidence: Rc<RejectedEvidence>,
        reference: &crate::drc::Checked,
        prepared: &Prepared<'_>,
    ) -> Rejected {
        if !evidence.stitch_vias.is_empty() {
            proposal
                .board
                .append_routes(Vec::new(), evidence.stitch_vias.clone());
        }
        let wanted = if self.plan.remaining != Remaining::Route {
            self.wanted_necks(
                &proposal.board,
                &evidence.checked,
                &evidence.fills,
                reference,
                prepared,
                &proposal.necks,
            )
        } else {
            Vec::new()
        };
        Rejected {
            board: proposal.board,
            fingerprint: proposal.fingerprint,
            route_seconds: proposal.route_seconds,
            evidence,
            necks: proposal.necks,
            wanted,
        }
    }

    fn verify_proposal(
        &mut self,
        prepared: &Prepared<'_>,
        state: &mut PlacementState,
        proposal: Proposal,
    ) -> Result<Outcome> {
        let reference = self.resolve_baseline(&proposal.board)?;
        if let Some(evidence) = state.rejected.get(&proposal.fingerprint).cloned() {
            return Ok(Outcome::Rejected(Box::new(self.rejected_from_evidence(
                proposal, evidence, &reference, prepared,
            ))));
        }
        self.verify_fresh(prepared, state, &reference, proposal)
    }

    fn verify_fresh(
        &mut self,
        prepared: &Prepared<'_>,
        state: &mut PlacementState,
        reference: &crate::drc::Checked,
        proposal: Proposal,
    ) -> Result<Outcome> {
        let outcome = self.verify_uncached(prepared, reference, proposal)?;
        if let Outcome::Rejected(ref rej) = outcome {
            state
                .rejected
                .insert(rej.fingerprint, Rc::clone(&rej.evidence));
        }
        Ok(outcome)
    }

    fn verify_uncached(
        &mut self,
        prepared: &Prepared<'_>,
        reference: &crate::drc::Checked,
        proposal: Proposal,
    ) -> Result<Outcome> {
        let Proposal {
            mut board,
            fingerprint,
            seeded,
            polished: _,
            route_seconds,
            necks: active_necks,
        } = proposal;
        let mut stitches = 0;
        let mut stitch_vias = Vec::new();
        let check = Instant::now();
        let mut checked = super::super::planes::save_and_refill(self.scratch, &board)?;
        self.stages.kicad += check.elapsed().as_secs_f64();
        let mut repaired_fills = None;
        // Never allow plane repair to touch preserved copper or a named net.
        if self.plan.remaining == Remaining::Route
            && prepared.groups.is_empty()
            && (checked.report.unconnected_count != 0 || !checked.thermals.is_empty())
        {
            let repair = Instant::now();
            let state =
                super::super::planes::repair_checked(&mut board, self.input, &prepared.knobs)?;
            checked = state.checked;
            repaired_fills = Some(state.fills);
            self.stages.repair += repair.elapsed().as_secs_f64();
        }
        let mut stitched = None;
        if self.plan.remaining == Remaining::Route
            && prepared.groups.is_empty()
            && checked.report.unconnected_count == 0
            && checked.report.by_type.contains_key("isolated_copper")
        {
            let repair = Instant::now();
            let fills = match repaired_fills.take() {
                Some(fills) => fills,
                None => Board::load(self.scratch)?.saved_fills(),
            };
            let mut state = super::super::planes::CheckedPlanes { checked, fills };
            let island_baseline =
                (!matches!(self.baseline_kind, crate::drc::PlanInput::Bare)).then_some(reference);
            let mut cleanup = super::super::planes::CleanupSummary::default();
            if let Err(error) = state.clean_floating_islands(
                &mut board,
                &prepared.base,
                self.input,
                &prepared.knobs,
                island_baseline,
                &mut cleanup,
            ) {
                self.stages.repair += repair.elapsed().as_secs_f64();
                if crate::drc::is_timeout_error(error.as_ref()) {
                    return Err(error);
                }
                eprintln!("[repair] floating-fill cleanup stopped early: {error}");
            } else {
                self.stages.repair += repair.elapsed().as_secs_f64();
            }
            stitches = cleanup.stitches;
            checked = state.checked;
            stitched = Some(state.fills);
        } else if !self.plan.stitch_nets.is_empty()
            && checked.report.unconnected_count == 0
            && checked.report.by_type.contains_key("isolated_copper")
        {
            let repair = Instant::now();
            let mut state = super::super::planes::CheckedPlanes {
                checked,
                fills: Board::load(self.scratch)?.saved_fills(),
            };
            // Keep the working board: strip_nets has already reserved retained
            // arcs as chords. Reopening the export here loses those obstacles.
            let initial = board.vias.len();
            state.stitch_selected(&mut board, self.input, &prepared.knobs, &self.plan.stitch_nets)?;
            stitches = board.vias.len() - initial;
            stitch_vias = board.vias[initial..].to_vec();
            checked = state.checked;
            stitched = Some(state.fills);
            // Stitch trials already verified the exact export. Only named
            // tasks need another saved snapshot for post-stitch measurements.
            if stitches != 0 && !prepared.groups.is_empty() {
                checked = super::super::planes::save_and_refill(self.scratch, &board)?;
                stitched = None;
            }
            self.stages.repair += repair.elapsed().as_secs_f64();
        }
        let judged = (|| -> Result<Vec<_>> {
            checked.validate_plan(reference, self.baseline_kind)?;
            if matches!(self.plan.remaining, Remaining::RouteExcept(_)) {
                checked.reject_new_findings(reference)?;
            }
            if self.plan.tasks.is_empty() {
                return Ok(Vec::new());
            }
            // Unlisted copper shapes the pours that named tasks refer to.
            let refilled = Board::load(self.scratch)?;
            self.plan.tasks.iter().map(|t| t.measure(&refilled)).collect()
        })();
        match judged {
            Ok(tasks) => Ok(Outcome::Accepted(Box::new(Accepted {
                board,
                seeded,
                route_seconds,
                stitches,
                checked,
                fills: stitched.or(repaired_fills),
                tasks,
            }))),
            Err(reason) => {
                let mut fills = Vec::new();
                // On a whole board most pours are cut in many places, and rerouting
                // everything for each refill has not closed them.
                if self.plan.remaining != Remaining::Route
                    && !checked.broken_pours(reference).is_empty()
                {
                    fills = match stitched {
                        Some(fills) => fills,
                        None => Board::load(self.scratch)?.saved_fills(),
                    };
                }
                let wanted = if self.plan.remaining != Remaining::Route {
                    self.wanted_necks(&board, &checked, &fills, reference, prepared, &active_necks)
                } else {
                    Vec::new()
                };
                let evidence = Rc::new(RejectedEvidence {
                    checked,
                    fills,
                    reason: reason.to_string(),
                    stitch_vias,
                });
                Ok(Outcome::Rejected(Box::new(Rejected {
                    board,
                    fingerprint,
                    route_seconds,
                    evidence,
                    necks: active_necks,
                    wanted,
                })))
            }
        }
    }

    fn wanted_necks(
        &self,
        board: &Board,
        checked: &crate::drc::Checked,
        fills: &[(String, pcbmaxxin_core::board::Pour)],
        reference: &crate::drc::Checked,
        prepared: &Prepared<'_>,
        taken: &[super::islands::Neck],
    ) -> Vec<super::islands::Neck> {
        let mut wanted =
            super::islands::spoke_room(board, checked.newly_starved(reference), taken);
        let broken = checked.broken_pours(reference);
        if !broken.is_empty() && !fills.is_empty() {
            wanted.extend(super::islands::necks(
                board,
                fills,
                self.input_fills,
                &prepared.board,
                &prepared.base,
                broken.into_iter(),
                taken,
            ));
        }
        wanted
    }

    fn retry_pours(
        &mut self,
        prepared: &mut Prepared<'_>,
        state: &mut PlacementState,
        best: &mut Rejected,
        limit: usize,
        polish: bool,
    ) -> Result<Option<Box<Accepted>>> {
        let reference = self.resolve_baseline(&best.board)?;
        let mut necks: Vec<super::islands::Neck> = std::mem::take(&mut best.necks);
        let base_segs = prepared.board.segments.len();
        let base_vias = prepared.board.vias.len();
        let mut verified_retries = 0usize;
        let mut same_streak = 0usize;
        let mut cycle_hits = 0usize;
        while verified_retries < limit && state.retries_left > 0 && !best.wanted.is_empty() {
            eprintln!(
                "[plan] {}, reserving {} necks",
                best.evidence.reason,
                best.wanted.len()
            );
            let tracks = &best.board.segments[base_segs..];
            let vias = &best.board.vias[base_vias..];
            for neck in &mut necks {
                neck.held &= !neck.crossed(tracks, vias, &prepared.base);
            }
            necks.append(&mut best.wanted);
            let trial = match self.route_only(
                prepared,
                Attempt::First,
                Mode::Complete,
                polish,
                &necks,
            ) {
                Ok(trial) => trial,
                Err(error) => {
                    eprintln!("[plan] {error}");
                    break;
                }
            };
            if trial.fingerprint == best.fingerprint {
                // Copper did not move (e.g. a neck landed on an unroutable layer
                // or was not wide enough). Re-query `wanted_necks` with the new
                // neck in `taken` without burning a duplicate KiCad refill.
                best.route_seconds += trial.route_seconds;
                same_streak += 1;
                if same_streak >= 3 {
                    eprintln!("[plan] repeated copper after neck reservation; stopping retries");
                    break;
                }
                best.wanted = self.wanted_necks(
                    &best.board,
                    &best.evidence.checked,
                    &best.evidence.fills,
                    &reference,
                    prepared,
                    &necks,
                );
                continue;
            }
            same_streak = 0;
            if let Some(evidence) = state.rejected.get(&trial.fingerprint).cloned() {
                // Already verified and rejected earlier in this placement:
                // never spend another KiCad refill on a known cycle.
                let mut trial = trial;
                trial.route_seconds += best.route_seconds;
                cycle_hits += 1;
                if cycle_hits >= 2 {
                    best.route_seconds = trial.route_seconds;
                    eprintln!("[plan] cycling across already-verified copper; stopping retries");
                    break;
                }
                *best = self.rejected_from_evidence(trial, evidence, &reference, prepared);
                continue;
            }
            verified_retries += 1;
            state.retries_left -= 1;
            let prior_seconds = best.route_seconds;
            match self.verify_fresh(prepared, state, &reference, trial) {
                Ok(Outcome::Accepted(mut acc)) => {
                    acc.route_seconds += prior_seconds;
                    return Ok(Some(acc));
                }
                Ok(Outcome::Rejected(mut rej)) => {
                    rej.route_seconds += prior_seconds;
                    *best = *rej;
                }
                Err(error) if crate::drc::is_timeout_error(error.as_ref()) => return Err(error),
                Err(error) => {
                    eprintln!("[plan] {error}");
                    break;
                }
            }
        }
        best.necks = necks;
        Ok(None)
    }

    fn verify_and_retry(
        &mut self,
        prepared: &mut Prepared<'_>,
        state: &mut PlacementState,
        proposal: Proposal,
        retry_limit: usize,
        polish: bool,
    ) -> Result<StageResult> {
        let proposal_seconds = proposal.route_seconds;
        match self.verify_proposal(prepared, state, proposal) {
            Ok(Outcome::Accepted(acc)) => Ok(StageResult::Accepted(acc)),
            Ok(Outcome::Rejected(mut rej)) => {
                if retry_limit > 0
                    && let Some(acc) =
                        self.retry_pours(prepared, state, &mut rej, retry_limit, polish)?
                {
                    return Ok(StageResult::Accepted(acc));
                }
                Ok(StageResult::Rejected(rej))
            }
            Err(error) if crate::drc::is_timeout_error(error.as_ref()) => Err(error),
            Err(error) => {
                eprintln!("[plan] {error}");
                Ok(StageResult::Failed(proposal_seconds))
            }
        }
    }

    fn finish_unpolished(
        &mut self,
        prepared: &mut Prepared<'_>,
        state: &mut PlacementState,
        mut best: Rejected,
    ) -> Result<Accepted> {
        let tuned = |t: &Task| matches!(t.route, Route::Pair { .. } | Route::Bus { .. });
        // Tuning elsewhere only helps against opens; capture before pour retries, matching main.
        let fallback = if self.plan.remaining != Remaining::Keep {
            Some(Attempt::ReverseRemainder)
        } else {
            (best.evidence.checked.report.unconnected_count > 0
                && self.plan.tasks.iter().any(tuned))
            .then_some(Attempt::Retune)
        };
        let limit = state.retries_left;
        if let Some(acc) = self.retry_pours(prepared, state, &mut best, limit, false)? {
            return Ok(*acc);
        }
        if let Some(next) = fallback {
            let how = match next {
                Attempt::Retune => "alternate tuning locations",
                _ => "the unlisted nets in reverse order",
            };
            eprintln!("[plan] {}, trying {how}", best.evidence.reason);
            // Last-resort attempt never runs pre-screen or depends on prior necks.
            let mut routed = self.route_only(prepared, next, Mode::Complete, false, &[])?;
            routed.route_seconds += best.route_seconds;
            return match self.verify_proposal(prepared, state, routed)? {
                Outcome::Accepted(acc) => Ok(*acc),
                Outcome::Rejected(rej) => Err(rej.evidence.reason.clone().into()),
            };
        }
        Err(best.evidence.reason.clone().into())
    }

    fn attempt(&mut self, prepared: &mut Prepared<'_>) -> Result<Accepted> {
        let mut state = PlacementState::new();
        if self.plan.remaining == Remaining::Keep && prepared.has_strict_planes() {
            // Try strict inner-plane costs first so selective edits stay off
            // poured inner planes whenever outer/signal layers suffice.
            let strict_t0 = Instant::now();
            let strict_seconds = match self.route_only(
                prepared,
                Attempt::First,
                Mode::Complete,
                true,
                &[],
            ) {
                Ok(initial) => {
                    let (proposal, _) = self.prescreen(prepared, initial);
                    match self.verify_and_retry(prepared, &mut state, proposal, 1, true)? {
                        StageResult::Accepted(acc) => return Ok(*acc),
                        StageResult::Rejected(rej) => rej.route_seconds,
                        StageResult::Failed(secs) => secs,
                    }
                }
                Err(error) => {
                    eprintln!("[plan] {error}");
                    strict_t0.elapsed().as_secs_f64()
                }
            };
            eprintln!("[plan] relaxing inner-plane cost after strict rejection");
            prepared.set_plane_policy(super::PlanePolicy::Relaxed);
            let result = self.attempt_body(prepared, &mut state).map(|mut acc| {
                acc.route_seconds += strict_seconds;
                acc
            });
            if result.is_err() {
                prepared.set_plane_policy(super::PlanePolicy::Strict);
            }
            return result;
        }
        self.attempt_body(prepared, &mut state)
    }

    fn attempt_body(
        &mut self,
        prepared: &mut Prepared<'_>,
        state: &mut PlacementState,
    ) -> Result<Accepted> {
        // Speculatively try via reduction and pour pre-screening under one
        // shared placement budget. Identical pre-repair copper fingerprints
        // reuse immutable KiCad rejection evidence without another refill, and
        // typed KiCad timeouts stop immediately instead of looping.
        enum PlainStart {
            Reroute(f64),
            Verified(Box<Rejected>),
        }

        let start = match self.route_only(prepared, Attempt::First, Mode::Complete, true, &[]) {
            Ok(initial) => {
                let (proposal, unscreened) = self.prescreen(prepared, initial);
                let orig = if let Some(mut orig) = unscreened {
                    match self.verify_and_retry(
                        prepared,
                        state,
                        proposal,
                        POUR_RETRIES / 2,
                        true,
                    )? {
                        StageResult::Accepted(acc) => return Ok(*acc),
                        StageResult::Rejected(rej) => {
                            eprintln!(
                                "[plan] pre-screened route failed; verifying unscreened route"
                            );
                            orig.route_seconds += rej.route_seconds;
                            orig
                        }
                        StageResult::Failed(secs) => {
                            eprintln!("[plan] verifying unscreened route");
                            orig.route_seconds += secs;
                            orig
                        }
                    }
                } else {
                    proposal
                };
                if !orig.polished {
                    match self.verify_and_retry(prepared, state, orig, 0, false)? {
                        StageResult::Accepted(acc) => return Ok(*acc),
                        StageResult::Rejected(rej) => PlainStart::Verified(rej),
                        StageResult::Failed(secs) => PlainStart::Reroute(secs),
                    }
                } else {
                    match self.verify_and_retry(
                        prepared,
                        state,
                        orig,
                        Self::POLISHED_RETRIES,
                        true,
                    )? {
                        StageResult::Accepted(acc) => return Ok(*acc),
                        StageResult::Rejected(rej) => {
                            eprintln!("[plan] retrying without via reduction");
                            PlainStart::Reroute(rej.route_seconds)
                        }
                        StageResult::Failed(secs) => {
                            eprintln!("[plan] retrying without via reduction");
                            PlainStart::Reroute(secs)
                        }
                    }
                }
            }
            Err(error) => {
                eprintln!("[plan] {error}; retrying without via reduction");
                PlainStart::Reroute(0.)
            }
        };
        let plain = match start {
            PlainStart::Verified(rej) => *rej,
            PlainStart::Reroute(prior_seconds) => {
                let mut routed =
                    self.route_only(prepared, Attempt::First, Mode::Complete, false, &[])?;
                routed.route_seconds += prior_seconds;
                match self.verify_proposal(prepared, state, routed)? {
                    Outcome::Accepted(acc) => return Ok(*acc),
                    Outcome::Rejected(rej) => *rej,
                }
            }
        };
        self.finish_unpolished(prepared, state, plain)
    }
}

/// The caller supplies a private sibling project for refill, never the input.
pub fn run(input: &Path, spec: &Path, scratch: &Path, rounds: usize) -> Result<(Board, Value)> {
    let start = Instant::now();
    let plan = Plan::parse(&fs::read(spec)?)?;
    let source = Board::load(input)?;
    let baseline_kind = crate::drc::PlanInput::from(&source);
    let input_fills = if plan.remaining != Remaining::Route {
        source.saved_fills()
    } else {
        Vec::new()
    };
    let mut prepared = prepare(input, source, &plan, rounds)?;
    let original = prepared
        .board
        .footprints
        .iter()
        .map(|fp| (fp.x, fp.y))
        .collect::<Vec<_>>();
    let fills_state = super::islands::InputFills::new(&prepared.board, &input_fills);
    let mut runner = Runner {
        input,
        scratch,
        rounds,
        plan: &plan,
        baseline_kind,
        input_fills: fills_state,
        baseline: Baseline::Running(RunningBaseline::spawn(input)),
        stages: Stages::default(),
    };
    // Try fixed placement first. Never reuse old routes or search indices
    // after moving pads. An already verified solution needs no displacement.
    let retry = plan.shift_mm.map(|mm| (mm, prepared.board.clone()));
    let accepted = match runner.attempt(&mut prepared) {
        Ok(accepted) => accepted,
        Err(first) if crate::drc::is_timeout_error(first.as_ref()) => return Err(first),
        Err(first) => {
            let Some((mm, mut trial)) = retry else {
                return Err(first);
            };
            eprintln!("[plan] fixed placement failed: {first}");
            super::shift_passives(&mut trial, &prepared.base, &prepared.knobs, mm)?;
            if trial
                .footprints
                .iter()
                .zip(&original)
                .all(|(fp, &old)| (fp.x, fp.y) == old)
            {
                return Err(first);
            }
            prepared.board = trial;
            runner.input_fills = super::islands::InputFills::Stale;
            runner.attempt(&mut prepared)?
        }
    };
    let Accepted {
        mut board,
        seeded,
        route_seconds,
        stitches,
        mut checked,
        fills,
        tasks,
    } = accepted;
    if plan.remaining != Remaining::Keep
        && prepared.groups.is_empty()
        && !prepared.base.fitted_power_targets().is_empty()
    {
        let preserved: HashSet<&str> = plan
            .remaining
            .preserved()
            .iter()
            .map(String::as_str)
            .collect();
        let targets: super::widen::Targets = prepared
            .base
            .fitted_power_targets()
            .iter()
            .filter(|(name, _)| !preserved.contains(name.as_str()))
            .map(|(name, &width)| (name.clone(), width))
            .collect();
        if !targets.is_empty() {
            let widen_t0 = Instant::now();
            let widened = (|| -> Result<Option<(Board, super::super::planes::CheckedPlanes)>> {
                let fills = match fills {
                    Some(f) => f,
                    None => Board::load(scratch)?.saved_fills(),
                };
                let baseline = super::super::planes::CheckedPlanes {
                    checked: checked.clone(),
                    fills,
                };
                let (widened_board, final_planes, _) = super::widen::widen_with(
                    &board,
                    input,
                    &targets,
                    Some((&prepared.base, &baseline)),
                )?;
                let Some(planes) = final_planes else {
                    return Ok(None);
                };
                if matches!(plan.remaining, Remaining::RouteExcept(_)) {
                    let reference = runner.baseline.resolve(input, scratch, &board)?;
                    planes.checked.reject_new_findings(&reference)?;
                }
                Ok(Some((widened_board, planes)))
            })();
            match widened {
                Ok(Some((widened_board, final_planes))) => {
                    board = widened_board;
                    checked = final_planes.checked;
                }
                Ok(None) => {}
                Err(error) => {
                    eprintln!("[widen] post-fit power widening skipped: {error}");
                }
            }
            runner.stages.repair += widen_t0.elapsed().as_secs_f64();
        }
    }
    let moved: Vec<_> = board
        .footprints
        .iter()
        .zip(original)
        .filter(|(fp, old)| (fp.x, fp.y) != *old)
        .map(|(fp, old)| json!({"ref":fp.refdes,"before":old,"after":[fp.x,fp.y]}))
        .collect();
    let report = json!({"verified":true,"preserved_nets":plan.remaining.preserved(),"stitch_vias":stitches,"stages_seconds":runner.stages,"guided_routes":seeded,"tasks":tasks,"moved":moved,"drc":checked.report,"routing_seconds":route_seconds,"verified_seconds":start.elapsed().as_secs_f64()});
    Ok((board, report))
}
