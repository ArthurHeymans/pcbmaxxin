//! Ordered, explicit routing contracts. Previously accepted groups become
//! fixed copper. Nothing is published until the exported board passes KiCad.
use super::{Board, Goal, Knobs, Net, PlaneFeedback, Rules, Solver, selected_requests};
use pcbmaxxin_core::metrics::{PairMetrics, net_reference_coverage};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashSet, fs, path::Path, time::Instant};

pub(super) mod guide;
mod pair;
mod tune;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    remaining: Remaining,
    tasks: Vec<Task>,
    shift_mm: Option<f64>,
    #[serde(default)]
    guide: guide::Guide,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Remaining {
    Keep,
    Route,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Task {
    route: Route,
    width_mm: Option<f64>,
    via: Option<[f64; 2]>,
    #[serde(default)]
    layers: Vec<String>,
    reference: Option<Reference>,
    max_vias: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    net: String,
    min_percent: f64,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Route {
    Signal {
        net: String,
    },
    Pair {
        nets: [String; 2],
        gap_mm: f64,
        max_skew_mm: f64,
        #[serde(default)]
        min_parallel_percent: f64,
    },
    Bus {
        nets: Vec<String>,
        max_skew_mm: f64,
    },
    Power {
        net: String,
    },
}

impl Route {
    fn names(&self) -> &[String] {
        match self {
            Self::Signal { net } | Self::Power { net } => std::slice::from_ref(net),
            Self::Pair { nets, .. } => nets,
            Self::Bus { nets, .. } => nets,
        }
    }
}

fn resolve(board: &Board, name: &str) -> Result<u32> {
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
        let mut knobs = Knobs::default();
        let r = &mut knobs.route;
        r.trace_width_mm = self.width_mm.unwrap_or(base.width);
        r.clearance_mm = base.clearance;
        [r.via_diameter_mm, r.via_drill_mm] = self.via.unwrap_or([base.diameter, base.drill]);
        Rules::for_project(board, &knobs, project, base.pitch, true)
    }

    fn measure(&self, board: &Board) -> Result<Value> {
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
        }
        if let Some(reference) = &self.reference {
            let mut coverage = vec![];
            for name in names {
                if name == &reference.net {
                    return Err("a net cannot reference itself".into());
                }
                let ids = HashSet::from([resolve(board, name)?]);
                let c = net_reference_coverage(board, &reference.net, &ids).ok_or_else(|| {
                    format!("{name}: no measurable adjacent {} fill", reference.net)
                })?;
                let pct = 100. * c.backed_mm / c.sampled_mm;
                if !(0.0..=100.0).contains(&reference.min_percent) || pct < reference.min_percent {
                    return Err(format!(
                        "{name}: {:.2}% adjacent {} coverage, need {}%",
                        pct, reference.net, reference.min_percent
                    )
                    .into());
                }
                coverage.push(pct);
            }
            out["reference_percent"] = json!(coverage);
        }
        Ok(out)
    }
}

fn group(
    board: &mut Board,
    rules: &Rules,
    task: Option<&Task>,
    ids: &HashSet<u32>,
    rounds: usize,
    plan: &Plan,
    placement: tune::Placement,
) -> Result<usize> {
    let mut solver =
        Solver::new(board, rules).ok_or("unsupported layer stack or grid too large")?;
    let layers = task.map_or(&[][..], |t| &t.layers[..]);
    for layer in layers {
        if !solver.grid.layers.contains(layer) {
            return Err(format!("unavailable signal layer {layer}").into());
        }
    }
    solver.grid.freeze(board, rules, layers);
    let mut nets = selected_requests(&solver.grid, board, rules, |id| {
        ids.contains(&id) == task.is_some()
    });
    if let Some(t) = task {
        if nets.len() != ids.len() {
            return Err(format!("{:?}: no routable terminal pair", t.route.names()).into());
        }
        for n in &nets {
            if !matches!(t.route, Route::Power { .. })
                && n.tasks.iter().any(|j| matches!(j.goal, Goal::Plane))
            {
                return Err("use a power task for plane connections".into());
            }
            if matches!(t.route, Route::Bus { .. }) && n.tasks.len() != 1 {
                return Err("bus members must each have two terminals".into());
            }
        }
    }
    let mut seeded = 0;
    if let Some(Task {
        route: Route::Pair { gap_mm, .. },
        ..
    }) = task
    {
        pair::route(&mut solver, &mut nets, *gap_mm)?;
    } else {
        seeded = guide::seed(&mut solver, &mut nets, plan.guide)?;
        solver.negotiate(&mut nets, rounds, &PlaneFeedback::default(), None);
        if seeded > 0 && nets.iter().any(|n| n.tasks.len() != n.route.paths.len()) {
            eprintln!(
                "[guide] incomplete with {seeded} seeds; retrying the group without guidance"
            );
            // No topology, history or demand from the guided attempt may
            // affect the control. Static copper and pad access are identical.
            for cells in solver.grid.banks_mut() {
                for c in cells {
                    c.demand = 0;
                    c.history = 0;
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
    }
    if let Some(Route::Pair { max_skew_mm, .. } | Route::Bus { max_skew_mm, .. }) =
        task.map(|t| &t.route)
    {
        let coupled = task.is_some_and(|t| matches!(t.route, Route::Pair { .. }));
        tune::match_lengths(&mut solver, &mut nets, *max_skew_mm, coupled, placement);
    }
    if plan.remaining == Remaining::Route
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
    let mut tracks = Vec::new();
    let mut vias = Vec::new();
    for n in &nets {
        if n.conflicts(&solver.grid).next().is_some() || n.route.paths.len() != n.tasks.len() {
            return Err(format!(
                "no complete, legal route for {}",
                board.net_name_by_id[&n.id]
            )
            .into());
        }
        let mut edges = super::Edges::new(&n.route.paths);
        for path in &n.route.paths {
            path.emit(
                n.id,
                &solver.grid,
                rules,
                &mut tracks,
                &mut vias,
                &mut edges,
            );
        }
    }
    board.append_routes(tracks, vias);
    Ok(seeded)
}

/// The caller supplies a private sibling project for refill, never the input.
pub fn run(input: &Path, spec: &Path, scratch: &Path, rounds: usize) -> Result<(Board, Value)> {
    let start = Instant::now();
    let plan: Plan = serde_json::from_slice(&fs::read(spec)?)?;
    if !(1..=1000).contains(&rounds) || (plan.tasks.is_empty() && plan.remaining == Remaining::Keep)
    {
        return Err("need 1..1000 rounds and at least one routing target".into());
    }
    let mut board = Board::load(input)?;
    let mut knobs = Knobs::default();
    knobs.infer_from_board(&board, input);
    let base = Rules::for_project(&board, &knobs, input, 0.25, false)?;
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
        if matches!(&t.route, Route::Bus { nets, .. } if nets.len() < 2) {
            return Err("a bus requires at least two members".into());
        }
        if let Route::Pair { max_skew_mm, .. } | Route::Bus { max_skew_mm, .. } = t.route
            && max_skew_mm < 0.
        {
            return Err("max_skew_mm must be non-negative".into());
        }
        let mut ids = HashSet::new();
        for name in t.route.names() {
            let id = resolve(&board, name)?;
            if !selected.insert(id) {
                return Err(format!("net {name} specified twice").into());
            }
            ids.insert(id);
        }
        groups.push((t, ids, t.rules(&board, &base, input)?));
    }
    if let Some(mm) = plan.shift_mm
        && !(mm > 0. && mm <= 1.)
    {
        return Err("shift_mm must be in (0, 1]".into());
    }
    let original = board
        .footprints
        .iter()
        .map(|fp| (fp.x, fp.y))
        .collect::<Vec<_>>();
    match plan.remaining {
        Remaining::Keep => {
            if plan.shift_mm.is_some() {
                return Err("cannot move parts with retained copper".into());
            }
            board.strip_nets(&selected)?;
        }
        Remaining::Route => {
            let all = board.nets.iter().map(|n| n.id).collect();
            board.strip_nets(&all)?;
        }
    }
    // Running KiCad in the source directory can create local project state.
    fs::copy(input, scratch)?;
    let before = crate::drc::check(scratch, false)?;
    let route = |board: &mut Board, placement| -> Result<_> {
        let routing = Instant::now();
        let mut seeded = 0;
        let initial = (board.segments.len(), board.vias.len());
        for (task, ids, rules) in &groups {
            seeded += group(board, rules, Some(task), ids, rounds, &plan, placement)?;
        }
        if plan.remaining == Remaining::Route {
            seeded += group(board, &base, None, &selected, rounds, &plan, placement)?;
        }
        if (board.segments.len(), board.vias.len()) == initial {
            return Err("no copper routed".into());
        }
        let route_seconds = routing.elapsed().as_secs_f64();
        board.save(scratch)?;
        let mut checked = crate::drc::refill_copy(scratch)?;
        // Never allow plane repair to touch preserved copper or a named net.
        if plan.remaining == Remaining::Route
            && groups.is_empty()
            && (checked.report.unconnected_count != 0 || !checked.thermals.is_empty())
        {
            super::super::planes::repair_checked(board, input, &knobs)?;
            board.save(scratch)?;
            checked = crate::drc::refill_copy(scratch)?;
        }
        Ok((seeded, route_seconds, checked))
    };
    let attempt = |board: &mut Board| -> Result<_> {
        let try_other_end = plan.remaining == Remaining::Keep
            && plan
                .tasks
                .iter()
                .any(|t| matches!(t.route, Route::Pair { .. } | Route::Bus { .. }));
        let retry = try_other_end.then(|| board.clone());
        let (mut seeded, mut route_seconds, mut checked) = route(board, tune::Placement::First)?;
        if checked.report.unconnected_count > 0
            && let Some(mut other) = retry
        {
            eprintln!(
                "[plan] {} opens after refill, trying alternate tuning locations",
                checked.report.unconnected_count
            );
            let (count, elapsed, report) = route(&mut other, tune::Placement::Opposite)?;
            route_seconds += elapsed;
            seeded = count;
            checked = report;
            *board = other;
        }
        checked.validate_against(&before)?;
        let refilled = Board::load(scratch)?;
        let tasks = plan
            .tasks
            .iter()
            .map(|t| t.measure(&refilled))
            .collect::<Result<Vec<_>>>()?;
        Ok((seeded, route_seconds, checked.report, tasks))
    };
    // Try fixed placement first. Never reuse old routes or search indices
    // after moving pads. An already verified solution needs no displacement.
    let retry = plan.shift_mm.map(|mm| (mm, board.clone()));
    let (seeded, route_seconds, drc, tasks) = match attempt(&mut board) {
        Ok(report) => report,
        Err(first) => {
            let Some((mm, mut trial)) = retry else {
                return Err(first);
            };
            eprintln!("[plan] fixed placement failed: {first}");
            super::shift_passives(&mut trial, &base, &knobs, mm)?;
            if trial
                .footprints
                .iter()
                .zip(&original)
                .all(|(fp, &old)| (fp.x, fp.y) == old)
            {
                return Err(first);
            }
            let result = attempt(&mut trial)?;
            board = trial;
            result
        }
    };
    let moved: Vec<_> = board
        .footprints
        .iter()
        .zip(original)
        .filter(|(fp, old)| (fp.x, fp.y) != *old)
        .map(|(fp, old)| json!({"ref":fp.refdes,"before":old,"after":[fp.x,fp.y]}))
        .collect();
    let report = json!({"guided_routes":seeded,"tasks":tasks,"moved":moved,"drc":drc,"routing_seconds":route_seconds,"verified_seconds":start.elapsed().as_secs_f64()});
    Ok((board, report))
}
