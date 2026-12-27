//! Verified alternatives for fixed-placement, unrouted signal boards. A tree
//! produced here is only valid for export, never for a checkpoint or repair.
use super::*;
use crate::drc::{Checked, DrcReport, Refill, check_routes_until};
use std::path::Path as File;
use std::time::Duration;

mod access;
pub(super) mod polish;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Cost of the ordinary route is only comparable when it passed the same checks.
#[derive(serde::Serialize)]
pub struct Comparison {
    selected: Attempt,
    baseline: Option<Geometry>,
    result: Geometry,
}

#[derive(serde::Serialize)]
struct Geometry {
    vias: usize,
    trace_mm: f64,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Attempt {
    Original,
    FewerVias,
    PolishOriginal,
    Aligned,
    PadEnds,
    /// The same retries at the ordinary via price, for congested boards.
    AlignedOrdinary,
    PadEndsOrdinary,
}

impl Attempt {
    /// Negotiation cost of a layer change in mm of travel, if not ordinary.
    fn via_mm(self) -> Option<f64> {
        matches!(self, Self::FewerVias | Self::Aligned | Self::PadEnds).then_some(4.)
    }
}

struct Layout {
    board: Board,
    summary: OceanSummary,
    checked: Checked,
    mm: f64,
    attempt: Attempt,
}

impl Layout {
    fn geometry(&self) -> Geometry {
        Geometry {
            vias: self.board.vias.len(),
            trace_mm: self.mm,
        }
    }
}

fn length(tracks: &[TrackSegment]) -> f64 {
    tracks
        .iter()
        .map(|t| (t.x0 - t.x1).hypot(t.y0 - t.y1))
        .sum()
}

// A higher via price can still add transitions to an individual clock or
// pair. Name matching is a conservative fallback, not an electrical model.
pub(super) fn pair_nets(board: &Board, rules: &Rules) -> HashSet<u32> {
    let mut ids: HashSet<u32> = differential_pairs(board)
        .into_iter()
        .flat_map(|(a, b)| [a, b])
        .collect();
    ids.extend(rules.pairs.keys().copied());
    ids
}

pub(super) fn watched(board: &Board, rules: &Rules, protect: &[String]) -> HashSet<u32> {
    let mut ids = pair_nets(board, rules);
    for (&id, name) in &board.net_name_by_id {
        let upper = name.to_ascii_uppercase();
        if protect.contains(name)
            || name.ends_with(['+', '-'])
            || [
                "CLK", "SCK", "USB", "XTAL", "HDMI", "DDR", "MCLK", "ETH", "PCIE", "CSI", "MIPI",
            ]
            .iter()
            .any(|key| upper.contains(key))
        {
            ids.insert(id);
        }
    }
    ids
}

fn via_growth(before: &Board, after: &Board, protected: &HashSet<u32>) -> bool {
    let mut available = BTreeMap::<u32, usize>::new();
    for via in &before.vias {
        *available.entry(via.net_id).or_default() += 1;
    }
    for via in &after.vias {
        if protected.contains(&via.net_id) {
            let count = available.entry(via.net_id).or_default();
            if *count == 0 {
                return true;
            }
            *count -= 1;
        }
    }
    false
}

fn check(board: &mut Board, project: &File, timeout: Duration) -> Result<Checked> {
    let scratch = tempfile::tempdir()?;
    let path = scratch.path().join("trial.kicad_pcb");
    let project = project.with_extension("kicad_pro");
    if project.try_exists()? {
        std::fs::copy(project, path.with_extension("kicad_pro"))?;
    }
    board.save(&path)?;
    let refill = if board.doc.ast().zones.iter().any(|z| !z.has_keepout) {
        Refill::SaveBoard
    } else {
        Refill::ReportOnly
    };
    let checked = check_routes_until(&path, timeout, refill)?;
    if refill == Refill::SaveBoard {
        // KiCad rewrites the entire scratch project. Take only the fill cache
        // back into the source document; pending tracks and vias stay on Board.
        let filled = board.with_checked_fills(&Board::load(&path)?)?;
        std::fs::write(&path, filled)?;
        board.doc = Board::load(&path)?.doc;
    }
    Ok(checked)
}

struct Trials<'a> {
    input: &'a Board,
    unrouted: Checked,
    project: &'a File,
    watched: HashSet<u32>,
    start: Instant,
    deadline: Instant,
    rounds: usize,
}

impl Trials<'_> {
    fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }
    fn verify(
        &self,
        mut board: Board,
        summary: OceanSummary,
        attempt: Attempt,
    ) -> Result<Option<Layout>> {
        let timeout = if matches!(attempt, Attempt::Original) {
            crate::drc::default_timeout(self.project)
        } else {
            self.deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_secs(10))
        };
        let checked = check(&mut board, self.project, timeout)?;
        let clean = checked.clean_route_from(&self.unrouted);
        let mm = length(&board.segments);
        eprintln!(
            "[quality] {attempt:?} clean={clean} opens={} vias={} mm={mm:.3}",
            checked.report.unconnected_count,
            board.vias.len()
        );
        if let Some(count) = checked.report.by_type.get("isolated_copper") {
            eprintln!("[quality] rejected {attempt:?}: {count} isolated copper findings: {:?}", checked.island_counts());
        }
        Ok(clean.then_some(Layout {
            board,
            summary,
            checked,
            mm,
            attempt,
        }))
    }

    fn alternative(
        &self,
        base: &Rules,
        attempt: Attempt,
        baseline: Option<&Layout>,
    ) -> Result<Option<Layout>> {
        if self.expired() {
            eprintln!("[quality] skipped {attempt:?}: deadline reached");
            return Ok(None);
        }
        let started = Instant::now();
        let mut rules = base.clone();
        if matches!(attempt, Attempt::Aligned | Attempt::AlignedOrdinary) {
            if !access::align(self.input, &mut rules) {
                eprintln!("[quality] skipped {attempt:?}: no regular land rows");
                return Ok(None);
            }
            eprintln!("[quality] {attempt:?} pitch {:.4} mm", rules.pitch);
        }
        // Via cost is stored as physical length, so pitch alignment keeps the
        // same mm penalty automatically.
        rules.via_cost = attempt.via_mm().map_or(base.via_cost, ViaCost::Length);
        let Some(scope) = RoutingScope::for_board(self.input, &rules) else {
            return Ok(None);
        };
        let rules = scope.rules();
        let Some(mut solver) = Solver::new_in(self.input, &scope, Some(self.deadline)) else {
            return Ok(None);
        };
        let mut nets = requests(&solver.grid, self.input, rules);
        let leads = if matches!(attempt, Attempt::PadEnds | Attempt::PadEndsOrdinary) {
            let leads = access::leads(&solver, &mut nets);
            if leads.is_empty() {
                eprintln!("[quality] skipped {attempt:?}: no land needs a lead");
                return Ok(None);
            }
            solver.grid.freeze_leads(rules, &leads);
            leads
        } else {
            Vec::new()
        };
        // Every quality candidate must close all nets; fail fast before
        // spending 160 negotiation rounds when static traps remain.
        let trapped = nets
            .iter()
            .filter(|n| n.routable.len() < n.tasks.len())
            .count();
        if trapped > 0 {
            eprintln!("[quality] skipped {attempt:?}: {trapped} nets still statically trapped");
            return Ok(None);
        }
        solver.negotiate(&mut nets, self.rounds, &PlaneFeedback::default(), None);
        solver.straighten(&mut nets);
        solver.repair_forbidden_steps(&mut nets, None);
        let open = nets
            .iter()
            .filter(|n| {
                n.tasks.len() != n.route.paths.len() || n.conflicts(&solver.grid).next().is_some()
            })
            .count();
        if open > 0 {
            eprintln!("[quality] rejected {attempt:?}: {open} nets open or in conflict");
            return Ok(None);
        }
        if matches!(
            attempt,
            Attempt::FewerVias | Attempt::AlignedOrdinary | Attempt::PadEndsOrdinary
        ) && !self.expired()
        {
            let limit = baseline.map(|old| old.mm);
            polish::optimize(
                &mut solver,
                &mut nets,
                &self.watched,
                polish::Scope::SignalsOnly,
                polish::Topology::ExportOnly,
                polish::Policy::WholeBoard { limit },
            );
        }
        self.finish(solver, nets, leads, attempt, baseline, started)
    }

    // If the fresh route moved a protected net, try improving the legal
    // baseline in place instead. Rebuild only the discarded demand stamps.
    fn polish_original(
        &self,
        rules: &Rules,
        mut nets: Vec<Net>,
        baseline: &Layout,
    ) -> Result<Option<Layout>> {
        if self.expired() {
            return Ok(None);
        }
        let started = Instant::now();
        let Some(scope) = RoutingScope::for_board(self.input, rules) else {
            return Ok(None);
        };
        let Some(mut solver) = Solver::new_in(self.input, &scope, Some(self.deadline)) else {
            return Ok(None);
        };
        for n in &mut nets {
            if n.route.paths.len() != n.tasks.len() {
                return Ok(None);
            }
            n.route = solver.stamp_paths(n.id, std::mem::take(&mut n.route.paths));
            n.route.occupy(&mut solver.grid, true);
        }
        polish::optimize(
            &mut solver,
            &mut nets,
            &self.watched,
            polish::Scope::SignalsOnly,
            polish::Topology::ExportOnly,
            polish::Policy::WholeBoard {
                limit: Some(baseline.mm),
            },
        );
        self.finish(
            solver,
            nets,
            Vec::new(),
            Attempt::PolishOriginal,
            Some(baseline),
            started,
        )
    }

    fn finish(
        &self,
        solver: Solver<'_>,
        nets: Vec<Net>,
        leads: Vec<TrackSegment>,
        attempt: Attempt,
        baseline: Option<&Layout>,
        started: Instant,
    ) -> Result<Option<Layout>> {
        if nets
            .iter()
            .any(|n| n.conflicts(&solver.grid).next().is_some())
        {
            return Ok(None);
        }
        let mut board = self.input.clone();
        let summary = emit_with_leads(
            &mut board,
            &solver.grid,
            solver.rules,
            &nets,
            started,
            leads,
        );
        drop(solver);
        if let Some(old) = baseline
            && (board.vias.len() >= old.board.vias.len()
                || length(&board.segments) > 1.05 * old.mm
                || via_growth(&old.board, &board, &self.watched))
        {
            eprintln!("[quality] rejected {attempt:?}: via or length budget");
            return Ok(None);
        }
        if baseline.is_some() && self.expired() {
            eprintln!("[quality] rejected {attempt:?}: deadline reached before verification");
            return Ok(None);
        }
        let candidate = self.verify(board, summary, attempt)?;
        if let (Some(old), Some(new)) = (baseline, &candidate) {
            if new.checked.new_findings(&old.checked).next().is_some() {
                eprintln!("[quality] rejected {attempt:?}: new KiCad finding");
                return Ok(None);
            }
            if let Some((id, layer)) = super::super::planes::split_or_lost(
                &old.board.saved_fills(), &new.board.saved_fills(),
            ) {
                eprintln!("[quality] rejected {attempt:?}: split or lost zone {id} on {layer}");
                return Ok(None);
            }
        }
        Ok(candidate)
    }
}

/// Produce a clean board or leave the caller's input untouched. Only try
/// pad-access alternatives when ordinary negotiation could not close it.
pub fn route(
    board: &mut Board,
    rules: &Rules,
    project: &File,
    rounds: usize,
    protect: &[String],
) -> Result<(OceanSummary, DrcReport, Comparison)> {
    if !board.segments.is_empty()
        || !board.vias.is_empty()
        || !board.doc.ast().arcs.is_empty()
        || project.with_extension("kicad_dru").try_exists()?
        || rules.pair_gap.is_some()
    {
        return Err("quality routing requires an unrouted board without custom rules or explicit pair fitting".into());
    }
    for name in protect {
        if !board.net_name_by_id.values().any(|n| n == name) {
            return Err(format!("unknown protected net {name}").into());
        }
    }
    let start = Instant::now();
    // Keep total quality-mode optimization and retries bounded. A verified
    // clean baseline is always returned even if optional optimization expires.
    let mut original = board.clone();
    let timeout = crate::drc::default_timeout(project);
    let trials = Trials {
        unrouted: check(&mut original, project, timeout)?,
        input: board,
        project,
        start,
        deadline: start + timeout,
        rounds: rounds.clamp(1, 1000),
        watched: watched(board, rules, protect),
    };
    let (summary, nets) = solve(
        &mut original,
        rules,
        trials.rounds,
        Run::Quality,
        &custom::Spacing::default(),
    )
    .ok_or("unsupported layer stack or grid too large")?;
    let old = trials.verify(original, summary, Attempt::Original)?;
    let baseline = old.as_ref().map(Layout::geometry);
    let mut selected = if let Some(original) = old {
        let alternative = if original.board.vias.is_empty() {
            Ok(None)
        } else {
            trials
                .alternative(rules, Attempt::FewerVias, Some(&original))
                .and_then(|candidate| match candidate {
                    Some(layout) => Ok(Some(layout)),
                    None => trials.polish_original(rules, nets, &original),
                })
        };
        match alternative {
            Ok(Some(layout)) => layout,
            Ok(None) => original,
            Err(err) => {
                eprintln!("[quality] keeping verified original: {err}");
                original
            }
        }
    } else {
        drop(nets);
        let mut recovered = None;
        // Try ordinary via pricing first so congested recoveries converge
        // quickly, then polish if clean; keep 4 mm via retries as fallback.
        for attempt in [
            Attempt::AlignedOrdinary,
            Attempt::PadEndsOrdinary,
            Attempt::Aligned,
            Attempt::PadEnds,
        ] {
            if trials.expired() {
                eprintln!("[quality] stopping retries: deadline reached");
                break;
            }
            match trials.alternative(rules, attempt, None) {
                Ok(Some(layout)) => {
                    recovered = Some(layout);
                    break;
                }
                Ok(None) => {}
                // One failed KiCad run must not skip the remaining retries.
                Err(err) => eprintln!("[quality] {attempt:?} failed: {err}"),
            }
        }
        recovered.ok_or("no quality candidate passed KiCad verification")?
    };
    eprintln!("[quality] selected {:?}", selected.attempt);
    selected.summary.total_ms = trials.start.elapsed().as_secs_f64() * 1000.;
    let comparison = Comparison {
        selected: selected.attempt,
        baseline,
        result: selected.geometry(),
    };
    *board = selected.board;
    Ok((selected.summary, selected.checked.report, comparison))
}
