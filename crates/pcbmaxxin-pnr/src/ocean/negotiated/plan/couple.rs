//! Declared differential pairs, routed jointly at their class's width and gap.
//! `route_pairs` lays them on an empty board and routes the rest around them.
//! `couple` works on complete copper: it takes one pair at a time and may move
//! neighbours, but an edit survives only if KiCad reports no new finding.
use super::{
    Attempt, Mode, Pass, Plan, Prepared, Remaining, Route, Rules, Stages, Task, group,
    prepare_with, ribbon::Ribbon,
};
use crate::ocean::OceanSummary;
use crate::ocean::negotiated::Targets;
use crate::ocean::planes::{CheckedPlanes, reload, repair_checked, verify_local};
use pcbmaxxin_core::{
    Board, Knobs, TrackSegment, Via, metrics::PairMetrics, metrics::differential_pairs,
};
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Edge gap error still counted as coupled.
const TOLERANCE_MM: f64 = 0.01;
/// Leave pairs alone that already hold their gap this well.
const GOOD_PERCENT: f64 = 50.;
/// Smallest improvement worth disturbing accepted copper for.
const GAIN_PERCENT: f64 = 5.;
/// Allowed length difference when the routed pair was already closer.
const SKEW_MM: f64 = 1.;
/// Looser limit while laying pairs first. Two independent legs do worse.
const FIRST_SKEW_MM: f64 = 2.5;
/// Release other nets within these distances of a pair routed separately,
/// one pass per entry. Pairs laid first already had an empty board.
const REACH_MM: [f64; 3] = [0., 1., 3.];
const MAX_RELEASED: usize = 32;
/// Whole-board reroutes to try when pairs block other connections.
const MAX_RETREATS: usize = 4;

/// One declared pair, measured on the board that is exported.
#[derive(Debug, serde::Serialize)]
pub struct Coupled {
    pub nets: [String; 2],
    pub gap_mm: f64,
    pub width_mm: f64,
    /// Before `couple`, on a board that was already routed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before: Option<Fit>,
    pub after: Fit,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Fit {
    /// Share of both legs' length running parallel at the declared gap.
    pub coupled_percent: f64,
    /// Share of both legs' length at the declared pair width.
    pub at_width_percent: f64,
    pub skew_mm: f64,
    pub vias: [usize; 2],
}

pub struct PairRoute {
    pub board: Board,
    pub summary: OceanSummary,
    pub pairs: Vec<Coupled>,
}

/// How the caller resolved the project for a new route.
pub struct Resolved {
    pub knobs: Knobs,
    pub rules: Rules,
    /// Nets the caller will `widen` afterwards.
    pub targets: Targets,
}

struct Pair {
    ids: [u32; 2],
    names: [String; 2],
    class: String,
    gap: f64,
    width: f64,
}

impl Fit {
    fn vias(&self) -> usize {
        self.vias.iter().sum()
    }
    fn settled(&self) -> bool {
        self.coupled_percent >= GOOD_PERCENT && self.at_width_percent > 99.9
    }
}

impl Pair {
    fn fit(&self, board: &Board) -> Fit {
        let band = Ribbon {
            tolerance_mm: TOLERANCE_MM,
            min_percent: 0.,
            max_uncoupled_mm: None,
        }
        .band(self.gap);
        let m = PairMetrics::in_band(board, self.ids, &board.segments, &board.vias, band);
        let [a, b] = m.trace_mm;
        let total = (a + b).max(1e-9);
        // Rounding can leave a sum just above its total, or at -0.
        let percent = |mm: f64| (100. * mm / total).min(100.) + 0.;
        let at_width: f64 = board
            .segments
            .iter()
            .filter(|s| self.ids.contains(&s.net_id) && (s.width - self.width).abs() < 1e-6)
            .map(|s| (s.x1 - s.x0).hypot(s.y1 - s.y0))
            .sum();
        Fit {
            coupled_percent: percent(m.parallel_mm.iter().sum()),
            at_width_percent: percent(at_width),
            skew_mm: (a - b).abs(),
            vias: m.vias,
        }
    }
}

struct Input {
    board: Board,
    knobs: Knobs,
    rules: Rules,
    pairs: Vec<Pair>,
}

impl Input {
    fn new(
        board: &Board,
        project: &Path,
        resolved: Resolved,
        classes: &[String],
        rounds: usize,
    ) -> Result<Self> {
        if !(1..=1000).contains(&rounds) {
            return Err("need 1..1000 rounds".into());
        }
        let Resolved {
            knobs,
            rules,
            targets,
        } = resolved;
        // Net selection needs original records, not a routed board in memory.
        let board = reload(board, project)?;
        let pairs = declared(&board, &rules, classes)?;
        if let Some(net) = pairs
            .iter()
            .flat_map(|p| &p.names)
            .find(|n| targets.contains_key(*n))
        {
            return Err(
                format!("{net}: widening a pair would undo its gap; taper another class").into(),
            );
        }
        Ok(Self {
            board,
            knobs,
            rules,
            pairs,
        })
    }
}

/// Every differential pair with both nets in one of the named classes.
fn declared(board: &Board, rules: &Rules, classes: &[String]) -> Result<Vec<Pair>> {
    let mut pairs = Vec::new();
    let pads = |net| {
        board
            .footprints
            .iter()
            .flat_map(|fp| &fp.pads)
            .filter(|p| p.net_id == net)
            .count()
    };
    // A class pattern can also match the unused pins of a connector.
    for (a, b) in differential_pairs(board)
        .into_iter()
        .filter(|&(a, b)| pads(a) > 1 && pads(b) > 1)
    {
        let Some(class) = rules.pair_class(a, b).filter(|c| classes.contains(&c.name)) else {
            continue;
        };
        let (Some(gap), Some(width)) = (class.gap, class.width) else {
            return Err(format!("class {:?} declares no pair width and gap", class.name).into());
        };
        pairs.push(Pair {
            ids: [a, b],
            names: [a, b].map(|id| board.net_name_by_id[&id].clone()),
            class: class.name.clone(),
            gap,
            width,
        });
    }
    match classes
        .iter()
        .find(|name| !pairs.iter().any(|p| p.class == **name))
    {
        Some(name) => Err(format!("no differential pair has both nets in class {name:?}").into()),
        None => Ok(pairs),
    }
}

/// Nets with straight tracks near the pair that a signal group can reroute.
/// Nets with pours, locked or unassigned copper stay put, and so does every
/// other differential pair: a signal group would undo its geometry.
fn neighbours(board: &Board, pair: &Pair, fixed: &HashSet<u32>, reach: f64) -> Vec<String> {
    let own: Vec<_> = board
        .segments
        .iter()
        .filter(|s| pair.ids.contains(&s.net_id))
        .collect();
    let near: HashSet<u32> = board
        .segments
        .iter()
        .filter(|s| !pair.ids.contains(&s.net_id) && !fixed.contains(&s.net_id))
        .filter(|s| {
            own.iter().any(|o| {
                crate::ocean::seg_seg_dist((s.x0, s.y0), (s.x1, s.y1), (o.x0, o.y0), (o.x1, o.y1))
                    < reach
            })
        })
        .map(|s| s.net_id)
        .collect();
    let mut names: Vec<_> = near
        .iter()
        .filter_map(|id| board.net_name_by_id.get(id).cloned())
        .collect();
    names.sort();
    names
}

fn task(route: Route) -> Task {
    Task {
        route,
        width_mm: None,
        via: None,
        layers: vec![],
        reference: None,
        microstrip: None,
        timing: None,
        max_vias: None,
        priority: 0,
        prefer_layers: vec![],
        via_cost: None,
        corridor_mm: None,
    }
}

fn joint(pair: &Pair, max_skew_mm: f64, min_percent: f64) -> Task {
    task(Route::Pair {
        nets: pair.names.clone(),
        gap_mm: pair.gap,
        max_skew_mm,
        min_parallel_percent: 0.,
        ribbon: Some(Ribbon {
            tolerance_mm: TOLERANCE_MM,
            min_percent,
            max_uncoupled_mm: None,
        }),
        equal_vias: false,
    })
}

fn plan(remaining: Remaining, tasks: Vec<Task>) -> Plan {
    Plan {
        remaining,
        tasks,
        stitch_nets: vec![],
        shift_mm: None,
        guide: Default::default(),
    }
}

/// Route one pair and its released neighbours without consulting KiCad.
fn propose(
    input: &Input,
    project: &Path,
    board: &Board,
    (pair, now): (&Pair, Fit),
    released: &[String],
    rounds: usize,
) -> Result<Board> {
    let gain = if now.at_width_percent > 99.9 {
        GAIN_PERCENT
    } else {
        0.
    };
    let mut tasks = vec![joint(
        pair,
        now.skew_mm.max(SKEW_MM),
        (now.coupled_percent + gain).min(100.),
    )];
    match released {
        [] => {}
        [net] => tasks.push(task(Route::Signal { net: net.clone() })),
        nets => tasks.push(task(Route::Group {
            nets: nets.to_vec(),
        })),
    }
    let plan = plan(Remaining::Keep, tasks);
    let mut prepared = prepare_with(
        project,
        board.clone(),
        &plan,
        rounds,
        input.knobs.clone(),
        input.rules.clone(),
    )?;
    prepared.route(
        &mut Pass {
            rounds,
            plan: &plan,
            attempt: Attempt::First,
            stages: &mut Stages::default(),
            mode: Mode::Complete,
            polish: true,
            necks: &[],
        },
        None,
    )?;
    // Retained arcs are search obstacles on the working board. Drop them, so
    // that both sides of a comparison measure the same kind of copper.
    reload(&prepared.board, project)
}

/// Refill the candidate, tying any pour islands it cut loose back in. `None`
/// if KiCad reports something new.
fn verify(
    board: &mut Board,
    project: &Path,
    knobs: &Knobs,
    before: &CheckedPlanes,
) -> Result<std::result::Result<CheckedPlanes, String>> {
    let mut state = verify_local(board, project)?;
    let nets: HashSet<_> = state
        .checked
        .islands_above(Some(&before.checked))
        .map(|i| i.net.clone())
        .collect();
    if !nets.is_empty() && board.doc.ast().arcs.is_empty() {
        state.stitch_selected(board, project, knobs, &Vec::from_iter(nets))?;
    }
    if let Some(finding) = state.checked.new_blocking(&before.checked) {
        return Ok(Err(finding));
    }
    let warning = state.checked.new_findings(&before.checked).next();
    Ok(match warning {
        Some((kind, items)) => Err(format!("new {kind}: {}", items.join(", "))),
        None => Ok(state),
    })
}

/// Bring declared pairs closer to their class's width and gap, one by one.
fn improve(
    input: &Input,
    project: &Path,
    mut board: Board,
    mut state: CheckedPlanes,
    reaches: &[f64],
    rounds: usize,
) -> Result<Board> {
    // Find locked legs and teardrops now, not as a failure of every attempt.
    let legs = input.pairs.iter().flat_map(|p| p.ids).collect();
    board.clone().strip_nets(&legs)?;
    let paired: Vec<u32> = differential_pairs(&board)
        .into_iter()
        .flat_map(|(a, b)| [a, b])
        .collect();
    for &reach in reaches {
        for pair in &input.pairs {
            let now = pair.fit(&board);
            if now.settled() {
                continue;
            }
            let locked_tracks = board.locked_segments();
            let locked_vias = board.locked_vias();
            let fixed = paired
                .iter()
                .copied()
                .chain(board.copper_zone_nets.iter().copied())
                .chain(locked_tracks.iter().map(|&i| board.segments[i].net_id))
                .chain(locked_vias.iter().map(|&i| board.vias[i].net_id))
                .chain([0])
                .collect();
            let released = neighbours(&board, pair, &fixed, reach);
            if released.len() > MAX_RELEASED || (reach > 0. && released.is_empty()) {
                continue;
            }
            let name = &pair.names[0];
            let mut trial = match propose(input, project, &board, (pair, now), &released, rounds) {
                Ok(trial) => trial,
                Err(e) => {
                    eprintln!("[couple] {name}: kept, {e}");
                    continue;
                }
            };
            let next = pair.fit(&trial);
            // One joint layer change is a fair price for coupling.
            if next.vias() > now.vias() + 2 {
                eprintln!(
                    "[couple] {name}: kept, {:?} vias instead of {:?}",
                    next.vias, now.vias
                );
                continue;
            }
            match verify(&mut trial, project, &input.knobs, &state)? {
                Ok(checked) => {
                    eprintln!(
                        "[couple] {name}: {:.0}% -> {:.0}% at {} mm, moved {} other nets",
                        now.coupled_percent,
                        next.coupled_percent,
                        pair.gap,
                        released.len()
                    );
                    (board, state) = (reload(&trial, project)?, checked);
                }
                Err(finding) => eprintln!("[couple] {name}: kept, {finding}"),
            }
        }
    }
    Ok(board)
}

/// Improve the pairs of the named net classes on an already routed board. A
/// pair that cannot improve keeps its routed copper.
pub fn couple(
    input: &Board,
    project: &Path,
    classes: &[String],
    rounds: usize,
) -> Result<(Board, Vec<Coupled>)> {
    let mut knobs = Knobs::default();
    knobs.infer_from_board(input, project);
    let rules = Rules::for_routed(input, &knobs, project)?;
    let input = Input::new(
        input,
        project,
        Resolved {
            knobs,
            rules,
            targets: Targets::new(),
        },
        classes,
        rounds,
    )?;
    let state = verify_local(&input.board, project)?;
    let board = improve(
        &input,
        project,
        input.board.clone(),
        state,
        &REACH_MM,
        rounds,
    )?;
    let report = report(&input.pairs, Some(&input.board), &board);
    Ok((board, report))
}

fn report(pairs: &[Pair], before: Option<&Board>, after: &Board) -> Vec<Coupled> {
    pairs
        .iter()
        .map(|p| Coupled {
            nets: p.names.clone(),
            gap_mm: p.gap,
            width_mm: p.width,
            before: before.map(|board| p.fit(board)),
            after: p.fit(after),
        })
        .collect()
}

/// Joint copper of one pair, before the rest of the board is routed.
struct Laid {
    ids: [u32; 2],
    name: String,
    tracks: Vec<TrackSegment>,
    vias: Vec<Via>,
    connected: usize,
}

impl Laid {
    fn distance(&self, points: &[(f64, f64)]) -> f64 {
        points
            .iter()
            .flat_map(|&p| {
                self.tracks
                    .iter()
                    .map(move |s| crate::ocean::pt_seg_dist(p, (s.x0, s.y0), (s.x1, s.y1)))
            })
            .fold(f64::INFINITY, f64::min)
    }
}

struct Candidate {
    board: Board,
    state: CheckedPlanes,
    connected: usize,
    missing: usize,
}

/// Lay every pair that finds a joint path on the empty board.
fn lay(prepared: &Prepared<'_>, pairs: &[&Pair], pass: &mut Pass<'_>) -> Vec<Laid> {
    let mut laid: Vec<Laid> = Vec::new();
    let mut board = prepared.board.clone();
    for ((task, ids, rules), pair) in prepared.groups.iter().zip(pairs) {
        let (s, v) = (board.segments.len(), board.vias.len());
        let mut trial = board.clone();
        let routed = match group(&mut trial, rules, Some(task), ids, pass) {
            Ok(routed) => routed,
            Err(e) => {
                eprintln!("[couple] {}: routed separately, {e}", pair.names[0]);
                continue;
            }
        };
        laid.push(Laid {
            ids: pair.ids,
            name: pair.names[0].clone(),
            tracks: trial.segments[s..].to_vec(),
            vias: trial.vias[v..].to_vec(),
            connected: routed.connected,
        });
        board = trial;
    }
    laid
}

/// Route the declared pairs before anything else. When a connection stays
/// open, the pair nearest to it gives way and is routed as plain signals,
/// unless `keep` holds on to every pair and accepts the first result. Then a
/// rest that cannot be routed is an error, not a reason to drop the pairs.
/// Returns the board with the fewest opens, or `None` if no pair stayed.
fn pairs_first(
    input: &Input,
    project: &Path,
    rounds: usize,
    keep: bool,
) -> Result<Option<Candidate>> {
    // Short pairs have the fewest ways around an obstacle.
    let span = |pair: &Pair| {
        let pads: Vec<_> = input
            .board
            .footprints
            .iter()
            .flat_map(|fp| {
                fp.pads
                    .iter()
                    .filter(|p| p.net_id == pair.ids[0])
                    .map(|p| fp.pad_world_pos(p))
            })
            .collect();
        pads.iter()
            .flat_map(|p| pads.iter().map(move |q| (p.0 - q.0).hypot(p.1 - q.1)))
            .fold(0., f64::max)
    };
    let mut pairs: Vec<_> = input.pairs.iter().collect();
    pairs.sort_by(|a, b| span(a).total_cmp(&span(b)));
    let plan = plan(
        Remaining::Route,
        pairs.iter().map(|p| joint(p, FIRST_SKEW_MM, 0.)).collect(),
    );
    let board = input.board.clone();
    let prepared = prepare_with(
        project,
        board,
        &plan,
        rounds,
        input.knobs.clone(),
        input.rules.clone(),
    )?;
    let mut stages = Stages::default();
    let mut pass = Pass {
        rounds,
        plan: &plan,
        attempt: Attempt::First,
        stages: &mut stages,
        mode: Mode::LayPair,
        polish: false,
        necks: &[],
    };
    let mut laid = lay(&prepared, &pairs, &mut pass);
    pass.mode = Mode::Remainder;
    let mut best: Option<Candidate> = None;
    for _ in 0..MAX_RETREATS {
        if laid.is_empty() {
            break;
        }
        let mut board = prepared.board.clone();
        for pair in &laid {
            board.append_routes(pair.tracks.clone(), pair.vias.clone());
        }
        let fixed = laid.iter().flat_map(|p| p.ids).collect();
        let rest = match group(&mut board, &prepared.base, None, &fixed, &mut pass) {
            Ok(rest) => rest,
            Err(e) if keep => {
                return Err(format!(
                    "cannot route around the {} pairs laid first: {e}",
                    laid.len()
                )
                .into());
            }
            Err(e) => {
                eprintln!("[couple] {} pairs first: {e}", laid.len());
                break;
            }
        };
        let connected = rest.connected + laid.iter().map(|p| p.connected).sum::<usize>();
        let state = repair_checked(&mut board, project, &input.knobs)?;
        let opens = state.checked.report.unconnected_count;
        eprintln!("[couple] {} pairs first: {opens} opens", laid.len());
        // KiCad gives no usable position for an open between two zones.
        let blocking: HashSet<_> = state
            .checked
            .open_ends()
            .filter(|ends| !ends.is_empty())
            .filter_map(|ends| {
                laid.iter()
                    .min_by(|a, b| a.distance(&ends).total_cmp(&b.distance(&ends)))
                    .map(|p| p.ids[0])
            })
            .collect();
        if best
            .as_ref()
            .is_none_or(|b| opens < b.state.checked.report.unconnected_count)
        {
            best = Some(Candidate {
                board,
                state,
                connected,
                missing: rest.missing,
            });
        }
        if keep || blocking.is_empty() {
            break;
        }
        laid.retain(|pair| {
            let stays = !blocking.contains(&pair.ids[0]);
            if !stays {
                eprintln!("[couple] {}: gives way to an open connection", pair.name);
            }
            stays
        });
    }
    Ok(best)
}

/// Route a board with the declared pairs first. `ordinary` routes it without
/// that priority. It only runs if the first result has opens or errors, and
/// wins unless the pairs-first board is at least as clean.
///
/// With `keep_pairs`, a pairs-first result is taken as it is, opens and all:
/// `ordinary` and the pass that retries single pairs only run if no pair
/// could be laid first.
pub fn route_pairs(
    unrouted: &Board,
    project: &Path,
    resolved: Resolved,
    classes: &[String],
    rounds: usize,
    keep_pairs: bool,
    ordinary: impl FnOnce() -> Result<(Board, OceanSummary)>,
) -> Result<PairRoute> {
    let start = Instant::now();
    let input = Input::new(unrouted, project, resolved, classes, rounds)?;
    let first = pairs_first(&input, project, rounds, keep_pairs)?;
    let kept = keep_pairs && first.is_some();
    let clean = match &first {
        Some(c) if !kept && c.state.checked.report.unconnected_count == 0 => {
            let bare = {
                let mut board = input.board.clone();
                board.strip_routes();
                verify_local(&board, project)?
            };
            c.state.checked.new_errors(&bare.checked).next().is_none()
        }
        _ => false,
    };
    let (board, state, summary, reaches) = match first {
        Some(c) if kept || clean => finish(c, &input, start),
        first => {
            let (board, summary) = ordinary()?;
            let state = verify_local(&board, project)?;
            match first {
                Some(c) if c.state.checked.replaces(&state.checked) => finish(c, &input, start),
                _ => {
                    eprintln!("[couple] keeping the ordinary route");
                    (board, state, summary, &REACH_MM[..])
                }
            }
        }
    };
    let mut board = reload(&board, project)?;
    // The retry pass routes and refills the board once per unsettled pair.
    if !kept {
        board = improve(&input, project, board, state, reaches, rounds)?;
    }
    let pairs = report(&input.pairs, None, &board);
    Ok(PairRoute {
        board,
        summary,
        pairs,
    })
}

fn finish(
    c: Candidate,
    input: &Input,
    start: Instant,
) -> (Board, CheckedPlanes, OceanSummary, &'static [f64]) {
    let total_ms = start.elapsed().as_secs_f64() * 1000.;
    let summary = OceanSummary {
        coarse_pitch_mm: input.rules.pitch,
        routed_connections: c.connected,
        failed_connections: c.missing,
        signal_vias: 0,
        power_vias: 0,
        total_segments: 0,
        all_octilinear: true,
        stage2_ms: total_ms,
        total_ms,
    };
    (c.board, c.state, summary, &REACH_MM[..1])
}
