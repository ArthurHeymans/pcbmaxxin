//! Read-only regional search. Every returned option is a complete repair
//! request against the current revision, not a handle to speculative state.
use super::super::{Plan, score};
use super::{
    Board, CopperRef, Goal, Path, Pin2Pin, ProbeCosts, Repair, RepairFailure, Result, Search,
    Strategy, Value, Window, check_plan, inside, json, resolve, selected_requests,
};
use crate::ocean::negotiated::Resource;
use crate::ocean::pt_seg_dist;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::time::Instant;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Explore {
    net: String,
    region_mm: Option<[f64; 4]>,
    max_movable_nets: usize,
    candidates: usize,
    budget_ms: u64,
    allowed_nets: Option<Vec<String>>,
}

struct OptionScore {
    missing: usize,
    copper: score::Assessment,
    request: Repair,
}

enum Outcome {
    Candidate(OptionScore),
    Rejected(Value),
    Late,
}

impl Explore {
    // A starting box for an agent without coordinates. Snap outwards, not
    // inwards: a cut through a pad escape can leave an unreachable stub.
    fn region(&self, board: &Board) -> Result<[f64; 4]> {
        if let Some(region) = self.region_mm {
            return Ok(region);
        }
        let target = resolve(board, &self.net)?;
        let mut left = f64::INFINITY;
        let mut top = f64::INFINITY;
        let mut right = f64::NEG_INFINITY;
        let mut bottom = f64::NEG_INFINITY;
        for fp in &board.footprints {
            for pad in fp.pads.iter().filter(|p| p.net_id == target) {
                let (x, y) = fp.pad_world_pos(pad);
                left = left.min(x);
                top = top.min(y);
                right = right.max(x);
                bottom = bottom.max(y);
            }
        }
        if !left.is_finite() {
            return Err("target has no pad contacts".into());
        }
        let lower = |x: f64| ((x - 2.5) / 2.).floor() * 2.;
        let upper = |x: f64| ((x + 2.5) / 2.).ceil() * 2.;
        Ok([lower(left), lower(top), upper(right), upper(bottom)])
    }

    pub(in super::super) fn run(
        &self,
        board: &Board,
        input: &Path,
        rounds: usize,
        start: Instant,
        revision: u64,
        plan: Option<&Plan>,
    ) -> Result<Value> {
        if !(1..=16).contains(&self.candidates) || self.max_movable_nets > 32 {
            return Err("candidates must be 1..16 and max_movable_nets 0..32".into());
        }
        let repair = Repair {
            net: self.net.clone(),
            region_mm: self.region(board)?,
            movable_nets: vec![],
            preserve_outside: true,
            budget_ms: self.budget_ms,
            via_cost: None,
            strategy: Some(Strategy::Fixed),
            revision: Some(revision),
        };
        let deadline = repair.deadline(start)?;
        let preserved = plan.map_or(&[][..], |p| p.remaining.preserved());
        let allowed = self
            .allowed_nets
            .as_ref()
            .map(|names| {
                names
                    .iter()
                    .map(|n| {
                        if preserved.contains(n) {
                            return Err(format!("net {n} is preserved by route_except").into());
                        }
                        resolve(board, n)
                    })
                    .collect::<Result<HashSet<_>>>()
            })
            .transpose()?;
        let site = repair.prepare(board, input, rounds, deadline, plan)?;
        let window = site.window(&repair)?;
        // Fixed copper must be independent of neighbor discovery: an arc
        // on a potential neighbor must not disqualify a target-only bridge.
        let mut results = Results::default();
        results.record(&repair, site.evaluate(&repair, plan));
        let mut trials = Vec::new();
        if results.options.len() < self.candidates && !results.timed_out {
            let groups = match window.groups(self.max_movable_nets, allowed.as_ref(), preserved) {
                Ok(groups) => groups,
                Err(_) if Instant::now() >= deadline => {
                    results.timed_out = true;
                    Vec::new()
                }
                Err(e) => return Err(e),
            };
            for group in groups.into_iter().filter(|group| !group.is_empty()) {
                let mut request = repair.clone();
                request.strategy = Some(Strategy::Window);
                request.movable_nets = group
                    .iter()
                    .map(|id| board.net_name_by_id[id].clone())
                    .collect();
                trials.push(request);
            }
            // Focused cuts can cost less copper than an entire window.
            if let Some(first) = trials.first() {
                let mut focused = first.clone();
                focused.strategy = Some(Strategy::Blockers);
                trials.insert(2.min(trials.len()), focused);
            }
            // Try a cheaper layer transition after the ordinary cuts.
            let cheaper = (window.scope.rules().via_steps() / 3).clamp(1, 10000);
            let mut alternate = repair.clone();
            alternate.via_cost = Some(cheaper);
            trials.push(alternate);
            for i in 0..trials.len() - 1 {
                let mut request = trials[i].clone();
                request.via_cost = Some(cheaper);
                trials.push(request);
            }
        }
        // Cap simultaneous full-size grids. Never let a slow sibling discard
        // a result which finished its local checks and scoring on time.
        let cells = window
            .base
            .views()
            .map(|grid| grid.cells.len())
            .sum::<usize>();
        let width = if cells > 5_000_000 { 1 } else { 2 };
        for batch in trials.chunks(width) {
            if Instant::now() >= deadline {
                results.timed_out = true;
                break;
            }
            let outcomes: Vec<_> = batch.par_iter().map(|r| site.evaluate(r, plan)).collect();
            for (request, outcome) in batch.iter().zip(outcomes) {
                results.record(request, outcome);
            }
            if results.options.len() >= self.candidates {
                break;
            }
        }
        let Results {
            mut options,
            attempts,
            timed_out,
        } = results;
        options.sort_by_key(|c| {
            (
                c.missing,
                c.copper.removed,
                c.copper.vias,
                c.copper.length_nm,
            )
        });
        let candidates: Vec<_> = options
            .into_iter()
            .take(self.candidates)
            .map(|c| {
                let mut request = json!(c.request);
                request["op"] = json!("repair");
                json!({"request":request,"missing_after":c.missing,"diff":c.copper.diff,
                   "geometry_id":c.copper.geometry.to_string(),"verified":false})
            })
            .collect();
        Ok(
            json!({"net":self.net,"region_mm":repair.region_mm,"verified":false,"candidates":candidates,"attempts":attempts,
            "timed_out":timed_out,"preview_seconds":start.elapsed().as_secs_f64()}),
        )
    }
}

#[derive(Default)]
struct Results {
    options: Vec<OptionScore>,
    attempts: Vec<Value>,
    timed_out: bool,
}

impl Results {
    fn record(&mut self, request: &Repair, result: Outcome) {
        let mut attempt = json!({"movable_nets":request.movable_nets,"via_cost":request.via_cost,"strategy":request.strategy});
        let status = match result {
            Outcome::Candidate(c)
                if self
                    .options
                    .iter()
                    .any(|old| old.copper.geometry == c.copper.geometry) =>
            {
                "duplicate"
            }
            Outcome::Candidate(c) => {
                self.options.push(c);
                "candidate"
            }
            Outcome::Rejected(report) => {
                attempt["failure"] = report;
                "rejected"
            }
            Outcome::Late => {
                self.timed_out = true;
                "timeout"
            }
        };
        attempt["status"] = json!(status);
        self.attempts.push(attempt);
    }
}

impl super::Site<'_> {
    fn evaluate(&self, request: &Repair, plan: Option<&Plan>) -> Outcome {
        let result = self
            .window(request)
            .and_then(|trial| trial.solve(request.strategy))
            .and_then(|candidate| {
                check_plan(plan, &candidate.board)?;
                Ok(OptionScore {
                    missing: candidate.missing,
                    copper: score::assess(self.board, &candidate.board),
                    request: request.clone(),
                })
            });
        if Instant::now() >= self.deadline {
            return Outcome::Late;
        }
        match result {
            Ok(candidate) => Outcome::Candidate(candidate),
            Err(e) => Outcome::Rejected(
                json!({"error":e.to_string(),"repair":e.downcast_ref::<RepairFailure>()}),
            ),
        }
    }
}

impl Window<'_> {
    fn groups(
        &self,
        cap: usize,
        allowed: Option<&HashSet<u32>>,
        preserved: &[String],
    ) -> Result<Vec<Vec<u32>>> {
        let board = self.original;
        let grid = self.base.for_net(self.target);
        let circuit =
            super::Circuit::for_preview(board, &grid.layers, &self.goals, self.scope.rules());
        let before = circuit.measure(&board.segments, &board.vias);
        let gaps = before.region_links(|p| self.available(p), self.deadline);
        self.time()?;
        let gaps = gaps.ok_or("cannot enumerate gap contacts")?;
        if gaps.is_empty() {
            return Err("no explicit target gap with both contacts in region".into());
        }
        if cap == 0 {
            return Ok(vec![vec![]]);
        }
        let cut = self.eligible(|id| {
            id != self.target
                && allowed.is_none_or(|a| a.contains(&id))
                && !board
                    .net_name_by_id
                    .get(&id)
                    .is_some_and(|n| preserved.contains(n))
        })?;
        let mut eligible: HashSet<_> = cut
            .segments
            .iter()
            .map(|&i| board.segments[i].net_id)
            .chain(cut.vias.iter().map(|&i| board.vias[i].net_id))
            .collect();
        if allowed.is_none() {
            for (p, n) in pcbmaxxin_core::metrics::differential_pairs(board) {
                eligible.remove(&p);
                eligible.remove(&n);
            }
            eligible.retain(|id| {
                let Some(name) = board.net_name_by_id.get(id) else {
                    return false;
                };
                let leaf = name.rsplit('/').next().unwrap_or(name).to_ascii_uppercase();
                !leaf.starts_with(['+', '-'])
                    && !["GND", "VCC", "VSS", "VDD", "AGND", "DGND"]
                        .iter()
                        .any(|rail| leaf.starts_with(rail))
            });
        }
        let signals: HashSet<_> = selected_requests(self.base, board, self.scope.rules(), |id| {
            eligible.contains(&id)
        })
        .into_iter()
        .filter(|n| n.tasks.iter().all(|t| matches!(t.goal, Goal::Pin(_))))
        .map(|n| n.id)
        .collect();
        let mut direct = self.crossings(&gaps)?;
        direct.retain(|id| signals.contains(id));
        direct.truncate(cap);
        let mut groups = vec![direct.clone()];
        if direct.len() == cap {
            return Ok(groups);
        }
        let free = |id| signals.contains(&id) && !direct.contains(&id);
        // Try freeing the next escape lane at a target terminal, even
        // when the relaxed guide did not cross that neighbor directly.
        let mut nearest = BTreeMap::<u32, f64>::new();
        for fp in &board.footprints {
            for pad in fp.pads.iter().filter(|p| free(p.net_id)) {
                let (x, y) = fp.pad_world_pos(pad);
                if !inside(self.region, (x, y), 0.) {
                    continue;
                }
                for g in &gaps {
                    for (a, b) in [g.src_xy, g.dst_xy] {
                        let d = (x - a).hypot(y - b);
                        let prior = nearest.entry(pad.net_id).or_insert(d);
                        *prior = prior.min(d);
                    }
                }
            }
        }
        let escape = nearest
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id);
        // A via within one step of minimum clearance can pin a whole
        // parallel lane. Try moving pairs along each obstructing net.
        let mut pairs = BTreeSet::new();
        let mut singles = BTreeSet::new();
        let mut via_count = BTreeMap::<u32, usize>::new();
        for &i in &cut.vias {
            *via_count.entry(board.vias[i].net_id).or_default() += 1;
        }
        let reach = 3. * self.scope.rules().diameter;
        for &id in &direct {
            self.time()?;
            for layer in &grid.layers {
                let mut owners = BTreeSet::new();
                for &i in &cut.vias {
                    self.time()?;
                    let v = &board.vias[i];
                    let p = (v.x, v.y);
                    if !free(v.net_id)
                        || !gaps
                            .iter()
                            .any(|g| pt_seg_dist(p, g.src_xy, g.dst_xy) <= reach)
                    {
                        continue;
                    }
                    if board.segments.iter().any(|s| {
                        s.net_id == id
                            && &s.layer == layer
                            && pt_seg_dist(p, (s.x0, s.y0), (s.x1, s.y1))
                                <= (v.size + s.width) * 0.5 + grid.profile.gap + grid.pitch
                    }) {
                        owners.insert(v.net_id);
                    }
                }
                let mut owners: Vec<_> = owners.into_iter().collect();
                owners.sort_by_key(|id| via_count[id]);
                owners.truncate(8);
                for (i, &a) in owners.iter().enumerate() {
                    singles.insert(a);
                    for &b in &owners[..i] {
                        pairs.insert((via_count[&a] + via_count[&b], [a, b]));
                    }
                }
            }
        }
        let mut add = |extra: &[u32]| {
            let mut group = direct.clone();
            group.extend_from_slice(extra);
            group.sort_unstable();
            group.dedup();
            if group.len() > direct.len() && group.len() <= cap && !groups.contains(&group) {
                groups.push(group);
            }
        };
        if let Some(id) = escape {
            for &(_, [a, b]) in pairs.iter().take(6) {
                add(&[id, a, b]);
            }
            add(&[id]);
        }
        for (_, pair) in pairs.iter().take(6) {
            add(pair);
        }
        for &id in singles.iter().take(6) {
            add(&[id]);
        }
        groups.truncate(12);
        Ok(groups)
    }

    fn crossings(&self, gaps: &[Pin2Pin]) -> Result<Vec<u32>> {
        let mut bounded = self.base.for_net(self.target).clone();
        bounded.restrict_region(self.region);
        let grid = &bounded;
        let board = self.original;
        let visit = |record: &mut dyn FnMut(Resource, u32)| -> Result<()> {
            for chunk in board.segments.chunks(64) {
                self.time()?;
                grid.visit_copper(self.scope.rules(), chunk, &[], |r, c| {
                    if let CopperRef::Segment(i) = c {
                        record(r, chunk[i].net_id);
                    }
                });
            }
            for chunk in board.vias.chunks(64) {
                self.time()?;
                grid.visit_copper(self.scope.rules(), &[], chunk, |r, c| {
                    if let CopperRef::Via(i) = c {
                        record(r, chunk[i].net_id);
                    }
                });
            }
            Ok(())
        };
        let mut probe = ProbeCosts::new(grid);
        visit(&mut |r, owner| {
            if owner != self.target {
                probe.mark(r);
            }
        })?;
        let mut search = Search::new(grid);
        search.deadline = Some(self.deadline);
        let used = self.guide(grid, &mut search, board, gaps, &probe)?;
        if used.is_empty() {
            return Ok(Vec::new());
        }
        let mut hits = BTreeMap::<u32, HashSet<_>>::new();
        visit(&mut |r, owner| {
            if owner != self.target && used.contains(&r) {
                hits.entry(owner).or_default().insert(r);
            }
        })?;
        let mut nets: Vec<_> = hits.keys().copied().collect();
        nets.sort_by_key(|id| std::cmp::Reverse(hits[id].len()));
        Ok(nets)
    }
}
