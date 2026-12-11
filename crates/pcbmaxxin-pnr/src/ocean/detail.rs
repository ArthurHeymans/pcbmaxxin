//! Last-pass detailed routing. A route is provisional until physical contact
//! and clearance are checked against all the copper it would leave behind.
use super::{Circuit, OctiChain, Pin2Pin, StaticObs, Via, local_micro_astar, pt_seg_dist};
use pcbmaxxin_core::{Board, Knobs};
use std::collections::BTreeMap;

pub(super) struct Detail<'a> {
    pub circuit: &'a Circuit<'a>,
    pub board: &'a Board,
    pub knobs: &'a Knobs,
    pub layers: &'a [String],
    pub fixed: &'a [StaticObs],
}

#[derive(Clone)]
struct Proposal {
    tracks: Vec<OctiChain>,
    vias: Vec<Via>,
}

impl Detail<'_> {
    fn route(&self, candidate: &mut Proposal, task: &Pin2Pin, pitch: f64, reverse: bool) -> bool {
        let rules = &self.knobs.route;
        let pad = rules.trace_width_mm * 0.5 + rules.clearance_mm + 0.001;
        let trace = rules.trace_width_mm + rules.clearance_mm + 0.001;
        let a = (task.src_xy, task.src_layers);
        let b = (task.dst_xy, task.dst_layers);
        let (from, to) = if reverse { (b, a) } else { (a, b) };
        let Some((tracks, new_vias)) = local_micro_astar(
            task.net_id,
            from.0,
            from.1,
            to.0,
            to.1,
            &candidate.tracks,
            None,
            &candidate.vias,
            self.fixed,
            self.board,
            self.knobs,
            self.layers,
            (1 << self.layers.len()) - 1,
            &[],
            pad,
            trace,
            true,
            if reverse { 10. } else { 6. },
            pitch,
        ) else {
            return false;
        };
        candidate.tracks.extend(tracks);
        candidate.vias.extend(new_vias);
        true
    }

    /// Remove entire nets rather than a chain between vias. Reconnect the
    /// requested net before its blocker. Missing terminal pairs for each net
    /// are derived again after rip-up, not from stale paths.
    fn reroute(
        &self,
        current: &Proposal,
        nets: &[u32],
        pitch: f64,
        reverse: bool,
    ) -> Option<Proposal> {
        let mut candidate = current.clone();
        candidate.tracks.retain(|ch| !nets.contains(&ch.net_id));
        candidate.vias.retain(|v| !nets.contains(&v.net_id));
        let stripped = self.circuit.snapshot(&candidate.tracks, &candidate.vias);
        let tasks = self.circuit.missing(&stripped);
        for &net in nets {
            for task in tasks.iter().filter(|task| task.net_id == net) {
                if !self.route(&mut candidate, task, pitch, reverse) {
                    return None;
                }
            }
        }
        Some(candidate)
    }

    fn blockers(&self, current: &Proposal, task: &Pin2Pin) -> Vec<u32> {
        let mut distance = BTreeMap::<u32, f64>::new();
        for ch in &current.tracks {
            if ch.net_id == task.net_id {
                continue;
            }
            let d = distance.entry(ch.net_id).or_insert(f64::INFINITY);
            for ab in ch.vertices().windows(2) {
                for p in [task.src_xy, task.dst_xy] {
                    *d = d.min(pt_seg_dist(p, ab[0], ab[1]));
                }
            }
        }
        let mut close: Vec<_> = distance.into_iter().filter(|&(_, d)| d < 1.5).collect();
        close.sort_by(|a, b| a.1.total_cmp(&b.1));
        // Nearby traces parallel to a pad row can block its only escape
        // even when several perpendicular traces are closer to the center.
        let budget = if task.hpwl < 3.0 { close.len() } else { 3 };
        close.into_iter().take(budget).map(|(net, _)| net).collect()
    }

    /// On a pinned end segment a parallel slide would move a pad or via.
    /// Keep both endpoints and move the interior with two octilinear bends.
    fn trim(&self, current: &mut Proposal, state: &mut super::copper::State) {
        let conflicts = state.conflicting_nets();
        for ci in 0..current.tracks.len() {
            let chain = current.tracks[ci].clone();
            if !conflicts.contains(&chain.net_id) {
                continue;
            }
            let vertices = chain.vertices();
            let mut segments = chain.to_track_segments().into_iter();
            'segment: for (i, ab) in vertices.windows(2).enumerate() {
                let (a, b) = (ab[0], ab[1]);
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                if dx.hypot(dy) <= 0.0001 {
                    continue;
                }
                let Some(segment) = segments.next() else {
                    break;
                };
                if !self.circuit.clashes(&segment, &current.vias) {
                    continue;
                }
                for distance in [0.01, 0.025, 0.05, 0.1] {
                    if 2. * distance >= dx.abs().max(dy.abs()) {
                        continue;
                    }
                    let (x, y) = (distance * dx.signum(), distance * dy.signum());
                    let bends = if dx.abs() < 0.000001 {
                        [distance, -distance].map(|d| ((a.0 + d, a.1 + y), (b.0 + d, b.1 - y)))
                    } else if dy.abs() < 0.000001 {
                        [distance, -distance].map(|d| ((a.0 + x, a.1 + d), (b.0 - x, b.1 + d)))
                    } else {
                        [
                            ((a.0 + x, a.1), (b.0, b.1 - y)),
                            ((a.0, a.1 + y), (b.0 - x, b.1)),
                        ]
                    };
                    for (p, q) in bends {
                        let mut points = vertices.clone();
                        points.splice(i + 1..i + 1, [p, q]);
                        let Some(patch) = OctiChain::from_polyline(
                            chain.net_id,
                            chain.layer.clone(),
                            chain.width,
                            &points,
                            0.,
                        ) else {
                            continue;
                        };
                        if patch
                            .to_track_segments()
                            .iter()
                            .any(|s| self.circuit.clashes(s, &current.vias))
                        {
                            continue;
                        }
                        current.tracks[ci] = patch;
                        let next = self.circuit.snapshot(&current.tracks, &current.vias);
                        if next.preserves(state) && next.no_new_conflicts(state) {
                            *state = next;
                            break 'segment;
                        }
                        current.tracks[ci] = chain.clone();
                    }
                }
            }
        }
    }

    pub fn finish(&self, chains: &mut Vec<OctiChain>, vias: &mut Vec<Via>) {
        let mut state = self.circuit.snapshot(chains, vias);
        let mut current = Proposal {
            tracks: std::mem::take(chains),
            vias: std::mem::take(vias),
        };
        self.trim(&mut current, &mut state);
        for net in state.conflicting_nets() {
            if !current.tracks.iter().any(|ch| ch.net_id == net)
                || !state.conflicting_nets().contains(&net)
            {
                continue;
            }
            for (pitch, reverse) in [(0.0625, false), (0.04, false), (0.025, true)] {
                let Some(candidate) = self.reroute(&current, &[net], pitch, reverse) else {
                    continue;
                };
                let next = self.circuit.snapshot(&candidate.tracks, &candidate.vias);
                if next.preserves(&state)
                    && next.no_new_conflicts(&state)
                    && !next.conflicting_nets().contains(&net)
                {
                    current = candidate;
                    state = next;
                    break;
                }
            }
        }
        // Retry opens after removing obstructions. Try both orientations so
        // the search grid can be aligned to either off-grid endpoint.
        'task: for task in self.circuit.missing(&state) {
            for (pitch, reverse) in [(0.05, false), (0.0625, true), (0.025, false)] {
                let mut candidate = current.clone();
                if !self.route(&mut candidate, &task, pitch, reverse) {
                    continue;
                }
                let next = self.circuit.snapshot(&candidate.tracks, &candidate.vias);
                if next.failed < state.failed
                    && next.preserves(&state)
                    && next.no_new_conflicts(&state)
                {
                    current = candidate;
                    state = next;
                    continue 'task;
                }
            }
            // Negotiate near a trapped terminal. A proposal that restores the
            // blocker but breaks another branch is not progress.
            for blocker in self.blockers(&current, &task) {
                for (ci, ch) in current
                    .tracks
                    .iter()
                    .enumerate()
                    .filter(|(_, ch)| ch.net_id == blocker)
                {
                    if !ch.vertices().windows(2).any(|ab| {
                        [task.src_xy, task.dst_xy]
                            .iter()
                            .any(|&p| pt_seg_dist(p, ab[0], ab[1]) < 1.5)
                    }) {
                        continue;
                    }
                    let Some(layer) = self.layers.iter().position(|l| *l == ch.layer) else {
                        continue;
                    };
                    let repair = Pin2Pin {
                        net_id: blocker,
                        net_name: String::new(),
                        src_xy: ch.start,
                        dst_xy: ch.end,
                        src_layers: 1 << layer,
                        dst_layers: 1 << layer,
                        hpwl: 0.,
                    };
                    let mut candidate = current.clone();
                    candidate.tracks.remove(ci);
                    if !self.route(&mut candidate, &task, 0.05, false)
                        || !self.route(&mut candidate, &repair, 0.05, false)
                    {
                        continue;
                    }
                    let next = self.circuit.snapshot(&candidate.tracks, &candidate.vias);
                    if next.failed < state.failed
                        && next.preserves(&state)
                        && next.no_new_conflicts(&state)
                    {
                        current = candidate;
                        state = next;
                        continue 'task;
                    }
                }
                let Some(candidate) =
                    self.reroute(&current, &[task.net_id, blocker], 0.0625, false)
                else {
                    continue;
                };
                let next = self.circuit.snapshot(&candidate.tracks, &candidate.vias);
                if next.failed < state.failed
                    && next.preserves(&state)
                    && next.no_new_conflicts(&state)
                {
                    current = candidate;
                    state = next;
                    break;
                }
            }
        }
        *chains = current.tracks;
        *vias = current.vias;
    }
}
