//! Repair small detached fills by editing only the latest generated copper.
//! Keep all zone definitions and retained copper immutable. The geometry
//! heuristics propose one batch; only a fresh refill can accept it.
use super::{
    Board, Circuit, CopperSelection, Grid, Instant, Patch, Point, Rect, Result, contained, inside,
    resolve,
};
use crate::drc::Checked;
use crate::ocean::{Via, pt_seg_dist};
use pcbmaxxin_core::TrackSegment as Wire;
use std::collections::BTreeSet;

// These bounds limit speculative edits, not the project's design rules.
const MAX_FRAGMENTS: usize = 32;
const MAX_EXTENT_MM: f64 = 2.;
const MAX_SPAN: usize = 24;

#[derive(serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    ReseatVia,
    RestoreSpan,
    LayerHop,
    Shift,
    SharedEdit,
    NoEdit,
}

struct Fragment {
    net: u32,
    layer: String,
    outline: Vec<Point>,
    fill: Vec<Point>,
}
fn a(s: &Wire) -> Point {
    (s.x0, s.y0)
}
fn b(s: &Wire) -> Point {
    (s.x1, s.y1)
}
fn at(v: &Via) -> Point {
    (v.x, v.y)
}
fn distance(x: Point, y: Point) -> f64 {
    (x.0 - y.0).hypot(x.1 - y.1)
}
fn segment(s: &Wire, p: Point, q: Point) -> Wire {
    Wire {
        x0: p.0,
        y0: p.1,
        x1: q.0,
        y1: q.1,
        ..s.clone()
    }
}
fn wire_path(s: &Wire, points: &[Point]) -> Vec<Wire> {
    points
        .windows(2)
        .filter(|p| distance(p[0], p[1]) > 1e-6)
        .map(|p| segment(s, p[0], p[1]))
        .collect()
}
fn octi(s: &Wire) -> bool {
    let dx = (s.x0 - s.x1).abs();
    let dy = (s.y0 - s.y1).abs();
    // Independent nanometre rounding of four endpoint coordinates can
    // change the difference of the two projections by up to 2 nm.
    dx.min(dy) < 1e-6 || (dx - dy).abs() <= 2e-6 + 1e-10
}
fn bounds(ps: &[Point]) -> Rect {
    let mut r = Rect {
        x0: ps[0].0,
        x1: ps[0].0,
        y0: ps[0].1,
        y1: ps[0].1,
    };
    for &(x, y) in ps {
        r.x0 = r.x0.min(x);
        r.x1 = r.x1.max(x);
        r.y0 = r.y0.min(y);
        r.y1 = r.y1.max(y);
    }
    r
}

impl Patch {
    pub(in super::super) fn refine(
        &self,
        source: &Board,
        filled: &Board,
        before: &Checked,
        report: &Checked,
        deadline: Instant,
    ) -> Result<(tempfile::NamedTempFile, Vec<serde_json::Value>)> {
        let mut fragments = vec![];
        for island in report.islands_above(Some(before)).take(MAX_FRAGMENTS) {
            if Instant::now() >= deadline {
                return Err("zone refinement budget exhausted".into());
            }
            let Some(pcbmaxxin_core::board::ZoneRemnant { outline, fill }) =
                filled.zone_remnant(&island.net, &island.layer, island.anchor)
            else {
                continue;
            };
            if !outline
                .iter()
                .all(|&p| inside(self.region, p, 0.) && distance(p, island.anchor) <= MAX_EXTENT_MM)
            {
                continue;
            }
            let net = resolve(source, &island.net)?;
            fragments.push(Fragment {
                net,
                layer: island.layer.clone(),
                outline,
                fill,
            });
        }
        if fragments.is_empty() {
            return Err("no new small isolated zones inside the repair window".into());
        }
        let mut orig = source.clone();
        let first = self.retained_tracks;
        let vi = self.retained_vias;
        let mut wires = source.segments[first..].to_vec();
        let mut vias = source.vias[vi..].to_vec();
        orig.strip_copper(&CopperSelection {
            segments: (first..source.segments.len()).collect(),
            vias: (vi..source.vias.len()).collect(),
        })?;
        let layers: Vec<_> = Grid::routing_layers(source)
            .map(|i| source.copper_layers[i].name.clone())
            .collect();
        let circuit = Circuit::for_preview(source, &layers, &self.goals, &self.rules);
        let prior = circuit.measure(&source.segments, &source.vias);
        let retained = circuit.measure(&orig.segments[..first], &orig.vias);
        // Do not let a bad span poison the rest of the batch. Check retained
        // stubs and pad groups as well as collisions with foreign copper.
        let viable = |w: &[Wire], v: &[Via]| {
            if Instant::now() >= deadline
                || w.iter()
                    .any(|s| !contained(self.region, s) || !octi(s) || a(s) == b(s))
                || v.iter()
                    .any(|via| !inside(self.region, at(via), via.size / 2.))
            {
                return false;
            }
            let tracks: Vec<_> = orig.segments[..first].iter().chain(w).cloned().collect();
            let holes: Vec<_> = orig.vias.iter().chain(v).cloned().collect();
            let state = circuit.measure(&tracks, &holes);
            state.preserves(&prior)
                && state.preserves_retained(&prior, &retained)
                && state.no_new_conflicts(&prior)
        };
        let old: Vec<_> = self.old_tracks.iter().collect();
        let mut restored: Vec<Wire> = Vec::new();
        let mut changed = false;
        let mut paired = BTreeSet::new();
        let mut attempts = Vec::new();
        for (index, z) in fragments.iter().enumerate() {
            let mut record = |action: Action| {
                attempts.push(serde_json::json!({
                    "net":source.net_name_by_id[&z.net],"layer":z.layer,
                    "anchor_mm":z.outline[0],"action":action
                }))
            };
            if Instant::now() >= deadline {
                return Err("zone refinement budget exhausted".into());
            }
            let center = bounds(&z.outline).center();
            if paired.contains(&index) {
                record(Action::SharedEdit);
                continue;
            }
            if let Some((moved, holes)) = reseat(&wires, &vias, &self.old_vias, z)
                && viable(&moved, &holes)
            {
                wires = moved;
                vias = holes;
                changed = true;
                record(Action::ReseatVia);
                continue;
            }
            // Reuse a short original track between two surviving contacts.
            let span = old
                .iter()
                .copied()
                .filter(|s| {
                    s.layer == z.layer
                        && z.outline.iter().any(|&p| {
                            pt_seg_dist(p, a(s), b(s)) < s.width / 2. + self.rules.clearance
                        })
                })
                .find_map(|s| {
                    if restored.iter().any(|w| {
                        w.net_id == s.net_id
                            && w.layer == s.layer
                            && ((a(w) == a(s) && b(w) == b(s)) || (a(w) == b(s) && b(w) == a(s)))
                    }) {
                        return Some(Action::SharedEdit);
                    }
                    let (lo, hi, path) = restore(&wires, &old, s)?;
                    let mut moved = wires.clone();
                    moved.splice(lo..=hi, path.iter().cloned());
                    if !viable(&moved, &vias) {
                        return None;
                    }
                    wires = moved;
                    changed = true;
                    restored.extend(path);
                    Some(Action::RestoreSpan)
                });
            if let Some(action) = span {
                record(action);
                continue;
            }
            let prior = self
                .old_vias
                .iter()
                .find(|v| v.net_id != z.net && distance(center, at(v)) < v.size);
            if let Some(v) = prior
                && fragments.iter().any(|other| {
                    other.net == z.net
                        && other.layer != z.layer
                        && distance(bounds(&other.outline).center(), center) < v.size
                })
            {
                let pair = fragments
                    .iter()
                    .filter(|o| {
                        o.net == z.net && distance(bounds(&o.outline).center(), center) < v.size
                    })
                    .collect::<Vec<_>>();
                if let Some((i, patch, extra)) =
                    self.hop(&wires, &vias, &orig, &pair, v, deadline)?
                {
                    let mut moved = wires.clone();
                    moved.splice(i..=i, patch);
                    let mut holes = vias.clone();
                    holes.extend(extra);
                    if !viable(&moved, &holes) {
                        record(Action::NoEdit);
                        continue;
                    }
                    wires = moved;
                    vias = holes;
                    changed = true;
                    for (n, other) in fragments.iter().enumerate() {
                        if other.net == z.net
                            && distance(bounds(&other.outline).center(), center) < v.size
                        {
                            paired.insert(n);
                        }
                    }
                    record(Action::LayerHop);
                    continue;
                }
            }
            if let Some((i, end, patch)) = shift(&wires, z, self.rules.clearance) {
                let mut moved = wires.clone();
                moved.splice(i..=end, patch);
                if !viable(&moved, &vias) {
                    record(Action::NoEdit);
                    continue;
                }
                wires = moved;
                changed = true;
                record(Action::Shift);
            } else {
                record(Action::NoEdit);
            }
        }
        if Instant::now() >= deadline {
            return Err("zone refinement budget exhausted".into());
        }
        if !changed {
            return Err("no locally valid zone adjustment".into());
        }
        let counts = (wires.len(), vias.len());
        orig.append_routes(wires, vias);
        let export = tempfile::Builder::new().suffix(".kicad_pcb").tempfile()?;
        orig.save(export.path())?;
        let board = Board::load(export.path())?;
        if board.net_name_by_id != source.net_name_by_id
            || board.segments.len() != first + counts.0
            || board.vias.len() != vi + counts.1
            || board.segments[first..]
                .iter()
                .any(|s| !contained(self.region, s) || !octi(s) || a(s) == b(s))
            || board.vias[vi..]
                .iter()
                .any(|v| !inside(self.region, at(v), v.size / 2.))
        {
            return Err("refinement exceeded the repair boundary or lost copper records".into());
        }
        let after = circuit.measure(&board.segments, &board.vias);
        if !after.preserves(&prior)
            || !after.preserves_retained(&prior, &retained)
            || !after.no_new_conflicts(&prior)
        {
            return Err("refinement failed local connectivity or clearance checks".into());
        }
        Ok((export, attempts))
    }

    fn hop(
        &self,
        wires: &[Wire],
        vias: &[Via],
        fixed: &Board,
        pair: &[&Fragment],
        old: &Via,
        deadline: Instant,
    ) -> Result<Option<Hop>> {
        let c = bounds(
            &pair
                .iter()
                .flat_map(|z| z.outline.iter().copied())
                .collect::<Vec<_>>(),
        )
        .center();
        let layers: Vec<_> = Grid::routing_layers(fixed)
            .map(|i| fixed.copper_layers[i].name.clone())
            .collect();
        let mut guard = Circuit::for_preview(fixed, &layers, &[], &self.rules);
        guard.lock(&fixed.segments, &fixed.vias);
        guard.lock(wires, vias);
        let step = self.rules.pitch / 2.;
        let snap = |x: f64, origin: f64| origin + ((x - origin) / step).round() * step;
        for (i, s) in wires.iter().enumerate() {
            if s.net_id != old.net_id
                || (s.y1 - s.y0).abs() > 1e-6
                || pt_seg_dist(c, a(s), b(s)) > old.size * 1.5
            {
                continue;
            }
            let Some(other) = pair
                .iter()
                .find(|z| z.layer != s.layer && layers.contains(&z.layer))
            else {
                continue;
            };
            if !layers.contains(&s.layer) {
                continue;
            }
            let toward = (c.1 - s.y0).signum();
            let along = (s.x1 - s.x0).signum();
            for offset in 0..=20 {
                for sign in [1., -1.] {
                    let x = snap(c.0, s.x0) + offset as f64 * sign * step;
                    for j in 1..=16 {
                        if Instant::now() >= deadline {
                            return Err("zone refinement budget exhausted".into());
                        }
                        let y = s.y0 + toward * j as f64 * step;
                        let far =
                            y + toward * ((old.size + self.rules.clearance) / step).ceil() * step;
                        let extra = [far, y].map(|y| Via {
                            x,
                            y,
                            ..old.clone()
                        });
                        if extra.iter().any(|v| guard.blocks_stitch(v)) {
                            continue;
                        }
                        let p = (x - along * (far - s.y0).abs(), s.y0);
                        let q = (x + along * (y - s.y0).abs(), s.y0);
                        if (p.0 - s.x0) * along <= 0. || (s.x1 - q.0) * along <= 0. {
                            continue;
                        }
                        let mut patch = wire_path(s, &[a(s), p, (x, far), (x, y), q, b(s)]);
                        if patch.len() != 5 {
                            continue;
                        }
                        patch[2].layer = other.layer.clone();
                        if patch.iter().any(|w| guard.clashes(w, &[])) {
                            continue;
                        }
                        if pair.iter().all(|z| {
                            z.outline.iter().all(|&p| {
                                extra.iter().any(|v| {
                                    distance(p, at(v)) <= v.size / 2. + self.rules.clearance
                                }) || patch.iter().any(|w| {
                                    w.layer == z.layer
                                        && pt_seg_dist(p, a(w), b(w))
                                            < w.width / 2. + self.rules.clearance
                                })
                            })
                        }) {
                            return Ok(Some((i, patch, extra)));
                        }
                    }
                }
            }
        }
        Ok(None)
    }
}

type Hop = (usize, Vec<Wire>, [Via; 2]);

// Move a generated via back to a former landing only when all its new
// incident edges can follow without introducing an arbitrary-angle track.
fn reseat(
    wires: &[Wire],
    vias: &[Via],
    old: &[Via],
    z: &Fragment,
) -> Option<(Vec<Wire>, Vec<Via>)> {
    for prev in old
        .iter()
        .filter(|v| v.net_id == z.net && z.fill.iter().any(|&p| distance(p, at(v)) < v.size / 2.))
    {
        for (index, v) in vias.iter().enumerate().filter(|(_, v)| {
            v.net_id == z.net && distance(at(v), at(prev)) <= v.size / 2. && at(v) != at(prev)
        }) {
            let mut moved = wires.to_vec();
            for s in moved.iter_mut().filter(|s| s.net_id == v.net_id) {
                if distance(a(s), at(v)) < 1e-6 {
                    s.x0 = prev.x;
                    s.y0 = prev.y;
                }
                if distance(b(s), at(v)) < 1e-6 {
                    s.x1 = prev.x;
                    s.y1 = prev.y;
                }
            }
            moved.retain(|s| a(s) != b(s));
            if moved.iter().all(octi) {
                let mut holes = vias.to_vec();
                holes[index] = prev.clone();
                return Some((moved, holes));
            }
        }
    }
    None
}

fn restore(wires: &[Wire], old: &[&Wire], seed: &Wire) -> Option<(usize, usize, Vec<Wire>)> {
    let mut path = vec![seed.clone()];
    for front in [true, false] {
        loop {
            let p = if front { a(&path[0]) } else { b(path.last()?) };
            if wires.iter().any(|s| {
                s.net_id == seed.net_id
                    && s.layer == seed.layer
                    && (distance(a(s), p) < 1e-6 || distance(b(s), p) < 1e-6)
            }) {
                break;
            }
            if path.len() >= MAX_SPAN {
                return None;
            }
            let mut choices = old.iter().copied().filter(|s| {
                s.net_id == seed.net_id
                    && s.layer == seed.layer
                    && (a(s) == p || b(s) == p)
                    && !path
                        .iter()
                        .any(|w| (a(w) == a(s) && b(w) == b(s)) || (a(w) == b(s) && b(w) == a(s)))
            });
            let next = choices.next()?;
            if choices.next().is_some() {
                return None;
            }
            let q = if a(next) == p { b(next) } else { a(next) };
            if front {
                path.insert(0, segment(next, q, p));
            } else {
                path.push(segment(next, p, q));
            }
        }
    }
    let from = a(&path[0]);
    let to = b(path.last()?);
    for (i, w) in wires.iter().enumerate() {
        if w.net_id != seed.net_id || w.layer != seed.layer || (a(w) != from && a(w) != to) {
            continue;
        }
        let end = if a(w) == from { to } else { from };
        let mut prev = a(w);
        for (j, s) in wires.iter().enumerate().skip(i).take(MAX_SPAN) {
            if a(s) != prev || s.net_id != w.net_id || s.layer != w.layer {
                break;
            }
            if b(s) == end {
                return Some((i, j, path));
            }
            prev = b(s);
        }
    }
    None
}

fn shift(wires: &[Wire], z: &Fragment, gap: f64) -> Option<(usize, usize, Vec<Wire>)> {
    let r = bounds(&z.fill);
    let full = bounds(&z.outline);
    for (i, s) in wires.iter().enumerate() {
        let reach = s.width / 2. + gap;
        if s.net_id == z.net
            || s.layer != z.layer
            || !z
                .fill
                .iter()
                .any(|&p| pt_seg_dist(p, a(s), b(s)) < reach + 0.01)
        {
            continue;
        }
        if (s.y0 - s.y1).abs() < 1e-6 && (s.x0 - s.x1).abs() > r.width() + 2. * reach {
            let sign = (r.center().1 - s.y0).signum();
            let delta = (r.y0 - s.y0).abs().max((r.y1 - s.y0).abs()) - reach + 0.02;
            let x0 = r.x0 - 0.05;
            let x1 = r.x1 + 0.05;
            if x0 - delta < s.x0.min(s.x1)
                || x1 + delta > s.x0.max(s.x1)
                || delta <= 0.
                || delta > reach
            {
                continue;
            }
            let y = s.y0 + sign * delta;
            let mut points = [(x0 - delta, s.y0), (x0, y), (x1, y), (x1 + delta, s.y0)];
            if s.x0 > s.x1 {
                points.reverse();
            }
            let patch = wire_path(s, &[a(s), points[0], points[1], points[2], points[3], b(s)]);
            return Some((i, i, patch));
        }
        let Some(next) = wires.get(i + 1) else {
            continue;
        };
        if next.net_id != s.net_id
            || next.layer != s.layer
            || b(s) != a(next)
            || full.width() >= 2. * reach
        {
            continue;
        }
        let x = full.center().0;
        let dy = (next.y1 - s.y0).signum();
        let y0 = s.y0 + dy * (s.x0 - x).abs();
        let y1 = next.y1 - dy * (next.x1 - x).abs();
        if (y1 - y0) * dy <= 0. {
            continue;
        }
        let patch = wire_path(s, &[a(s), (x, y0), (x, y1), b(next)]);
        if z.outline
            .iter()
            .all(|&p| patch.iter().any(|w| pt_seg_dist(p, a(w), b(w)) < reach))
        {
            return Some((i, i + 1, patch));
        }
    }
    None
}
