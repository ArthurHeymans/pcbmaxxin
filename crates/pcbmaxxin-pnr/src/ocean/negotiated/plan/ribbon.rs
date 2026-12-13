//! Continuous offsets for a straight common trunk. Keep the two launches,
//! turns and drills, and join the new centerline with symmetric 45° tapers.
use super::super::{Board, Circuit, Point, Rules, TrackSegment, Via};
use crate::ocean::seg_seg_dist;
use pcbmaxxin_core::metrics::PairMetrics;
use serde::Deserialize;

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Ribbon {
    pub tolerance_mm: f64,
    pub min_percent: f64,
    pub max_uncoupled_mm: Option<f64>,
}

impl Ribbon {
    pub fn band(&self, gap: f64) -> (f64, f64) {
        ((gap - self.tolerance_mm).max(0.), gap + self.tolerance_mm)
    }
}

fn ends(s: &TrackSegment) -> [Point; 2] {
    [(s.x0, s.y0), (s.x1, s.y1)]
}
fn length(s: &TrackSegment) -> f64 {
    (s.x1 - s.x0).hypot(s.y1 - s.y0)
}

// Move only the interior of a parallel span. The two legs change length
// equally, so no additional length tuning is needed. Coordinates are
// rounded to KiCad's nanometres *before* testing any candidate.
fn offsets(
    a: &TrackSegment,
    b: &TrackSegment,
    gap: f64,
    margin: f64,
) -> Option<[Vec<TrackSegment>; 2]> {
    if a.net_id == b.net_id || a.layer != b.layer {
        return None;
    }
    let len = length(a);
    if len < 2. * margin || length(b) < 2. * margin {
        return None;
    }
    let (u, v) = ((a.x1 - a.x0) / len, (a.y1 - a.y0) / len);
    let along = |(x, y): Point| (x - a.x0) * u + (y - a.y0) * v;
    let normal = |(x, y): Point| (y - a.y0) * u - (x - a.x0) * v;
    let [p, q] = ends(b);
    let d = normal(p);
    if (normal(q) - d).abs() > 1e-7 {
        return None;
    }
    // A diagonal's normal projects one coordinate step by 1/sqrt(2).
    // Round displacement down, not the residual gap, at the clearance floor.
    let quantum = if u.abs() > 0.1 && v.abs() > 0.1 {
        std::f64::consts::FRAC_1_SQRT_2 * 1e-6
    } else {
        1e-6
    };
    let shift =
        (((d.abs() - gap - (a.width + b.width) * 0.5) * 0.5 + 1e-10) / quantum).floor() * quantum;
    if shift < quantum {
        return None;
    }
    let lo = along(p).min(along(q)).max(0.) + margin;
    let hi = along(p).max(along(q)).min(len) - margin;
    if hi - lo - 2. * shift < (4. * a.width).max(0.6) {
        return None;
    }
    let nm = |x: f64| (x * 1e6).round() / 1e6;
    let at = |t: f64, n: f64| (nm(a.x0 + t * u - n * v), nm(a.y0 + t * v + n * u));
    let leg = |s: &TrackSegment, n: f64, offset: f64| {
        let [first, last] = ends(s);
        let mut points = [
            at(lo, n),
            at(lo + shift, offset),
            at(hi - shift, offset),
            at(hi, n),
        ];
        if along(first) > along(last) {
            points.reverse();
        }
        let [x, y, z, w] = points;
        [first, x, y, z, w, last]
            .windows(2)
            .map(|p| TrackSegment {
                x0: p[0].0,
                y0: p[0].1,
                x1: p[1].0,
                y1: p[1].1,
                ..s.clone()
            })
            .collect()
    };
    let delta = d.signum() * shift;
    Some([leg(a, 0., delta), leg(b, d, d - delta)])
}

fn separation(a: &TrackSegment, b: &TrackSegment) -> f64 {
    if a.layer != b.layer {
        return f64::INFINITY;
    }
    let [p, q] = ends(a);
    let [r, s] = ends(b);
    seg_seg_dist(p, q, r, s) - (a.width + b.width) * 0.5
}

pub(super) fn fit(
    board: &Board,
    grid: &super::super::Grid,
    rules: &Rules,
    tracks: &mut Vec<TrackSegment>,
    vias: &[Via],
    gap: f64,
    ribbon: &Ribbon,
) {
    let Some(first) = tracks.first() else {
        return;
    };
    let Some(second) = tracks.iter().find(|s| s.net_id != first.net_id) else {
        return;
    };
    let ids = [first.net_id, second.net_id];
    let mut circuit = Circuit::new(board, &grid.layers, &[], &Default::default(), &[], &[]);
    circuit.lock(&board.segments, &board.vias);
    circuit.lock(&[], vias);
    let index = circuit.obstacle_index();
    let band = ribbon.band(gap);
    let score = |wires: &[TrackSegment]| {
        let m = PairMetrics::in_band(board, ids, wires, vias, band);
        m.parallel_mm.iter().sum::<f64>() / m.trace_mm.iter().sum::<f64>().max(1e-9)
    };
    let mut best = score(tracks);
    // Longest gain first. A committed replacement becomes an obstacle
    // for the next pair of spans. Never alter a T junction or a via.
    for _ in 0..8 {
        let mut winner = None;
        for (i, a) in tracks.iter().enumerate() {
            for (j, b) in tracks.iter().enumerate().skip(i + 1) {
                for margin in [rules.width + rules.clearance + 0.01, 0.5, 0.75, 1., 2., 3.] {
                    let Some([left, right]) = offsets(a, b, gap, margin) else {
                        continue;
                    };
                    // A legal new centerline is not enough: removing an
                    // inline contact would leave a pad, via or stub behind.
                    let removable = |original: &TrackSegment, parts: &[TrackSegment]| {
                        let removed = TrackSegment {
                            x0: parts[0].x1,
                            y0: parts[0].y1,
                            x1: parts[4].x0,
                            y1: parts[4].y0,
                            ..original.clone()
                        };
                        grid.for_net(original.net_id).clear_span(&removed)
                            && index.clear(&circuit, &removed, 0.000002)
                            && tracks.iter().enumerate().all(|(k, other)| {
                                k == i || k == j || separation(&removed, other) > 0.000001
                            })
                    };
                    if !removable(a, &left) || !removable(b, &right) {
                        continue;
                    }
                    let clear = |s: &TrackSegment| {
                        grid.for_net(s.net_id).clear_span(s)
                            && index.clear(&circuit, s, rules.clearance.max(rules.hole_clearance))
                            && tracks.iter().enumerate().all(|(k, other)| {
                                k == i || k == j || separation(s, other) + 1e-7 >= rules.clearance
                            })
                    };
                    if !left[1..4].iter().chain(&right[1..4]).all(clear)
                        || left.iter().any(|a| {
                            right
                                .iter()
                                .any(|b| separation(a, b) + 1e-7 < rules.clearance)
                        })
                    {
                        continue;
                    }
                    let mut trial = tracks.clone();
                    trial.splice(j..=j, right);
                    trial.splice(i..=i, left);
                    let next = score(&trial);
                    if next > best + 1e-6 {
                        best = next;
                        winner = Some(trial);
                    }
                    break;
                }
            }
        }
        let Some(next) = winner else {
            break;
        };
        *tracks = next;
    }
}
