//! Continuous offsets along a common trunk and around matched 45° bends.
//! Keep launches and drills fixed and join the new span with 45° tapers.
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
    // Negative moves the legs apart, when the grid put them too close.
    let run = shift.abs();
    if run < quantum {
        return None;
    }
    let lo = along(p).min(along(q)).max(0.) + margin;
    let hi = along(p).max(along(q)).min(len) - margin;
    if hi - lo - 2. * run < (4. * a.width).max(0.6) {
        return None;
    }
    let nm = |x: f64| (x * 1e6).round() / 1e6;
    let at = |t: f64, n: f64| (nm(a.x0 + t * u - n * v), nm(a.y0 + t * v + n * u));
    let leg = |s: &TrackSegment, n: f64, offset: f64| {
        let [first, last] = ends(s);
        let mut points = [
            at(lo, n),
            at(lo + run, offset),
            at(hi - run, offset),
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

fn line(s: &TrackSegment, a: Point, b: Point) -> TrackSegment {
    TrackSegment {
        x0: a.0,
        y0: a.1,
        x1: b.0,
        y1: b.1,
        ..s.clone()
    }
}

fn direction(s: &TrackSegment) -> Point {
    let l = length(s);
    ((s.x1 - s.x0) / l, (s.y1 - s.y0) / l)
}

fn dot(a: Point, b: Point) -> f64 {
    a.0 * b.0 + a.1 * b.1
}
fn sub(a: Point, b: Point) -> Point {
    (a.0 - b.0, a.1 - b.1)
}
fn normal(v: Point) -> Point {
    (-v.1, v.0)
}
fn offset(p: Point, v: Point, d: f64) -> Point {
    (p.0 + v.0 * d, p.1 + v.1 * d)
}
fn round(p: Point) -> Point {
    ((p.0 * 1e6).round() / 1e6, (p.1 * 1e6).round() / 1e6)
}

// The intersection of the two shifted lines is the miter. Offsetting each
// of the old vertices directly would change the spacing at the corner.
fn bend(
    a: &[TrackSegment],
    b: &[TrackSegment],
    gap: f64,
    margin: f64,
) -> Option<[Vec<TrackSegment>; 2]> {
    let valid = |s: &[TrackSegment]| {
        s[0].net_id == s[1].net_id
            && s[0].layer == s[1].layer
            && ends(&s[0])[1] == ends(&s[1])[0]
            && s.iter().all(|l| length(l) > margin + 0.35)
    };
    if a[0].net_id == b[0].net_id || a[0].layer != b[0].layer || !valid(a) || !valid(b) {
        return None;
    }
    let u = direction(&a[0]);
    let v = direction(&a[1]);
    if (dot(u, v) - std::f64::consts::FRAC_1_SQRT_2).abs() > 1e-8
        || dot(u, direction(&b[0])) < 0.999999999
        || dot(v, direction(&b[1])) < 0.999999999
    {
        return None;
    }
    let diff = sub(ends(&b[0])[1], ends(&a[0])[1]);
    let d0 = dot(diff, normal(u));
    let d1 = dot(diff, normal(v));
    if d0 * d1 <= 0. {
        return None;
    }
    let center = gap + (a[0].width + b[0].width) * 0.5 + 0.000002;
    let x = (d0.abs() - center) * 0.5;
    let y = (d1.abs() - center) * 0.5;
    if x <= 0. || y <= 0. || x.max(y) > center {
        return None;
    }
    let det = dot(normal(u), v);
    let side = |s: &[TrackSegment], sign: f64| -> Option<Vec<TrackSegment>> {
        let first = ends(&s[0])[0];
        let last = ends(&s[1])[1];
        let corner = ends(&s[0])[1];
        let entry = offset(first, u, margin);
        let exit = offset(last, v, -margin);
        let p = offset(offset(entry, u, x), normal(u), sign * x);
        let q = offset(offset(exit, v, -y), normal(v), sign * y);
        let m = offset(
            offset(corner, normal(u), sign * x),
            u,
            sign * (x * dot(u, v) - y) / det,
        );
        if dot(sub(m, p), u) < 0.3 || dot(sub(q, m), v) < 0.3 {
            return None;
        }
        let points = [
            first,
            round(entry),
            round(p),
            round(m),
            round(q),
            round(exit),
            last,
        ];
        Some(points.windows(2).map(|w| line(&s[0], w[0], w[1])).collect())
    };
    Some([side(a, d0.signum())?, side(b, -d0.signum())?])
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
    task: &super::Task,
) {
    let super::Route::Pair {
        gap_mm: gap,
        max_skew_mm: max_skew,
        ribbon: Some(ribbon),
        ..
    } = &task.route
    else {
        return;
    };
    let (gap, max_skew) = (*gap, *max_skew);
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
    // A declared pair gap may be tighter than the clearance to other nets.
    let coupled = gap.min(rules.net_gap(ids[0]));
    let band = ribbon.band(gap);
    let score = |wires: &[TrackSegment]| {
        let m = PairMetrics::in_band(board, ids, wires, vias, band);
        if (m.trace_mm[0] - m.trace_mm[1]).abs() > max_skew + 1e-6 {
            return -1.;
        }
        if let Some(timing) = &task.timing {
            let [Ok(a), Ok(b)] = [0, 1].map(|i| {
                timing.delay(
                    &m.nets[i],
                    m.vias[i],
                    wires.iter().filter(|s| s.net_id == ids[i]),
                )
            }) else {
                return -1.;
            };
            if (a - b).abs() > timing.max_skew_ps + 1e-6 {
                return -1.;
            }
        }
        m.parallel_mm.iter().sum::<f64>() / m.trace_mm.iter().sum::<f64>().max(1e-9)
    };
    let mut best = score(tracks);
    // Longest gain first. A committed replacement becomes an obstacle
    // for the next pair of spans. Never alter a T junction or a via.
    for _ in 0..8 {
        let mut winner = None;
        for (i, a) in tracks.iter().enumerate() {
            for (j, b) in tracks.iter().enumerate().skip(i + 1) {
                if a.net_id == b.net_id || a.layer != b.layer {
                    continue;
                }
                for count in [2, 1] {
                    if i + count > j || j + count > tracks.len() {
                        continue;
                    }
                    let unchanged =
                        |k| !(i..i + count).contains(&k) && !(j..j + count).contains(&k);
                    for margin in [rules.width + rules.clearance + 0.01, 0.5, 0.75, 1., 2., 3.] {
                        let trial = if count == 2 {
                            bend(&tracks[i..i + 2], &tracks[j..j + 2], gap, margin)
                        } else {
                            offsets(a, b, gap, margin)
                        };
                        let Some([left, right]) = trial else {
                            continue;
                        };
                        // A legal new centerline is not enough: removing an
                        // inline contact would leave a pad, via or stub behind.
                        let removable = |start: usize, parts: &[TrackSegment]| {
                            (0..count).all(|n| {
                                let original = &tracks[start + n];
                                let [mut p, mut q] = ends(original);
                                if n == 0 {
                                    p = ends(&parts[0])[1];
                                }
                                if n + 1 == count {
                                    q = ends(parts.last().unwrap())[0];
                                }
                                let removed = line(original, p, q);
                                grid.for_net(original.net_id).clear_span(&removed)
                                    && index.clear(&circuit, &removed, 0.000002)
                                    && tracks.iter().enumerate().all(|(k, other)| {
                                        !unchanged(k) || separation(&removed, other) > 0.000001
                                    })
                            })
                        };
                        if !removable(i, &left) || !removable(j, &right) {
                            continue;
                        }
                        let clear = |s: &TrackSegment| {
                            grid.for_net(s.net_id).clear_span(s)
                                && index.clear(
                                    &circuit,
                                    s,
                                    rules.clearance.max(rules.hole_clearance),
                                )
                                && tracks.iter().enumerate().all(|(k, other)| {
                                    let limit = if other.net_id == s.net_id {
                                        rules.clearance
                                    } else {
                                        coupled
                                    };
                                    !unchanged(k) || separation(s, other) + 1e-7 >= limit
                                })
                        };
                        if !left[1..left.len() - 1]
                            .iter()
                            .chain(&right[1..right.len() - 1])
                            .all(clear)
                            || left.iter().any(|a| {
                                right
                                    .iter()
                                    .any(|b| separation(a, b) + 1e-7 < coupled)
                            })
                        {
                            continue;
                        }
                        let mut trial = tracks.clone();
                        trial.splice(j..j + count, right);
                        trial.splice(i..i + count, left);
                        let next = score(&trial);
                        if next > best + 1e-6 {
                            best = next;
                            winner = Some(trial);
                        }
                        if next >= 0. {
                            break;
                        }
                    }
                }
            }
        }
        let Some(next) = winner else {
            break;
        };
        *tracks = next;
    }
}
