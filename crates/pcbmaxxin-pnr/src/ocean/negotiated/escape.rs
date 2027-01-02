//! Placement feedback uses static accessibility, not a particular ordering
//! of routed nets. Only explicitly opted-in, unlocked passives can move.
use super::{Grid, NetClasses, Rules};
use pcbmaxxin_core::{Board, Footprint, Knobs, Pad, Side};
use std::collections::{BTreeMap, BTreeSet, HashSet};

fn nm(x: f64) -> i64 {
    (x * 1e6).round() as i64
}

// A row shares its face, long-axis coordinate and land width. Sort by
// physical position, not pad number, footprint origin or file order.
fn rows(fp: &Footprint) -> impl Iterator<Item = (usize, i64, Vec<(i64, usize)>)> {
    let mut rows = BTreeMap::<_, Vec<_>>::new();
    for (i, p) in fp.pads.iter().enumerate() {
        let Some(side) = p.smd_side() else {
            continue;
        };
        if (p.rot_deg - (p.rot_deg / 90.).round() * 90.).abs() > 1e-6 {
            continue;
        }
        let (w, h) = p.world_size();
        if w.max(h) < 2. * w.min(h) {
            continue;
        }
        let (x, y) = fp.pad_world_pos(p);
        let axis = usize::from(h < w);
        let front = side == Side::Front;
        rows.entry((axis, front, nm([y, x][axis]), nm(w.min(h))))
            .or_default()
            .push((nm([x, y][axis]), i));
    }
    rows.into_iter().map(|((axis, _, _, land), mut row)| {
        row.sort_unstable();
        (axis, land, row)
    })
}

#[derive(Clone, Copy)]
pub(super) enum Tip {
    Left,
    Right,
    Up,
    Down,
}

impl Tip {
    pub(super) fn contact(self, (dx, dy): super::Point, pad: &Pad, width: f64) -> (bool, f64) {
        let (along, across) = match self {
            Self::Left => (-dx, dy),
            Self::Right => (dx, dy),
            Self::Up => (-dy, dx),
            Self::Down => (dy, dx),
        };
        // Only at a flat end may the centreline stop outside the land.
        // The round cap must overlap it by at least half the trace radius.
        let flat = pad.size_x.min(pad.size_y) * 0.5 - pad.corner_radius;
        let allowance = if across.abs() <= flat {
            width * 0.25
        } else {
            0.
        };
        (along < 0., allowance)
    }
}

pub(super) fn stagger(fp: &Footprint, grid: &Grid) -> Vec<Option<Tip>> {
    let mut tips = vec![None; fp.pads.len()];
    for (axis, land, row) in rows(fp) {
        for (i, pair) in row.windows(2).enumerate() {
            let [(a, left), (b, right)] = [pair[0], pair[1]];
            let (p, q) = (&fp.pads[left], &fp.pads[right]);
            if p.net_id == 0 || q.net_id == 0 || p.net_id == q.net_id || a == b {
                continue;
            }
            let x = grid.for_net(p.net_id).profile;
            let y = grid.for_net(q.net_id).profile;
            if b - a >= nm((x.width + y.width) * 0.5 + x.gap.max(y.gap)) {
                continue;
            }
            for (j, index, width) in [(i, left, x.width), (i + 1, right, y.width)] {
                if land <= nm(width) && fp.pads[index].polygon_half_size == [0., 0.] {
                    tips[index] = Some(match (axis, j.is_multiple_of(2)) {
                        (0, true) => Tip::Down,
                        (0, false) => Tip::Up,
                        (_, true) => Tip::Left,
                        (_, false) => Tip::Right,
                    });
                }
            }
        }
    }
    tips
}

/// A candidate lattice and the number of tight pins it seals in.
struct Fit {
    sealed: usize,
    pitch: f64,
    phase: [Option<f64>; 2],
}

/// When a trace just fits between adjacent lands, a sub-grid translation
/// can erase every legal start on a row. Fit an integer subdivision of the
/// pad pitch and retain the exact phase, not a histogram bin center.
pub(super) fn align_leads(
    board: &Board,
    pitch: f64,
    width: f64,
    clearance: f64,
    floor: f64,
    classes: Option<&NetClasses>,
) -> Option<(f64, [Option<f64>; 2])> {
    let mut critical = Vec::new();
    for fp in &board.footprints {
        let dimensions = |(pos, i): (i64, usize)| {
            let p = &fp.pads[i];
            let profile = classes.and_then(|c| c.exception(p.net_id));
            let net_w = profile.map_or(classes.map_or(width, |c| c.normal.width), |pr| pr.width);
            let net_clr = profile.map_or(classes.map_or(clearance, |c| c.normal.gap), |pr| pr.gap);
            let gap = if p.clearance > 0. {
                floor.max(p.clearance)
            } else {
                net_clr
            };
            (pos, p.net_id, nm(net_w), nm(gap))
        };
        for (axis, land, row) in rows(fp) {
            let row: Vec<_> = row.into_iter().map(dimensions).collect();
            for run in row.windows(3) {
                let (pos, net_id, net_w, mid_gap) = run[1];
                if net_id == 0 {
                    continue;
                }
                let gap = mid_gap.max(run[0].3).max(run[2].3);
                let period = pos - run[0].0;
                let slack = 2 * period - land - net_w - 2 * gap;
                if period > 0 && run[2].0 - pos == period && (0..nm(pitch)).contains(&slack) {
                    critical.push((period, axis, pos, slack));
                }
            }
        }
    }
    if critical.is_empty() {
        return None;
    }
    let blocked = |pitch: f64, axis: usize, phase: f64| {
        critical
            .iter()
            .filter(|&&(_, a, pos, slack)| {
                let d = (pos as f64 / 1e6 - phase).rem_euclid(pitch);
                a == axis && 2. * d.min(pitch - d) * 1e6 > slack as f64 + 0.1
            })
            .count()
    };
    let old_phase = Grid::pad_phase(board, pitch);
    let before: usize = [0, 1]
        .map(|axis| blocked(pitch, axis, old_phase[axis]))
        .iter()
        .sum();
    if before == 0 {
        return None;
    }
    let mut periods = BTreeMap::new();
    for &(p, _, _, _) in &critical {
        *periods.entry(p).or_insert(0usize) += 1;
    }
    let (period, _) = periods.into_iter().max_by_key(|&(_, count)| count)?;
    // Rows of different parts rarely share a phase. Try each of their
    // offsets, and finer subdivisions until one of them suits every row.
    let fit = |steps: i64| {
        let fine = period as f64 / steps as f64 / 1e6;
        let fallback = Grid::pad_phase(board, fine);
        let axes = [0, 1].map(|axis| {
            let mut votes = BTreeMap::new();
            for &(_, _, pos, _) in critical.iter().filter(|c| c.1 == axis) {
                *votes
                    .entry((pos * steps).rem_euclid(period))
                    .or_insert(0usize) += 1;
            }
            votes
                .into_iter()
                .map(|(pos, count)| {
                    let phase = pos as f64 / steps as f64 / 1e6;
                    (blocked(fine, axis, phase), std::cmp::Reverse(count), phase)
                })
                .min_by_key(|&(blocked, count, _)| (blocked, count))
                .map_or(
                    (blocked(fine, axis, fallback[axis]), None),
                    |(n, _, phase)| (n, Some(phase)),
                )
        });
        Fit {
            sealed: axes[0].0 + axes[1].0,
            pitch: fine,
            phase: axes.map(|(_, phase)| phase),
        }
    };
    let mut best: Option<Fit> = None;
    for steps in (period + nm(pitch) - 1) / nm(pitch).. {
        let next = fit(steps);
        // Four times the cells is the most a few more pins may cost.
        if next.pitch < (pitch / 2.).max(0.025)
            || !Grid::keeps_classes(board, classes, next.pitch, pitch)
        {
            break;
        }
        let done = next.sealed == 0;
        if next.sealed < best.as_ref().map_or(before, |b| b.sealed) {
            best = Some(next);
        }
        if done {
            break;
        }
    }
    best.map(|fit| (fit.pitch, fit.phase))
}

/// A gap between retained copper that a track fits through with less than
/// one grid step to spare.
struct Lane {
    /// Position across the lane, on one of `LANE_AXES`.
    at: f64,
    /// Down to `-LANE_TOLERANCE`.
    slack: f64,
    length: f64,
}

/// Unit normals of the four track directions. A lattice line normal to a
/// diagonal lies at a multiple of pitch / sqrt(2).
const LANE_AXES: [super::Point; 4] = {
    const D: f64 = std::f64::consts::FRAC_1_SQRT_2;
    [(1., 0.), (0., 1.), (D, -D), (D, D)]
};

/// Retained tracks need not lie on any pad row, so a lane between two of
/// them can miss every line of the ordinary lattice. Return lattices that
/// reach the most such length on `layers`, or on all if empty, coarsest first.
pub(super) fn align_lanes(
    board: &Board,
    rules: &Rules,
    nets: &HashSet<u32>,
    layers: &[String],
) -> Vec<Rules> {
    struct Wall {
        at: f64,
        span: [f64; 2],
        reach: f64,
        track: bool,
    }
    const MIN_LANE_MM: f64 = 0.2;
    // Nets of one class need its lanes. A mixed group gets the Default ones.
    let (width, gap) = rules
        .classes
        .as_ref()
        .map_or((rules.width, rules.clearance), |c| {
            let mut own = nets.iter().map(|&n| c.exception(n).unwrap_or(c.normal));
            let first = own.next().unwrap_or(c.normal);
            let p = if own.all(|p| p == first) {
                first
            } else {
                c.normal
            };
            (p.width, p.gap)
        });
    let reach = |net: u32, half: f64| half + rules.net_gap(net).max(gap) + width / 2.;
    let dot = |a: super::Point, b: super::Point| a.0 * b.0 + a.1 * b.1;
    let mut lanes = [const { Vec::<Lane>::new() }; 4];
    let allowed = |l: &&String| layers.is_empty() || layers.contains(l);
    for layer in Grid::routing_layers(board)
        .map(|i| &board.copper_layers[i].name)
        .filter(allowed)
    {
        for (axis, &normal) in LANE_AXES.iter().enumerate() {
            let along = (-normal.1, normal.0);
            let tracks = board
                .segments
                .iter()
                .filter(|s| s.layer == *layer)
                .filter_map(|s| {
                    let (a, b) = ((s.x0, s.y0), (s.x1, s.y1));
                    let (p, q) = (dot(a, normal), dot(b, normal));
                    let (u, v) = (dot(a, along), dot(b, along));
                    // Coordinates are whole nanometres at best and often microns.
                    ((p - q).abs() < 0.002 && (u - v).abs() > MIN_LANE_MM).then(|| Wall {
                        at: (p + q) / 2.,
                        span: [u.min(v), u.max(v)],
                        reach: reach(s.net_id, s.width / 2.),
                        track: true,
                    })
                });
            let vias = board.vias.iter().map(|v| {
                let (p, u) = (dot((v.x, v.y), normal), dot((v.x, v.y), along));
                Wall {
                    at: p,
                    span: [u, u],
                    reach: reach(v.net_id, v.size / 2.),
                    track: false,
                }
            });
            let mut walls: Vec<_> = tracks.chain(vias).collect();
            walls.sort_by(|a, b| a.at.total_cmp(&b.at));
            let widest = walls.iter().map(|w| w.reach).fold(0., f64::max);
            for (i, a) in walls.iter().enumerate() {
                for b in walls[i + 1..]
                    .iter()
                    .take_while(|b| b.at - a.at < 2. * widest + rules.pitch)
                {
                    let (lo, hi) = (a.at + a.reach, b.at - b.reach);
                    let slack = hi - lo;
                    let span = [a.span[0].max(b.span[0]), a.span[1].min(b.span[1])];
                    if !(a.track || b.track)
                        || slack < -LANE_TOLERANCE
                        || slack >= rules.pitch
                        || span[1] < span[0]
                    {
                        continue;
                    }
                    let at = (lo + hi) / 2.;
                    // Something else may already run down the middle.
                    let near = walls.partition_point(|w| w.at < at - widest);
                    let taken = walls[near..]
                        .iter()
                        .take_while(|w| w.at <= at + widest)
                        .any(|w| {
                            (w.at - at).abs() < w.reach - slack.max(0.) / 2. - LANE_TOLERANCE
                                && w.span[0] <= span[1]
                                && w.span[1] >= span[0]
                        });
                    if !taken {
                        lanes[axis].push(Lane {
                            at,
                            slack,
                            length: (span[1] - span[0]).max(MIN_LANE_MM),
                        });
                    }
                }
            }
        }
    }
    if lanes.iter().all(Vec::is_empty) {
        return Vec::new();
    }
    let hit = |lane: &Lane, pitch: f64, phase: f64| {
        let d = (lane.at - phase).rem_euclid(pitch);
        d.min(pitch - d) <= lane.slack / 2. + LANE_TOLERANCE
    };
    let fit = |pitch: f64| {
        let pads = Grid::pad_phase(board, pitch);
        let fine = pitch * std::f64::consts::FRAC_1_SQRT_2;
        let score = |x: f64, y: f64| {
            let phases = [
                (x, pitch),
                (y, pitch),
                (dot((x, y), LANE_AXES[2]), fine),
                (dot((x, y), LANE_AXES[3]), fine),
            ];
            lanes
                .iter()
                .zip(phases)
                .flat_map(|(lanes, (phase, pitch))| {
                    lanes
                        .iter()
                        .filter(move |l| hit(l, pitch, phase))
                        .map(|l| l.length)
                })
                .sum::<f64>()
        };
        // Lanes drawn as a bundle share a phase. Try each one once.
        let distinct = |at: &mut dyn Iterator<Item = f64>| {
            let mut phases: Vec<_> = at.map(|p| p.rem_euclid(pitch)).collect();
            phases.sort_by(f64::total_cmp);
            phases.dedup_by(|a, b| *a - *b < LANE_TOLERANCE);
            phases
        };
        let mut best = (0., [0.; 2]);
        for x in distinct(&mut lanes[0].iter().map(|l| l.at).chain([pads[0]])) {
            // A diagonal lane fixes y once x is chosen.
            let ys = lanes[1]
                .iter()
                .map(|l| l.at)
                .chain([pads[1]])
                .chain(lanes[2].iter().map(|l| x - l.at * std::f64::consts::SQRT_2))
                .chain(lanes[3].iter().map(|l| l.at * std::f64::consts::SQRT_2 - x));
            for y in distinct(&mut { ys }) {
                let s = score(x, y);
                if s > best.0 {
                    best = (s, [x, y]);
                }
            }
        }
        best
    };
    let mut found = Vec::new();
    let mut reached = 0.;
    for steps in 1..=4 {
        let pitch = rules.pitch / f64::from(steps);
        // Finer lattices cost time on every retry. Stop once two class views
        // no longer fit.
        let fits = Grid::view_capacity(board, pitch) >= 2
            && Grid::keeps_classes(board, rules.classes.as_ref(), pitch, rules.pitch);
        if pitch < 0.018 || (steps > 1 && !fits) {
            break;
        }
        let (length, phase) = fit(pitch);
        if length > reached {
            reached = length;
            eprintln!("[lanes] pitch {pitch:.4} reaches {length:.2} mm of tight lanes");
            found.push(Rules {
                pitch,
                lead_phase: phase.map(Some),
                tolerance: LANE_TOLERANCE,
                ..rules.clone()
            });
        }
    }
    found
}

/// KiCad 10.0.8 accepts a gap up to 0.0005 mm short of the rule. Drawn 45
/// degree bundles rely on it: micron endpoints leave their gap 0.0002 short.
const LANE_TOLERANCE: f64 = 0.0004;

// A closed pocket without a drill site can only connect to a pin in
// the same pocket. Ignore all dynamic demand: a negative result must
// hold after arbitrary rip-up. A budget exit proves nothing.
pub(super) fn trapped(
    grid: &Grid,
    net: u32,
    layer: usize,
    start: usize,
    target: Option<usize>,
    budget: usize,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut work = vec![start];
    let access = |owner: u32| owner == 0 || owner == net;
    while let Some(pos) = work.pop() {
        if !seen.insert(pos) {
            continue;
        }
        if seen.len() > budget || Some(pos) == target || access(grid.cells[grid.holes + pos].owner)
        {
            return false;
        }
        let id = pos + layer * grid.area;
        let (x, y) = (pos % grid.nx, pos / grid.nx);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (u, v) = ((x as isize + dx) as usize, (y as isize + dy) as usize);
                if u >= grid.nx || v >= grid.ny {
                    continue;
                }
                let other = v * grid.nx + u;
                let next = layer * grid.area + other;
                if !grid.solid[other]
                    && access(grid.cells[next].owner)
                    && !seen.contains(&other)
                    && grid.permits_step(id, next, dx, dy, net)
                {
                    work.push(other);
                }
            }
        }
    }
    true
}

/// Test both ends of a row of elongated SMD pads. A bank of passives
/// immediately beyond the tips may leave no room for a drill or trace.
fn blocked(board: &Board, grid: &Grid) -> BTreeMap<(usize, usize), (i8, i8)> {
    let mut result = BTreeMap::new();
    let mut counts = BTreeMap::new();
    for pad in board.footprints.iter().flat_map(|fp| &fp.pads) {
        *counts.entry(pad.net_id).or_insert(0) += 1;
    }
    for fp in &board.footprints {
        if fp.pads.len() < 8 {
            continue;
        }
        let layer = if fp.side == Side::Front {
            0
        } else {
            grid.layers.len() - 1
        };
        for (pi, pad) in fp.pads.iter().enumerate() {
            if pad.net_id == 0 || counts[&pad.net_id] < 2 || pad.is_thru_hole() {
                continue;
            }
            let (w, h) = pad.world_size();
            let (x, y) = fp.pad_world_pos(pad);
            let dir = if w > 2. * h {
                ((x - fp.x).signum() as i8, 0)
            } else if h > 2. * w {
                (0, (y - fp.y).signum() as i8)
            } else {
                continue;
            };
            if trapped(grid, pad.net_id, layer, grid.at((x, y)), None, 20_000) {
                result.insert((fp.index, pi), dir);
            }
        }
    }
    result
}

pub fn shift_passives(
    board: &mut Board,
    rules: &Rules,
    knobs: &Knobs,
    distance: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    if !(0.0..=1.0).contains(&distance) || distance == 0. {
        return Err("escape shift must be in (0, 1] mm".into());
    }
    let scope = super::RoutingScope::for_board(board, rules)
        .ok_or("unsupported layer stack or grid too large")?;
    let grid =
        Grid::new(board, scope.rules()).ok_or("unsupported layer stack or grid too large")?;
    let initial = blocked(board, &grid);
    if initial.is_empty() {
        return Ok(());
    }
    drop(grid);
    let mut moves = BTreeMap::new();
    for (&(fi, pi), &(dx, dy)) in &initial {
        let ic = &board.footprints[fi];
        let (x, y) = ic.pad_world_pos(&ic.pads[pi]);
        eprintln!(
            "[escape] {}.{} has no reachable via on the static grid",
            ic.refdes, ic.pads[pi].name
        );
        for fp in &board.footprints {
            if fp.side != ic.side
                || fp.pads.len() != 2
                || fp.pads.iter().any(pcbmaxxin_core::Pad::is_thru_hole)
                || !fp.refdes.starts_with(['R', 'C'])
                || !fp.refdes[1..].bytes().all(|c| c.is_ascii_digit())
                || board.doc.ast().footprints[fp.index].locked
                || knobs.anchors.iter().any(|a| a.refdes == fp.refdes)
                || knobs
                    .pin_bindings
                    .iter()
                    .any(|a| a.part == fp.refdes || a.target_part == fp.refdes)
                || fp.half_w.max(fp.half_h) > 1.5
            {
                continue;
            }
            let offset = (fp.x - x) * f64::from(dx) + (fp.y - y) * f64::from(dy);
            let lateral = ((fp.x - x) * f64::from(dy) - (fp.y - y) * f64::from(dx)).abs();
            if offset > 0. && offset <= 2. && lateral <= 1.0 {
                let old = moves.insert(fp.index, (dx, dy));
                if old.is_some_and(|d| d != (dx, dy)) {
                    return Ok(());
                }
            }
        }
    }
    if moves.is_empty() {
        return Ok(());
    }
    let mut candidate = board.clone();
    for (&index, &(dx, dy)) in &moves {
        let part = &mut candidate.footprints[index];
        part.x += f64::from(dx) * distance;
        part.y += f64::from(dy) * distance;
    }
    for &index in moves.keys() {
        let fp = &candidate.footprints[index];
        let old = board.footprints[index].world_bbox(0.);
        let new = fp.world_bbox(0.);
        let outline = board.outline;
        if new.x0 < outline.x0
            || new.y0 < outline.y0
            || new.x1 > outline.x1
            || new.y1 > outline.y1
            || board
                .keepouts
                .iter()
                .any(|ko| new.overlap_area(ko.rect) > 0.)
        {
            return Ok(());
        }
        for other in &candidate.footprints {
            if fp.index == other.index || fp.side != other.side {
                continue;
            }
            if new.overlap_area(other.world_bbox(0.))
                > old.overlap_area(board.footprints[other.index].world_bbox(0.)) + 1e-8
            {
                return Ok(());
            }
        }
    }
    let next = blocked(
        &candidate,
        &Grid::new(&candidate, scope.rules()).ok_or("invalid shifted board")?,
    );
    if next.len() < initial.len() && next.keys().all(|k| initial.contains_key(k)) {
        for &index in moves.keys() {
            let fp = &candidate.footprints[index];
            eprintln!(
                "[escape] moved {} to {:.6}, {:.6} mm",
                fp.refdes, fp.x, fp.y
            );
        }
        *board = candidate;
    }
    Ok(())
}
