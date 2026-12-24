//! Placement feedback uses static accessibility, not a particular ordering
//! of routed nets. Only explicitly opted-in, unlocked passives can move.
use super::{Grid, NetClasses, Rules};
use pcbmaxxin_core::{Board, Footprint, Knobs, Pad, Side};
use std::collections::{BTreeMap, BTreeSet};

fn nm(x: f64) -> i64 {
    (x * 1e6).round() as i64
}

// A row shares its face, long-axis coordinate and land width. Sort by
// physical position, not pad number, footprint origin or file order.
fn rows(fp: &Footprint) -> impl Iterator<Item = (usize, i64, Vec<(i64, usize)>)> {
    let mut rows = BTreeMap::<_, Vec<_>>::new();
    for (i, p) in fp.pads.iter().enumerate() {
        if p.thru_hole || (p.rot_deg - (p.rot_deg / 90.).round() * 90.).abs() > 1e-6 {
            continue;
        }
        let (w, h) = p.world_size();
        if w.max(h) < 2. * w.min(h) {
            continue;
        }
        let (x, y) = fp.pad_world_pos(p);
        let axis = usize::from(h < w);
        let front = p.copper_side.unwrap_or(fp.side) == Side::Front;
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
        let allowance = if across.abs() <= flat { width * 0.25 } else { 0. };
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
    let before: usize = [0, 1].map(|axis| blocked(pitch, axis, old_phase[axis])).iter().sum();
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
                *votes.entry((pos * steps).rem_euclid(period)).or_insert(0usize) += 1;
            }
            votes
                .into_iter()
                .map(|(pos, count)| {
                    let phase = pos as f64 / steps as f64 / 1e6;
                    (blocked(fine, axis, phase), std::cmp::Reverse(count), phase)
                })
                .min_by_key(|&(blocked, count, _)| (blocked, count))
                .map_or((blocked(fine, axis, fallback[axis]), None), |(n, _, phase)| (n, Some(phase)))
        });
        Fit { sealed: axes[0].0 + axes[1].0, pitch: fine, phase: axes.map(|(_, phase)| phase) }
    };
    let mut best: Option<Fit> = None;
    for steps in (period + nm(pitch) - 1) / nm(pitch).. {
        let next = fit(steps);
        // Four times the cells is the most a few more pins may cost.
        if next.pitch < (pitch / 2.).max(0.025) || !Grid::keeps_classes(board, classes, next.pitch, pitch) {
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
            if pad.net_id == 0 || counts[&pad.net_id] < 2 || pad.thru_hole {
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
    let grid = Grid::new(board, rules).ok_or("unsupported layer stack or grid too large")?;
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
                || fp.pads.iter().any(|p| p.thru_hole)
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
        &Grid::new(&candidate, rules).ok_or("invalid shifted board")?,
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
