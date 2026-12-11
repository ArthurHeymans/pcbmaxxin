//! Placement feedback uses static accessibility, not a particular ordering
//! of routed nets. Only explicitly opted-in, unlocked passives can move.
use super::{Grid, Rules};
use pcbmaxxin_core::{Board, Knobs, Side};
use std::collections::{BTreeMap, BTreeSet};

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
                    && (dx == 0 || dy == 0 || grid.permits_diagonal(id, next, dx, dy, net))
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
