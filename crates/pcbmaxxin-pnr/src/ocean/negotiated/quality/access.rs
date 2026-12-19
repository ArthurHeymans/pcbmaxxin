//! Recovery for regularly spaced surface lands. Do not edit pads or class
//! dimensions. KiCad checks the final contact and spacing of every lead.
use super::*;

// Elongated lands, including SOT-23 (0.65 x 1.2 mm).
const LAND: f64 = 1.5;

// Fit the lattice to the tightest row instead of accumulating a fraction
// of a cell of drift per terminal. Independent offsets preserve both axes.
pub(super) fn align(board: &Board, rules: &mut Rules) -> bool {
    let width = |net| {
        rules
            .classes
            .as_ref()
            .and_then(|c| c.exception(net))
            .map_or(rules.width, |p| p.width)
    };
    let mut rows = Vec::new();
    for fp in &board.footprints {
        for (i, p) in fp.pads.iter().enumerate() {
            if p.thru_hole || p.net_id == 0 || p.size_x.max(p.size_y) < LAND * p.size_x.min(p.size_y)
            {
                continue;
            }
            let a = fp.pad_world_pos(p);
            for q in &fp.pads[..i] {
                if q.thru_hole
                    || q.net_id == 0
                    || q.net_id == p.net_id
                    || p.size_x != q.size_x
                    || p.size_y != q.size_y
                    || p.rot_deg != q.rot_deg
                {
                    continue;
                }
                let b = fp.pad_world_pos(q);
                let (dx, dy) = ((a.0 - b.0).abs(), (a.1 - b.1).abs());
                let period = dx.max(dy);
                if dx.min(dy) > 1e-5
                    || period < 0.1
                    || period > width(p.net_id).max(width(q.net_id)) + rules.clearance + rules.pitch
                {
                    continue;
                }
                rows.push((
                    period,
                    usize::from(dy > dx),
                    if dy > dx { a.1 } else { a.0 },
                ));
            }
        }
    }
    rows.sort_by(|x, y| x.0.total_cmp(&y.0));
    let Some(&(period, _, _)) = rows.first() else {
        return false;
    };
    let steps = (period / rules.pitch).ceil().max(7.);
    let pitch = period / steps;
    if pitch < 0.025 || pitch < rules.pitch * 0.5 {
        return false;
    }
    rules.pitch = pitch;
    for (spacing, axis, pos) in rows {
        if (period - spacing).abs() < 1e-5 {
            rules.lead_phase[axis] = Some(pos.rem_euclid(pitch));
        }
    }
    true
}

// Pad-specific clearances can admit a wire at the pad centre even though
// two neighbouring wires at that spacing are illegal. End inside the toe
// and keep the off-grid octilinear stub at full class width.
pub(super) fn leads(solver: &Solver, nets: &mut [Net]) -> Vec<TrackSegment> {
    let mut leads = vec![];
    for fp in &solver.board.footprints {
        for p in &fp.pads {
            if p.net_id == 0 || p.thru_hole || p.polygon_half_size != [0., 0.] {
                continue;
            }
            let id = p.net_id;
            let g = solver.grid.for_net(id);
            let width = g.profile.width;
            // Support any octilinear (multiple of 45 deg) elongated pad.
            let rem45 = (p.rot_deg - (p.rot_deg / 45.).round() * 45.).abs();
            if rem45 > 1e-4 {
                continue;
            }
            let (long, short) = (p.size_x.max(p.size_y), p.size_x.min(p.size_y));
            if long < LAND * short {
                continue;
            }
            let (sin, cos) = p.rot_deg.to_radians().sin_cos();
            let raw_axis = if p.size_x >= p.size_y {
                (cos, -sin)
            } else {
                (sin, cos)
            };
            let a = fp.pad_world_pos(p);
            let dot_out = (a.0 - fp.x) * raw_axis.0 + (a.1 - fp.y) * raw_axis.1;
            let dir = if dot_out < 0. { -1. } else { 1. };
            let u = (raw_axis.0 * dir, raw_axis.1 * dir);
            let perp = (-u.1, u.0);
            let crowded = fp.pads.iter().any(|q| {
                if q.net_id == id || q.net_id == 0 || q.thru_hole {
                    return false;
                }
                if (p.rot_deg - q.rot_deg).abs() > 1e-4 {
                    return false;
                }
                let qb = fp.pad_world_pos(q);
                let (dx, dy) = (qb.0 - a.0, qb.1 - a.1);
                let along = dx * u.0 + dy * u.1;
                let across = (dx * perp.0 + dy * perp.1).abs();
                let other = solver.grid.for_net(q.net_id).profile;
                let span = (width + other.width) / 2. + g.profile.gap.max(other.gap);
                along.abs() < 1e-4 && across < span + g.pitch
            });
            let Some(net) = nets.iter_mut().find(|n| n.id == id) else {
                continue;
            };
            let layer = if p.copper_side.unwrap_or(fp.side) == Side::Front {
                0
            } else {
                g.layers.len() - 1
            };
            // Trigger for stranded, trapped, or crowded fine-pitch pads.
            let stranded_or_trapped = net.tasks.iter().enumerate().any(|(ti, job)| {
                let goal = match job.goal {
                    Goal::Pin(pin) => Some(pin),
                    Goal::Plane => None,
                };
                [Some(job.start), goal].into_iter().flatten().any(|pin| {
                    if pin.mask != 1 << layer || pad_sdf(a, p, pin.center) > 1e-6 {
                        return false;
                    }
                    let owner = g.cells[layer * g.area + pin.cell].owner;
                    g.solid[pin.cell]
                        || (owner != 0 && owner != id)
                        || !net.routable.contains(&ti)
                })
            });
            if !crowded && !stranded_or_trapped {
                continue;
            }
            let edge = (a.0 + u.0 * long * 0.5, a.1 + u.1 * long * 0.5);
            // End at most at the land centre. A trace longer than the land
            // overhangs its heel; KiCad then rejects the attempt.
            let back = (width * 0.75).min(long * 0.5);
            let tip = (edge.0 - u.0 * back, edge.1 - u.1 * back);
            for i in 0..8 {
                let dist = width * 0.5 + (1.5 + i as f64) * g.pitch;
                let cell = g.at((edge.0 + u.0 * dist, edge.1 + u.1 * dist));
                let owner = g.cells[layer * g.area + cell].owner;
                if g.solid[cell]
                    || (owner != 0 && owner != id)
                    || escape::trapped(g, id, layer, cell, None, 512)
                {
                    continue;
                }
                let point = g.xy(cell);
                let (dx, dy) = (point.0 - edge.0, point.1 - edge.1);
                let along = dx * u.0 + dy * u.1;
                let cross = dx * perp.0 + dy * perp.1;
                if along < cross.abs() {
                    continue;
                }
                let bend_dist = along - cross.abs();
                let bend = (edge.0 + u.0 * bend_dist, edge.1 + u.1 * bend_dist);
                let mut moved = false;
                for job in &mut net.tasks {
                    let Goal::Pin(other) = &mut job.goal else {
                        continue;
                    };
                    for pin in [&mut job.start, other] {
                        if pin.mask == 1 << layer && pad_sdf(a, p, pin.center) <= 1e-6 {
                            pin.cell = cell;
                            moved = true;
                        }
                    }
                }
                if !moved {
                    break;
                }
                for (u_pt, v_pt) in [(tip, bend), (bend, point)] {
                    if (u_pt.0 - v_pt.0).hypot(u_pt.1 - v_pt.1) > 1e-6 {
                        leads.push(TrackSegment {
                            x0: u_pt.0,
                            y0: u_pt.1,
                            x1: v_pt.0,
                            y1: v_pt.1,
                            width,
                            net_id: id,
                            layer: g.layers[layer].clone(),
                        });
                    }
                }
                break;
            }
        }
    }
    if !leads.is_empty() {
        for net in nets.iter_mut() {
            let g = solver.grid.for_net(net.id);
            let isolated = |a: Pin, b: Pin| {
                a.mask.is_power_of_two()
                    && escape::trapped(g, net.id, a.mask.trailing_zeros() as usize, a.cell, Some(b.cell), 512)
            };
            net.routable = net
                .tasks
                .iter()
                .enumerate()
                .filter_map(|(i, job)| match job.goal {
                    Goal::Pin(other) if isolated(job.start, other) || isolated(other, job.start) => {
                        None
                    }
                    _ => Some(i),
                })
                .collect();
        }
    }
    leads
}
