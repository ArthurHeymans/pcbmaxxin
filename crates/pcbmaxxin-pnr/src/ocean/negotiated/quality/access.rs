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
// and keep the off-grid horizontal/vertical stub at full class width.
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
            let (sin, cos) = p.rot_deg.to_radians().sin_cos();
            if sin.abs().min(cos.abs()) > 1e-6 {
                continue;
            }
            let (w, h) = if cos.abs() > 0.5 {
                (p.size_x, p.size_y)
            } else {
                (p.size_y, p.size_x)
            };
            if w.max(h) < LAND * w.min(h) || width <= w.min(h) {
                continue;
            }
            let a = fp.pad_world_pos(p);
            let horizontal = w > h;
            let swap = |v: Point| if horizontal { v } else { (v.1, v.0) };
            let (center, mid) = swap(a);
            let crowded = fp.pads.iter().any(|q| {
                if q.net_id == id || q.net_id == 0 || p.rot_deg != q.rot_deg || q.thru_hole {
                    return false;
                }
                let (along, across) = swap(fp.pad_world_pos(q));
                let other = solver.grid.for_net(q.net_id).profile;
                let span = (width + other.width) / 2. + g.profile.gap.max(other.gap);
                (center - along).abs() < 1e-5 && (mid - across).abs() < span + g.pitch
            });
            let Some(net) = nets.iter_mut().find(|n| n.id == id) else {
                continue;
            };
            let layer = if p.copper_side.unwrap_or(fp.side) == Side::Front {
                0
            } else {
                g.layers.len() - 1
            };
            // A wide class can leave no legal cell inside the land at all.
            let stranded = net.tasks.iter().any(|job| {
                let goal = match job.goal {
                    Goal::Pin(pin) => Some(pin),
                    Goal::Plane => None,
                };
                [Some(job.start), goal].into_iter().flatten().any(|pin| {
                    let owner = g.cells[layer * g.area + pin.cell].owner;
                    pin.center == a && (g.solid[pin.cell] || (owner != 0 && owner != id))
                })
            });
            if !crowded && !stranded {
                continue;
            }
            let dir = (center - swap((fp.x, fp.y)).0).signum();
            let edge = center + dir * w.max(h) / 2.;
            // End at most at the land centre. A trace longer than the land
            // overhangs its heel; KiCad then rejects the attempt.
            let tip = swap((edge - dir * (width * 0.75).min(w.max(h) / 2.), mid));
            for i in 0..5 {
                let dist = width * 0.5 + (1.5 + i as f64) * g.pitch;
                let cell = g.at(swap((edge + dir * dist, mid)));
                let owner = g.cells[layer * g.area + cell].owner;
                if g.solid[cell] || (owner != 0 && owner != id) {
                    continue;
                }
                let point = g.xy(cell);
                let (along, cross) = swap(point);
                let bend = swap((along - dir * (cross - mid).abs(), mid));
                if (along - edge) * dir < (cross - mid).abs() {
                    continue;
                }
                let mut moved = false;
                for job in &mut net.tasks {
                    let Goal::Pin(other) = &mut job.goal else {
                        continue;
                    };
                    for pin in [&mut job.start, other] {
                        if pin.center == a && pin.mask == 1 << layer {
                            pin.cell = cell;
                            moved = true;
                        }
                    }
                }
                if !moved {
                    break;
                }
                net.routable = (0..net.tasks.len()).collect();
                for (u, v) in [(tip, bend), (bend, point)] {
                    if (u.0 - v.0).hypot(u.1 - v.1) > 1e-6 {
                        leads.push(TrackSegment {
                            x0: u.0,
                            y0: u.1,
                            x1: v.0,
                            y1: v.1,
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
    leads
}
