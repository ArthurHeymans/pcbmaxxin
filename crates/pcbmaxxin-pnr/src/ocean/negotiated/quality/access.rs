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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::ocean::negotiated) enum LeadMode {
    /// Only pads that are statically trapped or blocked on the routing grid.
    /// Permits fab-clamped short necking for Default-class nets when full width
    /// cannot escape; explicit non-Default classes keep their full class width.
    TrappedOnly,
    /// Quality-mode retry: also pre-escapes crowded elongated rows at full width.
    CrowdedAndTrapped,
}

pub(in crate::ocean::negotiated) use super::widen::CopperScope;

#[derive(Clone)]
pub(in crate::ocean::negotiated) struct Lead {
    pub node: usize,
    pub segments: Vec<TrackSegment>,
}

/// Index into `nets[net_idx].leads[lead_idx]` plus its anchor metadata,
/// avoiding duplicate copies of lead segments during placement.
struct PlacedRef {
    net_idx: usize,
    lead_idx: usize,
    net_id: u32,
    layer: usize,
    anchor: Point,
    anchor_width: f64,
    gap: f64,
}

fn pad_matches_pin(a: Point, pad: &pcbmaxxin_core::Pad, pin: Pin, layer: usize) -> bool {
    pin.mask == 1 << layer
        && pin.terminal_mask == 1 << layer
        && ((pin.center.0 - a.0).hypot(pin.center.1 - a.1) < 1e-5
            || pad_sdf(a, pad, pin.center) <= 1e-6)
}

struct PadExit<'a> {
    board: &'a Board,
    id: u32,
    layer: usize,
    layer_name: String,
    pad_side: Side,
    center: Point,
    edge: Point,
    long: f64,
    u: Point,
    perp: Point,
    search_width: f64,
    own_gap: f64,
    pitch: f64,
}

impl PadExit<'_> {
    fn slot_offsets_ahead(&self, min_slot: f64) -> Vec<f64> {
        let mut ahead = Vec::<(f64, f64, f64)>::new();
        for ofp in &self.board.footprints {
            let bbox = ofp.world_bbox(3.5);
            if self.center.0 < bbox.x0
                || self.center.0 > bbox.x1
                || self.center.1 < bbox.y0
                || self.center.1 > bbox.y1
            {
                continue;
            }
            for q in &ofp.pads {
                if q.net_id == self.id
                    || (!q.thru_hole && q.copper_side.unwrap_or(ofp.side) != self.pad_side)
                {
                    continue;
                }
                let (qx, qy) = ofp.pad_world_pos(q);
                let (dx, dy) = (qx - self.edge.0, qy - self.edge.1);
                let along = dx * self.u.0 + dy * self.u.1;
                let cross = dx * self.perp.0 + dy * self.perp.1;
                if along > 0.15 && along < 2.5 && cross.abs() < 1.5 {
                    let (qw, qh) = q.world_size();
                    let half_p = (qw * self.perp.0.abs() + qh * self.perp.1.abs()) * 0.5;
                    ahead.push((along, cross - half_p, cross + half_p));
                }
            }
        }
        let mut slots = Vec::new();
        for (i, &(al1, lo1, hi1)) in ahead.iter().enumerate() {
            for &(al2, lo2, hi2) in &ahead[..i] {
                if (al1 - al2).abs() > 0.5 {
                    continue;
                }
                let (left_hi, right_lo) = if hi1 < lo2 {
                    (hi1, lo2)
                } else if hi2 < lo1 {
                    (hi2, lo1)
                } else {
                    continue;
                };
                let gap_w = right_lo - left_hi;
                if gap_w >= min_slot - 1e-4 && gap_w <= 1.2 {
                    let mid = (left_hi + right_lo) * 0.5;
                    if slots.iter().all(|&m: &f64| (m - mid).abs() > 0.01) {
                        slots.push(mid);
                    }
                }
            }
        }
        slots
    }

    fn candidate_shapes(
        &self,
        tip: Point,
        point: Point,
        along: f64,
        cross: f64,
        slot_offsets: &[f64],
    ) -> Vec<Vec<Point>> {
        let mut shapes = Vec::new();
        let far = along - cross.abs();
        if cross.abs() <= 1e-5 {
            shapes.push(vec![tip, point]);
        } else {
            if far >= 0.05 {
                let bend = (self.edge.0 + self.u.0 * far, self.edge.1 + self.u.1 * far);
                shapes.push(vec![tip, bend, point]);
            }
            for near in [0.06, 0.15, 0.30] {
                if near + cross.abs() < along - 1e-5 {
                    let b0 = (
                        self.edge.0 + self.u.0 * near,
                        self.edge.1 + self.u.1 * near,
                    );
                    let b1 = (
                        b0.0 + self.u.0 * cross.abs() + self.perp.0 * cross,
                        b0.1 + self.u.1 * cross.abs() + self.perp.1 * cross,
                    );
                    shapes.push(vec![tip, b0, b1, point]);
                }
            }
        }
        for &sc in slot_offsets {
            let jog_out = (cross - sc).abs();
            for near in [0.06, 0.15, 0.30] {
                let start_slot = near + sc.abs();
                let end_slot = along - jog_out;
                if start_slot < end_slot - 1e-4 {
                    let b0 = (
                        self.edge.0 + self.u.0 * near,
                        self.edge.1 + self.u.1 * near,
                    );
                    let b1 = (
                        self.edge.0 + self.u.0 * start_slot + self.perp.0 * sc,
                        self.edge.1 + self.u.1 * start_slot + self.perp.1 * sc,
                    );
                    let b2 = (
                        self.edge.0 + self.u.0 * end_slot + self.perp.0 * sc,
                        self.edge.1 + self.u.1 * end_slot + self.perp.1 * sc,
                    );
                    shapes.push(vec![tip, b0, b1, b2, point]);
                }
            }
        }
        shapes
    }

    fn segments_clear(
        &self,
        segs: &[TrackSegment],
        lead_w: f64,
        space: &widen::SegmentSpace<'_>,
        nets: &[Net],
        placed: &[PlacedRef],
    ) -> bool {
        segs.iter().all(|s| {
            if !space.fits(s, 0.002) {
                return false;
            }
            let (p0, p1) = ((s.x0, s.y0), (s.x1, s.y1));
            placed.iter().all(|other| {
                if other.net_id == self.id || other.layer != self.layer {
                    return true;
                }
                let gap = self.own_gap.max(other.gap);
                let other_segs = &nets[other.net_idx].leads[other.lead_idx].segments;
                // Keep this frozen lead clear of earlier leads and their grid anchors.
                crate::ocean::pt_seg_dist(other.anchor, p0, p1)
                    >= (lead_w + other.anchor_width) * 0.5 + gap + 1e-4
                    && other_segs.iter().all(|os| {
                        crate::ocean::seg_seg_dist(p0, p1, (os.x0, os.y0), (os.x1, os.y1))
                            >= (lead_w + os.width) * 0.5 + gap + 0.001
                    })
            })
        })
    }

    fn find(
        &self,
        g: &Grid,
        space: &widen::SegmentSpace<'_>,
        nets: &[Net],
        placed: &[PlacedRef],
        widths: &[f64],
        trapped: bool,
    ) -> Option<(usize, Vec<TrackSegment>, Point, f64)> {
        let min_lead_w = *widths.last().unwrap_or(&self.search_width);
        let slot_offsets = if trapped {
            self.slot_offsets_ahead(min_lead_w + 2. * self.own_gap)
        } else {
            Vec::new()
        };
        let passes: &[(&[isize], usize)] = if trapped {
            &[(&[0], 8), (&[-1, 1], 12), (&[0, -1, 1, -2, 2, -3, 3], 32)]
        } else {
            &[(&[0], 8)]
        };
        // Prefer full class width across nearby offsets before thinning.
        for &lead_w in widths {
            let back = (lead_w * 0.75).min(self.long * 0.5);
            let tip = (self.edge.0 - self.u.0 * back, self.edge.1 - self.u.1 * back);
            for &(lat_offsets, max_steps) in passes {
                for i in 0..max_steps {
                    let dist = lead_w * 0.5 + (1.5 + i as f64) * self.pitch;
                    for &lat in lat_offsets {
                        let target_pt = (
                            self.edge.0 + self.u.0 * dist + self.perp.0 * lat as f64 * self.pitch,
                            self.edge.1 + self.u.1 * dist + self.perp.1 * lat as f64 * self.pitch,
                        );
                        let cell = g.at(target_pt);
                        let owner = g.cells[self.layer * g.area + cell].owner;
                        if g.solid[cell]
                            || (owner != 0 && owner != self.id)
                            || escape::trapped(g, self.id, self.layer, cell, None, 512)
                        {
                            continue;
                        }
                        let point = g.xy(cell);
                        let (dx, dy) = (point.0 - self.edge.0, point.1 - self.edge.1);
                        let along = dx * self.u.0 + dy * self.u.1;
                        let cross = dx * self.perp.0 + dy * self.perp.1;
                        if along < cross.abs() {
                            continue;
                        }
                        let anchor_clash = placed.iter().any(|other| {
                            if other.net_id == self.id || other.layer != self.layer {
                                return false;
                            }
                            let gap = self.own_gap.max(other.gap);
                            let other_segs = &nets[other.net_idx].leads[other.lead_idx].segments;
                            (point.0 - other.anchor.0).hypot(point.1 - other.anchor.1)
                                < (self.search_width + other.anchor_width) * 0.5 + gap - 1e-6
                                || other_segs.iter().any(|os| {
                                    crate::ocean::pt_seg_dist(point, (os.x0, os.y0), (os.x1, os.y1))
                                        < (self.search_width + os.width) * 0.5 + gap + 1e-4
                                })
                        });
                        if anchor_clash {
                            continue;
                        }
                        for pts in self.candidate_shapes(tip, point, along, cross, &slot_offsets) {
                            let segs: Vec<TrackSegment> = pts
                                .windows(2)
                                .filter(|w| (w[0].0 - w[1].0).hypot(w[0].1 - w[1].1) > 1e-6)
                                .map(|w| TrackSegment {
                                    x0: w[0].0,
                                    y0: w[0].1,
                                    x1: w[1].0,
                                    y1: w[1].1,
                                    width: lead_w,
                                    net_id: self.id,
                                    layer: self.layer_name.clone(),
                                })
                                .collect();
                            if !segs.is_empty()
                                && self.segments_clear(&segs, lead_w, space, nets, placed)
                            {
                                return Some((cell, segs, point, lead_w));
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

/// Emit short, octilinear, DRC-checked escape stubs for trapped or crowded
/// elongated surface lands, storing each stub on its `Net` and freezing it
/// onto `solver.grid` so adjacent fine-pitch pads fan out without colliding.
pub(in crate::ocean::negotiated) fn leads(
    solver: &mut Solver<'_>,
    nets: &mut [Net],
    mode: LeadMode,
    scope: CopperScope,
) -> bool {
    let board = solver.board;
    let rules = solver.rules;
    if matches!(rules.pad_exits, PadExits::Disabled) {
        return false;
    }
    let layers = solver.grid.layers.clone();
    let polygons = grid::polygon_boxes(board);
    let around = widen::Surroundings::new(board, rules);
    let mut space: Option<widen::SegmentSpace<'_>> = None;
    let mut placed = Vec::<PlacedRef>::new();

    for (fi, fp) in board.footprints.iter().enumerate() {
        for (pi, p) in fp.pads.iter().enumerate() {
            // Skip thru-holes and custom polygon pads: a custom pad's bounding
            // box is not guaranteed conductive at its outer edge.
            if p.net_id == 0
                || p.thru_hole
                || p.polygon_half_size[0] > 0.
                || p.polygon_half_size[1] > 0.
                || polygons.contains_key(&(fi, pi))
            {
                continue;
            }
            let id = p.net_id;
            let rem45 = (p.rot_deg - (p.rot_deg / 45.).round() * 45.).abs();
            if rem45 > 1e-4 {
                continue;
            }
            let (long, short) = (p.size_x.max(p.size_y), p.size_x.min(p.size_y));
            if long < LAND * short {
                continue;
            }
            let Some(net_idx) = nets.iter().position(|n| n.id == id) else {
                continue;
            };
            let (width, search_width, own_gap, pitch, layer, area, layer_name) = {
                let g = solver.grid.for_net(id);
                let l = if p.copper_side.unwrap_or(fp.side) == Side::Front {
                    0
                } else {
                    g.layers.len() - 1
                };
                (
                    g.emitted_profile(id).width,
                    g.profile.width,
                    g.profile.gap,
                    g.pitch,
                    l,
                    g.area,
                    g.layers[l].clone(),
                )
            };
            let pad_side = p.copper_side.unwrap_or(fp.side);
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

            let stranded_or_trapped = {
                let g = solver.grid.for_net(id);
                let net = &nets[net_idx];
                net.tasks.iter().any(|job| {
                    let check_pin = |pin: Pin, other: Option<Pin>| {
                        if !pad_matches_pin(a, p, pin, layer) {
                            return false;
                        }
                        let owner = g.cells[layer * g.area + pin.cell].owner;
                        g.solid[pin.cell]
                            || (owner != 0 && owner != id)
                            || escape::trapped(
                                g,
                                id,
                                layer,
                                pin.cell,
                                other
                                    .filter(|o| pin.mask & o.mask != 0)
                                    .map(|o| o.cell),
                                512,
                            )
                    };
                    match job.goal {
                        Goal::Pin(other) => {
                            check_pin(job.start, Some(other)) || check_pin(other, Some(job.start))
                        }
                        Goal::Plane => check_pin(job.start, None),
                    }
                })
            };
            let crowded = mode == LeadMode::CrowdedAndTrapped
                && fp.pads.iter().any(|q| {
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
                    let span = (search_width + other.width) / 2. + own_gap.max(other.gap);
                    along.abs() < 1e-4 && across < span + pitch
                });
            if !stranded_or_trapped && !crowded {
                continue;
            }

            let space_ref = space.get_or_insert_with(|| {
                widen::SegmentSpace::new(board, rules, &layers, &polygons, &around, scope)
            });

            // Explicit non-Default net classes and unresolved class tables keep
            // their full width unless the user requested --taper-class.
            let mut widths = vec![width];
            if stranded_or_trapped
                && let Some(neck_floor) = rules.pad_exits.neck_floor_for(id)
                && neck_floor + 1e-6 < width
            {
                for cand in [
                    (width * 0.6).max(neck_floor),
                    (width * 0.45).max(neck_floor),
                    neck_floor,
                ] {
                    // Round up so quantization never drops below the fab minimum.
                    let w = ((cand * 1e4).ceil() / 1e4).clamp(neck_floor, width);
                    if w < width - 1e-6 && widths.iter().all(|&prev| (prev - w).abs() > 1e-4) {
                        widths.push(w);
                    }
                }
            }

            let exit = PadExit {
                board,
                id,
                layer,
                layer_name,
                pad_side,
                center: a,
                edge: (a.0 + u.0 * long * 0.5, a.1 + u.1 * long * 0.5),
                long,
                u,
                perp,
                search_width,
                own_gap,
                pitch,
            };
            let Some((cell, segs, point, lead_w)) = exit.find(
                solver.grid.for_net(id),
                space_ref,
                nets,
                &placed,
                &widths,
                stranded_or_trapped,
            ) else {
                continue;
            };

            let mut moved = false;
            for job in &mut nets[net_idx].tasks {
                let mut update = |pin: &mut Pin| {
                    if pad_matches_pin(a, p, *pin, layer) {
                        pin.cell = cell;
                        moved = true;
                    }
                };
                update(&mut job.start);
                if let Goal::Pin(other) = &mut job.goal {
                    update(other);
                }
            }
            if moved {
                if lead_w < width - 1e-6 {
                    eprintln!(
                        "[access] {}: short pad-exit lead {:.3} -> {:.3} mm",
                        board.net_name_by_id[&id], width, lead_w
                    );
                }
                solver.grid.freeze_leads(rules, &segs);
                let lead_idx = nets[net_idx].leads.len();
                nets[net_idx].leads.push(Lead {
                    node: layer * area + cell,
                    segments: segs,
                });
                placed.push(PlacedRef {
                    net_idx,
                    lead_idx,
                    net_id: id,
                    layer,
                    anchor: point,
                    anchor_width: search_width,
                    gap: own_gap,
                });
            }
        }
    }

    if !placed.is_empty() {
        for net in nets.iter_mut() {
            recompute_routable(&solver.grid, net);
        }
    }
    !placed.is_empty()
}
