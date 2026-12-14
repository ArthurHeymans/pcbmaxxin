//! A track center and a drill center are different resources. One through
//! drill reserves clearance on every copper layer, even on a plane layer.
use super::{Point, Rules};
use crate::ocean::{pt_seg_dist, seg_seg_dist};
use pcbmaxxin_core::{Board, Rect, Side};

pub(super) const WALL: u32 = u32::MAX;

#[derive(Default, Clone, Copy)]
pub(super) struct Cell {
    pub owner: u32,
    pub demand: u16,
    pub history: u16,
}

#[derive(Clone, Copy)]
enum Stencil {
    Exact,
    Swept,
}

const STEP_DIRS: [(f64, f64); 4] = [(1., 0.), (0., 1.), (1., -1.), (1., 1.)];

#[inline]
fn block_owner(slot: &mut u32, net: u32) {
    *slot = if net != 0 && (*slot == 0 || *slot == net) {
        net
    } else {
        WALL
    };
}

impl Cell {
    pub(super) fn block(&mut self, net: u32) {
        block_owner(&mut self.owner, net);
    }
}

// A two-pad net tie can have a copper bridge between the pad centers.
// A trace may approach its own end from outside the bridge, but the
// bridge itself must never become routing space for either net.
struct TieEnd {
    center: Point,
    radius: f64,
    net: u32,
}

fn tie_ends(board: &Board, layer: &str, rect: Rect) -> Option<[TieEnd; 2]> {
    let (cx, cy) = rect.center();
    let ends = if rect.width() > rect.height() {
        [(rect.x0, cy), (rect.x1, cy)]
    } else {
        [(cx, rect.y0), (cx, rect.y1)]
    };
    for (fp, src) in board.footprints.iter().zip(&board.doc.ast().footprints) {
        let [a, b] = fp.pads.as_slice() else { continue };
        if a.net_id == b.net_id
            || !src
                .net_tie_pad_groups
                .iter()
                .any(|g| g.contains(&a.name) && g.contains(&b.name))
        {
            continue;
        }
        let [p, q] = [a, b].map(|pad| TieEnd {
            center: fp.pad_world_pos(pad),
            radius: pad.corner_radius,
            net: pad.net_id,
        });
        let on_face = |pad: &pcbmaxxin_core::Pad| {
            !pad.thru_hole
                && pad.net_id != 0
                && pad.corner_radius > 0.
                && layer
                    == if pad.copper_side.unwrap_or(fp.side) == Side::Front {
                        "F.Cu"
                    } else {
                        "B.Cu"
                    }
        };
        let at = |p: Point, q: Point| (p.0 - q.0).hypot(p.1 - q.1) < 1e-6;
        if on_face(a)
            && on_face(b)
            && ((at(p.center, ends[0]) && at(q.center, ends[1]))
                || (at(p.center, ends[1]) && at(q.center, ends[0])))
        {
            return Some([p, q]);
        }
    }
    None
}

// A custom land with a tiny anchor is not symmetric about its pin.
// Keep the anchor as the terminal but center the keepout on the polygon.
fn polygon_boxes(board: &Board, pitch: f64) -> std::collections::BTreeMap<(usize, usize), Rect> {
    use kiutils_sexpr::{Atom, Node};
    fn text(n: &Node) -> Option<&str> {
        match n {
            Node::Atom {
                atom: Atom::Symbol(s) | Atom::Quoted(s),
                ..
            } => Some(s),
            _ => None,
        }
    }
    fn lists<'a>(nodes: &'a [Node], key: &'static str) -> impl Iterator<Item = &'a [Node]> {
        nodes.iter().filter_map(move |n| match n {
            Node::List { items, .. } if items.first().and_then(text) == Some(key) => {
                Some(items.as_slice())
            }
            _ => None,
        })
    }
    fn bounds(pad: &[Node], hx: f64, hy: f64) -> Option<Rect> {
        let primitives = lists(pad, "primitives").next()?;
        if primitives.len() != 2 {
            return None;
        }
        let poly = lists(primitives, "gr_poly").next()?;
        let half = lists(poly, "width")
            .next()?
            .get(1)
            .and_then(text)?
            .parse::<f64>()
            .ok()?
            * 0.5;
        if !half.is_finite() || half < 0. {
            return None;
        }
        let mut r = Rect {
            x0: -hx,
            y0: -hy,
            x1: hx,
            y1: hy,
        };
        let pts = lists(poly, "pts").next()?;
        let mut count = 0;
        for xy in lists(pts, "xy") {
            let x = text(xy.get(1)?)?.parse::<f64>().ok()?;
            let y = text(xy.get(2)?)?.parse::<f64>().ok()?;
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            r.x0 = r.x0.min(x - half);
            r.x1 = r.x1.max(x + half);
            r.y0 = r.y0.min(y - half);
            r.y1 = r.y1.max(y + half);
            count += 1;
        }
        (count >= 3 && count + 1 == pts.len()).then_some(r)
    }
    let mut boxes = std::collections::BTreeMap::new();
    let Some(Node::List { items, .. }) = board.doc.cst().nodes.first() else {
        return boxes;
    };
    for (fi, (fp, nodes)) in board
        .footprints
        .iter()
        .zip(lists(items, "footprint"))
        .enumerate()
    {
        if !fp
            .pads
            .iter()
            .any(|p| p.size_x.max(p.size_y) < pitch && p.polygon_half_size != [0., 0.])
        {
            continue;
        }
        // Match Board's copper-only pad indices, not raw stencil apertures.
        let source = &board.doc.ast().footprints[fi];
        let lands = lists(nodes, "pad")
            .zip(&source.pads)
            .filter_map(|(raw, pad)| {
                (pad.drill.is_some()
                    || pad.layers.is_empty()
                    || pad.layers.iter().any(|l| l.ends_with(".Cu")))
                .then_some(raw)
            });
        for (pi, (p, raw)) in fp.pads.iter().zip(lands).enumerate() {
            if !p.thru_hole
                && raw.get(1).and_then(text) == Some(p.name.as_str())
                && p.size_x.max(p.size_y) < pitch
                && raw.get(3).and_then(text) == Some("custom")
                && let Some(rect) = bounds(raw, p.size_x * 0.5, p.size_y * 0.5)
            {
                boxes.insert((fi, pi), rect);
            }
        }
    }
    boxes
}

#[derive(Clone)]
pub(super) struct Grid {
    pub gap: f64,
    wider: Vec<Grid>,
    members: Vec<u32>,
    pub nx: usize,
    pub ny: usize,
    pub layers: Vec<String>,
    pub pitch: f64,
    origin: Point,
    pub area: usize,
    pub holes: usize,
    pub cells: Vec<Cell>,
    pub plane_cost: Vec<u32>,
    pub solid: Vec<bool>,
    // Ownership of the four canonical undirected steps leaving a cell:
    // (+x, 0), (0, +y), (+x, -y), (+x, +y). Both endpoints may clear an
    // obstacle while the swept segment between them clips it.
    steps: Vec<[u32; 4]>,
    // Offsets relative to the center of a straight track and a through hole.
    wire: Vec<(isize, isize, bool)>,
    fringe: [Vec<(isize, isize, bool)>; 9],
    drill: Vec<(isize, isize, bool)>,
}

impl Grid {
    pub fn routing(board: &Board, rules: &Rules) -> Option<Self> {
        Self::routing_until(board, rules, None)
    }

    pub(super) fn routing_until(
        board: &Board,
        rules: &Rules,
        deadline: Option<std::time::Instant>,
    ) -> Option<Self> {
        let layers = Self::routing_layers(board)
            .map(|i| board.copper_layers[i].name.clone())
            .collect();
        let wide = Self::build(board, rules, None, layers, deadline)?;
        let Some(classes) = rules.classes.as_ref().filter(|_| wide.holes <= 8_000_000) else {
            return Some(wide);
        };
        let mut gaps: Vec<_> = classes
            .assigned()
            .filter_map(|(_, gap)| (gap < rules.clearance).then_some(gap))
            .collect();
        gaps.sort_by(f64::total_cmp);
        gaps.dedup();
        // Bound total cell count. If a level does not fit, round its nets
        // up to the strictest bank, never down to the default.
        gaps.truncate(16_000_000 / wide.holes - 2);
        let mut grid = Self::build(
            board,
            rules,
            Some(classes.normal),
            wide.layers.clone(),
            deadline,
        )?;
        for gap in gaps {
            grid.wider.push(Self::build(
                board,
                rules,
                Some(gap),
                wide.layers.clone(),
                deadline,
            )?);
        }
        grid.wider.push(wide);
        for (id, gap) in classes.assigned() {
            grid.wider
                .iter_mut()
                .find(|g| g.gap >= gap)?
                .members
                .push(id);
        }
        Some(grid)
    }

    pub fn for_net(&self, net: u32) -> &Grid {
        self.wider
            .iter()
            .find(|g| g.members.contains(&net))
            .unwrap_or(self)
    }

    pub fn views(&self) -> impl Iterator<Item = &Grid> {
        std::iter::once(self).chain(&self.wider)
    }

    pub fn banks_mut(&mut self) -> impl Iterator<Item = &mut [Cell]> {
        std::iter::once(self.cells.as_mut_slice())
            .chain(self.wider.iter_mut().map(|g| g.cells.as_mut_slice()))
    }

    // A routing layer index can differ from its physical stack index.
    // Outer copper is needed for pad access even when marked as power.
    pub(super) fn routing_layers(board: &Board) -> impl Iterator<Item = usize> + '_ {
        board.copper_layers.iter().enumerate().filter_map(|(i, l)| {
            (l.kind != "power" || matches!(l.name.as_str(), "F.Cu" | "B.Cu")).then_some(i)
        })
    }

    pub fn new(board: &Board, rules: &Rules) -> Option<Self> {
        let layers = Self::routing_layers(board)
            .map(|i| board.copper_layers[i].name.clone())
            .collect();
        Self::build(board, rules, None, layers, None)
    }

    pub fn refill(board: &Board, rules: &Rules) -> Option<Self> {
        // Flood existing fills across *all* layers. Mark dedicated inner
        // planes unavailable for new wire, not absent from connectivity.
        let layers = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        let mut grid = Self::build(board, rules, None, layers, None)?;
        for (i, layer) in board.copper_layers.iter().enumerate() {
            if layer.kind == "power" && i > 0 && i + 1 < grid.layers.len() {
                for cell in &mut grid.cells[i * grid.area..(i + 1) * grid.area] {
                    cell.block(0);
                }
            }
        }
        Some(grid)
    }

    pub(super) fn pad_phase(board: &Board, pitch: f64) -> [f64; 2] {
        let mut offsets = [[0usize; 100]; 2];
        for fp in &board.footprints {
            for pad in &fp.pads {
                let (x, y) = fp.pad_world_pos(pad);
                for (i, p) in [x, y].into_iter().enumerate() {
                    offsets[i][((p.rem_euclid(pitch) / pitch * 100.).round() as usize) % 100] += 1;
                }
            }
        }
        offsets.map(|axis| {
            axis.iter().enumerate().max_by_key(|(_, n)| *n).unwrap().0 as f64 * pitch / 100.
        })
    }

    fn build(
        board: &Board,
        rules: &Rules,
        gap: Option<f64>,
        layers: Vec<String>,
        deadline: Option<std::time::Instant>,
    ) -> Option<Self> {
        let expired = || deadline.is_some_and(|end| std::time::Instant::now() >= end);
        if expired() {
            return None;
        }
        if !(2..=8).contains(&layers.len()) || layers.first()? != "F.Cu" || layers.last()? != "B.Cu"
        {
            return None;
        }
        let pitch = rules.pitch;
        let nx = (board.outline.width() / pitch).ceil() as usize + 1;
        let ny = (board.outline.height() / pitch).ceil() as usize + 1;
        let area = nx.checked_mul(ny)?;
        let holes = area.checked_mul(layers.len())?;
        if nx < 4 || ny < 4 || holes > 16_000_000 {
            return None;
        }
        // Fit the routing lattice to pad rows, not to the location of the
        // surrounding sheet. Keep the two axes independent.
        let phases = Self::pad_phase(board, pitch);
        let origin = |start: f64, i: usize| {
            let phase = rules.lead_phase[i].unwrap_or(phases[i]);
            start - (start - phase).rem_euclid(pitch)
        };
        let plane_cost = layers
            .iter()
            .map(|name| {
                if !name.starts_with("In") {
                    return 0;
                }
                // A detour across a split supply layer is more likely to
                // sever a narrow neck than one across a continuous plane.
                match board
                    .zone_layers_by_net
                    .values()
                    .filter(|ls| ls.contains(name))
                    .count()
                {
                    0 => 0,
                    1 => 4,
                    _ => 9,
                }
            })
            .collect();
        let mut cells = vec![Cell::default(); holes + area];
        let mut solid = vec![false; area];
        let mut steps = vec![[0u32; 4]; holes];
        let mut grid = Self {
            gap: gap.unwrap_or(rules.clearance),
            wider: Vec::new(),
            members: Vec::new(),
            nx,
            ny,
            area,
            holes,
            pitch,
            layers,
            plane_cost,
            origin: (origin(board.outline.x0, 0), origin(board.outline.y0, 1)),
            cells: vec![],
            solid: vec![],
            steps: vec![],
            wire: vec![],
            fringe: Default::default(),
            drill: vec![],
        };
        let radius = rules.width / 2.;
        let via = rules.diameter / 2.;
        let clr = rules.clearance;
        let bit_all = (1 << grid.layers.len()) - 1;
        let boxes = polygon_boxes(board, pitch);
        for (fi, fp) in board.footprints.iter().enumerate() {
            if expired() {
                return None;
            }
            for (pi, pad) in fp.pads.iter().enumerate() {
                let (x, y) = fp.pad_world_pos(pad);
                let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
                let (x, y, half_x, half_y) = if let Some(rect) = boxes.get(&(fi, pi)) {
                    let (u, v) = rect.center();
                    (
                        x + cos * u + sin * v,
                        y - sin * u + cos * v,
                        rect.width() * 0.5,
                        rect.height() * 0.5,
                    )
                } else {
                    (
                        x,
                        y,
                        (0.5 * pad.size_x).max(pad.polygon_half_size[0]),
                        (0.5 * pad.size_y).max(pad.polygon_half_size[1]),
                    )
                };
                let w = 2. * (cos.abs() * half_x + sin.abs() * half_y);
                let h = 2. * (sin.abs() * half_x + cos.abs() * half_y);
                let r = pad.corner_radius;
                // Reserve the maximum around unassigned pads and any pad
                // whose class is stricter than this observer's.
                let clr = gap
                    .filter(|&g| {
                        pad.net_id != 0
                            && !rules.classes.as_ref().is_some_and(|c| {
                                c.assigned()
                                    .any(|(id, clearance)| id == pad.net_id && clearance > g)
                            })
                    })
                    .unwrap_or(clr);
                // A positive local override replaces net-class clearance in
                // KiCad. It cannot waive board minima or explicit knobs.
                let gap = if pad.thru_hole {
                    clr.max(pad.clearance).max(if pad.net_id == 0 {
                        rules.hole_clearance
                    } else {
                        0.
                    })
                } else if pad.clearance > 0. {
                    rules.pad_floor.max(pad.clearance)
                } else {
                    clr
                };
                // A pad override can relax copper spacing, not the board's
                // clearance from the drilled hole to foreign copper.
                let via_limit = (via + gap).max(rules.drill * 0.5 + rules.hole_clearance);
                let margin = via_limit.max(radius + pitch * std::f64::consts::SQRT_2 + gap);
                let layers = if pad.thru_hole {
                    bit_all
                } else if pad.copper_side.unwrap_or(fp.side) == Side::Front {
                    1
                } else {
                    1 << (grid.layers.len() - 1)
                };
                grid.visit(
                    (x, y),
                    (w * 0.5 + margin, h * 0.5 + margin),
                    |id, (cx, cy)| {
                        let dx = cx - x;
                        let dy = cy - y;
                        let a = ((cos * dx - sin * dy).abs() - half_x + r).max(0.);
                        let b = ((sin * dx + cos * dy).abs() - half_y + r).max(0.);
                        let dist = a.hypot(b) - r;
                        if dist < radius + gap - 1e-7 {
                            for layer in 0..grid.layers.len() {
                                if layers & (1 << layer) != 0 {
                                    cells[id + layer * area].block(pad.net_id);
                                }
                            }
                        }
                        if dist >= radius + gap - 1e-7 && dist < radius + gap + 1.415 * pitch {
                            let start = (cos * dx - sin * dy, sin * dx + cos * dy);
                            let (hx, hy) = (half_x - r, half_y - r);
                            for (k, (ux, uy)) in STEP_DIRS.into_iter().enumerate() {
                                let (x_step, y_step) = (ux * pitch, uy * pitch);
                                let end = (
                                    start.0 + cos * x_step - sin * y_step,
                                    start.1 + sin * x_step + cos * y_step,
                                );
                                if crate::ocean::seg_box_dist(start, end, -hx, -hy, hx, hy)
                                    < radius + gap + r - 1e-7
                                {
                                    for layer in 0..grid.layers.len() {
                                        if layers & (1 << layer) == 0 {
                                            continue;
                                        }
                                        block_owner(&mut steps[id + layer * area][k], pad.net_id);
                                    }
                                }
                            }
                        }
                        if dist < via_limit - 1e-7 {
                            // The annulus may meet its own copper. The drill
                            // must still stay outside the solder mask opening.
                            let outside = rules.annulus == super::Annulus::AllowContact
                                && dist >= rules.drill * 0.5 + pad.mask_margin.max(0.) + 0.020;
                            let allowed = if dist >= via + gap - 1e-7
                                || (!pad.thru_hole && (pad.heatsink || outside))
                            {
                                pad.net_id
                            } else {
                                0
                            };
                            cells[id + holes].block(allowed);
                        }
                    },
                );
            }
        }
        for (layer, artwork) in board.copper_graphics() {
            use pcbmaxxin_core::board::Artwork;
            let index = grid.layers.iter().position(|l| *l == layer);
            let (rect, owner, gap) = match artwork {
                Artwork::Copper(rect) => (rect, Some(0), clr),
                // Unowned mask artwork can expose nearby copper. Leave
                // clearance around it, unlike an opening for a pad.
                Artwork::Window { bounds, owner } => {
                    (bounds, owner, if owner == Some(0) { clr } else { 0. })
                }
                Artwork::Aperture {
                    start: a,
                    end: b,
                    radius: r,
                } => {
                    grid.visit(
                        ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5),
                        (
                            (a.0 - b.0).abs() * 0.5 + r + via,
                            (a.1 - b.1).abs() * 0.5 + r + via,
                        ),
                        |id, p| {
                            let d = pt_seg_dist(p, a, b) - r;
                            if d < via {
                                cells[id + holes].block(0);
                            }
                            if let Some(li) = index
                                // Keep the entire swept trace, including the midpoint
                                // of diagonal steps, outside the mask opening.
                                && d < radius + pitch * std::f64::consts::FRAC_1_SQRT_2
                            {
                                cells[id + area * li].block(0);
                            }
                        },
                    );
                    continue;
                }
            };
            let tie = match artwork {
                Artwork::Copper(_) => tie_ends(board, &layer, rect),
                _ => None,
            };
            let margin = via + gap;
            grid.visit(
                rect.center(),
                (rect.width() * 0.5 + margin, rect.height() * 0.5 + margin),
                |id, (x, y)| {
                    let dx = (rect.x0 - x).max(x - rect.x1).max(0.);
                    let dy = (rect.y0 - y).max(y - rect.y1).max(0.);
                    let d = dx.hypot(dy);
                    if d < margin {
                        cells[id + holes].block(0);
                    }
                    if let (Some(li), Some(owner)) = (index, owner)
                        && d < (radius + gap).hypot(pitch * std::f64::consts::FRAC_1_SQRT_2)
                    {
                        let approach = tie.as_ref().and_then(|ends| {
                            // Even the midpoint of a diagonal must stay outside.
                            if d <= radius.hypot(pitch * std::f64::consts::FRAC_1_SQRT_2) {
                                return None;
                            }
                            let u = x.clamp(rect.x0, rect.x1);
                            let v = y.clamp(rect.y0, rect.y1);
                            ends.iter().find(|e| {
                                (e.center.0 - u).hypot(e.center.1 - v) + radius <= e.radius
                            })
                        });
                        cells[id + area * li].block(approach.map_or(owner, |end| end.net));
                    }
                },
            );
        }
        for ko in &board.keepouts {
            let rect = ko.rect;
            grid.visit(
                rect.center(),
                (0.5 * rect.width() + via, 0.5 * rect.height() + via),
                |id, (x, y)| {
                    if ko.no_vias && ko.intersects_disk(x, y, via + 0.001) {
                        cells[holes + id].block(0);
                    }
                    if ko.no_tracks && ko.intersects_disk(x, y, radius + 0.001) {
                        for (i, l) in grid.layers.iter().enumerate() {
                            if ko.layers.is_empty()
                                || ko.layers.iter().any(|s| s == l || s == "*.Cu")
                            {
                                cells[id + i * area].block(0);
                            }
                        }
                    }
                },
            );
        }
        // Exclude the exterior, including outline notches. Only use parity
        // when Edge.Cuts is a set of closed line contours.
        let mut ends = std::collections::BTreeSet::new();
        for &(x, y, u, v) in &board.edge_cuts {
            for p in [(x, y), (u, v)] {
                let key = ((p.0 * 1e6).round() as i64, (p.1 * 1e6).round() as i64);
                if !ends.insert(key) {
                    ends.remove(&key);
                }
            }
        }
        let closed = ends.is_empty() && !board.edge_cuts.is_empty();
        for row in 0..ny {
            if expired() {
                return None;
            }
            let y = grid.xy(row * nx).1;
            let mut cuts: Vec<_> = board
                .edge_cuts
                .iter()
                .filter(|&&(_, a, _, b)| (a > y) != (b > y))
                .map(|&(x, a, u, b)| x + (y - a) * (u - x) / (b - a))
                .collect();
            cuts.sort_by(f64::total_cmp);
            let mut i = 0;
            for col in 0..nx {
                let id = row * nx + col;
                let x = grid.xy(id).0;
                while i < cuts.len() && cuts[i] < x {
                    i += 1;
                }
                let mut d = (x - board.outline.x0)
                    .min(board.outline.x1 - x)
                    .min(y - board.outline.y0)
                    .min(board.outline.y1 - y);
                if closed && i % 2 == 0 {
                    d = 0.;
                }
                if d < rules.edge + via {
                    cells[holes + id].block(0);
                }
                if d < rules.edge + radius {
                    solid[id] = true;
                }
            }
        }
        for &(x, y, u, v) in &board.edge_cuts {
            let margin = rules.edge + via;
            grid.visit(
                ((x + u) / 2., (y + v) / 2.),
                ((u - x).abs() * 0.5 + margin, (v - y).abs() * 0.5 + margin),
                |id, p| {
                    let d = pt_seg_dist(p, (x, y), (u, v));
                    if d < rules.edge + radius {
                        solid[id] = true;
                    }
                    if d < rules.edge + via {
                        cells[holes + id].block(0);
                    }
                },
            );
        }
        let clr = grid.gap;
        let rules = Rules {
            clearance: clr,
            ..*rules
        };
        let tv = rules.trace_via();
        let vv = rules.via_via();
        let range = (vv.max(tv) / pitch).ceil() as isize;
        for y in -range..=range {
            for x in -range..=range {
                let d = (x as f64).hypot(y as f64) * pitch;
                // Along a diagonal the nearest point may be halfway between two
                // grid samples. Include that distance in the swept circle.
                let swept = |r: f64| {
                    d < r - 1e-7
                        || ((x + y) & 1 != 0
                            && x != 0
                            && y != 0
                            && (x.abs() - y.abs()).abs() == 1
                            && d * d - 0.5 * pitch * pitch < r * r - 1e-9)
                };
                if swept(tv) {
                    grid.wire.push((x, y, swept(rules.width + clr)));
                }
                if d < vv - 1e-7 {
                    grid.drill.push((x, y, swept(tv)));
                }
            }
        }
        // Consecutive wire samples overlap. For each unit step retain only
        // offsets not covered by the previous sample. A drill-only exclusion
        // there does not cover a wire exclusion here. wire is in (y, x) order.
        for (i, fringe) in grid.fringe.iter_mut().enumerate() {
            let (dx, dy) = ((i % 3) as isize - 1, (i / 3) as isize - 1);
            for &(x, y, wire) in &grid.wire {
                let prev = grid
                    .wire
                    .binary_search_by_key(&(y + dy, x + dx), |&(u, v, _)| (v, u));
                if !prev.is_ok_and(|j| !wire || grid.wire[j].2) {
                    fringe.push((x, y, wire));
                }
            }
        }
        grid.cells = cells;
        grid.solid = solid;
        grid.steps = steps;
        Some(grid)
    }
    /// Existing copper is continuous, not snapped to the new lattice. Stamp
    /// exact cell clearance so minimum-pitch parallel lanes stay open, and
    /// block any axial or 45-degree step whose centerline clips frozen copper.
    /// Through drills see obstacles on every layer.
    pub(super) fn freeze(&mut self, board: &Board, rules: &Rules, allowed: &[String]) {
        self.restrict_layers(allowed);
        self.freeze_copper(rules, &board.segments, &board.vias, |_| 0);
        for grid in &mut self.wider {
            grid.freeze(board, rules, allowed);
        }
    }

    // A straight grid step costs 10. Bias rather than block nonpreferred
    // layers and seed congestion history outside the requested rectangle.
    pub(super) fn prefer(&mut self, preferred: &[String], corridor: Option<[f64; 4]>) {
        if !preferred.is_empty() {
            for (layer, cost) in self.layers.iter().zip(&mut self.plane_cost) {
                if !preferred.contains(layer) {
                    *cost += 5;
                }
            }
        }
        if let Some([left, top, right, bottom]) = corridor {
            for xy in 0..self.area {
                let (x, y) = self.xy(xy);
                if x < left || x > right || y < top || y > bottom {
                    for l in 0..self.layers.len() {
                        self.cells[l * self.area + xy].history = 5;
                    }
                }
            }
        }
        for grid in &mut self.wider {
            grid.prefer(preferred, corridor);
        }
    }

    fn restrict_layers(&mut self, allowed: &[String]) {
        for (i, layer) in self.layers.iter().enumerate() {
            if !allowed.is_empty() && !allowed.contains(layer) {
                for c in &mut self.cells[i * self.area..(i + 1) * self.area] {
                    c.block(0);
                }
            }
        }
    }

    // A diagnostic search may pay to cross retained copper. Static obstacles
    // and layer constraints stay hard. Never use this grid to emit a route.
    pub(super) fn probe_copper(&mut self, board: &Board, rules: &Rules, allowed: &[String]) {
        self.restrict_layers(allowed);
        let mut cells = std::mem::take(&mut self.cells);
        self.copper_cells(rules, &board.segments, &board.vias, |id, _| {
            cells[id].demand = 1
        });
        self.cells = cells;
        for grid in &mut self.wider {
            grid.probe_copper(board, rules, allowed);
        }
    }

    pub(super) fn freeze_region(
        &mut self,
        board: &Board,
        rules: &Rules,
        rect: Rect,
        deadline: std::time::Instant,
    ) -> bool {
        for chunk in board.segments.chunks(128) {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            self.freeze_copper(rules, chunk, &[], std::convert::identity);
        }
        self.freeze_copper(rules, &[], &board.vias, std::convert::identity);
        for xy in 0..self.area {
            let (x, y) = self.xy(xy);
            let margin = (x - rect.x0)
                .min(rect.x1 - x)
                .min(y - rect.y0)
                .min(rect.y1 - y);
            if margin < rules.width / 2. {
                self.solid[xy] = true;
            }
            if margin < rules.diameter / 2. {
                self.cells[self.holes + xy].block(0);
            }
        }
        self.wider
            .iter_mut()
            .all(|grid| grid.freeze_region(board, rules, rect, deadline))
            && std::time::Instant::now() < deadline
    }

    pub(super) fn freeze_repairs(&mut self, rules: &Rules, repairs: &super::islands::Bridge) {
        self.freeze_copper(
            rules,
            &repairs.tracks,
            &repairs.vias,
            std::convert::identity,
        );
    }

    fn freeze_copper(
        &mut self,
        rules: &Rules,
        tracks: &[super::TrackSegment],
        vias: &[super::Via],
        owner: fn(u32) -> u32,
    ) {
        let mut cells = std::mem::take(&mut self.cells);
        self.copper_cells_mode(rules, tracks, vias, Stencil::Exact, |id, net| {
            cells[id].block(if id >= self.holes { 0 } else { owner(net) });
        });
        self.cells = cells;
        // Exact cell clearance preserves parallel minimum-pitch lanes; block
        // any axial or 45-degree step whose centerline clips a frozen track or via.
        let pitch = self.pitch;
        let area = self.area;
        let clr = self.gap;
        let mut steps = std::mem::take(&mut self.steps);
        for s in tracks {
            let Some(l) = self.layers.iter().position(|name| *name == s.layer) else {
                continue;
            };
            let wire = (rules.width + s.width) * 0.5 + clr;
            let r = wire + 1.415 * pitch;
            let net = owner(s.net_id);
            self.visit(
                ((s.x0 + s.x1) * 0.5, (s.y0 + s.y1) * 0.5),
                ((s.x1 - s.x0).abs() * 0.5 + r, (s.y1 - s.y0).abs() * 0.5 + r),
                |i, (x, y)| {
                    let d = pt_seg_dist((x, y), (s.x0, s.y0), (s.x1, s.y1));
                    if d >= wire - 1e-7 && d < r {
                        for (k, (ux, uy)) in STEP_DIRS.into_iter().enumerate() {
                            if seg_seg_dist(
                                (x, y),
                                (x + ux * pitch, y + uy * pitch),
                                (s.x0, s.y0),
                                (s.x1, s.y1),
                            ) < wire - 1e-7
                            {
                                block_owner(&mut steps[l * area + i][k], net);
                            }
                        }
                    }
                },
            );
        }
        for v in vias {
            let land = (v.size * 0.5 + clr).max(v.drill * 0.5 + rules.hole_clearance);
            let wire = rules.width * 0.5 + land;
            let r = wire + 1.415 * pitch;
            let net = owner(v.net_id);
            self.visit((v.x, v.y), (r, r), |i, (x, y)| {
                let d = (x - v.x).hypot(y - v.y);
                if d >= wire - 1e-7 && d < r {
                    for (k, (ux, uy)) in STEP_DIRS.into_iter().enumerate() {
                        if pt_seg_dist((v.x, v.y), (x, y), (x + ux * pitch, y + uy * pitch))
                            < wire - 1e-7
                        {
                            for l in 0..self.layers.len() {
                                block_owner(&mut steps[l * area + i][k], net);
                            }
                        }
                    }
                }
            });
        }
        self.steps = steps;
    }

    pub(super) fn copper_cells(
        &self,
        rules: &Rules,
        tracks: &[super::TrackSegment],
        vias: &[super::Via],
        mark: impl FnMut(usize, u32),
    ) {
        // Diagnostic callers (explain, blockers) keep conservative swept cells
        // so they never report a path clear that the hard edge stencil rejects.
        self.copper_cells_mode(rules, tracks, vias, Stencil::Swept, mark);
    }

    fn copper_cells_mode(
        &self,
        rules: &Rules,
        tracks: &[super::TrackSegment],
        vias: &[super::Via],
        stencil: Stencil,
        mut mark: impl FnMut(usize, u32),
    ) {
        let inflate = |radius: f64| match stencil {
            Stencil::Swept => radius.hypot(self.pitch * std::f64::consts::FRAC_1_SQRT_2),
            Stencil::Exact => radius,
        };
        let clr = self.gap;
        let via = (rules.diameter * 0.5 + clr).max(rules.drill * 0.5 + rules.hole_clearance);
        for s in tracks {
            let layer = self.layers.iter().position(|l| *l == s.layer);
            let wire = inflate((rules.width + s.width) * 0.5 + clr);
            let hole = via + s.width * 0.5;
            let r = wire.max(hole);
            self.visit(
                ((s.x0 + s.x1) * 0.5, (s.y0 + s.y1) * 0.5),
                ((s.x1 - s.x0).abs() * 0.5 + r, (s.y1 - s.y0).abs() * 0.5 + r),
                |i, (x, y)| {
                    let d = pt_seg_dist((x, y), (s.x0, s.y0), (s.x1, s.y1));
                    if d < wire - 1e-7
                        && let Some(l) = layer
                    {
                        mark(l * self.area + i, s.net_id);
                    }
                    if d < hole - 1e-7 {
                        mark(self.holes + i, s.net_id);
                    }
                },
            );
        }
        for v in vias {
            let land = (v.size * 0.5 + clr).max(v.drill * 0.5 + rules.hole_clearance);
            let wire = inflate(rules.width * 0.5 + land);
            let hole = (via + v.size * 0.5)
                .max(rules.diameter * 0.5 + land)
                .max((rules.drill + v.drill) * 0.5 + rules.drill_spacing);
            let r = wire.max(hole);
            self.visit((v.x, v.y), (r, r), |i, (x, y)| {
                let d = (x - v.x).hypot(y - v.y);
                if d < wire - 1e-7 {
                    for l in 0..self.layers.len() {
                        mark(l * self.area + i, v.net_id);
                    }
                }
                if d < hole - 1e-7 {
                    mark(self.holes + i, v.net_id);
                }
            });
        }
    }

    /// Check a continuous edit against the same static stencil as the maze.
    /// Reject cells touching *any* pad, including the moving net's own pad.
    /// Demand belongs to the old route and is checked separately in geometry.
    pub(super) fn clear_span(&self, s: &pcbmaxxin_core::TrackSegment) -> bool {
        let Some(layer) = self.layers.iter().position(|l| *l == s.layer) else {
            return false;
        };
        let (dx, dy) = (s.x1 - s.x0, s.y1 - s.y0);
        let steps = ((dx.hypot(dy) * 2. / self.pitch).ceil() as usize).max(1);
        (0..=steps).all(|k| {
            let t = k as f64 / steps as f64;
            let x = (s.x0 + t * dx - self.origin.0) / self.pitch;
            let y = (s.y0 + t * dy - self.origin.1) / self.pitch;
            if x < 0. || y < 0. || x.ceil() >= self.nx as f64 || y.ceil() >= self.ny as f64 {
                return false;
            }
            [y.floor() as usize, y.ceil() as usize]
                .into_iter()
                .all(|row| {
                    [x.floor() as usize, x.ceil() as usize]
                        .into_iter()
                        .all(|col| {
                            let xy = row * self.nx + col;
                            !self.solid[xy] && self.cells[layer * self.area + xy].owner == 0
                        })
                })
        })
    }

    pub fn free_for_wire(&self, id: usize, net: u32) -> bool {
        let c = self.cells[id];
        !self.solid[id % self.area] && c.demand == 0 && (c.owner == 0 || c.owner == net)
    }
    #[inline]
    pub fn permits_step(&self, id: usize, next: usize, dx: isize, dy: isize, net: u32) -> bool {
        if dx == 0 && dy == 0 {
            return true;
        }
        let (from, dir) = if dy == 0 {
            (if dx > 0 { id } else { next }, 0)
        } else if dx == 0 {
            (if dy > 0 { id } else { next }, 1)
        } else {
            (if dx > 0 { id } else { next }, if dx == dy { 3 } else { 2 })
        };
        let owner = self.steps[from][dir];
        owner == 0 || owner == net
    }
    pub fn at(&self, p: Point) -> usize {
        let x = (((p.0 - self.origin.0) / self.pitch).round() as usize).min(self.nx - 1);
        let y = (((p.1 - self.origin.1) / self.pitch).round() as usize).min(self.ny - 1);
        y * self.nx + x
    }
    pub fn xy(&self, id: usize) -> Point {
        let i = id % self.area;
        (
            self.origin.0 + (i % self.nx) as f64 * self.pitch,
            self.origin.1 + (i / self.nx) as f64 * self.pitch,
        )
    }
    fn visit(&self, (x, y): Point, (rx, ry): Point, mut f: impl FnMut(usize, Point)) {
        let lo = self.at((x - rx, y - ry));
        let hi = self.at((x + rx, y + ry));
        for row in lo / self.nx..=hi / self.nx {
            for col in lo % self.nx..=hi % self.nx {
                let i = row * self.nx + col;
                f(i, self.xy(i));
            }
        }
    }
    pub fn halo(&self, id: usize, f: impl FnMut(usize)) {
        self.step_halo(id, None, f);
    }

    pub fn step_halo(&self, id: usize, previous: Option<usize>, mut f: impl FnMut(usize)) {
        let center = id % self.area;
        let (x, y) = ((center % self.nx) as isize, (center / self.nx) as isize);
        let via = id >= self.holes;
        let offsets = if via {
            &self.drill
        } else if let Some(prev) = previous
            && prev / self.area == id / self.area
        {
            let prev = prev % self.area;
            let dx = x - (prev % self.nx) as isize;
            let dy = y - (prev / self.nx) as isize;
            if dx.abs() <= 1 && dy.abs() <= 1 {
                &self.fringe[(4 + dx + 3 * dy) as usize]
            } else {
                &self.wire
            }
        } else {
            &self.wire
        };
        for &(dx, dy, wire) in offsets {
            let (xx, yy) = ((x + dx) as usize, (y + dy) as usize);
            if xx >= self.nx || yy >= self.ny {
                continue;
            }
            let at = yy * self.nx + xx;
            f(self.holes + at);
            if wire {
                if via {
                    for l in 0..self.layers.len() {
                        f(l * self.area + at);
                    }
                } else {
                    f(id - center + at);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pcbmaxxin_core::{Knobs, TrackSegment};
    use std::path::Path;

    #[test]
    fn frozen_copper_allows_exact_pitch_lane_and_blocks_clipping_axial_step() {
        let file = Path::new("tests/fixtures/rectangle.kicad_pcb");
        let board = Board::load(file).unwrap();
        let mut rules = Rules::for_project(&board, &Knobs::default(), file, 0.08, false).unwrap();
        rules.width = 0.20;
        rules.clearance = 0.20;
        rules.pitch = 0.08;
        let mut grid = Grid::routing(&board, &rules).unwrap();

        let a = grid.at((grid.origin.0 + 1.6, grid.origin.1 + 1.6));
        let (ax, ay) = grid.xy(a);
        let b = a + 1; // (+pitch, 0) horizontal step
        let parallel = TrackSegment {
            x0: ax - 0.8,
            y0: ay + 0.40,
            x1: ax + 0.8,
            y1: ay + 0.40,
            width: 0.20,
            layer: "F.Cu".into(),
            net_id: 1,
        };
        // Exact minimum pitch (0.40 mm = width + clearance): both cells and step stay open.
        grid.freeze_copper(&rules, &[parallel], &[], std::convert::identity);
        assert!(grid.free_for_wire(a, 2));
        assert!(grid.free_for_wire(b, 2));
        assert!(grid.permits_step(a, b, 1, 0, 2));
        assert!(grid.permits_step(b, a, -1, 0, 2));

        // Endpoint 0.399 mm above midpoint (ax + 0.04, ay): 0.401 mm from both a and b,
        // so both cells clear 0.40 mm while the horizontal step clips it.
        let stub = TrackSegment {
            x0: ax + 0.04,
            y0: ay - 0.399,
            x1: ax + 0.04,
            y1: ay - 1.0,
            width: 0.20,
            layer: "F.Cu".into(),
            net_id: 1,
        };
        grid.freeze_copper(&rules, &[stub], &[], std::convert::identity);
        assert!(grid.free_for_wire(a, 2));
        assert!(grid.free_for_wire(b, 2));
        assert!(!grid.permits_step(a, b, 1, 0, 2));
        assert!(!grid.permits_step(b, a, -1, 0, 2));
        assert!(grid.permits_step(a, b, 1, 0, 1));
    }
}
