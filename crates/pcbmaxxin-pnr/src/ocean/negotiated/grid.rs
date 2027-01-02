//! A track center and a drill center are different resources. One through
//! drill reserves clearance on every copper layer, even on a plane layer.
use super::{NetClasses, Point, Profile, RoutingScope, Rules};
use crate::ocean::{pt_seg_dist, seg_seg_dist};
use pcbmaxxin_core::{Board, Rect, Side};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub(super) const WALL: u32 = u32::MAX;
/// The most that repeated conflicts can add to the price of a cell.
pub(super) const MAX_HISTORY: u16 = 2000;
/// A via enters a neck in one cell, a track in about ten.
const NECK_VIA_PRICE: u16 = 10 * MAX_HISTORY;
const _: () = assert!(pcbmaxxin_core::board::MAX_NET_ID < WALL);

#[derive(Default, Clone, Copy)]
pub(super) struct Cell {
    pub owner: u32,
    pub demand: u16,
    pub history: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Direction {
    East = 0,
    South = 1,
    NorthEast = 2,
    SouthEast = 3,
}

impl Direction {
    const ALL: [Self; 4] = [Self::East, Self::South, Self::NorthEast, Self::SouthEast];

    #[inline]
    const fn grid_delta(self) -> (isize, isize) {
        match self {
            Self::East => (1, 0),
            Self::South => (0, 1),
            Self::NorthEast => (1, -1),
            Self::SouthEast => (1, 1),
        }
    }

    #[inline]
    const fn offset(self) -> (f64, f64) {
        let (dx, dy) = self.grid_delta();
        (dx as f64, dy as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Step {
    pub from: usize,
    pub direction: Direction,
}

impl Step {
    #[inline]
    pub(super) fn canonical(id: usize, next: usize, dx: isize, dy: isize) -> Option<Self> {
        if dx == 0 && dy == 0 {
            return None;
        }
        let (from, direction) = if dy == 0 {
            (if dx > 0 { id } else { next }, Direction::East)
        } else if dx == 0 {
            (if dy > 0 { id } else { next }, Direction::South)
        } else {
            (
                if dx > 0 { id } else { next },
                if dx == dy {
                    Direction::SouthEast
                } else {
                    Direction::NorthEast
                },
            )
        };
        Some(Self { from, direction })
    }

    pub(super) fn from_cells(grid: &Grid, a: usize, b: usize) -> Option<Self> {
        step_from_indices(grid.nx, grid.area, a, b)
    }

    pub(super) fn midpoint(self, grid: &Grid) -> Point {
        let (x, y) = grid.xy(self.from);
        let (ux, uy) = self.direction.offset();
        (x + ux * grid.pitch * 0.5, y + uy * grid.pitch * 0.5)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Resource {
    Wire(usize),
    Drill(usize),
    Step(Step),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum CopperRef {
    Segment(usize),
    Via(usize),
}

#[derive(Clone, Copy)]
pub(super) enum FreezeOwner {
    /// Block every net, including the copper's own net.
    Wall,
    /// Keep wire and step ownership by net; drills stay walled.
    WireOnly,
    /// Tracks keep ownership on wire, step, and drill cells so plane bridges
    /// can drill beside same-net traces; vias still wall drills.
    OwnedTrackDrills,
}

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
            pad.smd_side().is_some_and(|side| {
                pad.net_id != 0
                    && pad.corner_radius > 0.
                    && layer == if side == Side::Front { "F.Cu" } else { "B.Cu" }
            })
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

// A custom land need not be symmetric about its pin. Keep the anchor as the
// terminal but put the keepout around the anchor and the drawn copper. Lands
// with other primitives keep the symmetric bound of `polygon_half_size`.
pub(super) fn polygon_boxes(board: &Board) -> std::collections::BTreeMap<(usize, usize), Rect> {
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
    fn point(n: &[Node]) -> Option<Point> {
        let x = text(n.get(1)?)?.parse::<f64>().ok()?;
        let y = text(n.get(2)?)?.parse::<f64>().ok()?;
        (x.is_finite() && y.is_finite()).then_some((x, y))
    }
    fn bounds(pad: &[Node], hx: f64, hy: f64) -> Option<Rect> {
        // KiCad draws every other anchor as a circle as wide as the first size.
        let rect = lists(pad, "options")
            .flat_map(|o| lists(o, "anchor"))
            .any(|a| a.get(1).and_then(text) == Some("rect"));
        let hy = if rect { hy } else { hx };
        let mut r = Rect {
            x0: -hx,
            y0: -hy,
            x1: hx,
            y1: hy,
        };
        // The first item is the `primitives` keyword.
        for node in lists(pad, "primitives").next()?.iter().skip(1) {
            let Node::List { items: shape, .. } = node else {
                return None;
            };
            let half = lists(shape, "width")
                .next()?
                .get(1)
                .and_then(text)?
                .parse::<f64>()
                .ok()?
                * 0.5;
            if !half.is_finite() || half < 0. {
                return None;
            }
            let mut cover = |(x, y): Point, reach: f64| {
                r.x0 = r.x0.min(x - reach);
                r.x1 = r.x1.max(x + reach);
                r.y0 = r.y0.min(y - reach);
                r.y1 = r.y1.max(y + reach);
            };
            let find = |key| lists(shape, key).next().and_then(point);
            match shape.first().and_then(text)? {
                "gr_rect" | "gr_line" => {
                    cover(find("start")?, half);
                    cover(find("end")?, half);
                }
                "gr_circle" => {
                    let (x, y) = find("center")?;
                    let (u, v) = find("end")?;
                    cover((x, y), (x - u).hypot(y - v) + half);
                }
                "gr_poly" => {
                    let pts = lists(shape, "pts").next()?;
                    // An arc inside the outline can leave the hull of its corners.
                    if lists(pts, "xy").count() + 1 != pts.len() {
                        return None;
                    }
                    for xy in lists(pts, "xy") {
                        cover(point(xy)?, half);
                    }
                }
                _ => return None,
            }
        }
        Some(r)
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
        let has_custom = fp
            .pads
            .iter()
            .any(|p| !p.is_thru_hole() && p.polygon_half_size != [0., 0.]);
        let has_offset = fp
            .pads
            .iter()
            .any(|p| p.is_thru_hole() && p.polygon_half_size != [0., 0.]);
        if !has_custom && !has_offset {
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
            if raw.get(1).and_then(text) != Some(p.name.as_str()) {
                continue;
            }
            // Moves the copper, but not the position, of any pad.
            let offset = lists(raw, "drill")
                .flat_map(|d| lists(d, "offset"))
                .next()
                .and_then(point);
            if !p.is_thru_hole()
                && raw.get(3).and_then(text) == Some("custom")
                && let Some(r) = bounds(raw, p.size_x * 0.5, p.size_y * 0.5)
            {
                let (ox, oy) = offset.unwrap_or_default();
                boxes.insert(
                    (fi, pi),
                    Rect {
                        x0: r.x0 + ox,
                        y0: r.y0 + oy,
                        x1: r.x1 + ox,
                        y1: r.y1 + oy,
                    },
                );
            } else if p.is_thru_hole()
                && raw.get(3).and_then(text) != Some("custom")
                && let Some((ox, oy)) = offset
            {
                let (dx, dy) = lists(raw, "rect_delta")
                    .next()
                    .and_then(|d| {
                        Some((
                            d.get(1).and_then(text)?.parse::<f64>().ok()?,
                            d.get(2).and_then(text)?.parse::<f64>().ok()?,
                        ))
                    })
                    .unwrap_or((0., 0.));
                let hx = p.size_x * 0.5 + dy.abs() * 0.5;
                let hy = p.size_y * 0.5 + dx.abs() * 0.5;
                boxes.insert(
                    (fi, pi),
                    Rect {
                        x0: ox - hx,
                        y0: oy - hy,
                        x1: ox + hx,
                        y1: oy + hy,
                    },
                );
            }
        }
    }
    boxes
}

/// Grid offsets a routed cell of one profile reserves against another:
/// wire offsets around a track cell, drill offsets around a via. The flag
/// marks offsets that also block wire, not only drills.
#[derive(Clone, Default)]
pub(super) struct Stencil {
    wire: Vec<(isize, isize, bool)>,
    fringe: [Vec<(isize, isize, bool)>; 9],
    drill: Vec<(isize, isize, bool)>,
}

fn stencil_radius(reach: f64, pitch: f64) -> Option<isize> {
    const MAX_RADIUS: f64 = 1024.0;
    if !reach.is_finite() || !pitch.is_finite() || pitch <= 0. || reach < 0. {
        return None;
    }
    let cells = (reach / pitch).ceil();
    if !cells.is_finite() || cells > MAX_RADIUS {
        return None;
    }
    Some(cells as isize + 1)
}

impl Stencil {
    /// What `source` copper reserves on a grid that routes `observer`.
    /// Two nets keep the larger gap; hole clearance applies to each drill.
    fn new(pitch: f64, rules: &Rules, source: Profile, observer: Profile) -> Option<Self> {
        let gap = source.gap.max(observer.gap);
        let hole = rules.hole_clearance;
        let land = |p: Profile| (p.diameter * 0.5 + gap).max(p.drill * 0.5 + hole);
        // Source track to observer via, source via to observer track.
        let track_via = source.width * 0.5 + land(observer);
        let via_track = observer.width * 0.5 + land(source);
        let track_track = (source.width + observer.width) * 0.5 + gap;
        let via_via = ((source.diameter + observer.diameter) * 0.5 + gap)
            .max((source.diameter + observer.drill) * 0.5 + hole)
            .max((observer.diameter + source.drill) * 0.5 + hole)
            .max((source.drill + observer.drill) * 0.5 + rules.drill_spacing);
        let reach = [track_track, track_via, via_track, via_via]
            .into_iter()
            .fold(0., f64::max);
        let range = stencil_radius(reach, pitch)?;
        let mut stencil = Self::default();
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
                if swept(track_via) || swept(track_track) {
                    stencil.wire.push((x, y, swept(track_track)));
                }
                if d < via_via - 1e-7 || swept(via_track) {
                    stencil.drill.push((x, y, swept(via_track)));
                }
            }
        }
        // Consecutive wire samples overlap. For each unit step retain only
        // offsets not covered by the previous sample. A drill-only exclusion
        // there does not cover a wire exclusion here. wire is in (y, x) order.
        for (i, fringe) in stencil.fringe.iter_mut().enumerate() {
            let (dx, dy) = ((i % 3) as isize - 1, (i / 3) as isize - 1);
            for &(x, y, wire) in &stencil.wire {
                let prev = stencil
                    .wire
                    .binary_search_by_key(&(y + dy, x + dx), |&(u, v, _)| (v, u));
                if !prev.is_ok_and(|j| !wire || stencil.wire[j].2) {
                    fringe.push((x, y, wire));
                }
            }
        }
        Some(stencil)
    }
}

#[derive(Clone)]
pub(super) struct Grid {
    pub profile: Profile,
    wider: Vec<Grid>,
    /// Nets assigned to this view, mapped to their declared class profile
    /// (which may be narrower than `profile` when the cell budget merges views).
    members: HashMap<u32, Profile>,
    pub nx: usize,
    pub ny: usize,
    pub layers: Vec<String>,
    pub pitch: f64,
    origin: Point,
    pub area: usize,
    pub holes: usize,
    pub cells: Vec<Cell>,
    pub plane_cost: Vec<u32>,
    pub smd_via_near: Vec<bool>,
    pub solid: Vec<bool>,
    // Ownership of the four canonical undirected steps leaving a cell:
    // (+x, 0), (0, +y), (+x, -y), (+x, +y). Both endpoints may clear an
    // obstacle while the swept segment between them clips it.
    // Parallel orders change demand, never swept-step ownership. Only
    // freezing additional copper needs a private copy of this table.
    steps: Arc<Vec<[u32; 4]>>,
    // Keepout-clipping steps are checked after routing on whole-board ocean runs
    // and sealed directly into steps by freeze, freeze_region, and explain.
    forbidden_steps: Arc<std::collections::HashSet<Step>>,
    reserved: std::collections::HashSet<usize>,
    // What this grid's own copper reserves, and what copper routed on
    // each view reserves here, indexed like views().
    stencil: Stencil,
    sources: Vec<Stencil>,
}

fn step_from_indices(nx: usize, area: usize, a: usize, b: usize) -> Option<Step> {
    if nx == 0 || area == 0 || a / area != b / area {
        return None;
    }
    let (axy, bxy) = (a % area, b % area);
    let dx = isize::try_from(bxy % nx).ok()? - isize::try_from(axy % nx).ok()?;
    let dy = isize::try_from(bxy / nx).ok()? - isize::try_from(axy / nx).ok()?;
    if dx.abs() > 1 || dy.abs() > 1 {
        return None;
    }
    Step::canonical(a, b, dx, dy)
}

/// Most holes (cells on all routing layers) one routing view may have.
pub(super) const MAX_HOLES: usize = 16_000_000;
/// A view with more holes than this leaves no room for a second one in
/// `MAX_HOLES`, and its board counts as large.
pub(super) const LARGE_HOLES: usize = MAX_HOLES / 2;
pub(super) const MAX_LAYERS: usize = 31;

fn grid_dims(
    width: f64,
    height: f64,
    pitch: f64,
    layers: usize,
) -> Option<(usize, usize, usize, usize)> {
    if !(2..=MAX_LAYERS).contains(&layers)
        || !pitch.is_finite()
        || pitch <= 0.
        || !width.is_finite()
        || !height.is_finite()
        || width < 0.
        || height < 0.
    {
        return None;
    }
    let nx_f = (width / pitch).ceil();
    let ny_f = (height / pitch).ceil();
    if !nx_f.is_finite()
        || !ny_f.is_finite()
        || nx_f < 0.
        || ny_f < 0.
        || nx_f >= MAX_HOLES as f64
        || ny_f >= MAX_HOLES as f64
    {
        return None;
    }
    let nx = (nx_f as usize).checked_add(1)?;
    let ny = (ny_f as usize).checked_add(1)?;
    let area = nx.checked_mul(ny)?;
    let holes = area.checked_mul(layers)?;
    (nx >= 4 && ny >= 4 && holes <= MAX_HOLES).then_some((nx, ny, area, holes))
}

#[inline]
fn offset_xy_index(
    x: isize,
    y: isize,
    nx: usize,
    ny: usize,
    dx: isize,
    dy: isize,
) -> Option<usize> {
    let xx = usize::try_from(x.checked_add(dx)?).ok()?;
    let yy = usize::try_from(y.checked_add(dy)?).ok()?;
    (xx < nx && yy < ny).then(|| yy * nx + xx)
}

/// Merge sorted class profiles, each with its net count, into at most
/// `budget` views of neighbours. Pick the grouping that widens the fewest
/// nets the least. Returns the views and the view of each profile.
fn merge_views(profiles: &[(Profile, usize)], budget: usize) -> (Vec<Profile>, Vec<usize>) {
    let n = profiles.len();
    let budget = budget.clamp(1, n.max(1));
    let span = |i: usize, j: usize| {
        let top = profiles[i..j]
            .iter()
            .fold(profiles[i].0, |a, &(b, _)| a.max(b));
        let waste = profiles[i..j].iter().map(|&(p, nets)| {
            nets as f64 * (top.width - p.width + top.gap - p.gap + top.diameter - p.diameter)
        });
        (top, waste.sum::<f64>())
    };
    // best[g][j]: least waste for the first j profiles in g views.
    let mut best = vec![vec![(f64::INFINITY, 0); n + 1]; budget + 1];
    best[0][0].0 = 0.;
    for g in 1..=budget {
        for j in 1..=n {
            for i in g - 1..j {
                let cost = best[g - 1][i].0 + span(i, j).1;
                if cost < best[g][j].0 {
                    best[g][j] = (cost, i);
                }
            }
        }
    }
    let g = (1..=budget)
        .min_by(|&a, &b| best[a][n].0.total_cmp(&best[b][n].0))
        .unwrap_or(1);
    let (mut views, mut of) = (Vec::new(), vec![0; n]);
    let (mut g, mut j) = (g, n);
    while j > 0 {
        let i = best[g][j].1;
        views.push(span(i, j).0);
        of[i..j].fill(g - 1);
        (g, j) = (g - 1, i);
    }
    views.reverse();
    (views, of)
}

/// How many views of `holes` each routing may keep at once. A large board
/// gets a bigger total, so that it still has at least four and does not route
/// every net at the widest class. A view takes 24 to 29 bytes per hole.
fn views_that_fit(holes: usize) -> usize {
    let budget = if holes <= LARGE_HOLES {
        MAX_HOLES
    } else {
        4 * MAX_HOLES
    };
    budget / holes.max(1)
}

/// The class profiles with their net counts, and the view each one routes
/// on beside the Default view.
struct ClassViews {
    profiles: Vec<(Profile, usize)>,
    views: Vec<Profile>,
    of: Vec<usize>,
}

impl ClassViews {
    fn new_for(classes: &NetClasses, capacity: usize, active_nets: Option<&HashSet<u32>>) -> Self {
        let mut profiles: Vec<(Profile, usize)> = Vec::new();
        for (id, p) in classes.assigned() {
            if active_nets.is_some_and(|set| !set.contains(&id)) {
                continue;
            }
            match profiles.iter_mut().find(|(q, _)| *q == p) {
                Some((_, nets)) => *nets += 1,
                None => profiles.push((p, 1)),
            }
        }
        if profiles.is_empty() {
            return Self {
                profiles,
                views: Vec::new(),
                of: Vec::new(),
            };
        }
        profiles.sort_by(|(a, _), (b, _)| {
            let key = |p: &Profile| [p.gap, p.width, p.diameter, p.drill];
            let (a, b) = (key(a), key(b));
            a.iter()
                .zip(&b)
                .map(|(x, y)| x.total_cmp(y))
                .fold(std::cmp::Ordering::Equal, std::cmp::Ordering::then)
        });
        let (views, of) = merge_views(&profiles, capacity.saturating_sub(1).max(1));
        Self {
            profiles,
            views,
            of,
        }
    }

    /// Every class profile with the one it routes at.
    fn routed(&self) -> impl Iterator<Item = (Profile, Profile)> + '_ {
        self.profiles
            .iter()
            .zip(&self.of)
            .map(|(&(own, _), &i)| (own, self.views[i]))
    }
}

impl Grid {
    /// Number of class views that share `MAX_HOLES` at this sampling pitch.
    /// Pitch selection prefers such grids to a large one, which gets the
    /// bigger budget of `views_that_fit`.
    pub(super) fn view_capacity(board: &Board, pitch: f64) -> usize {
        Self::window_holes(board, pitch, board.outline).map_or(0, |holes| MAX_HOLES / holes)
    }

    /// Whether the views that fit at `pitch` enlarge no class by more than
    /// a tenth, or by more than the views at `coarse` already do.
    pub(super) fn keeps_classes(
        board: &Board,
        classes: Option<&NetClasses>,
        pitch: f64,
        coarse: f64,
    ) -> bool {
        let [capacity, before] = [pitch, coarse].map(|p| Self::view_capacity(board, p));
        // A finer pitch must not turn a small grid with classes into a large one.
        if capacity < before.clamp(1, if classes.is_some() { 2 } else { 1 }) {
            return false;
        }
        classes.is_none_or(|classes| {
            let [next, now] = [pitch, coarse].map(|p| {
                let views = Self::window_holes(board, p, board.outline).map_or(0, views_that_fit);
                ClassViews::new_for(classes, views, None)
            });
            let sizes = |p: Profile| [p.width, p.gap, p.diameter];
            next.routed()
                .zip(now.routed())
                .all(|((own, next), (_, now))| {
                    let limits = sizes(own).into_iter().zip(sizes(now));
                    sizes(next)
                        .into_iter()
                        .zip(limits)
                        .all(|(next, (own, now))| next <= now.max(own * 1.1))
                })
        })
    }

    /// Holes needed by one routing view of `region` at `pitch`.
    pub(super) fn window_holes(board: &Board, pitch: f64, region: Rect) -> Option<usize> {
        grid_dims(
            region.width(),
            region.height(),
            pitch,
            Self::routing_layers(board).count(),
        )
        .map(|(_, _, _, holes)| holes)
    }

    /// Whether `rect` with `layers` at `pitch` fits within `max_holes`.
    pub(super) fn fits_region(rect: Rect, layers: usize, pitch: f64, max_holes: usize) -> bool {
        grid_dims(rect.width(), rect.height(), pitch, layers)
            .is_some_and(|(_, _, _, holes)| holes <= max_holes.min(MAX_HOLES))
    }

    /// Smallest pitch (rounded up to 1 um) for which `rect` with `layers`
    /// fits within `max_holes` (capped at `MAX_HOLES`).
    pub(super) fn min_pitch(rect: Rect, layers: usize, max_holes: usize) -> Option<f64> {
        let limit = max_holes.min(MAX_HOLES);
        if !(2..=MAX_LAYERS).contains(&layers)
            || rect.width() <= 0.
            || rect.height() <= 0.
            || limit == 0
        {
            return None;
        }
        let fits = |um: u64| Self::fits_region(rect, layers, um as f64 * 1e-3, limit);
        // grid_dims requires nx >= 4 and ny >= 4, which holds when min_dim / pitch > 2.
        let min_dim = rect.width().min(rect.height());
        let mut hi = (min_dim * 500.).floor().min(1e9) as u64;
        while hi >= 25 && (min_dim / (hi as f64 * 1e-3)).ceil() < 3. {
            hi -= 1;
        }
        if hi < 25 || !fits(hi) {
            return None;
        }
        let mut lo = 25u64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo as f64 * 1e-3)
    }

    pub(super) fn routing_in(
        board: &Board,
        scope: &RoutingScope,
        deadline: Option<std::time::Instant>,
    ) -> Option<Self> {
        let rules = scope.rules();
        let region = scope.bounds();
        let active = scope.active_nets();
        let layers = Self::routing_layers(board)
            .map(|i| board.copper_layers[i].name.clone())
            .collect();
        let Some(classes) = rules.classes.as_ref() else {
            return Self::build(board, rules, None, layers, region, deadline);
        };
        if let Some(single) = classes.single_profile(active) {
            return Self::build(board, rules, Some(single), layers, region, deadline);
        }
        let active_assigned = || {
            classes
                .assigned()
                .filter(|&(id, _)| active.is_none_or(|set| set.contains(&id)))
        };
        let mut grid = Self::build(board, rules, Some(classes.normal), layers, region, deadline)?;
        // Bound total cell count. If every class cannot have its own view,
        // merge neighbours. Each net takes the view its class was merged
        // into, never the default.
        let ClassViews {
            profiles,
            views,
            of,
        } = ClassViews::new_for(classes, views_that_fit(grid.holes), active);
        for profile in views {
            let view = Self::build(
                board,
                rules,
                Some(profile),
                grid.layers.clone(),
                region,
                deadline,
            )?;
            grid.wider.push(view);
        }
        for (&(profile, count), &index) in profiles.iter().zip(&of) {
            let merged = grid.wider[index].profile;
            if merged != profile {
                eprintln!(
                    "[grid] cell budget merged {count} nets from w/d/dr/g {:.3}/{:.3}/{:.3}/{:.3} into {:.3}/{:.3}/{:.3}/{:.3} mm view (emitting at declared class)",
                    profile.width,
                    profile.diameter,
                    profile.drill,
                    profile.gap,
                    merged.width,
                    merged.diameter,
                    merged.drill,
                    merged.gap
                );
            }
        }
        for (id, p) in active_assigned() {
            let i = profiles.iter().position(|&(q, _)| q == p)?;
            grid.wider[of[i]].members.insert(id, p);
        }
        let profiles: Vec<_> = grid.views().map(|g| g.profile).collect();
        let stencils = |view: &Grid| -> Option<Vec<Stencil>> {
            let observer = view.profile;
            profiles
                .iter()
                .map(|&source| Stencil::new(view.pitch, rules, source, observer))
                .collect()
        };
        grid.sources = stencils(&grid)?;
        for i in 0..grid.wider.len() {
            grid.wider[i].sources = stencils(&grid.wider[i])?;
        }
        Some(grid)
    }

    pub fn for_net(&self, net: u32) -> &Grid {
        self.wider
            .iter()
            .find(|g| g.members.contains_key(&net))
            .unwrap_or(self)
    }

    /// Declared class profile for copper emission. May be narrower than the
    /// merged search view when the cell budget combines class views; narrower
    /// copper on the same centerline preserves every clearance checked in search.
    pub(super) fn emitted_profile(&self, net: u32) -> Profile {
        self.views()
            .find_map(|g| g.members.get(&net).copied())
            .unwrap_or(self.profile)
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
        Self::build(board, rules, None, layers, board.outline, None)
    }

    /// Every copper layer, dedicated inner planes included.
    pub(super) fn physical(board: &Board, rules: &Rules) -> Option<Self> {
        let layers = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        Self::build(board, rules, None, layers, board.outline, None)
    }

    /// Physical grid, coarsening pitch (up to `rules.diameter`) only if
    /// `rules.pitch` exceeds `MAX_HOLES`. Safe only when cell IDs stay local.
    pub(super) fn physical_fitting(
        board: &Board,
        rules: &Rules,
        class: Option<Profile>,
    ) -> Option<Self> {
        let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        Self::build(board, rules, class, layers.clone(), board.outline, None).or_else(|| {
            let pitch = Self::min_pitch(board.outline, layers.len(), MAX_HOLES)?;
            if pitch > rules.diameter {
                return None;
            }
            let mut coarse = rules.clone();
            coarse.pitch = pitch;
            coarse.lead_phase = [None; 2];
            Self::build(board, &coarse, class, layers, board.outline, None)
        })
    }

    fn mask_inner_planes(board: &Board, grid: &mut Self) {
        // Flood existing fills across *all* layers. Mark dedicated inner
        // planes unavailable for new wire, not absent from connectivity.
        for (i, layer) in board.copper_layers.iter().enumerate() {
            if layer.kind == "power" && i > 0 && i + 1 < grid.layers.len() {
                for cell in &mut grid.cells[i * grid.area..(i + 1) * grid.area] {
                    cell.block(0);
                }
            }
        }
    }

    /// Strict physical refill grid sharing pitch and cell geometry with the solver.
    pub fn refill(board: &Board, rules: &Rules) -> Option<Self> {
        let mut grid = Self::physical(board, rules)?;
        Self::mask_inner_planes(board, &mut grid);
        Some(grid)
    }

    /// Refill grid that may coarsen pitch for self-contained island passes.
    pub(super) fn refill_fitting(
        board: &Board,
        rules: &Rules,
        class: Option<Profile>,
    ) -> Option<Self> {
        let mut grid = Self::physical_fitting(board, rules, class)?;
        Self::mask_inner_planes(board, &mut grid);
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
        class: Option<Profile>,
        layers: Vec<String>,
        region: Rect,
        deadline: Option<std::time::Instant>,
    ) -> Option<Self> {
        let profile = class.unwrap_or(Profile {
            width: rules.width,
            diameter: rules.diameter,
            drill: rules.drill,
            gap: rules.clearance,
        });
        let expired = || deadline.is_some_and(|end| std::time::Instant::now() >= end);
        if expired() {
            return None;
        }
        if !(2..=MAX_LAYERS).contains(&layers.len())
            || layers.first()? != "F.Cu"
            || layers.last()? != "B.Cu"
        {
            return None;
        }
        let region = region.intersect(board.outline)?;
        let pitch = rules.pitch;
        let (nx, ny, area, holes) =
            grid_dims(region.width(), region.height(), pitch, layers.len())?;
        // Fit the routing lattice to pad rows, not to the location of the
        // surrounding sheet. Keep the two axes independent.
        let phases = Self::pad_phase(board, pitch);
        let origin = |start: f64, i: usize| {
            let phase = rules.lead_phase[i].unwrap_or(phases[i]);
            start - (start - phase).rem_euclid(pitch)
        };
        let plane_cost = layers
            .iter()
            .map(|name| rules.layer_plane_cost(board, name))
            .collect();
        let mut cells = vec![Cell::default(); holes + area];
        let mut smd_via_near = vec![false; area];
        let mut smd_heatsink = vec![false; area];
        let mut solid = vec![false; area];
        let mut steps = vec![[0u32; 4]; holes];
        let mut grid = Self {
            profile,
            wider: Vec::new(),
            members: HashMap::new(),
            nx,
            ny,
            area,
            holes,
            pitch,
            layers,
            plane_cost,
            smd_via_near: vec![],
            origin: (origin(region.x0, 0), origin(region.y0, 1)),
            cells: vec![],
            solid: vec![],
            steps: Arc::default(),
            forbidden_steps: Arc::default(),
            reserved: Default::default(),
            stencil: Stencil::default(),
            sources: Vec::new(),
        };
        let radius = profile.width / 2.;
        let via = profile.diameter / 2.;
        let clr = rules.clearance;
        let bit_all = (1u32 << grid.layers.len()) - 1;
        let boxes = polygon_boxes(board);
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
                // Reserve the maximum around unassigned pads. A class view
                // keeps the larger of its own gap and the pad's class gap.
                let clr = match &rules.classes {
                    Some(c) if class.is_some() && pad.net_id != 0 => {
                        let owner = c.profile(pad.net_id);
                        profile.gap.max(owner.gap)
                    }
                    _ => clr,
                };
                let gap = rules.pad_clearance(pad, clr);
                // A pad override can relax copper spacing, not the board's
                // clearance from the drilled hole to foreign copper.
                let via_limit = (via + gap).max(profile.drill * 0.5 + rules.hole_clearance);
                let margin = via_limit.max(radius + pitch * std::f64::consts::SQRT_2 + gap);
                let layers = match pad.copper {
                    pcbmaxxin_core::PadCopper::Through => bit_all,
                    pcbmaxxin_core::PadCopper::Smd(Side::Front) => 1,
                    pcbmaxxin_core::PadCopper::Smd(Side::Back) => 1u32 << (grid.layers.len() - 1),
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
                            for dir in Direction::ALL {
                                let (ux, uy) = dir.offset();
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
                                        block_owner(
                                            &mut steps[id + layer * area][dir as usize],
                                            pad.net_id,
                                        );
                                    }
                                }
                            }
                        }
                        if dist < via_limit - 1e-7 {
                            // The annulus may meet its own copper. The drill
                            // must still stay outside the solder mask opening.
                            let outside = rules.annulus == super::Annulus::AllowContact
                                && dist >= profile.drill * 0.5 + pad.mask_margin.max(0.) + 0.020;
                            if !pad.is_thru_hole() && dist < via + gap - 1e-7 {
                                if pad.heatsink {
                                    smd_heatsink[id] = true;
                                } else if outside {
                                    smd_via_near[id] = true;
                                }
                            }
                            let allowed = if dist >= via + gap - 1e-7
                                || (!pad.is_thru_hole() && (pad.heatsink || outside))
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
        let mut forbidden_steps = std::collections::HashSet::new();
        for ko in &board.keepouts {
            let rect = ko.rect;
            // Keep the existing cell margin so the search lattice stays
            // unchanged. Swept steps use only export-rounding headroom.
            let cell = radius + 0.001;
            let track = radius + 0.00001;
            let reach = track + pitch * std::f64::consts::SQRT_2;
            let margin = reach.max(via + 0.001);
            grid.visit(
                rect.center(),
                (0.5 * rect.width() + margin, 0.5 * rect.height() + margin),
                |id, (x, y)| {
                    if ko.no_vias && ko.intersects_disk(x, y, via + 0.001) {
                        cells[holes + id].block(0);
                    }
                    if !ko.no_tracks {
                        return;
                    }
                    if ko.intersects_disk(x, y, cell) {
                        for (i, l) in grid.layers.iter().enumerate() {
                            if ko.matches_layer(l) {
                                cells[id + i * area].block(0);
                            }
                        }
                        return;
                    }
                    // Both adjacent cells may clear a corner while the
                    // segment between them clips the zone.
                    if !ko.intersects_disk(x, y, reach) {
                        return;
                    }
                    let (col, row) = ((id % nx) as isize, (id / nx) as isize);
                    for dir in Direction::ALL {
                        let (dx, dy) = dir.grid_delta();
                        let (nc, nr) = (col + dx, row + dy);
                        if nc < 0 || nr < 0 || nc >= nx as isize || nr >= ny as isize {
                            continue;
                        }
                        let (ux, uy) = dir.offset();
                        let to = (x + ux * pitch, y + uy * pitch);
                        if ko.intersects_segment((x, y), to, track) {
                            for (i, l) in grid.layers.iter().enumerate() {
                                if ko.matches_layer(l) {
                                    forbidden_steps.insert(Step {
                                        from: id + i * area,
                                        direction: dir,
                                    });
                                }
                            }
                        }
                    }
                },
            );
            if expired() {
                return None;
            }
        }
        // Exclude the exterior, including outline notches. Only use parity
        // when Edge.Cuts is a set of closed line contours (1 um endpoint tolerance).
        let mut ends = std::collections::BTreeSet::new();
        for &(x, y, u, v) in &board.edge_cuts {
            for p in [(x, y), (u, v)] {
                let key = ((p.0 * 1e3).round() as i64, (p.1 * 1e3).round() as i64);
                if !ends.insert(key) {
                    ends.remove(&key);
                }
            }
        }
        let closed = ends.is_empty() && !board.edge_cuts.is_empty();
        let mut row_cuts: Vec<Vec<f64>> = if closed {
            let mut buckets = vec![Vec::new(); ny];
            for &(x, a, u, b) in &board.edge_cuts {
                if a == b {
                    continue;
                }
                let lo = a.min(b);
                let hi = a.max(b);
                let r0 = (((lo - grid.origin.1) / pitch).floor() as isize).clamp(0, ny as isize)
                    as usize;
                let r1 =
                    (((hi - grid.origin.1) / pitch).ceil() as isize).clamp(-1, ny as isize - 1);
                if r1 < r0 as isize {
                    continue;
                }
                for (row, bucket) in buckets
                    .iter_mut()
                    .enumerate()
                    .take(r1 as usize + 1)
                    .skip(r0)
                {
                    let y = grid.xy(row * nx).1;
                    if (a > y) != (b > y) {
                        bucket.push(x + (y - a) * (u - x) / (b - a));
                    }
                }
            }
            buckets
        } else {
            Vec::new()
        };
        for row in 0..ny {
            if expired() {
                return None;
            }
            let y = grid.xy(row * nx).1;
            let cuts: &[f64] = match row_cuts.get_mut(row) {
                Some(v) => {
                    v.sort_by(f64::total_cmp);
                    v
                }
                None => &[],
            };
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
            // A wide trace can need more room from a cut than a via.
            let margin = rules.edge + via.max(radius);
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
            if expired() {
                return None;
            }
        }
        let edge_track = rules.edge + radius + 0.00001;
        let edge_reach = edge_track + pitch * std::f64::consts::SQRT_2;
        for &(x, y, u, v) in &board.edge_cuts {
            grid.visit(
                ((x + u) / 2., (y + v) / 2.),
                (
                    (u - x).abs() * 0.5 + edge_reach,
                    (v - y).abs() * 0.5 + edge_reach,
                ),
                |id, p| {
                    let d = pt_seg_dist(p, (x, y), (u, v));
                    if d < edge_track || d >= edge_reach {
                        return;
                    }
                    let (col, row) = ((id % nx) as isize, (id / nx) as isize);
                    for dir in Direction::ALL {
                        let (dx, dy) = dir.grid_delta();
                        let (nc, nr) = (col + dx, row + dy);
                        if nc < 0 || nr < 0 || nc >= nx as isize || nr >= ny as isize {
                            continue;
                        }
                        let (ux, uy) = dir.offset();
                        let to = (p.0 + ux * pitch, p.1 + uy * pitch);
                        if seg_seg_dist(p, to, (x, y), (u, v)) < edge_track {
                            for l in 0..grid.layers.len() {
                                forbidden_steps.insert(Step {
                                    from: id + l * area,
                                    direction: dir,
                                });
                            }
                        }
                    }
                },
            );
            if expired() {
                return None;
            }
        }
        for (near, &heat) in smd_via_near.iter_mut().zip(&smd_heatsink) {
            if heat {
                *near = false;
            }
        }
        grid.stencil = Stencil::new(pitch, rules, profile, profile)?;
        grid.cells = cells;
        grid.smd_via_near = smd_via_near;
        grid.solid = solid;
        grid.steps = Arc::new(steps);
        grid.forbidden_steps = Arc::new(forbidden_steps);
        Some(grid)
    }
    /// Existing copper is continuous, not snapped to the new lattice. Stamp
    /// exact cell clearance so minimum-pitch parallel lanes stay open, and
    /// block any axial or 45-degree step whose centerline clips frozen copper.
    /// Through drills see obstacles on every layer.
    pub(super) fn freeze(&mut self, board: &Board, rules: &Rules, allowed: &[String]) {
        self.restrict_layers(allowed);
        self.freeze_copper(rules, &board.segments, &board.vias, FreezeOwner::Wall);
        self.seal_forbidden_local();
        for grid in &mut self.wider {
            grid.freeze(board, rules, allowed);
        }
    }

    pub(super) fn freeze_board(&mut self, board: &Board, rules: &Rules, owner: FreezeOwner) {
        self.freeze_copper(rules, &board.segments, &board.vias, owner);
    }

    pub(super) fn freeze_bridge(
        &mut self,
        rules: &Rules,
        bridge: &super::islands::Bridge,
        owner: FreezeOwner,
    ) {
        self.freeze_copper(rules, &bridge.tracks, &bridge.vias, owner);
    }

    pub(super) fn has_high_plane_cost(&self) -> bool {
        self.plane_cost.iter().any(|&cost| cost > 9)
    }

    // A straight grid step costs 10. Bias rather than block nonpreferred
    // layers and seed congestion history outside the requested rectangle.
    pub(super) fn prefer(&mut self, preferred: &[String], corridor: Option<[f64; 4]>) {
        if !preferred.is_empty() {
            for (layer, cost) in self.layers.iter().zip(&mut self.plane_cost) {
                if preferred.contains(layer) {
                    *cost = 0;
                } else {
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

    /// Price tracks out of a neck on every class view. Crossing it stays
    /// possible, because a pin may have no other way out.
    pub(super) fn reserve_neck(&mut self, neck: &super::islands::Neck) {
        // No track can enter a dedicated plane, but every via cuts it.
        let layer = self.layers.iter().position(|name| *name == neck.layer);
        let wire = neck.wire_radius(self.profile);
        let drill = neck.drill_radius(self.profile);
        let reach = wire.max(drill);
        let mut near = Vec::new();
        for &p in &neck.points {
            self.visit(p, (reach, reach), |id, q| {
                let d = (p.0 - q.0).hypot(p.1 - q.1);
                near.extend(layer.filter(|_| d <= wire).map(|l| l * self.area + id));
                near.extend((d <= drill).then_some(self.holes + id));
            });
        }
        for id in near {
            self.cells[id].history = if id < self.holes {
                MAX_HISTORY
            } else {
                NECK_VIA_PRICE
            };
            self.reserved.insert(id);
        }
        for grid in &mut self.wider {
            grid.reserve_neck(neck);
        }
    }

    /// Whether a cell belongs to a neck. Edits after the search ignore its
    /// price, so they must ask.
    pub(super) fn is_reserved(&self, id: usize) -> bool {
        self.reserved.contains(&id)
    }

    /// Clear negotiation history while keeping reserved pour-neck prices intact.
    pub(super) fn clear_unreserved_history(&mut self) {
        for (id, cell) in self.cells.iter_mut().enumerate() {
            if !self.reserved.contains(&id) {
                cell.history = 0;
            }
        }
        for grid in &mut self.wider {
            grid.clear_unreserved_history();
        }
    }

    pub(super) fn restrict_layers(&mut self, allowed: &[String]) {
        for (i, layer) in self.layers.iter().enumerate() {
            if !allowed.is_empty() && !allowed.contains(layer) {
                for c in &mut self.cells[i * self.area..(i + 1) * self.area] {
                    c.block(0);
                }
            }
        }
        for grid in &mut self.wider {
            grid.restrict_layers(allowed);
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
            self.freeze_copper(rules, chunk, &[], FreezeOwner::WireOnly);
        }
        self.freeze_copper(rules, &[], &board.vias, FreezeOwner::WireOnly);
        self.restrict_region(rect);
        self.seal_forbidden_local();
        self.wider
            .iter_mut()
            .all(|grid| grid.freeze_region(board, rules, rect, deadline))
            && std::time::Instant::now() < deadline
    }

    pub(super) fn restrict_region(&mut self, rect: Rect) {
        for xy in 0..self.area {
            let (x, y) = self.xy(xy);
            let margin = (x - rect.x0)
                .min(rect.x1 - x)
                .min(y - rect.y0)
                .min(rect.y1 - y);
            if margin < self.profile.width / 2. {
                self.solid[xy] = true;
            }
            if margin < self.profile.diameter / 2. {
                self.cells[self.holes + xy].block(0);
            }
        }
    }

    // A lead is fixed even for nets routed in another width/clearance bank.
    pub(super) fn freeze_leads(&mut self, rules: &Rules, leads: &[super::TrackSegment]) {
        self.freeze_copper(rules, leads, &[], FreezeOwner::WireOnly);
        for view in &mut self.wider {
            view.freeze_leads(rules, leads);
        }
    }

    pub(super) fn freeze_repairs(&mut self, rules: &Rules, repairs: &super::islands::Bridge) {
        self.freeze_copper(rules, &repairs.tracks, &repairs.vias, FreezeOwner::WireOnly);
    }

    fn freeze_copper(
        &mut self,
        rules: &Rules,
        tracks: &[super::TrackSegment],
        vias: &[super::Via],
        mode: FreezeOwner,
    ) {
        let mut cells = std::mem::take(&mut self.cells);
        let mut ownership = std::mem::take(&mut self.steps);
        let steps = Arc::make_mut(&mut ownership);
        self.visit_copper(rules, tracks, vias, |resource, copper| {
            let (net, is_via) = match copper {
                CopperRef::Segment(i) => (tracks[i].net_id, false),
                CopperRef::Via(i) => (vias[i].net_id, true),
            };
            let wire_owner = match mode {
                FreezeOwner::Wall => 0,
                FreezeOwner::WireOnly | FreezeOwner::OwnedTrackDrills => net,
            };
            let drill_owner = match mode {
                FreezeOwner::OwnedTrackDrills if !is_via => net,
                _ => 0,
            };
            match resource {
                Resource::Wire(id) => cells[id].block(wire_owner),
                Resource::Drill(id) => cells[id].block(drill_owner),
                Resource::Step(s) => {
                    block_owner(&mut steps[s.from][s.direction as usize], wire_owner)
                }
            }
        });
        self.cells = cells;
        self.steps = ownership;
    }

    /// Single exact clearance visitor shared by hard freezing and diagnostics.
    /// Emits wire cells, through-drill cells, and any axial or 45-degree step
    /// whose endpoints clear the copper while its centerline clips it.
    pub(super) fn visit_copper(
        &self,
        rules: &Rules,
        tracks: &[super::TrackSegment],
        vias: &[super::Via],
        mark: impl FnMut(Resource, CopperRef),
    ) {
        self.visit_at_gap(rules, tracks, vias, self.profile.gap, mark);
    }

    pub(super) fn visit_at_gap(
        &self,
        rules: &Rules,
        tracks: &[super::TrackSegment],
        vias: &[super::Via],
        clr: f64,
        mut mark: impl FnMut(Resource, CopperRef),
    ) {
        let pitch = self.pitch;
        let area = self.area;
        let own = self.profile;
        // Fixed copper keeps its own net's class clearance too.
        let gap = |net: u32| match &rules.classes {
            Some(c) if net != 0 => clr.max(c.profile(net).gap),
            Some(_) => clr.max(rules.clearance),
            None => clr,
        };
        for (idx, s) in tracks.iter().enumerate() {
            let clr = gap(s.net_id);
            let via = (own.diameter * 0.5 + clr).max(own.drill * 0.5 + rules.hole_clearance);
            let layer = self.layers.iter().position(|l| *l == s.layer);
            let wire = (own.width + s.width) * 0.5 + clr;
            let hole = via + s.width * 0.5;
            let step_r = wire + 1.415 * pitch;
            let r = step_r.max(hole);
            let item = CopperRef::Segment(idx);
            self.visit_band((s.x0, s.y0), (s.x1, s.y1), r, |i, (x, y)| {
                let d = pt_seg_dist((x, y), (s.x0, s.y0), (s.x1, s.y1));
                if let Some(l) = layer {
                    if d < wire - rules.tolerance {
                        mark(Resource::Wire(l * area + i), item);
                    } else if d < step_r {
                        let (col, row) = ((i % self.nx) as isize, (i / self.nx) as isize);
                        for dir in Direction::ALL {
                            let (dx, dy) = dir.grid_delta();
                            let (nc, nr) = ((col + dx) as usize, (row + dy) as usize);
                            if nc >= self.nx || nr >= self.ny {
                                continue;
                            }
                            let (ux, uy) = dir.offset();
                            let to = (x + ux * pitch, y + uy * pitch);
                            if pt_seg_dist(to, (s.x0, s.y0), (s.x1, s.y1)) >= wire - rules.tolerance
                                && seg_seg_dist((x, y), to, (s.x0, s.y0), (s.x1, s.y1))
                                    < wire - rules.tolerance
                            {
                                mark(
                                    Resource::Step(Step {
                                        from: l * area + i,
                                        direction: dir,
                                    }),
                                    item,
                                );
                            }
                        }
                    }
                }
                if d < hole - rules.tolerance {
                    mark(Resource::Drill(self.holes + i), item);
                }
            });
        }
        for (idx, v) in vias.iter().enumerate() {
            let clr = gap(v.net_id);
            let via = (own.diameter * 0.5 + clr).max(own.drill * 0.5 + rules.hole_clearance);
            let land = (v.size * 0.5 + clr).max(v.drill * 0.5 + rules.hole_clearance);
            let wire = own.width * 0.5 + land;
            let hole = (via + v.size * 0.5)
                .max(own.diameter * 0.5 + land)
                .max((own.drill + v.drill) * 0.5 + rules.drill_spacing);
            let step_r = wire + 1.415 * pitch;
            let r = step_r.max(hole);
            let item = CopperRef::Via(idx);
            self.visit((v.x, v.y), (r, r), |i, (x, y)| {
                let d = (x - v.x).hypot(y - v.y);
                if d < wire - rules.tolerance {
                    for l in 0..self.layers.len() {
                        mark(Resource::Wire(l * area + i), item);
                    }
                } else if d < step_r {
                    let (col, row) = ((i % self.nx) as isize, (i / self.nx) as isize);
                    for dir in Direction::ALL {
                        let (dx, dy) = dir.grid_delta();
                        let (nc, nr) = ((col + dx) as usize, (row + dy) as usize);
                        if nc >= self.nx || nr >= self.ny {
                            continue;
                        }
                        let (ux, uy) = dir.offset();
                        let to = (x + ux * pitch, y + uy * pitch);
                        if (to.0 - v.x).hypot(to.1 - v.y) >= wire - rules.tolerance
                            && pt_seg_dist((v.x, v.y), (x, y), to) < wire - rules.tolerance
                        {
                            for l in 0..self.layers.len() {
                                mark(
                                    Resource::Step(Step {
                                        from: l * area + i,
                                        direction: dir,
                                    }),
                                    item,
                                );
                            }
                        }
                    }
                }
                if d < hole - rules.tolerance {
                    mark(Resource::Drill(self.holes + i), item);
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
                            !self.solid[xy]
                                && self.cells[layer * self.area + xy].owner == 0
                                && !self.is_reserved(layer * self.area + xy)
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
        let Some(step) = Step::canonical(id, next, dx, dy) else {
            return true;
        };
        let owner = self.steps[step.from][step.direction as usize];
        owner == 0 || owner == net
    }
    fn seal_forbidden_local(&mut self) {
        if self.forbidden_steps.is_empty() {
            return;
        }
        let steps = Arc::make_mut(&mut self.steps);
        for &s in self.forbidden_steps.iter() {
            block_owner(&mut steps[s.from][s.direction as usize], 0);
        }
    }
    /// Block exact swept keepout and board-edge steps in the step-owner table so
    /// search, pair routing, tuning, polishing, and straightening all reject them.
    pub(super) fn seal_forbidden(&mut self) {
        self.seal_forbidden_local();
        for g in &mut self.wider {
            g.seal_forbidden();
        }
    }
    pub(super) fn path_clips(&self, nodes: &[usize]) -> bool {
        nodes.windows(2).any(|w| {
            Step::from_cells(self, w[0], w[1]).is_some_and(|s| self.forbidden_steps.contains(&s))
        })
    }
    pub(super) fn mark_forbidden(&self, mask: &mut super::search::ProbeCosts) {
        for &step in self.forbidden_steps.iter() {
            mask.mark(Resource::Step(step));
        }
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
    fn span(
        lo: f64,
        hi: f64,
        origin: f64,
        pitch: f64,
        len: usize,
    ) -> Option<std::ops::RangeInclusive<usize>> {
        let a = ((lo - origin) / pitch).round() as isize;
        let b = ((hi - origin) / pitch).round() as isize;
        (b >= 0 && a < len as isize).then(|| a.max(0) as usize..=(b as usize).min(len - 1))
    }

    pub(super) fn visit(&self, (x, y): Point, (rx, ry): Point, mut f: impl FnMut(usize, Point)) {
        let Some(cols) = Self::span(x - rx, x + rx, self.origin.0, self.pitch, self.nx) else {
            return;
        };
        let Some(rows) = Self::span(y - ry, y + ry, self.origin.1, self.pitch, self.ny) else {
            return;
        };
        for row in rows {
            for col in cols.clone() {
                let i = row * self.nx + col;
                f(i, self.xy(i));
            }
        }
    }
    // A diagonal's bounding box can contain most of the board. On each
    // row only the part of the centerline within y +/- r can contribute;
    // expand its projection by r on either side. The visitor still tests
    // exact Euclidean distance, including the swept step between cells.
    pub(super) fn visit_band(
        &self,
        (x0, y0): Point,
        (x1, y1): Point,
        r: f64,
        mut visit: impl FnMut(usize, Point),
    ) {
        let (dx, dy) = (x1 - x0, y1 - y0);
        if dx == 0. || dy == 0. {
            self.visit(
                ((x0 + x1) / 2., (y0 + y1) / 2.),
                (dx.abs() / 2. + r, dy.abs() / 2. + r),
                visit,
            );
            return;
        }
        if Self::span(
            x0.min(x1) - r,
            x0.max(x1) + r,
            self.origin.0,
            self.pitch,
            self.nx,
        )
        .is_none()
        {
            return;
        }
        let Some(rows) = Self::span(
            y0.min(y1) - r,
            y0.max(y1) + r,
            self.origin.1,
            self.pitch,
            self.ny,
        ) else {
            return;
        };
        let project = |y: f64| x0 + dx * ((y - y0) / dy).clamp(0., 1.);
        for row in rows {
            let y = self.xy(row * self.nx).1;
            let (a, b) = (project(y - r), project(y + r));
            let Some(cols) = Self::span(
                a.min(b) - r,
                a.max(b) + r,
                self.origin.0,
                self.pitch,
                self.nx,
            ) else {
                continue;
            };
            let base = row * self.nx;
            for i in (base + *cols.start())..=(base + *cols.end()) {
                visit(i, self.xy(i));
            }
        }
    }

    pub fn halo(&self, id: usize, f: impl FnMut(usize)) {
        self.step_halo(id, None, f);
    }

    pub fn step_halo(&self, id: usize, previous: Option<usize>, f: impl FnMut(usize)) {
        self.stamp_step(&self.stencil, id, previous, f);
    }

    /// What a cell routed on view `source` (an index into views())
    /// reserves on this grid.
    pub fn source_halo(
        &self,
        source: usize,
        id: usize,
        previous: Option<usize>,
        f: impl FnMut(usize),
    ) {
        let stencil = self.sources.get(source).unwrap_or(&self.stencil);
        self.stamp_step(stencil, id, previous, f);
    }

    /// The index in views() of the view `net` routes on.
    pub fn view_of(&self, net: u32) -> usize {
        self.wider
            .iter()
            .position(|g| g.members.contains_key(&net))
            .map_or(0, |i| i + 1)
    }

    fn stamp_step(
        &self,
        stencil: &Stencil,
        id: usize,
        previous: Option<usize>,
        mut f: impl FnMut(usize),
    ) {
        let center = id % self.area;
        let (x, y) = ((center % self.nx) as isize, (center / self.nx) as isize);
        let via = id >= self.holes;
        let offsets = if via {
            &stencil.drill
        } else if let Some(prev) = previous
            && prev / self.area == id / self.area
        {
            let prev = prev % self.area;
            let dx = x - (prev % self.nx) as isize;
            let dy = y - (prev / self.nx) as isize;
            if dx.abs() <= 1 && dy.abs() <= 1 {
                &stencil.fringe[(4 + dx + 3 * dy) as usize]
            } else {
                &stencil.wire
            }
        } else {
            &stencil.wire
        };
        for &(dx, dy, wire) in offsets {
            let Some(at) = offset_xy_index(x, y, self.nx, self.ny, dx, dy) else {
                continue;
            };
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
    fn a_ring_land_blocks_only_the_ring() {
        // A solder nut's ring, anchored on one side of it. A box symmetric
        // about the anchor reached 4.85 mm past the far side of the ring.
        let file = Path::new("../pcbmaxxin-core/tests/fixtures/ring-land.kicad_pcb");
        let board = Board::load(file).unwrap();
        let r = polygon_boxes(&board)[&(0, 1)];
        for (got, want) in [r.x0, r.y0, r.x1, r.y1]
            .into_iter()
            .zip([-5.175, -2.75, 0.325, 2.75])
        {
            assert!((got - want).abs() < 1e-9, "{r:?}");
        }
    }

    #[test]
    fn a_keepout_covers_an_offset_land_and_its_round_anchor() {
        // A 2 x 0.65 mm pad with a circle anchor. KiCad 10.0.8 plots a 2 mm
        // disk with its center 3 mm to the right of the pad position.
        let file = Path::new("../pcbmaxxin-core/tests/fixtures/offset-land.kicad_pcb");
        let r = polygon_boxes(&Board::load(file).unwrap())[&(0, 0)];
        for (got, want) in [r.x0, r.y0, r.x1, r.y1].into_iter().zip([2., -1., 4., 1.]) {
            assert!((got - want).abs() < 1e-9, "{r:?}");
        }
    }

    #[test]
    fn a_rectangular_toe_blocks_only_its_own_side() {
        // A box symmetric about the pin would cover the channel of pad 9.
        let file = Path::new("../pcbmaxxin-core/tests/fixtures/rect-land.kicad_pcb");
        let board = Board::load(file).unwrap();
        let boxes = polygon_boxes(&board);
        assert_eq!(boxes.len(), 1);
        let r = boxes[&(0, 1)];
        assert_eq!([r.x0, r.y0, r.x1, r.y1], [-0.3, -0.5, 0.3, 0.15]);
    }

    #[test]
    fn merged_views_widen_few_nets() {
        let profile = |width| Profile {
            width,
            diameter: 0.7,
            drill: 0.3,
            gap: 0.2,
        };
        // Guide classes of a two-layer supply board, one net each. The
        // 0.8 mm class once routed at 2.75 mm and missed a SOT-23 land.
        let widths = [0.4, 0.5, 0.725, 0.8, 1.0, 1.25, 2.0, 2.75];
        let profiles = widths.map(|w| (profile(w), 1));
        let (views, of) = merge_views(&profiles, 3);
        assert_eq!(views.len(), 3);
        assert!(views[of[3]].width <= 1.25);
        for (i, (p, _)) in profiles.iter().enumerate() {
            assert!(views[of[i]].max(*p) == views[of[i]]);
        }
        // Busy narrow classes widen by a step, never to the rare widest.
        let busy = [
            (profile(0.3), 40),
            (profile(0.325), 30),
            (profile(0.375), 20),
            (profile(0.4), 10),
            (profile(0.5), 1),
        ];
        let (views, of) = merge_views(&busy, 3);
        assert_eq!(of, [0, 0, 1, 1, 2]);
        assert_eq!(
            views.iter().map(|v| v.width).collect::<Vec<_>>(),
            [0.325, 0.4, 0.5]
        );
    }

    #[test]
    fn large_boards_keep_class_views() {
        // Small boards share MAX_HOLES as before.
        assert_eq!(views_that_fit(1_000_000), 16);
        assert_eq!(views_that_fit(LARGE_HOLES), 2);
        // A 222 x 130 mm four-signal-layer grid at 0.09 mm has room for
        // Default and three classes instead of one shared view.
        assert_eq!(views_that_fit(14_274_912), 4);
        assert_eq!(views_that_fit(LARGE_HOLES + 1), 7);
        assert_eq!(views_that_fit(MAX_HOLES), 4);
    }

    #[test]
    fn a_finer_pitch_keeps_the_class_views_of_a_large_board() {
        let mut board = Board::load(Path::new("tests/fixtures/rectangle.kicad_pcb")).unwrap();
        board.outline = Rect {
            x0: 0.,
            y0: 0.,
            x1: 200.,
            y1: 130.,
        };
        let profile = |width| Profile {
            width,
            diameter: 0.7,
            drill: 0.3,
            gap: 0.2,
        };
        let classes = NetClasses {
            normal: profile(0.2),
            exceptions: [0.3, 0.5, 0.8, 1.2, 2.]
                .iter()
                .zip(1..)
                .map(|(&w, id)| (id, profile(w)))
                .collect(),
        };
        let keeps = |pitch, coarse| Grid::keeps_classes(&board, Some(&classes), pitch, coarse);
        // Six layers: room for every class at 0.135 mm, for only three at 0.105 mm.
        assert!(!keeps(0.105, 0.135));
        assert!(keeps(0.134, 0.135));
        // A small board stays small.
        assert!(!keeps(0.135, 0.15));
    }

    #[test]
    fn frozen_copper_allows_exact_pitch_lane_and_blocks_clipping_axial_step() {
        use super::super::search::ProbeCosts;
        use pcbmaxxin_core::Via;

        let file = Path::new("tests/fixtures/rectangle.kicad_pcb");
        let board = Board::load(file).unwrap();
        let mut rules = Rules::for_project(&board, &Knobs::default(), file, 0.08, false).unwrap();
        rules.width = 0.20;
        rules.clearance = 0.20;
        rules.pitch = 0.08;
        let scope = RoutingScope::full(&board, rules.clone());
        let mut grid = Grid::routing_in(&board, &scope, None).unwrap();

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
        // Exact minimum pitch (0.40 mm = width + clearance): hard grid and probe both keep lane open.
        let mut probe = ProbeCosts::new(&grid);
        grid.visit_copper(&rules, std::slice::from_ref(&parallel), &[], |res, _| {
            probe.mark(res)
        });
        let h_step = Step::from_cells(&grid, a, b).unwrap();
        assert_eq!(Some(h_step), Step::from_cells(&grid, b, a));
        assert!(!probe.contains(Resource::Wire(a)));
        assert!(!probe.contains(Resource::Wire(b)));
        assert!(!probe.contains(Resource::Step(h_step)));

        grid.freeze_copper(&rules, &[parallel], &[], FreezeOwner::WireOnly);
        assert!(grid.free_for_wire(a, 2));
        assert!(grid.free_for_wire(b, 2));
        assert!(grid.permits_step(a, b, 1, 0, 2));
        assert!(grid.permits_step(b, a, -1, 0, 2));

        // Endpoint 0.399 mm above midpoint (ax + 0.04, ay): 0.401 mm from both a and b,
        // so both cells clear 0.40 mm while the horizontal step clips it in both models.
        let stub = TrackSegment {
            x0: ax + 0.04,
            y0: ay - 0.399,
            x1: ax + 0.04,
            y1: ay - 1.0,
            width: 0.20,
            layer: "F.Cu".into(),
            net_id: 1,
        };
        let mut probe_stub = ProbeCosts::new(&grid);
        let mut hit_ref = None;
        grid.visit_copper(&rules, std::slice::from_ref(&stub), &[], |res, copper| {
            probe_stub.mark(res);
            if res == Resource::Step(h_step) {
                hit_ref = Some(copper);
            }
        });
        assert!(!probe_stub.contains(Resource::Wire(a)));
        assert!(!probe_stub.contains(Resource::Wire(b)));
        assert!(probe_stub.contains(Resource::Step(h_step)));
        assert_eq!(hit_ref, Some(CopperRef::Segment(0)));

        grid.freeze_copper(&rules, &[stub], &[], FreezeOwner::WireOnly);
        assert!(grid.free_for_wire(a, 2));
        assert!(grid.free_for_wire(b, 2));
        assert!(!grid.permits_step(a, b, 1, 0, 2));
        assert!(!grid.permits_step(b, a, -1, 0, 2));
        assert!(grid.permits_step(a, b, 1, 0, 1));

        // Diagonal step (+1, +1) whose endpoints clear a via while its midpoint clips it,
        // plus drill attribution for the same via.
        let c = grid.at((grid.origin.0 + 3.2, grid.origin.1 + 3.2));
        let (cx, cy) = grid.xy(c);
        let d = c + grid.nx + 1; // (+pitch, +pitch)
        let diag_step = Step::from_cells(&grid, c, d).unwrap();
        assert_eq!(Some(diag_step), Step::from_cells(&grid, d, c));
        // Via wire clearance = width/2 + size/2 + clearance = 0.10 + 0.35 + 0.20 = 0.65 mm.
        // Midpoint is (cx + 0.04, cy + 0.04); place via at perpendicular offset 0.648 mm
        // along (+1, -1)/sqrt(2) so midpoint dist = 0.648 < 0.65 while endpoint dists = hypot(0.648, 0.0566) = 0.6505 > 0.65.
        let off = 0.648 * std::f64::consts::FRAC_1_SQRT_2;
        let via = Via {
            x: cx + 0.04 + off,
            y: cy + 0.04 - off,
            size: 0.70,
            drill: 0.40,
            net_id: 1,
        };
        let mut probe_via = ProbeCosts::new(&grid);
        let mut diag_ref = None;
        let mut drill_hit = false;
        grid.visit_copper(&rules, &[], std::slice::from_ref(&via), |res, copper| {
            probe_via.mark(res);
            if res == Resource::Step(diag_step) {
                diag_ref = Some(copper);
            }
            if matches!(res, Resource::Drill(_)) && copper == CopperRef::Via(0) {
                drill_hit = true;
            }
        });
        assert!(!probe_via.contains(Resource::Wire(c)));
        assert!(!probe_via.contains(Resource::Wire(d)));
        assert!(probe_via.contains(Resource::Step(diag_step)));
        assert_eq!(diag_ref, Some(CopperRef::Via(0)));
        assert!(drill_hit);

        grid.freeze_copper(&rules, &[], &[via], FreezeOwner::WireOnly);
        assert!(grid.free_for_wire(c, 2));
        assert!(grid.free_for_wire(d, 2));
        assert!(!grid.permits_step(c, d, 1, 1, 2));
        assert!(!grid.permits_step(d, c, -1, -1, 2));

        // A step entering a blocked wire cell from a clear cell must NOT also
        // emit a redundant Resource::Step (otherwise CrossAt double-charges one side).
        let e = grid.at((grid.origin.0 + 4.8, grid.origin.1 + 1.6));
        let (ex, ey) = grid.xy(e);
        let f = e + 1;
        let ef_step = Step::from_cells(&grid, e, f).unwrap();
        let right_wall = TrackSegment {
            x0: ex + 0.44,
            y0: ey - 0.5,
            x1: ex + 0.44,
            y1: ey + 0.5,
            width: 0.20,
            layer: "F.Cu".into(),
            net_id: 1,
        };
        let mut probe_wall = ProbeCosts::new(&grid);
        grid.visit_copper(&rules, std::slice::from_ref(&right_wall), &[], |res, _| {
            probe_wall.mark(res)
        });
        assert!(!probe_wall.contains(Resource::Wire(e)));
        assert!(probe_wall.contains(Resource::Wire(f)));
        assert!(!probe_wall.contains(Resource::Step(ef_step)));
    }

    #[test]
    fn stencil_fringe_matches_union_of_consecutive_full_stamps() {
        use std::collections::BTreeSet;
        let file = Path::new("tests/fixtures/rectangle.kicad_pcb");
        let board = Board::load(file).unwrap();
        let rules = Rules::for_project(&board, &Knobs::default(), file, 0.08, false).unwrap();
        let narrow = Profile {
            width: 0.15,
            diameter: 0.5,
            drill: 0.25,
            gap: 0.15,
        };
        let wide = Profile {
            width: 0.40,
            diameter: 0.8,
            drill: 0.40,
            gap: 0.25,
        };
        for (source, observer) in [(narrow, narrow), (narrow, wide), (wide, narrow)] {
            let stencil = Stencil::new(0.08, &rules, source, observer).unwrap();
            let stamp_at = |offsets: &[(isize, isize, bool)], ox: isize, oy: isize| {
                let mut drills = BTreeSet::new();
                let mut wires = BTreeSet::new();
                for &(dx, dy, wire) in offsets {
                    drills.insert((ox + dx, oy + dy));
                    if wire {
                        wires.insert((ox + dx, oy + dy));
                    }
                }
                (wires, drills)
            };
            let (base_w, base_d) = stamp_at(&stencil.wire, 0, 0);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let fringe = &stencil.fringe[(4 + dx + 3 * dy) as usize];
                    let (step_w, step_d) = stamp_at(&stencil.wire, dx, dy);
                    let expected_w: BTreeSet<_> = base_w.union(&step_w).copied().collect();
                    let expected_d: BTreeSet<_> = base_d.union(&step_d).copied().collect();
                    let (fringe_w, fringe_d) = stamp_at(fringe, dx, dy);
                    let got_w: BTreeSet<_> = base_w.union(&fringe_w).copied().collect();
                    let got_d: BTreeSet<_> = base_d.union(&fringe_d).copied().collect();
                    assert_eq!(got_w, expected_w, "wire mismatch for step ({dx}, {dy})");
                    assert_eq!(got_d, expected_d, "drill mismatch for step ({dx}, {dy})");
                }
            }
        }
    }

    #[test]
    fn merge_views_matches_exhaustive_contiguous_partitions() {
        let profile = |width| Profile {
            width,
            diameter: 0.7,
            drill: 0.3,
            gap: 0.2,
        };
        let profiles = [
            (profile(0.20), 5),
            (profile(0.25), 20),
            (profile(0.40), 3),
            (profile(0.75), 12),
            (profile(1.20), 1),
        ];
        let waste_of = |slice: &[(Profile, usize)]| {
            let top = slice.iter().fold(slice[0].0, |a, &(b, _)| a.max(b));
            slice
                .iter()
                .map(|&(p, nets)| {
                    nets as f64
                        * (top.width - p.width + top.gap - p.gap + top.diameter - p.diameter)
                })
                .sum::<f64>()
        };
        let n = profiles.len();
        for budget in 1..=n {
            let (views, of) = merge_views(&profiles, budget);
            assert!(!views.is_empty() && views.len() <= budget);
            assert_eq!(of.len(), n);
            for (i, &(p, _)) in profiles.iter().enumerate() {
                assert!(of[i] < views.len());
                assert_eq!(views[of[i]].max(p), views[of[i]]);
            }
            assert!(of.windows(2).all(|w| w[0] <= w[1]));
            // Compute actual waste against the returned views, not recomputed slice tops.
            let got_waste: f64 = profiles
                .iter()
                .enumerate()
                .map(|(i, &(p, nets))| {
                    let top = views[of[i]];
                    nets as f64
                        * (top.width - p.width + top.gap - p.gap + top.diameter - p.diameter)
                })
                .sum();
            // Enumerate all contiguous partitions into at most `budget` groups.
            let mut best_waste = f64::INFINITY;
            for mask in 0u32..(1 << (n - 1)) {
                if mask.count_ones() as usize + 1 > budget {
                    continue;
                }
                let mut total = 0.;
                let mut lo = 0;
                for i in 0..n - 1 {
                    if (mask & (1 << i)) != 0 {
                        total += waste_of(&profiles[lo..=i]);
                        lo = i + 1;
                    }
                }
                total += waste_of(&profiles[lo..n]);
                best_waste = best_waste.min(total);
            }
            assert!(
                (got_waste - best_waste).abs() <= 1e-12,
                "budget={budget}: {got_waste} vs {best_waste}"
            );
        }
    }

    #[test]
    fn windowed_grid_keeps_true_outline_and_exact_min_pitch() {
        let file = Path::new("tests/fixtures/rectangle.kicad_pcb");
        let board = Board::load(file).unwrap();
        let rules = Rules::for_project(&board, &Knobs::default(), file, 0.1, false).unwrap();
        let full =
            Grid::routing_in(&board, &RoutingScope::full(&board, rules.clone()), None).unwrap();
        let o = board.outline;
        let window = Rect {
            x0: o.x0 + o.width() * 0.25,
            y0: o.y0 + o.height() * 0.25,
            x1: o.x1 - o.width() * 0.25,
            y1: o.y1 - o.height() * 0.25,
        };
        let layers = Grid::routing_layers(&board)
            .map(|i| board.copper_layers[i].name.clone())
            .collect();
        let sub = Grid::build(&board, &rules, None, layers, window, None).unwrap();
        assert!(sub.holes < full.holes);
        // Interior window border must not receive artificial board-edge clearance.
        let inner = sub.at((window.x0 + sub.pitch, window.center().1));
        assert!(!sub.solid[inner]);
        // Out-of-window visit must invoke the callback zero times.
        let mut hits = 0usize;
        sub.visit((o.x0 - 10., o.y0 - 10.), (0.5, 0.5), |_, _| hits += 1);
        assert_eq!(hits, 0);

        // Exact 1 um fit for a 200 x 100 mm, 10-layer board stays under 0.4 / 3.5 mm.
        let large = Rect {
            x0: 0.,
            y0: 0.,
            x1: 200.,
            y1: 100.,
        };
        let pitch = Grid::min_pitch(large, 10, MAX_HOLES).unwrap();
        assert!(pitch <= 0.113, "expected <= 0.113 mm, got {pitch}");
        assert!(Grid::fits_region(large, 10, pitch, MAX_HOLES));
        assert!(!Grid::fits_region(large, 10, pitch - 0.001, MAX_HOLES));
    }

    #[test]
    fn merged_class_view_emits_declared_profile() {
        use super::super::{Edges, Path as RoutePath};

        let file = Path::new("tests/fixtures/rectangle.kicad_pcb");
        let mut board = Board::load(file).unwrap();
        board.outline = Rect {
            x0: 0.,
            y0: 0.,
            x1: 200.,
            y1: 130.,
        };
        let mut rules = Rules::for_project(&board, &Knobs::default(), file, 0.15, false).unwrap();
        rules.pitch = 0.15;
        let narrow = Profile {
            width: 0.13,
            diameter: 0.45,
            drill: 0.2,
            gap: 0.13,
        };
        let wide = Profile {
            width: 0.4,
            diameter: 0.8,
            drill: 0.4,
            gap: 0.2,
        };
        let normal = Profile {
            width: 0.2,
            diameter: 0.6,
            drill: 0.3,
            gap: 0.2,
        };
        let net_narrow = 1;
        let net_wide = 2;
        rules.classes = Some(NetClasses {
            normal,
            exceptions: [(net_narrow, narrow), (net_wide, wide)].into(),
        });
        let scope = RoutingScope::full(&board, rules);
        let grid = Grid::routing_in(&board, &scope, None).unwrap();

        // Cell budget merges both exception classes into one wider search view,
        // while copper emission keeps each net's declared class dimensions.
        assert_eq!(grid.wider.len(), 1);
        assert_eq!(grid.for_net(net_narrow).profile, wide);

        let a = grid.at((1.0, 1.0));
        let b = a + 1;
        let c = b + grid.area;
        let path = RoutePath {
            task: 0,
            nodes: vec![a, b, c],
            drills: vec![b % grid.area],
        };
        let mut edges = Edges::new(std::slice::from_ref(&path));
        let (mut tracks, mut vias) = (Vec::new(), Vec::new());
        path.emit(net_narrow, &grid, &mut tracks, &mut vias, &mut edges);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].width, narrow.width);
        assert_eq!(vias.len(), 1);
        assert_eq!(vias[0].size, narrow.diameter);
        assert_eq!(vias[0].drill, narrow.drill);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn block_owner_is_monotonic_join() {
        let init: u32 = kani::any();
        let a: u32 = kani::any();
        let b: u32 = kani::any();

        // Commutativity: order of blocking two nets never matters.
        let mut ab = init;
        block_owner(&mut ab, a);
        block_owner(&mut ab, b);
        let mut ba = init;
        block_owner(&mut ba, b);
        block_owner(&mut ba, a);
        assert_eq!(ab, ba);

        // Idempotence: blocking the same net twice equals blocking once.
        let mut once = init;
        block_owner(&mut once, a);
        let mut twice = once;
        block_owner(&mut twice, a);
        assert_eq!(once, twice);

        // Open cell acquires a valid net owner.
        if a != 0 && a != WALL {
            let mut open = 0;
            block_owner(&mut open, a);
            assert_eq!(open, a);

            // Same-owner blocking preserves ownership.
            let mut same = a;
            block_owner(&mut same, a);
            assert_eq!(same, a);
        }

        // Monotonicity: once non-zero, never clears or switches to a different valid net.
        if init != 0 {
            assert_ne!(once, 0);
            assert!(once == init || once == WALL);
        }

        // WALL is absorbing on both the slot and incoming-net arguments.
        let mut wall = WALL;
        block_owner(&mut wall, a);
        assert_eq!(wall, WALL);
        let mut by_wall = init;
        block_owner(&mut by_wall, WALL);
        assert_eq!(by_wall, WALL);

        // Blocking with 0 (unowned/shared drill conflict) always produces WALL.
        let mut zero = init;
        block_owner(&mut zero, 0);
        assert_eq!(zero, WALL);

        // Distinct valid nonzero owners produce WALL.
        if init != 0 && init != WALL && a != 0 && a != WALL && init != a {
            assert_eq!(once, WALL);
        }
    }

    #[kani::proof]
    fn grid_dims_bounds_and_overflow_freedom() {
        let width: f64 = kani::any();
        let height: f64 = kani::any();
        let pitch: f64 = kani::any();
        let layers: usize = kani::any();
        if let Some((nx, ny, area, holes)) = grid_dims(width, height, pitch, layers) {
            assert!((2..=MAX_LAYERS).contains(&layers));
            assert!(pitch.is_finite() && pitch > 0.);
            assert!(width.is_finite() && width >= 0.);
            assert!(height.is_finite() && height >= 0.);
            assert!(nx >= 4 && ny >= 4);
            assert_eq!(area, nx * ny);
            assert_eq!(holes, area * layers);
            assert!(holes <= 16_000_000);
        }
    }

    #[kani::proof]
    fn step_from_indices_symmetric_and_rejects_bad_pairs() {
        const NX: usize = 5;
        const NY: usize = 4;
        const LAYERS: usize = 3;
        const AREA: usize = NX * NY;
        const HOLES: usize = AREA * LAYERS;
        let a: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(a < HOLES && b < HOLES);

        let ab = step_from_indices(NX, AREA, a, b);
        let ba = step_from_indices(NX, AREA, b, a);
        assert_eq!(ab, ba);

        let (la, axy) = (a / AREA, a % AREA);
        let (lb, bxy) = (b / AREA, b % AREA);
        let dx = (bxy % NX) as isize - (axy % NX) as isize;
        let dy = (bxy / NX) as isize - (axy / NX) as isize;
        let adjacent = la == lb && a != b && dx.abs() <= 1 && dy.abs() <= 1;
        assert_eq!(ab.is_some(), adjacent);
        if let Some(step) = ab {
            assert!(step.from < HOLES);
            assert_eq!(step.from / AREA, la);
            assert!(step.from == a || step.from == b);
            let other = if step.from == a { b } else { a };
            let (sdx, sdy) = step.direction.grid_delta();
            let fxy = step.from % AREA;
            let tx = (fxy % NX) as isize + sdx;
            let ty = (fxy / NX) as isize + sdy;
            assert!(tx >= 0 && tx < NX as isize && ty >= 0 && ty < NY as isize);
            assert_eq!(la * AREA + ty as usize * NX + tx as usize, other);
        }
    }

    #[kani::proof]
    fn offset_xy_index_in_bounds_and_resource_bank_safe() {
        const NX: usize = 9;
        const NY: usize = 7;
        const LAYERS: usize = 3;
        const AREA: usize = NX * NY;
        const HOLES: usize = AREA * LAYERS;
        let layer: usize = kani::any();
        kani::assume(layer < LAYERS);
        let x: usize = kani::any();
        let y: usize = kani::any();
        kani::assume(x < NX && y < NY);
        let dx: isize = kani::any();
        let dy: isize = kani::any();

        let center = y * NX + x;
        let id = layer * AREA + center;
        let res = offset_xy_index(x as isize, y as isize, NX, NY, dx, dy);
        let sx = x as i128 + dx as i128;
        let sy = y as i128 + dy as i128;
        let inside = sx >= 0 && sx < NX as i128 && sy >= 0 && sy < NY as i128;
        assert_eq!(res.is_some(), inside);
        if let Some(at) = res {
            assert_eq!(at, sy as usize * NX + sx as usize);
            assert!(at < AREA);
            // Drill resource bank.
            assert!(HOLES + at >= HOLES && HOLES + at < HOLES + AREA);
            // Wire resource bank on the same layer.
            let wire_idx = id - center + at;
            assert!(wire_idx < HOLES && wire_idx / AREA == layer);
        }
    }

    #[kani::proof]
    fn stencil_radius_bounded_and_overflow_free() {
        let reach: f64 = kani::any();
        let pitch: f64 = kani::any();
        if let Some(r) = stencil_radius(reach, pitch) {
            assert!(reach.is_finite() && reach >= 0.);
            assert!(pitch.is_finite() && pitch > 0.);
            assert!((1..=1025).contains(&r));
        }
    }
}
