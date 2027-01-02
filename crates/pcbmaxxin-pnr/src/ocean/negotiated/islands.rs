//! Stitch refilled plane islands. Raster connectivity only proposes edits;
//! KiCad must refill and verify them before they can replace the routed board.
use super::{Board, Edges, Grid, Path, Rules, Side, TrackSegment, Via};
use crate::drc::Endpoint;
use pcbmaxxin_core::board::{IslandRemoval, Pour, ZoneRules};
use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashSet, VecDeque};
use std::num::NonZeroU16;

#[derive(Clone)]
pub(in crate::ocean) struct Bridge {
    pub tracks: Vec<TrackSegment>,
    pub vias: Vec<Via>,
}

// A wire reserves both wire and drill clearance. A drill also excludes
// other holes of the same net. Never treat a via as a single-layer point.
pub(super) fn reserve(grid: &mut Grid, net: u32, cells: impl Iterator<Item = usize>) {
    let mut halo = Vec::new();
    let mut previous = None;
    for id in cells {
        grid.step_halo(id, previous.replace(id), |i| halo.push(i));
        for i in halo.drain(..) {
            let drill_pair = id >= grid.holes && i >= grid.holes;
            grid.cells[i].block(if drill_pair { 0 } else { net });
        }
    }
}

fn samples(grid: &Grid, s: &TrackSegment) -> Vec<usize> {
    let Some(layer) = grid.layers.iter().position(|l| *l == s.layer) else {
        return Vec::new();
    };
    let dx = s.x1 - s.x0;
    let dy = s.y1 - s.y0;
    // Sample at half pitch (matching grid.rs) so diagonal tracks on half-cell
    // boundaries never leave a 2-cell raster gap between consecutive samples.
    let steps = (dx.abs().max(dy.abs()) / (grid.pitch * 0.5)).ceil().max(1.) as usize;
    (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            layer * grid.area + grid.at((s.x0 + t * dx, s.y0 + t * dy))
        })
        .collect()
}

fn neighbors(grid: &Grid, id: usize) -> impl Iterator<Item = (usize, isize, isize)> + '_ {
    const DIRS: [(isize, isize); 8] = [
        (1, 0),
        (0, 1),
        (-1, 0),
        (0, -1),
        (-1, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
    ];
    let xy = id % grid.area;
    let (x, y) = (xy % grid.nx, xy / grid.nx);
    DIRS.into_iter().filter_map(move |(dx, dy)| {
        let (u, v) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
        (u < grid.nx && v < grid.ny).then(|| (id - xy + v * grid.nx + u, dx, dy))
    })
}

struct Copper {
    present: Vec<bool>,
    through: Vec<bool>,
    contacts: Vec<usize>,
    first_pad: usize,
}

impl Copper {
    fn new(grid: &Grid, board: &Board, net: u32, fills: &[(String, Pour)]) -> Self {
        let mut copper = Self {
            present: vec![false; grid.holes],
            through: vec![false; grid.area],
            contacts: Vec::new(),
            first_pad: 0,
        };
        for (name, polygon) in fills {
            if name == &board.net_name_by_id[&net]
                && let Some(l) = grid.layers.iter().position(|s| *s == polygon.layer)
            {
                polygon.rasterize(
                    grid.xy(0),
                    grid.pitch,
                    grid.nx,
                    &mut copper.present[l * grid.area..(l + 1) * grid.area],
                );
            }
        }
        for s in board.segments.iter().filter(|s| s.net_id == net) {
            for id in samples(grid, s) {
                copper.present[id] = true;
            }
        }
        for via in board.vias.iter().filter(|v| v.net_id == net) {
            let xy = grid.at((via.x, via.y));
            copper.through[xy] = true;
            copper.contacts.push(xy);
            for layer in 0..grid.layers.len() {
                copper.present[layer * grid.area + xy] = true;
            }
        }
        copper.first_pad = copper.contacts.len();
        for fp in &board.footprints {
            for pad in fp.pads.iter().filter(|p| p.net_id == net) {
                let (x, y) = fp.pad_world_pos(pad);
                let xy = grid.at((x, y));
                let (w, h) = pad.world_size();
                let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
                let smd_layer = match pad.copper {
                    pcbmaxxin_core::PadCopper::Through => {
                        copper.through[xy] = true;
                        None
                    }
                    pcbmaxxin_core::PadCopper::Smd(Side::Front) => Some(0),
                    pcbmaxxin_core::PadCopper::Smd(Side::Back) => Some(grid.layers.len() - 1),
                };
                let lo = grid.at((x - w / 2., y - h / 2.));
                let hi = grid.at((x + w / 2., y + h / 2.));
                for l in 0..grid.layers.len() {
                    if smd_layer.is_some_and(|side| l != side) {
                        continue;
                    }
                    let base = l * grid.area;
                    copper.contacts.push(base + xy);
                    copper.present[base + xy] = true;
                    for row in lo / grid.nx..=hi / grid.nx {
                        for col in lo % grid.nx..=hi % grid.nx {
                            let i = row * grid.nx + col;
                            let (u, v) = grid.xy(i);
                            let (dx, dy) = (u - x, v - y);
                            let r = pad.corner_radius;
                            let a = ((cos * dx - sin * dy).abs() - pad.size_x / 2. + r).max(0.);
                            let b = ((sin * dx + cos * dy).abs() - pad.size_y / 2. + r).max(0.);
                            if a.hypot(b) <= r + 1e-7 {
                                copper.present[base + i] = true;
                            }
                        }
                    }
                }
            }
        }
        copper
    }

    // Start at known contacts. The flood may pass
    // through filled polygons but only through plated holes between layers.
    fn label(&self, grid: &Grid, net: u32) -> Fronts {
        self.label_from(grid, net, self.contacts.iter().copied())
    }

    // Start at known contacts and also label contact-free floating fill islands.
    fn label_all(&self, grid: &Grid, net: u32) -> Fronts {
        self.label_from(
            grid,
            net,
            self.contacts.iter().copied().chain(0..grid.holes),
        )
    }

    fn label_from(&self, grid: &Grid, net: u32, seeds: impl Iterator<Item = usize>) -> Fronts {
        let mut region = vec![0; grid.holes];
        let mut sites = Vec::new();
        let count = self.flood(grid, &mut region, seeds, |id, border| {
            let xy = id % grid.area;
            let owner = grid.cells[grid.holes + xy].owner;
            if (border || self.through[xy] || owner == 0 || owner == net)
                && grid.free_for_wire(id, net)
            {
                sites.push(id);
            }
        });
        Fronts {
            region,
            count,
            sites,
        }
    }

    fn flood(
        &self,
        grid: &Grid,
        region: &mut [u32],
        seeds: impl Iterator<Item = usize>,
        mut visit: impl FnMut(usize, bool),
    ) -> u32 {
        let mut queue = VecDeque::new();
        let mut count = 0;
        for seed in seeds {
            if region[seed] != 0 || !self.present[seed] {
                continue;
            }
            count += 1;
            queue.push_back(seed);
            region[seed] = count;
            while let Some(id) = queue.pop_front() {
                let xy = id % grid.area;
                let mut border = false;
                for (other, _, _) in neighbors(grid, id) {
                    if !self.present[other] {
                        border = true;
                    } else if region[other] == 0 {
                        region[other] = count;
                        queue.push_back(other);
                    }
                }
                if self.through[xy] {
                    for l in 0..grid.layers.len() {
                        let other = xy + l * grid.area;
                        if region[other] == 0 {
                            region[other] = count;
                            queue.push_back(other);
                        }
                    }
                }
                visit(id, border);
            }
        }
        count
    }
}

// Use the last refill to identify the two components, but terminate on
// pads, tracks or via barrels only. Moving nearby signals during the
// negotiation can erase the very fill edge that suggested a shortcut.
pub(super) fn crossings(
    grid: &Grid,
    board: &Board,
    routed: &super::Net,
    fills: &[(String, Pour)],
    a: super::Pin,
    b: super::Pin,
) -> Vec<[usize; 2]> {
    // Flood all physical layers, but return only routing-grid ids. Dedicated
    // power layers can connect two vias without admitting a signal trace.
    let layers: Vec<_> = Grid::routing_layers(board).collect();
    let copper = Copper::new(grid, board, routed.id, fills);
    let fronts = copper.label(grid, routed.id);
    let label = |id: usize| fronts.region[id % grid.area + layers[id / grid.area] * grid.area];
    let region = |p: super::Pin| label(p.cell + p.mask.trailing_zeros() as usize * grid.area);
    let (a, b) = (region(a), region(b));
    if a == 0 || b == 0 || a == b {
        return vec![];
    }
    let mut left = Vec::new();
    let mut right = Vec::new();
    // Never round an off-grid repair onto a new terminal. Only paths and
    // pins in the original solve can supply splice points.
    let mut anchors = Vec::new();
    for path in &routed.route.paths {
        anchors.extend_from_slice(&path.nodes);
        for via in &path.drills {
            anchors.extend((0..layers.len()).map(|l| l * grid.area + via % grid.area));
        }
    }
    for job in &routed.tasks {
        let mut add =
            |p: super::Pin| anchors.push(p.cell + p.mask.trailing_zeros() as usize * grid.area);
        add(job.start);
        if let super::Goal::Pin(p) = job.goal {
            add(p);
        }
    }
    anchors.sort_unstable();
    anchors.dedup();
    for id in anchors {
        if label(id) == a {
            left.push(id);
        } else if label(id) == b {
            right.push(id);
        }
    }
    if left.len() > right.len() {
        std::mem::swap(&mut left, &mut right);
    }
    // Sample the smaller side and retain nearby alternatives on each
    // layer. One opposite-face option can escape a congested surface.
    let mut pairs = Vec::new();
    let dist = |i: usize, j: usize| {
        let (x, y) = grid.xy(i);
        let (u, v) = grid.xy(j);
        (x - u).hypot(y - v)
    };
    for &i in left.iter().step_by(left.len().div_ceil(128).max(1)) {
        for layer in 0..layers.len() {
            if let Some((cost, j)) = right
                .iter()
                .copied()
                .filter(|j| j / grid.area == layer)
                .map(|j| (dist(i, j), j))
                .min_by(|a, b| a.0.total_cmp(&b.0))
            {
                pairs.push((cost, [i, j]));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(idx) = pairs
        .iter()
        .position(|(_, p)| p[0] / grid.area != p[1] / grid.area)
    {
        pairs.swap(0, idx);
    }
    let mut result: Vec<[usize; 2]> = Vec::new();
    for (_, pair) in pairs {
        if !result.iter().any(|&[i, j]| {
            j / grid.area == pair[1] / grid.area && dist(i, pair[0]) < 1. && dist(j, pair[1]) < 1.
        }) {
            result.push(pair);
        }
        if result.len() == 6 {
            break;
        }
    }
    result
}

struct Fronts {
    region: Vec<u32>,
    count: u32,
    sites: Vec<usize>,
}

impl Fronts {
    // Propagate all boundaries together. Each collision of settled fronts
    // gives a possible bridge. Keep the cheapest crossing per island pair.
    fn connect(mut self, grid: &mut Grid, copper: &Copper, net: u32, reach_mm: f64) -> Vec<Bridge> {
        if self.count < 2 {
            return Vec::new();
        }
        let mut cost = vec![u32::MAX; grid.holes];
        let mut parent = vec![u32::MAX; grid.holes];
        let mut settled = vec![false; grid.holes];
        let mut heap = BinaryHeap::new();
        let mut links = BTreeMap::new();
        for id in self.sites {
            cost[id] = 0;
            heap.push(Reverse((0u32, id)));
        }
        let limit = (10. * reach_mm / grid.pitch) as u32;
        while let Some(Reverse((d, id))) = heap.pop() {
            if d != cost[id] {
                continue;
            }
            if d > limit {
                break;
            }
            settled[id] = true;
            let mut visit = |other: usize, step: u32| {
                if !grid.free_for_wire(other, net) {
                    return;
                }
                let (a, b) = (self.region[id], self.region[other]);
                if settled[other] && a != b {
                    let score = d + step + cost[other];
                    let key = (a.min(b), a.max(b));
                    let best = links.entry(key).or_insert((u32::MAX, id, other));
                    if score < best.0 {
                        *best = (score, id, other);
                    }
                }
                if !copper.present[other] && d + step < cost[other] {
                    parent[other] = id as u32;
                    self.region[other] = a;
                    cost[other] = d + step;
                    heap.push(Reverse((d + step, other)));
                }
            };
            for (other, dx, dy) in neighbors(grid, id) {
                let diag = dx != 0 && dy != 0;
                if grid.permits_step(id, other, dx, dy, net) {
                    visit(other, if diag { 14 } else { 10 });
                }
            }
            let xy = id % grid.area;
            let owner = grid.cells[grid.holes + xy].owner;
            if owner == 0 || owner == net {
                for l in 0..grid.layers.len() {
                    if l != id / grid.area {
                        visit(l * grid.area + xy, 240);
                    }
                }
            }
        }
        let trace = |mut i: usize| {
            let mut nodes = Vec::new();
            while i != u32::MAX as usize {
                nodes.push(i);
                i = parent[i] as usize;
            }
            nodes
        };
        let mut links: Vec<_> = links.into_values().collect();
        links.sort_unstable();
        let mut groups: Vec<_> = (0..=self.count).collect();
        let mut bridges = Vec::new();
        for (_, i, j) in links {
            let a = groups[self.region[i] as usize];
            let b = groups[self.region[j] as usize];
            if a == b {
                continue;
            }
            let mut nodes = trace(i);
            nodes.reverse();
            nodes.extend(trace(j));
            let drills: Vec<_> = nodes
                .windows(2)
                .filter_map(|s| {
                    (s[0] / grid.area != s[1] / grid.area).then_some(grid.holes + s[0] % grid.area)
                })
                .collect();
            if drills
                .iter()
                .any(|&id| grid.cells[id].owner == super::grid::WALL)
            {
                continue;
            }
            let path = Path {
                task: 0,
                nodes,
                drills,
            };
            if grid.path_clips(&path.nodes) {
                continue;
            }
            let mut edges = Edges::new(std::slice::from_ref(&path));
            let mut bridge = Bridge {
                tracks: Vec::new(),
                vias: Vec::new(),
            };
            path.emit(net, grid, &mut bridge.tracks, &mut bridge.vias, &mut edges);
            reserve(grid, net, path.used());
            bridges.push(bridge);
            for group in &mut groups {
                if *group == a {
                    *group = b;
                }
            }
        }
        bridges
    }
}

// A zone-to-zone DRC entry gives the same outline corner twice. Use a
// saved refill to locate the closest pair of via barrels on different
// pieces of that net. No copper geometry is imported into the new route.
impl super::PlaneFeedback {
    pub fn locate_islands(&mut self, snapshot: &Board, rules: &Rules) {
        self.locate_fills(snapshot, rules, &snapshot.saved_fills());
    }

    pub(super) fn locate_fills(
        &mut self,
        snapshot: &Board,
        rules: &Rules,
        fills: &[(String, Pour)],
    ) {
        if self.unlocated.is_empty() {
            return;
        }
        let mut fine = rules.clone();
        fine.pitch = 0.05;
        fine.lead_phase = [None; 2];
        let Some(grid) = Grid::new(snapshot, &fine) else {
            return;
        };
        for name in &self.unlocated {
            let Some((&net, _)) = snapshot.net_name_by_id.iter().find(|(_, n)| *n == name) else {
                continue;
            };
            if !fills.iter().any(|(n, _)| n == name) {
                continue;
            }
            let copper = Copper::new(&grid, snapshot, net, fills);
            let fronts = copper.label(&grid, net);
            let vias: Vec<_> = snapshot
                .vias
                .iter()
                .filter(|v| v.net_id == net)
                .map(|v| {
                    let point = (v.x, v.y);
                    (point, fronts.region[grid.at(point)])
                })
                .collect();
            let mut best = None;
            let mut distance = f64::INFINITY;
            for (i, &(a, region)) in vias.iter().enumerate() {
                for &(b, other) in &vias[i + 1..] {
                    if region == other {
                        continue;
                    }
                    let d = (a.0 - b.0).hypot(a.1 - b.1);
                    if d < distance {
                        best = Some([a, b]);
                        distance = d;
                    }
                }
            }
            if let Some(pair) = best {
                eprintln!("[feedback] isolated vias on {name}: {pair:?}");
                self.pairs.entry(name.clone()).or_default().push(pair);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum NeckRoom {
    /// Rejoin a pour piece; clearances combine with each view's `Profile`.
    Pour {
        /// `(zone_clearance.max(pour_gap), zone.min_thickness * 0.5)` when a zone covers the neck.
        zone: Option<(f64, f64)>,
        hole_clearance: f64,
        gap_edge: f64,
        extra: f64,
    },
    /// Fit thermal spokes around a starved pad center.
    Spokes { radius: f64 },
}

/// Room on one layer that the next attempt should leave to a pour.
#[derive(Clone)]
pub(super) struct Neck {
    room: NeckRoom,
    pub layer: String,
    pub points: Vec<super::Point>,
    /// Cleared once a route had to cross it. Another place must do then.
    pub held: bool,
}

impl Neck {
    pub fn wire_radius(&self, profile: super::Profile) -> f64 {
        match self.room {
            NeckRoom::Pour {
                zone,
                gap_edge,
                extra,
                ..
            } => {
                let phys = zone.map_or(0., |(cl, ht)| cl.max(profile.gap) + ht);
                gap_edge.max(phys) + extra + profile.width * 0.5
            }
            NeckRoom::Spokes { radius } => radius,
        }
    }

    pub fn drill_radius(&self, profile: super::Profile) -> f64 {
        match self.room {
            NeckRoom::Pour {
                zone,
                hole_clearance,
                gap_edge,
                extra,
            } => {
                let (phys, hole) = match zone {
                    Some((cl, ht)) => (
                        cl.max(profile.gap) + ht,
                        hole_clearance + ht + profile.drill * 0.5,
                    ),
                    None => (0., 0.),
                };
                let copper = gap_edge.max(phys) + profile.diameter * 0.5;
                copper.max(hole) + extra
            }
            NeckRoom::Spokes { radius } => {
                radius + (profile.diameter - profile.width).max(0.) * 0.5
            }
        }
    }

    /// Whether a route runs or drills through the strip after all.
    pub fn crossed(&self, tracks: &[TrackSegment], vias: &[Via], rules: &Rules) -> bool {
        let near = |a, b, r| {
            self.points
                .iter()
                .any(|&p| super::pt_seg_dist(p, a, b) < r * 0.8)
        };
        tracks.iter().any(|s| {
            let mut profile = rules.net_profile(s.net_id);
            profile.width = s.width;
            s.layer == self.layer && near((s.x0, s.y0), (s.x1, s.y1), self.wire_radius(profile))
        }) || vias.iter().any(|v| {
            let mut profile = rules.net_profile(v.net_id);
            profile.diameter = v.size;
            profile.drill = v.drill;
            near((v.x, v.y), (v.x, v.y), self.drill_radius(profile))
        })
    }
}

/// Room for the thermal spokes of pads that new tracks starved. Zones differ
/// in how much that takes, so ask for more each time it was not enough.
pub(super) fn spoke_room<'a>(
    board: &Board,
    starved: impl Iterator<Item = &'a crate::drc::Thermal>,
    taken: &[Neck],
) -> Vec<Neck> {
    const STEP_MM: f64 = 0.5;
    starved
        .filter_map(|t| {
            let near = |(x, y): super::Point| (x - t.center.0).hypot(y - t.center.1) < 0.001;
            let (w, h) = board
                .footprints
                .iter()
                .flat_map(|fp| fp.pads.iter().map(move |p| (fp.pad_world_pos(p), p)))
                .find(|&(at, _)| near(at))
                .map(|(_, p)| p.world_size())?;
            let tries = taken
                .iter()
                .filter(|n| {
                    matches!(n.room, NeckRoom::Spokes { .. })
                        && n.layer == t.layer
                        && near(n.points[0])
                })
                .count();
            Some(Neck {
                room: NeckRoom::Spokes {
                    radius: w.max(h) / 2. + STEP_MM * (2 + tries) as f64,
                },
                layer: t.layer.clone(),
                points: vec![t.center],
                held: true,
            })
        })
        .collect()
}

fn fine_pour_grid(fixed: &Board, rules: &Rules) -> Option<Grid> {
    let mut fine = rules.clone();
    fine.pitch = fine.pitch.min(0.1);
    fine.lead_phase = [None; 2];
    let mut grid = Grid::physical_fitting(fixed, &fine, None)?;
    grid.freeze_repairs(
        &fine,
        &Bridge {
            tracks: fixed.segments.clone(),
            vias: fixed.vias.clone(),
        },
    );
    Some(grid)
}

fn main_piece(pieces: &BTreeMap<u32, Vec<usize>>, through: &[bool], area: usize) -> Option<u32> {
    pieces
        .iter()
        .filter(|(_, cells)| cells.iter().any(|&id| through[id % area]))
        .max_by_key(|(_, cells)| cells.len())
        .map(|(&r, _)| r)
}

fn mark_taken(grid: &Grid, taken: &[Neck]) -> Vec<bool> {
    let mut used = vec![false; grid.holes];
    for old in taken {
        let Some(l) = grid.layers.iter().position(|name| *name == old.layer) else {
            continue;
        };
        let r = old.wire_radius(grid.profile);
        for &p in &old.points {
            grid.visit(p, (r, r), |id, _| {
                used[l * grid.area + id] = true;
            });
        }
    }
    used
}

fn bbox_window(
    grid: &Grid,
    bbox: pcbmaxxin_core::Rect,
) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let (x0, y0) = grid.xy(0);
    let span = |lo: f64, hi: f64, origin: f64, limit: usize| {
        if !lo.is_finite() || !hi.is_finite() {
            return 0..limit;
        }
        let a = (((lo - origin) / grid.pitch).floor() - 1.).clamp(0., limit as f64) as usize;
        let b = (((hi - origin) / grid.pitch).ceil() + 1.).clamp(0., limit as f64) as usize;
        a..b.max(a)
    };
    (
        span(bbox.x0, bbox.x1, x0, grid.nx),
        span(bbox.y0, bbox.y1, y0, grid.ny),
    )
}

fn pours_touch(
    a: &Pour,
    b: &Pour,
    ba: pcbmaxxin_core::Rect,
    bb: pcbmaxxin_core::Rect,
    eps: f64,
) -> bool {
    let inter = pcbmaxxin_core::Rect {
        x0: ba.x0.max(bb.x0) - eps,
        y0: ba.y0.max(bb.y0) - eps,
        x1: ba.x1.min(bb.x1) + eps,
        y1: ba.y1.min(bb.y1) + eps,
    };
    let clipped = |pour: &Pour| -> Vec<((f64, f64), (f64, f64))> {
        let mut edges = Vec::new();
        for ring in pour.contours() {
            if ring.len() < 2 {
                continue;
            }
            for (&p0, &p1) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                if p0.0.max(p1.0) >= inter.x0
                    && p0.0.min(p1.0) <= inter.x1
                    && p0.1.max(p1.1) >= inter.y0
                    && p0.1.min(p1.1) <= inter.y1
                {
                    edges.push((p0, p1));
                }
            }
        }
        edges
    };
    let ea = clipped(a);
    let eb = clipped(b);
    for &(a0, a1) in &ea {
        let ax0 = a0.0.min(a1.0) - eps;
        let ax1 = a0.0.max(a1.0) + eps;
        let ay0 = a0.1.min(a1.1) - eps;
        let ay1 = a0.1.max(a1.1) + eps;
        for &(b0, b1) in &eb {
            if b0.0.max(b1.0) < ax0
                || b0.0.min(b1.0) > ax1
                || b0.1.max(b1.1) < ay0
                || b0.1.min(b1.1) > ay1
            {
                continue;
            }
            if crate::ocean::seg_seg_dist(a0, a1, b0, b1) <= eps {
                return true;
            }
        }
    }
    a.contours()
        .iter()
        .flat_map(|r| r.first())
        .any(|&(x, y)| b.contains_disk(x, y, 0.))
        || b.contours()
            .iter()
            .flat_map(|r| r.first())
            .any(|&(x, y)| a.contains_disk(x, y, 0.))
}

fn rule_at(cell_rule: &[Option<NonZeroU16>], rules: &[ZoneRules], id: usize) -> Option<ZoneRules> {
    let idx = cell_rule[id]?.get() as usize - 1;
    Some(rules[idx])
}

/// Whether input saved fills still match the board geometry and unstripped copper.
#[derive(Clone, Copy)]
pub(super) enum InputFills<'a> {
    Current(&'a [(String, Pour)]),
    Stale,
}

impl<'a> InputFills<'a> {
    pub(super) fn new(fixed: &Board, fills: &'a [(String, Pour)]) -> Self {
        if fixed.stripped_copper() || fills.is_empty() {
            Self::Stale
        } else {
            Self::Current(fills)
        }
    }

    fn current(self) -> Option<&'a [(String, Pour)]> {
        match self {
            Self::Current(fills) => Some(fills),
            Self::Stale => None,
        }
    }
}

/// Connected copper components treating each KiCad `filled_polygon` as its own
/// node joined to real metal (pads, vias, tracks) where rasterized cells overlap,
/// and to touching polygons of other same-net zones whose outlines meet.
/// This avoids bridging sub-pitch clearance slots while keeping priority-cut
/// same-net zones united.
struct PourRegions {
    copper: Copper,
    regions: Vec<u32>,
    cell_rule: Vec<Option<NonZeroU16>>,
    rules: Vec<ZoneRules>,
    layer_max: Vec<Option<(f64, f64)>>,
}

impl PourRegions {
    fn build(
        grid: &Grid,
        board: &Board,
        net: u32,
        net_name: &str,
        fills: &[(String, Pour)],
    ) -> Self {
        let metal = Copper::new(grid, board, net, &[]);
        Self::from_metal(grid, metal, net_name, fills)
    }

    fn from_metal(grid: &Grid, metal: Copper, net_name: &str, fills: &[(String, Pour)]) -> Self {
        const TOUCH_EPS_MM: f64 = 1e-3;
        let mut regions = vec![0u32; grid.holes];
        let metal_count = metal.flood(grid, &mut regions, 0..grid.holes, |_, _| {}) as usize;
        let mut uf = crate::ocean::copper::Components::new();
        for _ in 0..=metal_count {
            uf.add();
        }
        let mut present = metal.present;
        let mut cell_rule = vec![None; grid.holes];
        let mut rules: Vec<ZoneRules> = Vec::new();
        let mut layer_max: Vec<Option<(f64, f64)>> = vec![None; grid.layers.len()];
        let mut layer_polys: Vec<Vec<(usize, &Pour, pcbmaxxin_core::Rect)>> =
            vec![Vec::new(); grid.layers.len()];
        let mut scratch = vec![false; grid.area];
        for (_, poly) in fills.iter().filter(|(n, _)| n == net_name) {
            let Some(l) = grid.layers.iter().position(|s| *s == poly.layer) else {
                continue;
            };
            let Some(bbox) = poly.bounds() else {
                continue;
            };
            let rule = poly.rules;
            let rule_idx = match rules.iter().position(|r| *r == rule) {
                Some(i) => i,
                None => {
                    let i = rules.len();
                    rules.push(rule);
                    i
                }
            };
            let rule_id = u16::try_from(rule_idx + 1).ok().and_then(NonZeroU16::new);
            layer_max[l] = Some(match layer_max[l] {
                Some((cl, mt)) => (cl.max(rule.clearance), mt.max(rule.min_thickness)),
                None => (rule.clearance, rule.min_thickness),
            });
            let node = uf.add();
            layer_polys[l].push((node, poly, bbox));
            poly.rasterize(grid.xy(0), grid.pitch, grid.nx, &mut scratch);
            let (xs, ys) = bbox_window(grid, bbox);
            let base = l * grid.area;
            for y in ys {
                let row = y * grid.nx;
                for x in xs.clone() {
                    let xy = row + x;
                    if std::mem::take(&mut scratch[xy]) {
                        let id = base + xy;
                        present[id] = true;
                        let prev = regions[id];
                        if prev != 0 {
                            uf.join(prev as usize, node);
                        } else {
                            regions[id] = node as u32;
                        }
                        if let Some(id_val) = rule_id {
                            cell_rule[id] = Some(id_val);
                        }
                    }
                }
            }
        }
        for polys in &layer_polys {
            for i in 0..polys.len() {
                let (na, pa, ba) = polys[i];
                for &(nb, pb, bb) in &polys[i + 1..] {
                    if pa.zone_id.is_some() && pa.zone_id == pb.zone_id {
                        continue;
                    }
                    if ba.x1 + TOUCH_EPS_MM < bb.x0
                        || bb.x1 + TOUCH_EPS_MM < ba.x0
                        || ba.y1 + TOUCH_EPS_MM < bb.y0
                        || bb.y1 + TOUCH_EPS_MM < ba.y0
                    {
                        continue;
                    }
                    if uf.root(na) != uf.root(nb) && pours_touch(pa, pb, ba, bb, TOUCH_EPS_MM) {
                        uf.join(na, nb);
                    }
                }
            }
        }
        for region in &mut regions {
            if *region != 0 {
                *region = uf.root(*region as usize) as u32;
            }
        }
        Self {
            copper: Copper {
                present,
                through: metal.through,
                contacts: metal.contacts,
                first_pad: metal.first_pad,
            },
            regions,
            cell_rule,
            rules,
            layer_max,
        }
    }

    fn anchored_mask(&self, area: usize) -> Option<Vec<u32>> {
        let anchored_set: HashSet<u32> = self
            .regions
            .iter()
            .enumerate()
            .filter(|&(id, &r)| r != 0 && self.copper.through[id % area])
            .map(|(_, &r)| r)
            .collect();
        if anchored_set.is_empty() {
            return None;
        }
        Some(
            self.regions
                .iter()
                .map(|&r| {
                    if r != 0 && anchored_set.contains(&r) {
                        r
                    } else {
                        0
                    }
                })
                .collect(),
        )
    }
}

/// Group current `regions` by baseline anchored component ID (or into one
/// global group when `base_anchored` is `None`), returning `(main_region, detached_pieces)`
/// for each split group that has an anchored main piece.
fn split_groups(
    regions: &[u32],
    through: &[bool],
    area: usize,
    base_anchored: Option<&[u32]>,
) -> Vec<(u32, Vec<Vec<usize>>)> {
    const SPLIT: u32 = u32::MAX;
    // Fast pre-check: avoid allocating per-cell vectors for intact pours.
    let seen = match base_anchored {
        None => {
            let mut first = 0u32;
            let mut any_split = false;
            for &r in regions {
                if r == 0 {
                    continue;
                }
                if first == 0 {
                    first = r;
                } else if first != r {
                    any_split = true;
                    break;
                }
            }
            if !any_split {
                return Vec::new();
            }
            vec![0, SPLIT]
        }
        Some(mask) => {
            let max_base = mask.iter().copied().max().unwrap_or(0) as usize;
            if max_base == 0 {
                return Vec::new();
            }
            let mut seen = vec![0u32; max_base + 1];
            let mut any_split = false;
            for (&r, &br) in regions.iter().zip(mask) {
                if r == 0 || br == 0 {
                    continue;
                }
                let slot = &mut seen[br as usize];
                if *slot == 0 {
                    *slot = r;
                } else if *slot != r {
                    *slot = SPLIT;
                    any_split = true;
                }
            }
            if !any_split {
                return Vec::new();
            }
            seen
        }
    };
    let mut by_base: BTreeMap<u32, BTreeMap<u32, Vec<usize>>> = BTreeMap::new();
    for (id, &r) in regions.iter().enumerate() {
        if r == 0 {
            continue;
        }
        let group = match base_anchored {
            Some(mask) => mask[id],
            None => 1,
        };
        if seen.get(group as usize) == Some(&SPLIT) {
            by_base
                .entry(group)
                .or_default()
                .entry(r)
                .or_default()
                .push(id);
        }
    }
    let mut out = Vec::new();
    for mut pieces in by_base.into_values() {
        if pieces.len() < 2 {
            continue;
        }
        let Some(main) = main_piece(&pieces, through, area) else {
            continue;
        };
        pieces.remove(&main);
        out.push((main, pieces.into_values().collect()));
    }
    out
}

/// Strips that would rejoin each piece of these nets that the refill of
/// `board` left apart. `fixed` is the same board without the newly routed
/// tracks. When `input_fills` is `Current`, splits are grouped per baseline
/// anchored component so pieces rejoin their own component and pre-existing
/// unanchored pieces are skipped. A neck in `taken` did not help, so prefer
/// another place.
pub(super) fn necks<'a>(
    board: &Board,
    fills: &[(String, Pour)],
    input_fills: InputFills<'_>,
    fixed: &Board,
    rules: &Rules,
    nets: impl Iterator<Item = &'a str>,
    taken: &[Neck],
) -> Vec<Neck> {
    const MAX_PIECES: usize = 32;
    let Some(grid) = fine_pour_grid(fixed, rules) else {
        return Vec::new();
    };
    let valid_input = input_fills.current();
    let used = mark_taken(&grid, taken);
    let mut cost = vec![u32::MAX; grid.holes];
    let mut found = Vec::new();
    for net in nets.filter_map(|name| board.nets.iter().find(|n| n.name == name && n.id != 0)) {
        let current = PourRegions::build(&grid, board, net.id, &net.name, fills);
        let baseline = valid_input
            .filter(|ifs| ifs.iter().any(|(n, _)| n == &net.name))
            .map(|ifs| {
                PourRegions::build(&grid, fixed, net.id, &net.name, ifs)
                    .anchored_mask(grid.area)
                    .unwrap_or_else(|| vec![0; grid.holes])
            });
        let groups = split_groups(
            &current.regions,
            &current.copper.through,
            grid.area,
            baseline.as_deref(),
        );
        let mut finder = NeckFinder {
            grid: &grid,
            taken,
            used: &used,
            cost: &mut cost,
            cell_rule: &current.cell_rule,
            zone_rules: &current.rules,
            layer_max: &current.layer_max,
            pour_gap: rules.net_profile(net.id).gap,
            hole_clearance: rules.hole_clearance,
        };
        let mut remaining = MAX_PIECES;
        for (main, detached) in groups {
            let anchored =
                |id: usize| current.regions[id] == main && current.copper.through[id % grid.area];
            for cells in detached.into_iter().take(remaining) {
                remaining -= 1;
                found.extend(finder.find(net.id, &current.copper, cells, anchored));
            }
            if remaining == 0 {
                break;
            }
        }
    }
    found
}

struct NeckFinder<'a> {
    grid: &'a Grid,
    taken: &'a [Neck],
    used: &'a [bool],
    cost: &'a mut [u32],
    cell_rule: &'a [Option<NonZeroU16>],
    zone_rules: &'a [ZoneRules],
    layer_max: &'a [Option<(f64, f64)>],
    pour_gap: f64,
    hole_clearance: f64,
}

impl NeckFinder<'_> {
    /// The shortest strip from a piece to a via or plated pad of the main body.
    /// It avoids retained copper, but may leave the outline of the pour. A strip that stopped at the
    /// edge of the main fill would let the same track pass just beyond it.
    /// `self.cost` holds `u32::MAX` everywhere, before and after.
    fn find(
        &mut self,
        net: u32,
        copper: &Copper,
        cells: Vec<usize>,
        anchored: impl Fn(usize) -> bool,
    ) -> Option<Neck> {
        const USED_PRICE: u32 = 100;
        // Counts settled cells, not distance: places already tried cost extra.
        const MAX_CELLS: usize = 2_000_000;
        let grid = self.grid;
        let mut parent = std::collections::HashMap::new();
        let mut touched = cells.clone();
        for &id in &cells {
            self.cost[id] = 0;
        }
        let mut heap: BinaryHeap<_> = cells.into_iter().map(|id| Reverse((0, id))).collect();
        let mut end = None;
        let mut settled = 0;
        while let Some(Reverse((d, id))) = heap.pop() {
            if d > self.cost[id] {
                continue;
            }
            settled += 1;
            if settled > MAX_CELLS {
                break;
            }
            if anchored(id) {
                end = Some(id);
                break;
            }
            for (next, dx, dy) in neighbors(grid, id) {
                if !copper.present[next]
                    && !(grid.free_for_wire(next, net) && grid.permits_step(id, next, dx, dy, net))
                {
                    continue;
                }
                let step = if dx != 0 && dy != 0 { 14 } else { 10 };
                let d = d + step + if self.used[next] { USED_PRICE } else { 0 };
                if d < self.cost[next] {
                    self.cost[next] = d;
                    touched.push(next);
                    parent.insert(next, id);
                    heap.push(Reverse((d, next)));
                }
            }
        }
        for id in touched {
            self.cost[id] = u32::MAX;
        }
        let end = end?;
        let strip: Vec<_> =
            std::iter::successors(Some(end), |id| parent.get(id).copied()).collect();
        // Keep each track or via edge at least this far from the strip. Use the
        // zone rules at the strip itself (falling back to the layer max) and let
        // each view combine its own profile clearance and copper radius. When an
        // already-held neck at the same bottleneck still split the pour, widen
        // the strip rather than repeating an idempotent reservation.
        const REPEAT_STEP_MM: f64 = 0.25;
        let gap = strip.iter().filter(|&&id| !copper.present[id]).count() as f64 * grid.pitch;
        let layer = end / grid.area;
        let layer_name = &grid.layers[layer];
        let mut zone: Option<(f64, f64)> = None;
        for &id in &strip {
            if let Some(rule) = rule_at(self.cell_rule, self.zone_rules, id) {
                let cl = rule.clearance.max(self.pour_gap);
                let ht = rule.min_thickness * 0.5;
                zone = Some(match zone {
                    Some((c, h)) => (c.max(cl), h.max(ht)),
                    None => (cl, ht),
                });
            }
        }
        if zone.is_none() {
            zone = self
                .layer_max
                .get(layer)
                .copied()
                .flatten()
                .map(|(cl, mt)| (cl.max(self.pour_gap), mt * 0.5));
        }
        let points: Vec<super::Point> = strip.into_iter().map(|id| grid.xy(id)).collect();
        let near = |a: Option<&super::Point>, b: Option<&super::Point>| {
            a.zip(b)
                .is_some_and(|(&p, &q)| (p.0 - q.0).hypot(p.1 - q.1) <= grid.pitch * 2.0)
        };
        let tries = self
            .taken
            .iter()
            .filter(|n| {
                matches!(n.room, NeckRoom::Pour { .. })
                    && n.held
                    && n.layer == *layer_name
                    && near(n.points.first(), points.first())
                    && near(n.points.last(), points.last())
            })
            .count();
        let gap_edge =
            ((gap * 0.5 + grid.pitch).clamp(0.3, 1.2) - grid.profile.width * 0.5).max(0.15);
        Some(Neck {
            room: NeckRoom::Pour {
                zone,
                hole_clearance: self.hole_clearance,
                gap_edge,
                extra: REPEAT_STEP_MM * tries.min(8) as f64,
            },
            layer: layer_name.clone(),
            points,
            held: true,
        })
    }
}

fn keeps_island(rule: ZoneRules, area_mm2: f64) -> bool {
    match rule.island_removal {
        IslandRemoval::Always => false,
        // Ignore tiny raster slivers below our 0.25 mm^2 noise threshold.
        IslandRemoval::Never => area_mm2 >= 0.25,
        IslandRemoval::BelowArea(min_mm2) => area_mm2 >= min_mm2,
    }
}

struct PourBaseline {
    metal: Vec<bool>,
    present: Vec<bool>,
    through: Vec<bool>,
    /// Per-cell 1-based index into `rules` (`None` = non-pour cell).
    cell_rule: Vec<Option<NonZeroU16>>,
    rules: Vec<ZoneRules>,
    /// Per-layer `(max_clearance, max_min_thickness)` across pours on that layer.
    layer_max: Vec<Option<(f64, f64)>>,
    /// Baseline anchored component ID (0 = unanchored in input fills).
    base_anchored: Vec<u32>,
}

impl PourBaseline {
    fn rule_at(&self, id: usize) -> Option<ZoneRules> {
        rule_at(&self.cell_rule, &self.rules, id)
    }

    fn build(grid: &Grid, fixed: &Board, fills: &[(String, Pour)], net_id: u32) -> Option<Self> {
        let net_name = fixed.net_name_by_id.get(&net_id)?;
        let base_metal = Copper::new(grid, fixed, net_id, &[]);
        let metal = base_metal.present.clone();
        let built = PourRegions::from_metal(grid, base_metal, net_name, fills);
        if built.layer_max.iter().all(Option::is_none) || built.rules.len() >= u16::MAX as usize {
            return None;
        }
        let base_anchored = built.anchored_mask(grid.area)?;
        Some(Self {
            metal,
            present: built.copper.present,
            through: built.copper.through,
            cell_rule: built.cell_rule,
            rules: built.rules,
            layer_max: built.layer_max,
            base_anchored,
        })
    }

    fn carve_cell(
        &self,
        present: &mut [bool],
        id: usize,
        dist: f64,
        radius: impl FnOnce(ZoneRules) -> f64,
    ) {
        if present[id]
            && !self.metal[id]
            && let Some(rule) = self.rule_at(id)
            && dist <= radius(rule)
        {
            present[id] = false;
        }
    }
}

struct PourEntry {
    net_id: u32,
    layers: BTreeSet<String>,
    bounds: pcbmaxxin_core::Rect,
    /// Cached baseline when within `MAX_CACHED_CELLS`.
    baseline: OnceCell<Option<PourBaseline>>,
}

/// In-process pour-split pre-screen built from saved input fills.
/// Lazily constructs the physical grid and per-net baselines only for pours
/// actually crossed by newly routed copper; KiCad still verifies the final route.
pub(super) struct PourScreen<'a> {
    rules: Rules,
    fills: &'a [(String, Pour)],
    stitch_nets: HashSet<u32>,
    grid: OnceCell<Option<Grid>>,
    cached_cells: usize,
    entries: Vec<PourEntry>,
}

impl<'a> PourScreen<'a> {
    /// Deterministic grid-size cutoff: skip screening huge boards instead of
    /// relying on a wall-clock timeout that varies with CPU load.
    const MAX_SCREEN_CELLS: usize = 8_000_000;
    /// Cap retained baseline memory across crossed nets (~64 MB at 8 bytes/cell).
    const MAX_CACHED_CELLS: usize = 8_000_000;

    pub(super) fn new(
        fixed: &Board,
        rules: &Rules,
        input_fills: InputFills<'a>,
        stitch_nets: &[String],
    ) -> Option<Self> {
        let fills = input_fills.current()?;
        if !Grid::fits_region(
            fixed.outline,
            fixed.copper_layers.len(),
            rules.pitch.min(0.1),
            Self::MAX_SCREEN_CELLS,
        ) {
            return None;
        }
        let stitch_ids: HashSet<u32> = stitch_nets
            .iter()
            .filter_map(|name| fixed.nets.iter().find(|n| n.id != 0 && n.name == *name))
            .map(|n| n.id)
            .collect();
        let mut by_net: BTreeMap<u32, (BTreeSet<String>, pcbmaxxin_core::Rect)> = BTreeMap::new();
        for (name, p) in fills {
            let Some(net) = fixed.nets.iter().find(|n| n.id != 0 && n.name == *name) else {
                continue;
            };
            let Some(b) = p.bounds() else {
                continue;
            };
            by_net
                .entry(net.id)
                .and_modify(|(layers, bounds)| {
                    layers.insert(p.layer.clone());
                    *bounds = bounds.union(b);
                })
                .or_insert_with(|| (BTreeSet::from([p.layer.clone()]), b));
        }
        let entries: Vec<PourEntry> = by_net
            .into_iter()
            .map(|(net_id, (layers, bounds))| PourEntry {
                net_id,
                layers,
                bounds,
                baseline: OnceCell::new(),
            })
            .collect();
        (!entries.is_empty()).then_some(Self {
            rules: rules.clone(),
            fills,
            stitch_nets: stitch_ids,
            grid: OnceCell::new(),
            cached_cells: 0,
            entries,
        })
    }

    pub(super) fn necks(
        &mut self,
        fixed: &Board,
        tracks: &[TrackSegment],
        vias: &[Via],
        taken: &[Neck],
    ) -> Vec<Neck> {
        const MAX_PIECES: usize = 16;
        let mut used: Option<Vec<bool>> = None;
        let mut cost: Option<Vec<u32>> = None;
        let mut found = Vec::new();
        for entry in &mut self.entries {
            let b = entry.bounds;
            let hit_track = tracks.iter().any(|s| {
                let pad = s.width * 0.5 + 2.0;
                s.net_id != entry.net_id
                    && entry.layers.contains(&s.layer)
                    && s.x0.max(s.x1) >= b.x0 - pad
                    && s.x0.min(s.x1) <= b.x1 + pad
                    && s.y0.max(s.y1) >= b.y0 - pad
                    && s.y0.min(s.y1) <= b.y1 + pad
            });
            let hit_via = vias.iter().any(|v| {
                let pad = v.size * 0.5 + 2.0;
                v.net_id != entry.net_id
                    && v.x >= b.x0 - pad
                    && v.x <= b.x1 + pad
                    && v.y >= b.y0 - pad
                    && v.y <= b.y1 + pad
            });
            if !hit_track && !hit_via {
                continue;
            }
            let Some(grid) = self
                .grid
                .get_or_init(|| {
                    fine_pour_grid(fixed, &self.rules).filter(|g| g.holes <= Self::MAX_SCREEN_CELLS)
                })
                .as_ref()
            else {
                return Vec::new();
            };
            let transient;
            let pour = match entry.baseline.get() {
                Some(Some(b)) => b,
                Some(None) => continue,
                None => {
                    let Some(built) = PourBaseline::build(grid, fixed, self.fills, entry.net_id)
                    else {
                        let _ = entry.baseline.set(None);
                        continue;
                    };
                    if self.cached_cells + grid.holes <= Self::MAX_CACHED_CELLS {
                        self.cached_cells += grid.holes;
                        entry
                            .baseline
                            .get_or_init(|| Some(built))
                            .as_ref()
                            .expect("baseline just initialized")
                    } else {
                        transient = built;
                        &transient
                    }
                }
            };
            let area = grid.area;
            let cell_area_mm2 = grid.pitch * grid.pitch;
            let pour_gap = self.rules.net_profile(entry.net_id).gap;
            let stitch_allows_islands = self.stitch_nets.contains(&entry.net_id);
            let mut present = pour.present.clone();
            let mut through = pour.through.clone();
            for s in tracks {
                if s.net_id == entry.net_id {
                    continue;
                }
                let Some(l) = grid.layers.iter().position(|name| *name == s.layer) else {
                    continue;
                };
                let Some((max_cl, max_mt)) = pour.layer_max[l] else {
                    continue;
                };
                let base_gap = pour_gap.max(self.rules.net_profile(s.net_id).gap);
                let bound_r = s.width * 0.5 + base_gap.max(max_cl) + max_mt * 0.5;
                grid.visit_band((s.x0, s.y0), (s.x1, s.y1), bound_r, |xy, p| {
                    let dist = crate::ocean::pt_seg_dist(p, (s.x0, s.y0), (s.x1, s.y1));
                    pour.carve_cell(&mut present, l * area + xy, dist, |rule| {
                        s.width * 0.5 + base_gap.max(rule.clearance) + rule.min_thickness * 0.5
                    });
                });
            }
            for v in vias {
                if v.net_id == entry.net_id {
                    continue;
                }
                let base_gap = pour_gap.max(self.rules.net_profile(v.net_id).gap);
                for (l, max_rule) in pour.layer_max.iter().enumerate() {
                    let Some((max_cl, max_mt)) = *max_rule else {
                        continue;
                    };
                    let bound_r = (v.size * 0.5 + base_gap.max(max_cl))
                        .max(v.drill * 0.5 + self.rules.hole_clearance)
                        + max_mt * 0.5;
                    grid.visit((v.x, v.y), (bound_r, bound_r), |xy, (x, y)| {
                        let dist = (x - v.x).hypot(y - v.y);
                        pour.carve_cell(&mut present, l * area + xy, dist, |rule| {
                            (v.size * 0.5 + base_gap.max(rule.clearance))
                                .max(v.drill * 0.5 + self.rules.hole_clearance)
                                + rule.min_thickness * 0.5
                        });
                    });
                }
            }
            // Newly routed same-net copper reconnects pieces across carved fills.
            for s in tracks.iter().filter(|s| s.net_id == entry.net_id) {
                for id in samples(grid, s) {
                    present[id] = true;
                }
            }
            for v in vias.iter().filter(|v| v.net_id == entry.net_id) {
                let xy = grid.at((v.x, v.y));
                through[xy] = true;
                for l in 0..grid.layers.len() {
                    present[l * area + xy] = true;
                }
            }
            let carved = Copper {
                present,
                through,
                contacts: Vec::new(),
                first_pad: 0,
            };
            let mut regions = vec![0; grid.holes];
            carved.flood(grid, &mut regions, 0..grid.holes, |_, _| {});
            // Group carved regions per baseline anchored component. A piece
            // matters only if it strands real metal (an open connection) or
            // survives its zone's island removal mode (unless stitch_nets will
            // stitch metal-free islands for this net).
            let groups = split_groups(&regions, &carved.through, area, Some(&pour.base_anchored));
            for (main, detached) in groups {
                let failing: Vec<Vec<usize>> = detached
                    .into_iter()
                    .filter(|cells| {
                        // A severed pad, via, or retained trace is always an open.
                        if cells.iter().any(|&id| pour.metal[id]) {
                            return true;
                        }
                        if stitch_allows_islands {
                            return false;
                        }
                        let piece_area = cells.len() as f64 * cell_area_mm2;
                        cells.iter().any(|&id| {
                            pour.rule_at(id)
                                .is_some_and(|rule| keeps_island(rule, piece_area))
                        })
                    })
                    .take(MAX_PIECES)
                    .collect();
                if failing.is_empty() {
                    continue;
                }
                let used_mask = used.get_or_insert_with(|| mark_taken(grid, taken));
                let cost_buf = cost.get_or_insert_with(|| vec![u32::MAX; grid.holes]);
                let anchored = |id: usize| regions[id] == main && carved.through[id % area];
                let mut finder = NeckFinder {
                    grid,
                    taken,
                    used: used_mask,
                    cost: cost_buf,
                    cell_rule: &pour.cell_rule,
                    zone_rules: &pour.rules,
                    layer_max: &pour.layer_max,
                    pour_gap,
                    hole_clearance: self.rules.hole_clearance,
                };
                for cells in failing {
                    found.extend(finder.find(entry.net_id, &carved, cells, anchored));
                }
            }
        }
        found
    }
}

struct RepairGrids<'a> {
    board: &'a Board,
    rules: &'a Rules,
    owner: super::grid::FreezeOwner,
    cached: Option<(Option<super::Profile>, Grid)>,
}

impl<'a> RepairGrids<'a> {
    fn new(board: &'a Board, rules: &'a Rules, owner: super::grid::FreezeOwner) -> Self {
        Self {
            board,
            rules,
            owner,
            cached: None,
        }
    }

    fn for_profile(
        &mut self,
        profile: Option<super::Profile>,
        prior: &[Bridge],
    ) -> Option<&mut Grid> {
        let rebuild = self.cached.as_ref().is_none_or(|(p, _)| *p != profile);
        if rebuild {
            let mut g = Grid::refill_fitting(self.board, self.rules, profile)?;
            g.freeze_board(self.board, self.rules, self.owner);
            for bridge in prior {
                g.freeze_bridge(self.rules, bridge, self.owner);
            }
            self.cached = Some((profile, g));
        }
        self.cached.as_mut().map(|(_, g)| g)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::ocean) enum StitchClearance {
    BoardWide,
    NetClass,
}

#[derive(Clone, Copy)]
pub(in crate::ocean) struct RejectedSite {
    pub net: u32,
    pub clearance: StitchClearance,
    pub x: f64,
    pub y: f64,
}

/// Find through holes that fit completely inside two real fills. A zone
/// outline corner in a DRC report need not be anywhere near the island.
pub(in crate::ocean) fn floating_vias<'a>(
    board: &Board,
    rules: &Rules,
    fills: &[(String, Pour)],
    nets: impl Iterator<Item = &'a str>,
    excluded: &[RejectedSite],
    clearance: StitchClearance,
) -> Vec<Via> {
    struct Stitch {
        via: Via,
        covers: BTreeSet<u32>,
    }
    if clearance == StitchClearance::NetClass && rules.classes.is_none() {
        return vec![];
    }
    const MAX_VIAS: usize = 32;
    const MAX_SAMPLES: usize = 4096;
    let mut grids = RepairGrids::new(board, rules, super::grid::FreezeOwner::Wall);
    let mut vias = Vec::<Via>::new();
    let mut remaining = 128;
    for name in nets.take(16) {
        if remaining == 0 || vias.len() == MAX_VIAS {
            break;
        }
        let Some(net) = board.nets.iter().find(|n| n.name == name && n.id != 0) else {
            continue;
        };
        let profile = match clearance {
            StitchClearance::BoardWide => None,
            StitchClearance::NetClass => Some(rules.net_profile(net.id)),
        };
        let Some(grid) = grids.for_profile(profile, &[]) else {
            continue;
        };
        let dia = grid.profile.diameter;
        let drill = grid.profile.drill;
        let radius = dia * 0.5;
        let via_sep = rules.via_sep(grid.profile);
        // A via between two floating pieces isn't an anchor. Flood from pad
        // bodies first, including copper reached through thermal spokes.
        let copper = Copper::new(grid, board, net.id, fills);
        let mut regions = vec![0; grid.holes];
        let pads = copper.contacts[copper.first_pad..].iter().copied();
        if copper.flood(grid, &mut regions, pads, |_, _| {}) == 0 {
            continue;
        }
        const ANCHORED: u32 = u32::MAX;
        for region in &mut regions {
            if *region != 0 {
                *region = ANCHORED;
            }
        }
        copper.flood(grid, &mut regions, 0..grid.holes, |_, _| {});
        let column = |xy| regions.chunks_exact(grid.area).map(move |layer| layer[xy]);
        let mut sites = BTreeMap::<u32, Vec<usize>>::new();
        for xy in 0..grid.area {
            if grid.solid[xy]
                || grid.cells[grid.holes + xy].owner != 0
                || !column(xy).any(|r| r == ANCHORED)
            {
                continue;
            }
            for r in column(xy).filter(|&r| r != 0 && r != ANCHORED) {
                if sites.len() < remaining || sites.contains_key(&r) {
                    let positions = sites.entry(r).or_default();
                    if positions.last() != Some(&xy) {
                        positions.push(xy);
                    }
                }
            }
        }
        let polygons: Vec<_> = fills
            .iter()
            .filter(|(n, _)| n == name)
            .filter_map(|(_, p)| Some((grid.layers.iter().position(|l| *l == p.layer)?, p)))
            .collect();
        let mut proposed = Vec::<Stitch>::new();
        remaining -= sites.len();
        for (component, candidates) in sites {
            if proposed.iter().any(|s| s.covers.contains(&component)) {
                continue;
            }
            // Spread the disk checks across the complete overlap, not just
            // the first scanlines. The raster alone cannot certify a hole.
            let stride = candidates.len().div_ceil(MAX_SAMPLES);
            let mut sample: Vec<_> = candidates.iter().step_by(stride).copied().collect();
            // Try the interior before the outer rows of the overlap.
            let mid = sample.len() / 2;
            sample.rotate_left(mid);
            for margin in [radius * 2., radius] {
                let Some(&xy) = sample.iter().find(|&&xy| {
                    let (x, y) = grid.xy(xy);
                    let fits = |r| {
                        polygons.iter().any(|(l, p)| {
                            regions[l * grid.area + xy] == r && p.contains_disk(x, y, margin)
                        })
                    };
                    vias.iter()
                        .chain(proposed.iter().map(|s| &s.via))
                        .all(|v| (v.x - x).hypot(v.y - y) >= via_sep)
                        && excluded.iter().all(|site| {
                            site.net != net.id
                                || site.clearance != clearance
                                || (site.x - x).hypot(site.y - y) >= via_sep
                        })
                        && fits(component)
                        && fits(ANCHORED)
                }) else {
                    continue;
                };
                let (x, y) = grid.xy(xy);
                // A center pixel on a third layer can graze an unrelated
                // island. Only credit complete annuli, even for extra hits.
                let covers = polygons
                    .iter()
                    .filter_map(|(layer, fill)| {
                        let r = regions[layer * grid.area + xy];
                        (r != 0 && r != ANCHORED && fill.contains_disk(x, y, radius)).then_some(r)
                    })
                    .collect();
                proposed.push(Stitch {
                    via: Via {
                        x,
                        y,
                        size: dia,
                        drill,
                        net_id: net.id,
                    },
                    covers,
                });
                break;
            }
        }
        // A later barrel can make an earlier one redundant. Keep only
        // drills with a component not reached by any other retained drill.
        for i in (0..proposed.len()).rev() {
            let others = proposed[..i].iter().chain(&proposed[i + 1..]);
            if proposed[i]
                .covers
                .iter()
                .all(|r| others.clone().any(|s| s.covers.contains(r)))
            {
                proposed.remove(i);
            }
        }
        vias.extend(
            proposed
                .into_iter()
                .take(MAX_VIAS - vias.len())
                .map(|s| s.via),
        );
    }
    vias
}

enum BridgeSeeds {
    ContactsOnly,
    AllCopper,
}

fn connect_bridges(
    board: &Board,
    rules: &Rules,
    fills: &[(String, Pour)],
    requests: impl IntoIterator<Item = (u32, BridgeSeeds, f64)>,
) -> Vec<Bridge> {
    let mut bridges = Vec::new();
    let mut grids = RepairGrids::new(board, rules, super::grid::FreezeOwner::OwnedTrackDrills);
    for (net, seeds, reach) in requests {
        let profile = rules.classes.as_ref().map(|_| rules.net_profile(net));
        let Some(grid) = grids.for_profile(profile, &bridges) else {
            continue;
        };
        let copper = Copper::new(grid, board, net, fills);
        let fronts = match seeds {
            BridgeSeeds::ContactsOnly => copper.label(grid, net),
            BridgeSeeds::AllCopper => copper.label_all(grid, net),
        };
        bridges.extend(fronts.connect(grid, &copper, net, reach));
    }
    bridges
}

pub(in crate::ocean) fn stitch(
    board: &Board,
    rules: &Rules,
    fills: &[(String, Pour)],
    opens: &BTreeMap<String, Vec<[Endpoint; 2]>>,
) -> Vec<Bridge> {
    let requests = opens.keys().filter_map(|name| {
        let net = board
            .pours
            .keys()
            .copied()
            .find(|n| board.net_name_by_id.get(n) == Some(name))?;
        let split_pour = opens[name]
            .iter()
            .any(|pair| matches!(pair, [Endpoint::Zone, Endpoint::Zone]));
        // Two separate pours can be farther apart than local fanouts.
        // Both fronts pay for detours and layer changes before they meet.
        Some((
            net,
            BridgeSeeds::ContactsOnly,
            if split_pour { 80. } else { 30. },
        ))
    });
    connect_bridges(board, rules, fills, requests)
}

/// Propose routed track/via bridges joining disconnected copper regions
/// (including contact-free floating fills) on `nets`. Callers must verify
/// every accepted edit through KiCad refill and DRC.
pub(in crate::ocean) fn bridge_floating_fills(
    board: &Board,
    rules: &Rules,
    fills: &[(String, Pour)],
    nets: &[String],
) -> Vec<Bridge> {
    let requests = nets.iter().filter_map(|name| {
        let net = board.nets.iter().find(|n| n.id != 0 && n.name == *name)?;
        Some((net.id, BridgeSeeds::AllCopper, 30.))
    });
    connect_bridges(board, rules, fills, requests)
}

fn outer_floating_islands(
    board: &Board,
    fills: &[(String, Pour)],
    nets: &[String],
) -> Vec<(f64, u32, Pour)> {
    let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
    if layers.is_empty() || layers.len() > 31 {
        return vec![];
    }
    let mut guard = crate::ocean::Circuit::new(board, &layers, &[]);
    guard.lock(&board.segments, &board.vias);
    let mut islands = Vec::new();
    for name in nets {
        let Some(net) = board.nets.iter().find(|n| n.id != 0 && n.name == *name) else {
            continue;
        };
        let pours: Vec<_> = fills
            .iter()
            .filter(|(n, _)| n == name)
            .map(|(_, p)| p.clone())
            .collect();
        let (anchored, _) = guard.anchored(board, net.id, &pours);
        for (fill, connected) in pours.into_iter().zip(anchored) {
            if connected || !matches!(fill.layer.as_str(), "F.Cu" | "B.Cu") {
                continue;
            }
            let area = fill.area();
            if area >= 1.0 {
                islands.push((area, net.id, fill));
            }
        }
    }
    islands.sort_by(|a, b| b.0.total_cmp(&a.0));
    islands
}

fn contour_dist(fill: &Pour, dist: impl Fn((f64, f64), (f64, f64)) -> f64) -> f64 {
    let mut best = f64::INFINITY;
    for pts in fill.contours() {
        if pts.len() < 2 {
            continue;
        }
        for (&a, &b) in pts.iter().zip(pts.iter().cycle().skip(1)) {
            best = best.min(dist(a, b));
        }
    }
    best
}

fn bordering_signals(
    board: &Board,
    pour_net: u32,
    fill: &Pour,
    protected: &std::collections::HashSet<u32>,
    bbox: pcbmaxxin_core::Rect,
) -> Vec<u32> {
    let margin = 0.6;
    let mut border_len: BTreeMap<u32, f64> = BTreeMap::new();
    for s in &board.segments {
        if s.net_id == 0
            || s.net_id == pour_net
            || s.layer != fill.layer
            || protected.contains(&s.net_id)
            || board.pours.contains_key(&s.net_id)
        {
            continue;
        }
        if s.x0.max(s.x1) < bbox.x0 - margin
            || s.x0.min(s.x1) > bbox.x1 + margin
            || s.y0.max(s.y1) < bbox.y0 - margin
            || s.y0.min(s.y1) > bbox.y1 + margin
        {
            continue;
        }
        if contour_dist(fill, |p0, p1| {
            crate::ocean::seg_seg_dist((s.x0, s.y0), (s.x1, s.y1), p0, p1)
        }) <= margin
        {
            *border_len.entry(s.net_id).or_default() += (s.x1 - s.x0).hypot(s.y1 - s.y0);
        }
    }
    let mut ranked: Vec<_> = border_len.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.into_iter().take(2).map(|(id, _)| id).collect()
}

fn reroute_around_island(
    board: &Board,
    rules: &Rules,
    sig_id: u32,
    fill: &Pour,
    bbox: pcbmaxxin_core::Rect,
) -> Option<(Board, isize)> {
    let old_vias = board.vias.iter().filter(|v| v.net_id == sig_id).count();
    let mut trial = board.clone();
    if !trial.strip_appended_net(sig_id) {
        return None;
    }
    let scope = super::RoutingScope::for_task(
        &trial,
        rules,
        std::collections::HashSet::from([sig_id]),
        None,
    )?;
    let mut solver = super::Solver::new_in(&trial, &scope, None)?;
    solver.grid.freeze(&trial, scope.rules(), &[]);
    let mut pad_xy = Vec::new();
    for fp in &trial.footprints {
        for p in &fp.pads {
            if p.net_id == sig_id {
                pad_xy.push(fp.pad_world_pos(p));
            }
        }
    }
    if let Some(layer_idx) = solver.grid.layers.iter().position(|l| *l == fill.layer) {
        let area = solver.grid.area;
        let view = solver.grid.for_net(sig_id);
        let mut flagged = Vec::new();
        view.visit(
            ((bbox.x0 + bbox.x1) * 0.5, (bbox.y0 + bbox.y1) * 0.5),
            (
                (bbox.x1 - bbox.x0) * 0.5 + 0.4,
                (bbox.y1 - bbox.y0) * 0.5 + 0.4,
            ),
            |xy, (x, y)| {
                if pad_xy.iter().all(|&(px, py)| (px - x).hypot(py - y) > 0.8)
                    && (fill.contains_disk(x, y, 0.0)
                        || contour_dist(fill, |p0, p1| crate::ocean::pt_seg_dist((x, y), p0, p1))
                            <= 0.4)
                {
                    flagged.push(layer_idx * area + xy);
                }
            },
        );
        for cells in solver.grid.banks_mut() {
            for &cell in &flagged {
                cells[cell].owner = super::grid::WALL;
            }
        }
    }
    let mut work = super::selected_requests(&solver.grid, &trial, scope.rules(), |id| id == sig_id);
    let net = work.first_mut()?;
    if net.routable.len() != net.tasks.len() {
        return None;
    }
    net.route = solver.propose(net, super::Mode::Legal, false);
    if net.route.paths.len() != net.tasks.len() || net.conflicts(&solver.grid).next().is_some() {
        return None;
    }
    // Occupy the proposed route before straightening so demand decrements match.
    net.route.occupy(&mut solver.grid, true);
    solver.straighten(&mut work);
    if work[0].route.paths.len() != work[0].tasks.len()
        || work[0].conflicts(&solver.grid).next().is_some()
    {
        return None;
    }
    let mut tracks = Vec::new();
    let mut vias = Vec::new();
    let mut edges = Edges::new(&work[0].route.paths);
    for path in &work[0].route.paths {
        path.emit(sig_id, &solver.grid, &mut tracks, &mut vias, &mut edges);
    }
    let delta = vias.len() as isize - old_vias as isize;
    trial.append_routes(tracks, vias);
    Some((trial, delta))
}

/// Try rerouting one non-protected signal net that borders an unanchored
/// outer-layer pour island, blocking the island footprint on that layer
/// so the track either shifts away or opens the pocket to the main pour.
pub(in crate::ocean) fn unblock_island_candidates(
    board: &Board,
    rules: &Rules,
    fills: &[(String, Pour)],
    nets: &[String],
    limit: usize,
) -> Vec<(String, Board, isize)> {
    let protected = super::quality::watched(board, rules, &[]);
    let mut seen_nets = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (_, pour_net, fill) in outer_floating_islands(board, fills, nets) {
        if out.len() >= limit {
            break;
        }
        let Some(bbox) = fill.bounds() else {
            continue;
        };
        for sig_id in bordering_signals(board, pour_net, &fill, &protected, bbox) {
            if out.len() >= limit || !seen_nets.insert(sig_id) {
                continue;
            }
            if let Some((trial, delta)) = reroute_around_island(board, rules, sig_id, &fill, bbox) {
                out.push((board.net_name_by_id[&sig_id].clone(), trial, delta));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pcbmaxxin_core::Knobs;
    use std::path::Path;

    #[test]
    fn stitch_can_start_from_and_drill_beside_own_fanout_track() {
        let file = Path::new("tests/fixtures/ulx3s-plane.kicad_pcb");
        let mut board = Board::load(file).unwrap();
        let rules = Rules::for_repair(&board, &Knobs::default(), file).unwrap();
        // Cover C59's GND pad on F.Cu with a same-net fanout stub so only
        // same-net copper remains around the pad; stitch must still bridge it
        // to the inner GND pour.
        let c59 = board
            .footprints
            .iter()
            .find(|fp| fp.side == Side::Front)
            .unwrap();
        let pad = c59.pads.iter().find(|p| p.net_id == 1).unwrap();
        let (px, py) = c59.pad_world_pos(pad);
        board.append_routes(
            vec![TrackSegment {
                x0: px,
                y0: py - 0.5,
                x1: px,
                y1: py + 1.5,
                width: 0.9,
                layer: "F.Cu".into(),
                net_id: 1,
            }],
            vec![],
        );
        let fills: Vec<(String, Pour)> = board
            .pours
            .get(&1)
            .unwrap()
            .iter()
            .map(|p| ("GND".into(), p.clone()))
            .collect();
        let mut opens = BTreeMap::new();
        opens.insert(
            "GND".into(),
            vec![[Endpoint::Contact(px, py), Endpoint::Zone]],
        );
        let bridges = stitch(&board, &rules, &fills, &opens);
        assert!(
            !bridges.is_empty() && bridges.iter().any(|b| !b.vias.is_empty()),
            "stitch must bridge a pad covered by its own net's fanout track"
        );
    }
}
