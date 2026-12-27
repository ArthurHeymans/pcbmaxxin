//! Stitch refilled plane islands. Raster connectivity only proposes edits;
//! KiCad must refill and verify them before they can replace the routed board.
use super::{Board, Edges, Grid, Path, Rules, Side, TrackSegment, Via};
use crate::drc::Endpoint;
use pcbmaxxin_core::board::Pour;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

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
    let steps = (dx.abs().max(dy.abs()) / grid.pitch).round().max(1.) as usize;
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
                let side = match pad.copper_side.unwrap_or(fp.side) {
                    Side::Front => 0,
                    Side::Back => grid.layers.len() - 1,
                };
                if pad.thru_hole {
                    copper.through[xy] = true;
                }
                let lo = grid.at((x - w / 2., y - h / 2.));
                let hi = grid.at((x + w / 2., y + h / 2.));
                for l in 0..grid.layers.len() {
                    if !pad.thru_hole && l != side {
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
        let mut region = vec![0; grid.holes];
        let mut sites = Vec::new();
        let count = self.flood(grid, &mut region, self.contacts.iter().copied(), |id, border| {
            let xy = id % grid.area;
            let owner = grid.cells[grid.holes + xy].owner;
            if (border || self.through[xy] || owner == 0 || owner == net)
                && grid.free_for_wire(id, net)
            {
                sites.push(id);
            }
        });
        Fronts { region, count, sites }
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
    fn connect(
        mut self,
        grid: &mut Grid,
        copper: &Copper,
        net: u32,
        reach_mm: f64,
    ) -> Vec<Bridge> {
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
            path.emit(
                net,
                grid,
                &mut bridge.tracks,
                &mut bridge.vias,
                &mut edges,
            );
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

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Need {
    /// Rejoin a piece of a pour.
    Pour,
    /// Fit the thermal spokes of the pad at the only point.
    Spokes,
}

/// Room on one layer that the next attempt should leave to a pour.
#[derive(Clone)]
pub(super) struct Neck {
    need: Need,
    pub layer: String,
    pub points: Vec<super::Point>,
    pub radius: f64,
    /// Cleared once a route had to cross it. Another place must do then.
    pub held: bool,
}

impl Neck {
    /// Whether a route runs or drills through the strip after all.
    pub fn crossed(&self, tracks: &[TrackSegment], vias: &[Via]) -> bool {
        let near = |a, b| self.points.iter().any(|&p| super::pt_seg_dist(p, a, b) < self.radius * 0.8);
        tracks.iter().any(|s| s.layer == self.layer && near((s.x0, s.y0), (s.x1, s.y1)))
            || vias.iter().any(|v| near((v.x, v.y), (v.x, v.y)))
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
    starved.filter_map(|t| {
        let near = |(x, y): super::Point| (x - t.center.0).hypot(y - t.center.1) < 0.001;
        let (w, h) = board.footprints.iter()
            .flat_map(|fp| fp.pads.iter().map(move |p| (fp.pad_world_pos(p), p)))
            .find(|&(at, _)| near(at)).map(|(_, p)| p.world_size())?;
        let tries = taken.iter()
            .filter(|n| n.need == Need::Spokes && n.layer == t.layer && near(n.points[0])).count();
        Some(Neck {
            need: Need::Spokes,
            layer: t.layer.clone(),
            points: vec![t.center],
            radius: w.max(h) / 2. + STEP_MM * (2 + tries) as f64,
            held: true,
        })
    }).collect()
}

/// Strips that would rejoin each piece of these nets that the refill of
/// `board` left apart. `fixed` is the same board without the newly routed
/// tracks. A neck in `taken` did not help, so prefer another place.
pub(super) fn necks<'a>(
    board: &Board,
    fills: &[(String, Pour)],
    fixed: &Board,
    rules: &Rules,
    nets: impl Iterator<Item = &'a str>,
    taken: &[Neck],
) -> Vec<Neck> {
    const MAX_PIECES: usize = 32;
    let mut fine = rules.clone();
    fine.pitch = fine.pitch.min(0.1);
    fine.lead_phase = [None; 2];
    let Some(mut grid) = Grid::physical_fitting(fixed, &fine) else {
        return Vec::new();
    };
    grid.freeze_repairs(&fine, &Bridge { tracks: fixed.segments.clone(), vias: fixed.vias.clone() });
    let mut used = vec![false; grid.holes];
    for old in taken {
        let Some(l) = grid.layers.iter().position(|name| *name == old.layer) else { continue };
        for &p in &old.points {
            grid.visit(p, (old.radius, old.radius), |id, _| used[l * grid.area + id] = true);
        }
    }
    let mut cost = vec![u32::MAX; grid.holes];
    let mut found = Vec::new();
    for net in nets.filter_map(|name| board.nets.iter().find(|n| n.name == name && n.id != 0)) {
        let copper = Copper::new(&grid, board, net.id, fills);
        let mut regions = vec![0; grid.holes];
        copper.flood(&grid, &mut regions, 0..grid.holes, |_, _| {});
        let mut pieces = BTreeMap::<u32, Vec<usize>>::new();
        for (id, &region) in regions.iter().enumerate().filter(|(_, r)| **r != 0) {
            pieces.entry(region).or_default().push(id);
        }
        // Only a piece with a via or plated pad can anchor the others.
        let main = pieces.iter()
            .filter(|(_, cells)| cells.iter().any(|&id| copper.through[id % grid.area]))
            .max_by_key(|(_, cells)| cells.len()).map(|(&r, _)| r);
        let Some(main) = main else { continue };
        pieces.remove(&main);
        let anchored = |id: usize| regions[id] == main && copper.through[id % grid.area];
        for cells in pieces.into_values().take(MAX_PIECES) {
            found.extend(neck(&grid, net.id, &copper, &used, &mut cost, cells, anchored));
        }
    }
    found
}

/// The shortest strip from a piece to a via or plated pad of the main body.
/// It avoids retained copper, but may leave the outline of the pour. A strip that stopped at the
/// edge of the main fill would let the same track pass just beyond it.
/// `cost` holds `u32::MAX` everywhere, before and after.
fn neck(
    grid: &Grid,
    net: u32,
    copper: &Copper,
    used: &[bool],
    cost: &mut [u32],
    cells: Vec<usize>,
    anchored: impl Fn(usize) -> bool,
) -> Option<Neck> {
    const USED_PRICE: u32 = 100;
    // Counts settled cells, not distance: places already tried cost extra.
    const MAX_CELLS: usize = 2_000_000;
    let mut parent = std::collections::HashMap::new();
    let mut touched = cells.clone();
    for &id in &cells {
        cost[id] = 0;
    }
    let mut heap: BinaryHeap<_> = cells.into_iter().map(|id| Reverse((0, id))).collect();
    let mut end = None;
    let mut settled = 0;
    while let Some(Reverse((d, id))) = heap.pop() {
        if d > cost[id] {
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
            let d = d + step + if used[next] { USED_PRICE } else { 0 };
            if d < cost[next] {
                cost[next] = d;
                touched.push(next);
                parent.insert(next, id);
                heap.push(Reverse((d, next)));
            }
        }
    }
    for id in touched {
        cost[id] = u32::MAX;
    }
    let end = end?;
    let strip: Vec<_> = std::iter::successors(Some(end), |id| parent.get(id).copied()).collect();
    // One track displaces its width plus the zone's clearance on both sides.
    // Keep the next one that far from the strip.
    let gap = strip.iter().filter(|&&id| !copper.present[id]).count() as f64 * grid.pitch;
    Some(Neck {
        need: Need::Pour,
        layer: grid.layers[end / grid.area].clone(),
        points: strip.into_iter().map(|id| grid.xy(id)).collect(),
        radius: (gap / 2. + grid.pitch).clamp(0.3, 1.2),
        held: true,
    })
}

/// Find through holes that fit completely inside two real fills. A zone
/// outline corner in a DRC report need not be anywhere near the island.
pub(in crate::ocean) fn floating_vias<'a>(
    board: &Board,
    rules: &Rules,
    fills: &[(String, Pour)],
    nets: impl Iterator<Item = &'a str>,
) -> Vec<Via> {
    struct Stitch {
        via: Via,
        covers: BTreeSet<u32>,
    }
    const MAX_VIAS: usize = 32;
    const MAX_SAMPLES: usize = 4096;
    let Some(mut grid) = Grid::refill_fitting(board, rules) else {
        return vec![];
    };
    grid.freeze(board, rules, &[]);
    let mut vias = Vec::<Via>::new();
    let radius = rules.diameter * 0.5;
    let mut remaining = 128;
    for name in nets.take(16) {
        if remaining == 0 || vias.len() == MAX_VIAS {
            break;
        }
        let Some(net) = board.nets.iter().find(|n| n.name == name && n.id != 0) else {
            continue;
        };
        // A via between two floating pieces isn't an anchor. Flood from pad
        // bodies first, including copper reached through thermal spokes.
        let copper = Copper::new(&grid, board, net.id, fills);
        let mut regions = vec![0; grid.holes];
        let pads = copper.contacts[copper.first_pad..].iter().copied();
        if copper.flood(&grid, &mut regions, pads, |_, _| {}) == 0 {
            continue;
        }
        const ANCHORED: u32 = u32::MAX;
        for region in &mut regions {
            if *region != 0 {
                *region = ANCHORED;
            }
        }
        copper.flood(&grid, &mut regions, 0..grid.holes, |_, _| {});
        let column = |xy| regions.chunks_exact(grid.area).map(move |layer| layer[xy]);
        let mut sites = BTreeMap::<u32, Vec<usize>>::new();
        for xy in 0..grid.area {
            if grid.solid[xy] || grid.cells[grid.holes + xy].owner != 0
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
        let polygons: Vec<_> = fills.iter().filter(|(n, _)| n == name)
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
                    let fits = |r| polygons.iter().any(|(l, p)| {
                        regions[l * grid.area + xy] == r && p.contains_disk(x, y, margin)
                    });
                    vias.iter().chain(proposed.iter().map(|s| &s.via))
                        .all(|v| (v.x - x).hypot(v.y - y) >= rules.via_via())
                        && fits(component) && fits(ANCHORED)
                }) else { continue };
                let (x, y) = grid.xy(xy);
                // A center pixel on a third layer can graze an unrelated
                // island. Only credit complete annuli, even for extra hits.
                let covers = polygons.iter().filter_map(|(layer, fill)| {
                    let r = regions[layer * grid.area + xy];
                    (r != 0 && r != ANCHORED && fill.contains_disk(x, y, radius)).then_some(r)
                }).collect();
                proposed.push(Stitch {
                    via: Via { x, y, size: rules.diameter, drill: rules.drill, net_id: net.id },
                    covers,
                });
                break;
            }
        }
        // A later barrel can make an earlier one redundant. Keep only
        // drills with a component not reached by any other retained drill.
        for i in (0..proposed.len()).rev() {
            let others = proposed[..i].iter().chain(&proposed[i + 1..]);
            if proposed[i].covers.iter().all(|r| others.clone().any(|s| s.covers.contains(r))) {
                proposed.remove(i);
            }
        }
        vias.extend(proposed.into_iter().take(MAX_VIAS - vias.len()).map(|s| s.via));
    }
    vias
}

pub(in crate::ocean) fn stitch(
    board: &Board,
    rules: &Rules,
    fills: &[(String, Pour)],
    opens: &BTreeMap<String, Vec<[Endpoint; 2]>>,
) -> Vec<Bridge> {
    let nets: Vec<_> = opens
        .keys()
        .filter_map(|name| {
            board
                .pours
                .keys()
                .copied()
                .find(|n| board.net_name_by_id.get(n) == Some(name))
        })
        .collect();
    if nets.is_empty() {
        return vec![];
    }
    let Some(mut grid) = Grid::refill_fitting(board, rules) else {
        return vec![];
    };
    for s in &board.segments {
        let nodes = samples(&grid, s);
        reserve(&mut grid, s.net_id, nodes.into_iter());
    }
    for via in &board.vias {
        let id = grid.holes + grid.at((via.x, via.y));
        reserve(&mut grid, via.net_id, std::iter::once(id));
    }
    let mut bridges = Vec::new();
    for net in nets {
        let copper = Copper::new(&grid, board, net, fills);
        let split_pour = opens[&board.net_name_by_id[&net]]
            .iter()
            .any(|pair| matches!(pair, [Endpoint::Zone, Endpoint::Zone]));
        // Two separate pours can be farther apart than local fanouts.
        // Both fronts pay for detours and layer changes before they meet.
        bridges.extend(copper.label(&grid, net).connect(
            &mut grid,
            &copper,
            net,
            if split_pour { 80. } else { 30. },
        ));
    }
    bridges
}
