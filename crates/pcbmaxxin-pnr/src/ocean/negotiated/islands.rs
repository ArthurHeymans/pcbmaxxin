//! Stitch refilled plane islands. Raster connectivity only proposes edits;
//! KiCad must refill and verify them before they can replace the routed board.
use super::{Board, Edges, Grid, Path, Rules, Side, TrackSegment, Via};
use crate::drc::Endpoint;
use pcbmaxxin_core::board::Pour;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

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
}

impl Copper {
    fn new(grid: &Grid, board: &Board, net: u32, fills: &[(String, Pour)]) -> Self {
        let mut copper = Self {
            present: vec![false; grid.holes],
            through: vec![false; grid.area],
            contacts: Vec::new(),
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
        let mut fronts = Fronts {
            region: vec![0; grid.holes],
            count: 0,
            sites: Vec::new(),
        };
        let mut queue = VecDeque::new();
        for &seed in &self.contacts {
            if fronts.region[seed] != 0 {
                continue;
            }
            fronts.count += 1;
            queue.push_back(seed);
            fronts.region[seed] = fronts.count;
            while let Some(id) = queue.pop_front() {
                let xy = id % grid.area;
                let mut border = false;
                for (other, _, _) in neighbors(grid, id) {
                    if !self.present[other] {
                        border = true;
                    } else if fronts.region[other] == 0 {
                        fronts.region[other] = fronts.count;
                        queue.push_back(other);
                    }
                }
                if self.through[xy] {
                    for l in 0..grid.layers.len() {
                        let other = xy + l * grid.area;
                        if fronts.region[other] == 0 {
                            fronts.region[other] = fronts.count;
                            queue.push_back(other);
                        }
                    }
                }
                let owner = grid.cells[grid.holes + xy].owner;
                if (border || self.through[xy] || owner == 0 || owner == net)
                    && grid.free_for_wire(id, net)
                {
                    fronts.sites.push(id);
                }
            }
        }
        fronts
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
        rules: &Rules,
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
                rules,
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
    let Some(mut grid) = Grid::refill(board, rules) else {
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
            rules,
            if split_pour { 80. } else { 30. },
        ));
    }
    bridges
}
