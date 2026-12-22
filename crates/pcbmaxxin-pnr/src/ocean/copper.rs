//! Connectivity of explicit copper. Plane connectivity is verified separately by
//! KiCad after refill. Never use an intended zone outline as a conductive bridge.
mod components;
use components::Components;

use super::{OctiChain, Pin2Pin, seg_box_dist, seg_seg_dist};
use pcbmaxxin_core::{Board, Side, TrackSegment, Via};
use rstar::{AABB, RTree, RTreeObject};
use std::collections::{BTreeMap, HashMap};

type Point = (f64, f64);

/// Integer nanometres for stable terminal identity, including coincident SMDs
/// on opposite sides. A terminal is a query; it never joins layers itself.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub(super) struct Terminal {
    net: u32,
    nm: [i64; 2],
    layers: u32,
}

impl Terminal {
    pub(super) fn new(net: u32, p: Point, layers: u32) -> Self {
        Self {
            net,
            nm: [(p.0 * 1e6).round() as i64, (p.1 * 1e6).round() as i64],
            layers,
        }
    }
    fn xy(self) -> Point {
        (self.nm[0] as f64 / 1e6, self.nm[1] as f64 / 1e6)
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Body {
    net: u32,
    layers: u32,
    /// A track centerline or a via center. For pads, the center of the rounded rectangle.
    a: Point,
    b: Point,
    radius: f64,
    feature: Feature,
}

#[derive(Clone, Copy, PartialEq)]
enum Feature {
    Track,
    Via { ring: f64 },
    Pad(PadCore),
}

#[derive(Clone, Copy, PartialEq)]
enum PadClearance {
    /// Whatever the two nets require.
    Class,
    AtLeast(f64),
    /// A local SMD clearance replaces both nets' class clearances.
    Exactly(f64),
}

impl PadClearance {
    fn new(pad: &pcbmaxxin_core::Pad, class: f64, rules: Option<&super::negotiated::Rules>) -> Self {
        match rules.map(|r| r.pad_clearance(pad, class)) {
            None => Self::Class,
            Some(gap) if !pad.thru_hole && pad.clearance > 0. => Self::Exactly(gap),
            Some(gap) => Self::AtLeast(gap),
        }
    }
    fn resolve(self, classes: f64) -> f64 {
        match self {
            Self::Class => classes,
            Self::AtLeast(gap) => gap.max(classes),
            Self::Exactly(gap) => gap,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct PadCore {
    clearance: PadClearance,
    hx: f64,
    hy: f64,
    sin: f64,
    cos: f64,
}

impl Body {
    fn pad(self) -> Option<PadCore> {
        match self.feature {
            Feature::Pad(pad) => Some(pad),
            _ => None,
        }
    }
    fn local(self, p: Point) -> Point {
        let pad = self.pad().unwrap();
        let (x, y) = (p.0 - self.a.0, p.1 - self.a.1);
        (pad.cos * x - pad.sin * y, pad.sin * x + pad.cos * y)
    }
    fn distance(self, a: Point, b: Point) -> f64 {
        if let Some(p) = self.pad() {
            seg_box_dist(self.local(a), self.local(b), -p.hx, -p.hy, p.hx, p.hy)
        } else {
            seg_seg_dist(self.a, self.b, a, b)
        }
    }
    fn gap(self, other: Self) -> f64 {
        let d = if let Some(p) = other.pad() {
            if self.pad().is_some() {
                let corners =
                    [(-p.hx, -p.hy), (p.hx, -p.hy), (p.hx, p.hy), (-p.hx, p.hy)].map(|(x, y)| {
                        (
                            other.a.0 + p.cos * x + p.sin * y,
                            other.a.1 - p.sin * x + p.cos * y,
                        )
                    });
                (0..4)
                    .map(|i| self.distance(corners[i], corners[(i + 1) % 4]))
                    .fold(other.distance(self.a, self.a), f64::min)
            } else {
                other.distance(self.a, self.b)
            }
        } else {
            self.distance(other.a, other.b)
        };
        d - self.radius - other.radius
    }
    fn bounds(&self, margin: f64) -> AABB<[f64; 2]> {
        let (x, y) = self.pad().map_or((0., 0.), |p| {
            (
                p.hx * p.cos.abs() + p.hy * p.sin.abs(),
                p.hx * p.sin.abs() + p.hy * p.cos.abs(),
            )
        });
        let r = self.radius + margin;
        AABB::from_corners(
            [
                self.a.0.min(self.b.0) - x - r,
                self.a.1.min(self.b.1) - y - r,
            ],
            [
                self.a.0.max(self.b.0) + x + r,
                self.a.1.max(self.b.1) + y + r,
            ],
        )
    }
}

#[derive(PartialEq)]
struct Entry(usize, Body);
impl RTreeObject for Entry {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        // A pad can demand more clearance than the query's track spacing.
        let gap = self.1.pad().map_or(0., |p| p.clearance.resolve(0.));
        self.1.bounds(gap)
    }
}

pub(super) struct Obstacles(RTree<Entry>);

pub(super) type Copper = (Vec<TrackSegment>, Vec<Via>);

// One entry per emitted object, not per maze step. Only replacing an
// entire net lets us invalidate all its incident pairs without reference
// counts for multiple violations between the same two nets.
pub(super) struct SpacingIndex {
    tree: RTree<Entry>,
    routes: Vec<Copper>,
    pairs: std::collections::BTreeSet<(u32, u32)>,
    maximum: f64,
}

impl SpacingIndex {
    pub(super) fn new(circuit: &Circuit<'_>, count: usize, maximum: f64) -> Self {
        Self {
            tree: circuit.obstacle_index().0,
            routes: vec![Copper::default(); count],
            pairs: Default::default(),
            maximum,
        }
    }

    pub(super) fn routes(&self) -> &[Copper] {
        &self.routes
    }

    pub(super) fn conflicts(&self) -> std::collections::BTreeSet<u32> {
        self.pairs.iter().flat_map(|&(a, b)| [a, b]).collect()
    }

    pub(super) fn replace(
        &mut self,
        circuit: &Circuit<'_>,
        idx: usize,
        net: u32,
        route: Copper,
        gap: impl Fn(u32, u32, Option<&str>) -> f64,
    ) -> Copper {
        let old = std::mem::replace(&mut self.routes[idx], route);
        for body in circuit.bodies(&old) {
            assert!(
                self.tree.remove(&Entry(idx, body)).is_some(),
                "stale spacing index"
            );
        }
        self.pairs.retain(|&(a, b)| a != net && b != net);
        for body in circuit.bodies(&self.routes[idx]) {
            debug_assert_eq!(body.net, net);
            for &Entry(_, other) in self
                .tree
                .locate_in_envelope_intersecting(body.bounds(self.maximum))
            {
                if net == other.net || body.layers & other.layers == 0 {
                    continue;
                }
                let layer = match (body.feature, other.feature) {
                    (Feature::Track, Feature::Track) => circuit
                        .layers
                        .get(body.layers.trailing_zeros() as usize)
                        .map(String::as_str),
                    _ => None,
                };
                let required = gap(net, other.net, layer);
                if required > 0. && body.gap(other) < required - 1e-6 {
                    // The other net's pad is immutable. Replacing that net's
                    // route must neither flag nor erase this pad conflict.
                    let b = if other.pad().is_some() {
                        net
                    } else {
                        other.net
                    };
                    self.pairs.insert((net.min(b), net.max(b)));
                }
            }
            self.tree.insert(Entry(idx, body));
        }
        old
    }
}

#[test]
#[ignore = "set ORIN to the pinned Antmicro project directory"]
fn orin_spacing_rollback_matches_full_scan() {
    let input = std::path::PathBuf::from(std::env::var_os("ORIN").expect("ORIN"))
        .join("jetson-orin-baseboard.kicad_pcb");
    let board = Board::load(&input).unwrap();
    let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
    let circuit = Circuit::new(&board, &layers, &[], &Default::default(), &[], &[]);
    // Use the board's PoE minimum across several dense supply nets to
    // exercise simultaneous track, barrel and fixed-pad conflicts.
    let gap = |_: u32, _: u32, _: Option<&str>| 0.5;
    let ids =
        ["GND", "+3V3", "+5V"].map(|name| board.nets.iter().find(|n| n.name == name).unwrap().id);
    let mut index = SpacingIndex::new(&circuit, ids.len(), 0.5);
    let mut swaps = ids.map(|id| {
        (
            board
                .segments
                .iter()
                .filter(|s| s.net_id == id)
                .cloned()
                .collect(),
            board
                .vias
                .iter()
                .filter(|v| v.net_id == id)
                .cloned()
                .collect(),
        )
    });
    for i in [0, 1, 2, 1, 0, 1, 0, 2, 1, 0] {
        swaps[i] = index.replace(&circuit, i, ids[i], std::mem::take(&mut swaps[i]), gap);
        let expected = circuit.spacing_conflicts(
            index.routes.iter().flat_map(|r| &r.0),
            index.routes.iter().flat_map(|r| &r.1),
            0.5,
            gap,
        );
        assert_eq!(index.conflicts(), expected);
    }
    assert!(index.conflicts().is_empty());
}

impl Obstacles {
    /// Conservative geometric preflight, not a zone or custom-rule check.
    /// Keep adjacent pads and via exits fixed even on the edited net.
    pub(super) fn clear(&self, circuit: &Circuit<'_>, wire: &TrackSegment, gap: f64) -> bool {
        let body = circuit.segment(wire);
        body.layers != 0
            && self
                .0
                .locate_in_envelope_intersecting(body.bounds(gap))
                .all(|Entry(_, other)| {
                    body.layers & other.layers == 0 || body.gap(*other) + 1e-7 >= gap
                })
    }

    /// Largest half width along this centerline that keeps every foreign
    /// object at its required gap plus `margin`. Infinite when nothing
    /// foreign limits the wire's own width.
    pub(super) fn room(
        &self,
        circuit: &Circuit<'_>,
        wire: &TrackSegment,
        margin: f64,
    ) -> f64 {
        let wide = circuit.segment(wire);
        let center = Body { radius: 0., ..wide };
        self.0
            .locate_in_envelope_intersecting(
                wide.bounds(circuit.widest_gap().max(circuit.hole_clearance) + margin),
            )
            .filter(|Entry(_, other)| {
                other.net != wide.net && other.layers & wide.layers != 0
            })
            .map(|Entry(_, other)| {
                other.gap(center) - circuit.required_gap(*other, center) - margin
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// Routing goals are fixed before rescue, in raw pad coordinates. The same
/// goal order makes partitions comparable across speculative edits.
pub(super) struct Circuit<'a> {
    layers: &'a [String],
    goals: Vec<(usize, usize)>,
    pins: Vec<Terminal>,
    fixed: Vec<Body>,
    names: &'a HashMap<u32, String>,
    escapes: &'a [TrackSegment],
    dogbones: &'a [Via],
    /// Clearance of every net not listed in `gaps`.
    clearance: f64,
    gaps: HashMap<u32, f64>,
    /// Tracks of these two nets may run this close together.
    coupled: Option<([u32; 2], f64)>,
    hole_clearance: f64,
}

pub(super) struct State {
    roots: Vec<usize>,
    sites: BTreeMap<usize, Vec<Terminal>>,
    pub(super) failed: usize,
    conflicts: BTreeMap<(u32, u32), f64>,
}

/// Snapshot across a batch of edits. If even one old terminal group splits,
/// restore the tracks and the vias together. Temporary shorts are resolved
/// separately, before the next checkpoint.
pub(super) struct Checkpoint {
    state: State,
    chains: Vec<OctiChain>,
    vias: Vec<Via>,
}

impl Checkpoint {
    pub(super) fn finish(
        self,
        circuit: &Circuit<'_>,
        chains: &mut Vec<OctiChain>,
        vias: &mut Vec<Via>,
    ) -> bool {
        // Roll back affected nets, then recheck: restoring old geometry can
        // collide with an otherwise valid edit on a neighbouring net.
        let mut restored = std::collections::BTreeSet::new();
        loop {
            let next = circuit.snapshot(chains, vias);
            let mut reject = std::collections::BTreeSet::new();
            let mut roots = HashMap::new();
            for ((&before, &after), pin) in
                self.state.roots.iter().zip(&next.roots).zip(&circuit.pins)
            {
                if *roots.entry(before).or_insert(after) != after {
                    reject.insert(pin.net);
                }
            }
            for (&pair, &gap) in &next.conflicts {
                if self
                    .state
                    .conflicts
                    .get(&pair)
                    .is_none_or(|&prior| gap < prior - 0.000001)
                {
                    reject.extend([pair.0, pair.1]);
                }
            }
            if reject.is_empty() {
                return true;
            }
            reject.retain(|net| restored.insert(*net));
            if reject.is_empty() || restored.len() >= circuit.pins.len() {
                *chains = self.chains;
                *vias = self.vias;
                return false;
            }
            chains.retain(|ch| !reject.contains(&ch.net_id));
            vias.retain(|v| !reject.contains(&v.net_id));
            chains.extend(
                self.chains
                    .iter()
                    .filter(|ch| reject.contains(&ch.net_id))
                    .cloned(),
            );
            vias.extend(
                self.vias
                    .iter()
                    .filter(|v| reject.contains(&v.net_id))
                    .cloned(),
            );
        }
    }
}

impl State {
    // A cut may separate several retained stubs, including stubs with no
    // pads. Group contacts by their original component, then join the new
    // components with a minimum-distance tree inside the editable area.
    pub(super) fn reconnect(
        &self,
        before: &Self,
        movable: &std::collections::HashSet<u32>,
        inside: impl Fn(Point) -> bool,
        deadline: std::time::Instant,
    ) -> Option<Vec<Pin2Pin>> {
        let mut original = HashMap::new();
        for (&root, sites) in &before.sites {
            for &site in sites.iter().filter(|t| movable.contains(&t.net)) {
                original.insert(site, root);
            }
        }
        let mut groups = BTreeMap::<usize, BTreeMap<usize, Vec<Terminal>>>::new();
        for (&root, sites) in &self.sites {
            for &site in sites.iter().filter(|t| movable.contains(&t.net)) {
                let old = *original.get(&site)?;
                let points = groups.entry(old).or_default().entry(root).or_default();
                if inside(site.xy()) {
                    points.push(site);
                }
            }
        }
        let mut links = Vec::new();
        for group in groups.into_values().filter(|g| g.len() > 1) {
            links.extend(Self::tree(group.into_values().collect(), deadline)?);
        }
        Some(links)
    }

    // Only the target net's pad goals are registered in a regional circuit.
    // Any two disconnected pad components with contacts in the box can join,
    // even if the global spanning tree linked them through a third component.
    pub(super) fn target_gaps(&self) -> usize {
        self.roots
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            .saturating_sub(1)
    }

    pub(super) fn region_links(
        &self,
        inside: impl Fn(Point) -> bool,
        deadline: std::time::Instant,
    ) -> Option<Vec<Pin2Pin>> {
        let components = self
            .roots
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|root| {
                self.sites[root]
                    .iter()
                    .copied()
                    .filter(|t| inside(t.xy()))
                    .collect::<Vec<_>>()
            })
            .filter(|sites| !sites.is_empty())
            .collect();
        Self::tree(components, deadline)
    }

    fn tree(components: Vec<Vec<Terminal>>, deadline: std::time::Instant) -> Option<Vec<Pin2Pin>> {
        if components.len() > 64 || components.iter().any(Vec::is_empty) {
            return None;
        }
        let mut links = Vec::new();
        let mut used = vec![false; components.len()];
        let mut best = vec![None::<Pin2Pin>; components.len()];
        let mut src = 0;
        for _ in 1..components.len() {
            used[src] = true;
            for (i, points) in components.iter().enumerate().filter(|(i, _)| !used[*i]) {
                for &a in &components[src] {
                    if std::time::Instant::now() >= deadline {
                        return None;
                    }
                    for &b in points {
                        let (p, q) = (a.xy(), b.xy());
                        let distance = (p.0 - q.0).hypot(p.1 - q.1);
                        if best[i].as_ref().is_none_or(|edge| distance < edge.hpwl) {
                            best[i] = Some(Pin2Pin {
                                net_id: a.net,
                                net_name: String::new(),
                                src_xy: p,
                                dst_xy: q,
                                src_layers: a.layers,
                                dst_layers: b.layers,
                                hpwl: distance,
                            });
                        }
                    }
                }
            }
            src = (0..best.len()).filter(|&i| !used[i]).min_by(|&i, &j| {
                best[i]
                    .as_ref()
                    .unwrap()
                    .hpwl
                    .total_cmp(&best[j].as_ref().unwrap().hpwl)
            })?;
            links.push(best[src].take()?);
        }
        Some(links)
    }

    // A disconnected retained stub can escape a pad-to-pad connectivity
    // check. Every retained site in an old component must still share a root.
    pub(super) fn preserves_retained(&self, before: &Self, retained: &Self) -> bool {
        let roots = |state: &Self| {
            state
                .sites
                .iter()
                .flat_map(|(&root, sites)| sites.iter().map(move |&site| (site, root)))
                .collect::<HashMap<_, _>>()
        };
        let old = roots(before);
        let new = roots(self);
        let mut mapping = HashMap::new();
        retained.sites.values().flatten().all(|site| {
            let (Some(&a), Some(&b)) = (old.get(site), new.get(site)) else {
                return false;
            };
            *mapping.entry(a).or_insert(b) == b
        })
    }

    pub(super) fn conflicting_nets(&self) -> std::collections::BTreeSet<u32> {
        self.conflicts.keys().flat_map(|&(a, b)| [a, b]).collect()
    }

    pub(super) fn no_new_conflicts(&self, old: &Self) -> bool {
        self.conflicts.iter().all(|(pair, gap)| {
            old.conflicts
                .get(pair)
                .is_some_and(|prior| *gap >= *prior - 0.000001)
        })
    }

    /// A net-count comparison alone misses exchanging one open for another.
    pub(super) fn preserves(&self, old: &Self) -> bool {
        let mut map = HashMap::new();
        self.roots.len() == old.roots.len()
            && old
                .roots
                .iter()
                .zip(&self.roots)
                .all(|(&before, &after)| *map.entry(before).or_insert(after) == after)
    }
}

impl<'a> Circuit<'a> {
    pub(super) fn new(
        board: &'a Board,
        layers: &'a [String],
        conns: &[Pin2Pin],
        ports: &HashMap<Terminal, Terminal>,
        escapes: &'a [TrackSegment],
        dogbones: &'a [Via],
    ) -> Self {
        Self::build(board, layers, conns, ports, escapes, dogbones, None)
    }

    pub(super) fn for_preview(
        board: &'a Board,
        layers: &'a [String],
        conns: &[Pin2Pin],
        rules: &super::negotiated::Rules,
    ) -> Self {
        Self::build(board, layers, conns, &HashMap::new(), &[], &[], Some(rules))
    }

    fn build(
        board: &'a Board,
        layers: &'a [String],
        conns: &[Pin2Pin],
        ports: &HashMap<Terminal, Terminal>,
        escapes: &'a [TrackSegment],
        dogbones: &'a [Via],
        rules: Option<&super::negotiated::Rules>,
    ) -> Self {
        let mut pins = Vec::new();
        let mut index = HashMap::new();
        let mut pin = |t: Terminal| {
            let t = ports.get(&t).copied().unwrap_or(t);
            *index.entry(t).or_insert_with(|| {
                pins.push(t);
                pins.len() - 1
            })
        };
        let goals = conns
            .iter()
            .map(|c| {
                (
                    pin(Terminal::new(c.net_id, c.src_xy, c.src_layers)),
                    pin(Terminal::new(c.net_id, c.dst_xy, c.dst_layers)),
                )
            })
            .collect();
        let (clearance, gaps) = rules.map(|r| r.net_gaps()).unwrap_or_default();
        let mut this = Self {
            layers,
            goals,
            pins,
            fixed: vec![],
            names: &board.net_name_by_id,
            escapes,
            dogbones,
            clearance,
            gaps,
            coupled: None,
            hole_clearance: rules.map_or(0., |r| r.hole_clearance),
        };
        for fp in &board.footprints {
            for pad in &fp.pads {
                let mask = this.mask(match pad.copper_side.unwrap_or(fp.side) {
                    Side::Front => "F.Cu",
                    Side::Back => "B.Cu",
                });
                let a = fp.pad_world_pos(pad);
                let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
                let r = pad.corner_radius;
                this.fixed.push(Body {
                    net: pad.net_id,
                    layers: if pad.thru_hole { this.all() } else { mask },
                    a,
                    b: a,
                    radius: r,
                    feature: Feature::Pad(PadCore {
                        clearance: PadClearance::new(pad, this.gap(pad.net_id), rules),
                        hx: pad.size_x * 0.5 - r,
                        hy: pad.size_y * 0.5 - r,
                        sin,
                        cos,
                    }),
                });
            }
        }
        this
    }
    /// Which polygons of one reference net reach a pad through explicit
    /// copper or another polygon? Center contacts deliberately exclude
    /// ambiguous edge-only thermals. Call only on refilled through-via boards.
    pub(super) fn anchored(
        &self,
        board: &Board,
        net: u32,
        pours: &[pcbmaxxin_core::board::Pour],
    ) -> (Vec<bool>, Vec<Vec<usize>>) {
        let mut groups = Components::new();
        let mut tree = RTree::<Entry>::new();
        let mut contacts = Vec::new();
        let mut pads = Vec::new();
        let mut via_links = Vec::new();
        let islands: Vec<_> = pours.iter().map(|_| groups.add()).collect();
        let mut add = |body: Body| {
            let id = groups.add();
            for &Entry(j, other) in tree.locate_in_envelope_intersecting(body.bounds(0.0000005)) {
                if body.layers & other.layers != 0 && body.gap(other) <= 0.0000005 {
                    groups.join(id, j);
                }
            }
            tree.insert(Entry(id, body));
            contacts.push((id, body));
            id
        };
        for &body in self
            .fixed
            .iter()
            .filter(|b| b.net == net && b.pad().is_some())
        {
            pads.push(add(body));
        }
        for s in board.segments.iter().filter(|s| s.net_id == net) {
            add(self.segment(s));
        }
        for v in board.vias.iter().filter(|v| v.net_id == net) {
            via_links.push((add(self.via(v)), Vec::new()));
        }
        for (i, pour) in pours.iter().enumerate() {
            let mask = self.mask(&pour.layer);
            for &(id, b) in &contacts {
                if mask & b.layers == 0 {
                    continue;
                }
                if pour.contains_disk(b.a.0, b.a.1, 0.)
                    || (b.a != b.b && pour.contains_disk(b.b.0, b.b.1, 0.))
                {
                    groups.join(islands[i], id);
                    if let Ok(v) = via_links.binary_search_by_key(&id, |x| x.0) {
                        via_links[v].1.push(i);
                    }
                }
            }
        }
        let roots: std::collections::HashSet<_> =
            pads.into_iter().map(|id| groups.root(id)).collect();
        let anchored = islands
            .iter()
            .map(|&id| roots.contains(&groups.root(id)))
            .collect();
        (
            anchored,
            via_links.into_iter().map(|(_, links)| links).collect(),
        )
    }

    pub(super) fn set_clearance(&mut self, clearance: f64) {
        self.clearance = clearance;
        self.gaps.clear();
    }
    /// Let the two legs of a declared pair run closer than other nets may.
    pub(super) fn couple(&mut self, nets: [u32; 2], gap: f64) {
        self.coupled = Some((nets, gap));
    }
    fn gap(&self, net: u32) -> f64 {
        self.gaps.get(&net).copied().unwrap_or(self.clearance)
    }
    fn widest_gap(&self) -> f64 {
        self.gaps.values().copied().fold(self.clearance, f64::max)
    }
    pub(super) fn checkpoint(&self, chains: &[OctiChain], vias: &[Via]) -> Checkpoint {
        Checkpoint {
            state: self.snapshot(chains, vias),
            chains: chains.to_vec(),
            vias: vias.to_vec(),
        }
    }
    fn mask(&self, layer: &str) -> u32 {
        self.layers
            .iter()
            .position(|l| l == layer)
            .map_or(0, |i| 1 << i)
    }
    fn all(&self) -> u32 {
        (1 << self.layers.len()) - 1
    }
    fn segment(&self, s: &TrackSegment) -> Body {
        Body {
            net: s.net_id,
            layers: self.mask(&s.layer),
            a: (s.x0, s.y0),
            b: (s.x1, s.y1),
            radius: s.width * 0.5,
            feature: Feature::Track,
        }
    }
    fn via(&self, v: &Via) -> Body {
        Body {
            net: v.net_id,
            layers: self.all(),
            a: (v.x, v.y),
            b: (v.x, v.y),
            radius: v.size * 0.5,
            feature: Feature::Via {
                ring: (v.size - v.drill) * 0.5,
            },
        }
    }
    pub(super) fn lock(&mut self, tracks: &[TrackSegment], vias: &[Via]) {
        for s in tracks {
            self.fixed.push(self.segment(s));
        }
        for v in vias {
            self.fixed.push(self.via(v));
        }
    }
    /// Reserve the bounding box of a custom pad's polygon, in pad coordinates.
    pub(super) fn lock_pad_extent(
        &mut self,
        fp: &pcbmaxxin_core::Footprint,
        pad: &pcbmaxxin_core::Pad,
        rect: pcbmaxxin_core::Rect,
        rules: &super::negotiated::Rules,
    ) {
        let (x, y) = fp.pad_world_pos(pad);
        let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
        let (u, v) = rect.center();
        let a = (x + cos * u + sin * v, y - sin * u + cos * v);
        let side = match pad.copper_side.unwrap_or(fp.side) {
            Side::Front => "F.Cu",
            Side::Back => "B.Cu",
        };
        let clearance = PadClearance::new(pad, self.gap(pad.net_id), Some(rules));
        self.fixed.push(Body {
            net: pad.net_id,
            layers: if pad.thru_hole { self.all() } else { self.mask(side) },
            a,
            b: a,
            radius: 0.,
            feature: Feature::Pad(PadCore {
                clearance,
                hx: rect.width() / 2.,
                hy: rect.height() / 2.,
                sin,
                cos,
            }),
        });
    }
    /// Reuse fixed pads, retained tracks and via lands across local trials.
    /// Original route edges are tested separately since two can be replaced.
    pub(super) fn obstacle_index(&self) -> Obstacles {
        Obstacles(RTree::bulk_load(
            self.fixed
                .iter()
                .copied()
                .enumerate()
                .map(|(i, body)| Entry(i, body))
                .collect(),
        ))
    }

    pub(super) fn snapshot(&self, chains: &[OctiChain], vias: &[Via]) -> State {
        let mut tracks: Vec<_> = chains
            .iter()
            .flat_map(OctiChain::to_track_segments)
            .collect();
        let mut vias = vias.to_vec();
        self.attach_escapes(&mut tracks, &mut vias);
        self.measure(&tracks, &vias)
    }
    pub(super) fn attach_escapes(&self, tracks: &mut Vec<TrackSegment>, vias: &mut Vec<Via>) {
        let endpoints: Vec<_> = tracks
            .iter()
            .flat_map(|s| [(s.net_id, s.x0, s.y0), (s.net_id, s.x1, s.y1)])
            .collect();
        let reached = |net, x: f64, y: f64| {
            endpoints
                .iter()
                .any(|&(n, a, b)| n == net && (x - a).hypot(y - b) < 0.08)
        };
        tracks.extend(
            self.escapes
                .iter()
                .filter(|s| reached(s.net_id, s.x1, s.y1))
                .cloned(),
        );
        vias.extend(
            self.dogbones
                .iter()
                .filter(|v| reached(v.net_id, v.x, v.y))
                .cloned(),
        );
    }
    /// Do not infer a via contact from coincident endpoints. An interior
    /// T-junction counts, as does overlap with the actual pad edge.
    pub(super) fn via_layers(&self, via: &Via, tracks: &[TrackSegment]) -> u32 {
        let disk = self.via(via);
        self.fixed
            .iter()
            .copied()
            .chain(
                tracks
                    .iter()
                    .filter(|s| s.net_id == via.net_id)
                    .map(|s| self.segment(s)),
            )
            .filter(|b| b.net == disk.net && disk.gap(*b) <= 0.0000005)
            .fold(0, |mask, b| mask | b.layers)
    }

    pub(super) fn clashes(&self, s: &TrackSegment, vias: &[Via]) -> bool {
        let track = self.segment(s);
        self.fixed
            .iter()
            .copied()
            .chain(vias.iter().map(|v| self.via(v)))
            .any(|b| {
                b.net != track.net
                    && b.layers & track.layers != 0
                    && b.gap(track) < self.required_gap(b, track) - 0.000001
            })
    }

    // A stitching hole may tap an existing wire, but it may not drill an
    // existing via or a pad, even if they are on the same net.
    pub(super) fn blocks_stitch(&self, via: &Via) -> bool {
        let disk = self.via(via);
        self.fixed.iter().any(|b| {
            (b.net != disk.net || b.pad().is_some() || b.layers == self.all())
                && b.gap(disk) < self.widest_gap() - 1e-6
        })
    }

    pub(super) fn clean_vias(&self, tracks: &[TrackSegment], vias: &mut Vec<Via>) {
        let old = self.measure(tracks, vias);
        let mut kept = Vec::<Via>::new();
        for v in vias.iter() {
            let disk = self.via(v);
            let redundant = self.fixed.iter().any(|b| {
                b.net == disk.net
                    && b.layers == self.all()
                    && b.distance(disk.a, disk.a) <= b.radius
            }) || kept.iter().any(|other| {
                other.net_id == v.net_id && (other.x - v.x).hypot(other.y - v.y) < 0.08
            });
            if !redundant && self.via_layers(v, tracks).count_ones() >= 2 {
                kept.push(v.clone());
            }
        }
        if kept.len() != vias.len() && self.measure(tracks, &kept).preserves(&old) {
            *vias = kept;
        }
    }

    pub(super) fn explicit_connections(&self, tracks: &[TrackSegment], vias: &[Via]) -> Vec<bool> {
        let state = self.measure(tracks, vias);
        self.goals
            .iter()
            .map(|&(a, b)| state.roots[a] == state.roots[b])
            .collect()
    }

    // A pad override affects the copper edge, not the distance to the hole.
    // Express both requirements as gaps measured from the actual via land.
    fn required_gap(&self, a: Body, b: Body) -> f64 {
        use Feature::*;
        let classes = self.gap(a.net).max(self.gap(b.net));
        // Copper must also clear the hole inside a foreign via's land.
        let hole = [a, b]
            .into_iter()
            .map(|body| match body.feature {
                Via { ring } => self.hole_clearance - ring,
                Track | Pad(_) => 0.,
            })
            .fold(0., f64::max);
        let copper = match (a.feature, b.feature) {
            (Pad(p), _) | (_, Pad(p)) => p.clearance.resolve(classes),
            (Track, Track) => match self.coupled {
                Some((nets, gap)) if nets == [a.net, b.net] || nets == [b.net, a.net] => gap.min(classes),
                _ => classes,
            },
            _ => classes,
        };
        copper.max(hole)
    }

    fn bodies<'b>(&'b self, route: &'b Copper) -> impl Iterator<Item = Body> + 'b {
        route
            .0
            .iter()
            .map(|s| self.segment(s))
            .chain(route.1.iter().map(|v| self.via(v)))
    }

    #[cfg(test)]
    pub(super) fn spacing_conflicts<'b>(
        &self,
        tracks: impl Iterator<Item = &'b TrackSegment>,
        vias: impl Iterator<Item = &'b Via>,
        maximum: f64,
        gap: impl Fn(u32, u32, Option<&str>) -> f64,
    ) -> std::collections::BTreeSet<u32> {
        let mut tree = self.obstacle_index().0;
        let mut result = std::collections::BTreeSet::new();
        for body in tracks
            .map(|s| self.segment(s))
            .chain(vias.map(|v| self.via(v)))
        {
            for &Entry(_, other) in tree.locate_in_envelope_intersecting(body.bounds(maximum)) {
                if body.net == other.net || body.layers & other.layers == 0 {
                    continue;
                }
                let layer = match (body.feature, other.feature) {
                    (Feature::Track, Feature::Track) => self
                        .layers
                        .get(body.layers.trailing_zeros() as usize)
                        .map(String::as_str),
                    _ => None,
                };
                let required = gap(body.net, other.net, layer);
                if required > 0. && body.gap(other) < required - 1e-6 {
                    result.insert(body.net);
                    if other.pad().is_none() {
                        result.insert(other.net);
                    }
                }
            }
            tree.insert(Entry(0, body));
        }
        result
    }

    pub(super) fn measure(&self, tracks: &[TrackSegment], vias: &[Via]) -> State {
        self.measure_filled(tracks, vias, &[])
    }

    fn measure_filled(
        &self,
        tracks: &[TrackSegment],
        vias: &[Via],
        fills: &[(String, pcbmaxxin_core::board::Pour)],
    ) -> State {
        let mut groups = Components::new();
        let mut tree = RTree::<Entry>::new();
        let mut sites = Vec::new();
        let mut conflicts = BTreeMap::new();
        let margin = self.widest_gap().max(self.hole_clearance) + 0.0000005;
        for body in self
            .fixed
            .iter()
            .copied()
            .chain(tracks.iter().map(|s| self.segment(s)))
            .chain(vias.iter().map(|v| self.via(v)))
        {
            let i = groups.add();
            for &Entry(j, other) in tree.locate_in_envelope_intersecting(body.bounds(margin)) {
                if body.layers & other.layers == 0 {
                    continue;
                }
                if body.net == other.net {
                    if body.net != 0 && body.gap(other) <= 0.0000005 {
                        groups.join(i, j);
                    }
                } else if i >= self.fixed.len() {
                    let gap = body.gap(other);
                    if gap < self.required_gap(body, other) - 0.000001 {
                        let key = (body.net.min(other.net), body.net.max(other.net));
                        let prior = conflicts.entry(key).or_insert(gap);
                        *prior = prior.min(gap);
                    }
                }
            }
            for p in [body.a, body.b] {
                sites.push((i, Terminal::new(body.net, p, body.layers)));
                if body.a == body.b {
                    break;
                }
            }
            tree.insert(Entry(i, body));
        }
        // Each filled polygon is one island, not the whole net or layer.
        // Sample actual landing points only. This is conservative for reliefs
        // that contact the edge but not the center of a pad.
        for (name, polygon) in fills {
            let layer = self.mask(&polygon.layer);
            let mut first = None;
            for &(id, site) in &sites {
                if layer & site.layers == 0 || self.names.get(&site.net) != Some(name) {
                    continue;
                }
                let (x, y) = site.xy();
                if polygon.contains_disk(x, y, 0.) {
                    if let Some(i) = first {
                        groups.join(i, id);
                    } else {
                        first = Some(id);
                    }
                }
            }
        }
        let roots: Vec<_> = self
            .pins
            .iter()
            .map(|&pin| {
                let p = pin.xy();
                tree.locate_in_envelope_intersecting(AABB::from_point([p.0, p.1]))
                    .find_map(|&Entry(i, b)| {
                        (b.net == pin.net
                            && b.layers & pin.layers != 0
                            && b.distance(p, p) <= b.radius + 0.0000005)
                            .then(|| groups.root(i))
                    })
                    .unwrap_or_else(|| groups.add())
            })
            .collect();
        let failed = self
            .goals
            .iter()
            .filter(|&&(a, b)| roots[a] != roots[b])
            .count();
        let mut by_root = BTreeMap::<_, Vec<_>>::new();
        for (i, p) in sites {
            by_root.entry(groups.root(i)).or_default().push(p);
        }
        for (&root, &pin) in roots.iter().zip(&self.pins) {
            by_root.entry(root).or_default().push(pin);
        }
        State {
            roots,
            failed,
            conflicts,
            sites: by_root,
        }
    }
    /// Find short same-layer bridges between distinct copper components of
    /// a net KiCad reported open. Include PTHs, vias, pads and trace ends.
    pub(super) fn plane_pairs(
        &self,
        board: &Board,
        fills: &[(String, pcbmaxxin_core::board::Pour)],
        opens: &BTreeMap<String, Vec<[crate::drc::Endpoint; 2]>>,
    ) -> Vec<Vec<Pin2Pin>> {
        let nets: std::collections::BTreeSet<_> = board
            .pours
            .keys()
            .copied()
            .filter(|n| opens.contains_key(&self.names[n]))
            .collect();
        if nets.is_empty() {
            return vec![];
        }
        let state = self.measure_filled(&board.segments, &board.vias, fills);
        // A thermal can touch the edge of a land without covering its
        // center. Such a component is not by itself evidence of an open.
        // Use KiCad's endpoint pairs to decide which groups need a bridge.
        let mut pairs = Vec::new();
        for net in nets {
            let groups: Vec<_> = state.sites.values().filter(|v| v[0].net == net).collect();
            let group = |item: &crate::drc::Endpoint| {
                let &crate::drc::Endpoint::Contact(x, y) = item else {
                    return None;
                };
                groups
                    .iter()
                    .enumerate()
                    .flat_map(|(i, sites)| {
                        sites.iter().map(move |t| {
                            let (u, v) = t.xy();
                            (i, (x - u).hypot(y - v))
                        })
                    })
                    .filter(|&(_, d)| d <= 0.002)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i)
            };
            let mut seen = std::collections::BTreeSet::new();
            let mut reports: Vec<_> = opens[&self.names[&net]]
                .iter()
                .map(|[src, dst]| (group(src), group(dst)))
                .collect();
            // Reserve specific pairs before the less precise zone fallback.
            reports.sort_by_key(|(a, b)| usize::from(a.is_none()) + usize::from(b.is_none()));
            for (a, b) in reports {
                // A zone has no reliable point. Keep the known endpoint
                // when available, and try nearby components on this net.
                let mut alternatives = Vec::new();
                for i in 0..groups.len() {
                    if a.is_some_and(|k| k != i) {
                        continue;
                    }
                    for j in 0..groups.len() {
                        if b.is_some_and(|k| k != j) || i == j || !seen.insert((i.min(j), i.max(j)))
                        {
                            continue;
                        }
                        alternatives.extend(self.closest_bridges(groups[i], groups[j]));
                    }
                }
                alternatives.sort_by(|a, b| a.hpwl.total_cmp(&b.hpwl));
                alternatives.truncate(12);
                if !alternatives.is_empty() {
                    pairs.push(alternatives);
                }
            }
        }
        pairs.sort_by(|a, b| a[0].hpwl.total_cmp(&b[0].hpwl));
        pairs
    }

    fn closest_bridges(&self, a: &[Terminal], b: &[Terminal]) -> impl Iterator<Item = Pin2Pin> {
        let mut closest = vec![None; self.layers.len()];
        for &s in a {
            for &t in b {
                let mut common = s.layers & t.layers;
                let (x, y) = s.xy();
                let (u, v) = t.xy();
                let d = (x - u).hypot(y - v);
                while common != 0 {
                    let idx = common.trailing_zeros() as usize;
                    common &= common - 1;
                    if closest[idx].as_ref().is_none_or(|p: &Pin2Pin| d < p.hpwl) {
                        closest[idx] = Some(Pin2Pin {
                            net_id: s.net,
                            net_name: String::new(),
                            src_xy: (x, y),
                            dst_xy: (u, v),
                            src_layers: 1 << idx,
                            dst_layers: 1 << idx,
                            hpwl: d,
                        });
                    }
                }
            }
        }
        closest.into_iter().flatten()
    }

    /// Route between copper components rather than retracing full pad pairs.
    /// Preserve the layer of the chosen point, even when both XYs coincide.
    pub(super) fn missing(&self, state: &State) -> Vec<Pin2Pin> {
        let mut tasks = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for &(s, d) in &self.goals {
            let (a, b) = (state.roots[s], state.roots[d]);
            if a == b || !seen.insert((a.min(b), a.max(b))) {
                continue;
            }
            let mut best = f64::INFINITY;
            let mut pair = (self.pins[s], self.pins[d]);
            for &u in &state.sites[&a] {
                for &v in &state.sites[&b] {
                    let dist = (u.xy().0 - v.xy().0).hypot(u.xy().1 - v.xy().1);
                    if dist < best {
                        best = dist;
                        pair = (u, v);
                    }
                }
            }
            let (u, v) = pair;
            tasks.push(Pin2Pin {
                net_id: u.net,
                net_name: self.names.get(&u.net).cloned().unwrap_or_default(),
                src_xy: u.xy(),
                dst_xy: v.xy(),
                src_layers: u.layers,
                dst_layers: v.layers,
                hpwl: best,
            });
        }
        tasks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opposite_layers_need_a_bridge_even_at_identical_xy() {
        // R58 and two open track ends extracted from the BL616CL router output.
        let board = Board::load(std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/bl616-vdd33.kicad_pcb"
        )))
        .unwrap();
        let net = board.footprints[0].pads[0].net_id;
        assert_ne!(net, 0);
        assert!(board.segments.iter().all(|s| s.net_id == net));
        let layers = ["F.Cu".into(), "B.Cu".into()];
        let goals = [(44.99, 23.2), (46.25, 41.25)].map(|xy| Pin2Pin {
            net_id: net,
            net_name: "VDD33_BL".into(),
            src_xy: xy,
            dst_xy: xy,
            src_layers: 1,
            dst_layers: 2,
            hpwl: 0.0,
        });
        let circuit = Circuit::new(&board, &layers, &goals, &HashMap::new(), &[], &[]);
        let open = circuit.measure(&board.segments, &[]);
        assert_eq!(open.failed, 2);
        assert_eq!(circuit.missing(&open).len(), 2);
        let via = |x, y| Via {
            x,
            y,
            net_id: net,
            size: 0.5,
            drill: 0.3,
        };
        let a = via(44.99, 23.2);
        let b = via(46.25, 41.25);
        let first = circuit.measure(&board.segments, std::slice::from_ref(&a));
        let second = circuit.measure(&board.segments, std::slice::from_ref(&b));
        assert_eq!(first.failed, 1);
        assert_eq!(second.failed, 1);
        assert!(!second.preserves(&first));
        let mut vias = vec![a, b];
        let closed = circuit.measure(&board.segments, &vias);
        assert_eq!(closed.failed, 0);
        assert!(closed.preserves(&first));
        assert!(!open.preserves(&closed));

        let mut tracks: Vec<_> = board
            .segments
            .iter()
            .map(|s| {
                OctiChain::from_polyline(
                    net,
                    s.layer.clone(),
                    s.width,
                    &[(s.x0, s.y0), (s.x1, s.y1)],
                    0.,
                )
                .unwrap()
            })
            .collect();
        let checkpoint = circuit.checkpoint(&tracks, &vias);
        vias.clear();
        checkpoint.finish(&circuit, &mut tracks, &mut vias);
        assert_eq!(circuit.snapshot(&tracks, &vias).failed, 0);
        assert_eq!(vias.len(), 2);

        // The real R58 repair connects to the middle of the diagonal B.Cu
        // segment rather than drilling the SMD pad.
        let mut repaired = board.segments.clone();
        repaired.push(TrackSegment {
            x0: 44.25,
            y0: 22.5,
            x1: 44.95,
            y1: 23.2,
            width: 0.15,
            layer: "F.Cu".into(),
            net_id: net,
        });
        vias[0] = via(44.25, 22.5);
        circuit.clean_vias(&repaired, &mut vias);
        assert_eq!(circuit.measure(&repaired, &vias).failed, 0);
        assert_eq!(vias.len(), 2);
    }

    #[test]
    fn spacing_index_matches_quadratic_oracle_with_pads_and_rollback() {
        let board = Board::load(std::path::Path::new("tests/fixtures/rectangle.kicad_pcb")).unwrap();
        let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        let circuit = Circuit::new(&board, &layers, &[], &Default::default(), &[], &[]);
        let gap = |_: u32, _: u32, _: Option<&str>| 0.5;
        let oracle = |routes: &[Copper]| {
            let mut active = Vec::new();
            for route in routes {
                active.extend(circuit.bodies(route));
            }
            let mut pairs = std::collections::BTreeSet::new();
            for (i, a) in active.iter().enumerate() {
                for other in circuit.fixed.iter().chain(&active[i + 1..]) {
                    if a.net == other.net || a.layers & other.layers == 0 {
                        continue;
                    }
                    let layer = match (a.feature, other.feature) {
                        (Feature::Track, Feature::Track) => circuit
                            .layers
                            .get(a.layers.trailing_zeros() as usize)
                            .map(String::as_str),
                        _ => None,
                    };
                    let required = gap(a.net, other.net, layer);
                    if required > 0. && a.gap(*other) < required - 1e-6 {
                        pairs.insert(a.net);
                        if other.pad().is_none() {
                            pairs.insert(other.net);
                        }
                    }
                }
            }
            pairs
        };
        let seg = |net_id, x0, y0, x1, y1| TrackSegment {
            x0,
            y0,
            x1,
            y1,
            width: 0.2,
            layer: "F.Cu".into(),
            net_id,
        };
        let pad_ref = circuit
            .fixed
            .iter()
            .find(|b| b.pad().is_some() && b.layers & 1 != 0)
            .unwrap();
        let pad_net = pad_ref.net;
        let other_a = pad_net + 100;
        let other_b = pad_net + 101;
        let ids = [pad_net, other_a, other_b];
        let mut index = SpacingIndex::new(&circuit, ids.len(), 0.5);
        // Three contacts between other_a and other_b (two track pairs + one via-via pair),
        // one track on other_a clipping pad_ref, and one track on pad_net conflicting with other_b.
        let mut swaps: [Copper; 3] = [
            (vec![seg(pad_net, 30., 21.6, 32., 21.6)], vec![]),
            (
                vec![
                    seg(other_a, pad_ref.a.0, pad_ref.a.1, pad_ref.a.0 + 2., pad_ref.a.1),
                    seg(other_a, 20., 20., 22., 20.),
                    seg(other_a, 20., 21., 22., 21.),
                ],
                vec![Via { x: 24., y: 20., size: 0.6, drill: 0.3, net_id: other_a }],
            ),
            (
                vec![
                    seg(other_b, 20., 20.3, 22., 20.3),
                    seg(other_b, 20., 21.3, 22., 21.3),
                    seg(other_b, 30., 21.3, 32., 21.3),
                ],
                vec![Via { x: 24.4, y: 20., size: 0.6, drill: 0.3, net_id: other_b }],
            ),
        ];
        // Insert pad_net (clean), other_a (clips pad_ref), other_b (conflicts with both).
        swaps[0] = index.replace(&circuit, 0, ids[0], std::mem::take(&mut swaps[0]), gap);
        assert_eq!(index.conflicts(), oracle(index.routes()));
        assert!(index.conflicts().is_empty());

        swaps[1] = index.replace(&circuit, 1, ids[1], std::mem::take(&mut swaps[1]), gap);
        assert_eq!(index.conflicts(), oracle(index.routes()));
        assert_eq!(index.conflicts(), [other_a].into_iter().collect());

        swaps[2] = index.replace(&circuit, 2, ids[2], std::mem::take(&mut swaps[2]), gap);
        assert_eq!(index.conflicts(), oracle(index.routes()));
        assert_eq!(index.conflicts(), [pad_net, other_a, other_b].into_iter().collect());

        // Non-empty -> non-empty replace on other_b: keep 1 of 3 contacts with other_a, clear pad_net.
        let partial_b: Copper = (vec![seg(other_b, 20., 20.3, 22., 20.3)], vec![]);
        let full_b = index.replace(&circuit, 2, ids[2], partial_b, gap);
        assert_eq!(index.conflicts(), oracle(index.routes()));
        assert_eq!(index.conflicts(), [other_a, other_b].into_iter().collect());

        // Restore full_b (non-empty -> non-empty), then clear pad_net (pad conflict must survive).
        index.replace(&circuit, 2, ids[2], full_b, gap);
        assert_eq!(index.conflicts(), oracle(index.routes()));
        assert_eq!(index.conflicts(), [pad_net, other_a, other_b].into_iter().collect());

        swaps[0] = index.replace(&circuit, 0, ids[0], std::mem::take(&mut swaps[0]), gap);
        assert_eq!(index.conflicts(), oracle(index.routes()));
        assert_eq!(index.conflicts(), [other_a, other_b].into_iter().collect());

        // Clear other_b: other_a's immutable-pad conflict must remain unmasked.
        swaps[2] = index.replace(&circuit, 2, ids[2], Copper::default(), gap);
        assert_eq!(index.conflicts(), oracle(index.routes()));
        assert_eq!(index.conflicts(), [other_a].into_iter().collect());

        // Explicitly clear every route and verify zero conflicts remain.
        for (i, &id) in ids.iter().enumerate() {
            index.replace(&circuit, i, id, Copper::default(), gap);
            assert_eq!(index.conflicts(), oracle(index.routes()));
        }
        assert!(index.conflicts().is_empty());
    }
}
