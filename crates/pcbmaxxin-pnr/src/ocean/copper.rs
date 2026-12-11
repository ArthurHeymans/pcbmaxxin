//! Connectivity of explicit copper. Plane connectivity is verified separately by
//! KiCad after refill. Never use an intended zone outline as a conductive bridge.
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

#[derive(Clone, Copy)]
struct Body {
    net: u32,
    layers: u32,
    /// A track centerline or a via center. For pads, the center of the rounded rectangle.
    a: Point,
    b: Point,
    radius: f64,
    pad: Option<PadCore>,
}

#[derive(Clone, Copy)]
struct PadCore {
    hx: f64,
    hy: f64,
    sin: f64,
    cos: f64,
}

impl Body {
    fn local(self, p: Point) -> Point {
        let pad = self.pad.unwrap();
        let (x, y) = (p.0 - self.a.0, p.1 - self.a.1);
        (pad.cos * x - pad.sin * y, pad.sin * x + pad.cos * y)
    }
    fn distance(self, a: Point, b: Point) -> f64 {
        if let Some(p) = self.pad {
            seg_box_dist(self.local(a), self.local(b), -p.hx, -p.hy, p.hx, p.hy)
        } else {
            seg_seg_dist(self.a, self.b, a, b)
        }
    }
    fn gap(self, other: Self) -> f64 {
        let d = if let Some(p) = other.pad {
            if self.pad.is_some() {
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
        let (x, y) = self.pad.map_or((0., 0.), |p| {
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

struct Entry(usize, Body);
impl RTreeObject for Entry {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        self.1.bounds(0.)
    }
}

#[derive(Default)]
struct Components(Vec<usize>);
impl Components {
    fn add(&mut self) -> usize {
        let i = self.0.len();
        self.0.push(i);
        i
    }
    fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a] = b;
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
}

pub(super) struct State {
    roots: Vec<usize>,
    sites: BTreeMap<usize, Vec<Terminal>>,
    pub(super) failed: usize,
}

impl State {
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
        let mut this = Self {
            layers,
            goals,
            pins,
            fixed: vec![],
            names: &board.net_name_by_id,
            escapes,
            dogbones,
        };
        for fp in &board.footprints {
            let mask = this.mask(if fp.side == Side::Front {
                "F.Cu"
            } else {
                "B.Cu"
            });
            for pad in &fp.pads {
                if pad.net_id == 0 {
                    continue;
                }
                let a = fp.pad_world_pos(pad);
                let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
                let r = pad.corner_radius;
                this.fixed.push(Body {
                    net: pad.net_id,
                    layers: if pad.thru_hole { this.all() } else { mask },
                    a,
                    b: a,
                    radius: r,
                    pad: Some(PadCore {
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
            pad: None,
        }
    }
    fn via(&self, v: &Via) -> Body {
        Body {
            net: v.net_id,
            layers: self.all(),
            a: (v.x, v.y),
            b: (v.x, v.y),
            radius: v.size * 0.5,
            pad: None,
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
    pub(super) fn measure(&self, tracks: &[TrackSegment], vias: &[Via]) -> State {
        let mut groups = Components::default();
        let mut tree = RTree::<Entry>::new();
        let mut sites = Vec::new();
        for body in self
            .fixed
            .iter()
            .copied()
            .chain(tracks.iter().map(|s| self.segment(s)))
            .chain(vias.iter().map(|v| self.via(v)))
        {
            let i = groups.add();
            for &Entry(j, other) in tree.locate_in_envelope_intersecting(body.bounds(0.0000005)) {
                if body.net == other.net
                    && body.layers & other.layers != 0
                    && body.gap(other) <= 0.0000005
                {
                    groups.join(i, j);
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
            sites: by_root,
        }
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
        let closed = circuit.measure(&board.segments, &[a, b]);
        assert_eq!(closed.failed, 0);
        assert!(closed.preserves(&first));
        assert!(!open.preserves(&closed));
    }
}
