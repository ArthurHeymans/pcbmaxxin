use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::time::Instant;

use pcbmaxxin_core::{Board, Knobs, Side, TrackSegment, Via};
use spade::{DelaunayTriangulation, HasPosition, Point2, Triangulation};

use crate::{PnrError, RouteSummary};

#[derive(Debug, Clone, Copy)]
struct TriVertex {
    pos: Point2<f64>,
    /// `Some(pad_idx)` for real pads, `None` for background Steiner points.
    pad_idx: Option<usize>,
    radius: f64,
    layer_mask: u32,
}

impl HasPosition for TriVertex {
    type Scalar = f64;
    fn position(&self) -> Point2<Self::Scalar> {
        self.pos
    }
}

#[derive(Debug, Clone)]
struct PadInfo {
    x: f64,
    y: f64,
    radius: f64,
    net_id: u32,
    layer_mask: u32,
    default_layer: usize,
}

#[derive(Debug, Clone)]
struct GateGeom {
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    ra: f64,
    rb: f64,
    /// Open usable length along `(a -> b)` after subtracting endpoint radii.
    open_len: f64,
}

#[derive(Debug, Clone)]
struct Connection {
    net_id: u32,
    src_node: usize,
    dst_node: usize,
    src_world: (f64, f64),
    dst_world: (f64, f64),
}

#[derive(Debug, Clone, Copy)]
struct FaceChord {
    conn_idx: usize,
    net_id: u32,
    u: usize,
    v: usize,
}

fn orient2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

/// True when two chords `(u1, v1)` and `(u2, v2)` strictly cross in the interior of a triangle.
fn chords_cross(u1: usize, v1: usize, u2: usize, v2: usize, node_xy: &[(f64, f64)]) -> bool {
    if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
        return false;
    }
    let a = node_xy[u1];
    let b = node_xy[v1];
    let c = node_xy[u2];
    let d = node_xy[v2];
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    (o1 * o2 < -1e-9) && (o3 * o4 < -1e-9)
}

struct AstarScratch {
    seen_epoch: Vec<u32>,
    g_score: Vec<u32>,
    parent: Vec<u32>,
    epoch: u32,
    heap: BinaryHeap<Reverse<(u32, usize)>>,
}

impl AstarScratch {
    fn new(n: usize) -> Self {
        Self {
            seen_epoch: vec![0; n],
            g_score: vec![u32::MAX; n],
            parent: vec![u32::MAX; n],
            epoch: 0,
            heap: BinaryHeap::with_capacity(4096),
        }
    }

    fn reset(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        self.heap.clear();
        self.epoch
    }
}

/// Pad-aligned Delaunay Triangulation dual/gate PathFinder router.
///
/// Every pad sits on an exact triangulation vertex (zero off-grid stubs).
/// Traces escape from pads into incident triangles and cross Delaunay edges ("gates")
/// with exact physical clearance capacity `cap = floor((gap - clearance) / (width + clearance))`.
/// Multiple tracks sharing a gate are automatically spread across distinct slots along the gate.
pub fn run_delaunay_routing(board: &mut Board, knobs: &Knobs) -> Result<RouteSummary, PnrError> {
    let t0 = Instant::now();

    let signal_layers: Vec<String> = board
        .copper_layers
        .iter()
        .filter(|l| l.kind != "power")
        .map(|l| l.name.clone())
        .collect();
    let layers = if signal_layers.is_empty() {
        vec!["F.Cu".to_owned(), "B.Cu".to_owned()]
    } else {
        signal_layers
    };
    let nlayers = layers.len();
    let all_layers_mask: u32 = if nlayers >= 32 {
        u32::MAX
    } else {
        (1u32 << nlayers) - 1
    };

    // 1. Collect all pads with exact world coords and effective obstacle radius.
    let mut pads: Vec<PadInfo> = Vec::new();
    for fp in &board.footprints {
        let fp_layer = match fp.side {
            Side::Front => 0,
            Side::Back => nlayers - 1,
        };
        for pad in &fp.pads {
            let (wx, wy) = fp.pad_world_pos(pad);
            let radius = 0.5 * pad.size_x.max(pad.size_y);
            let layer_mask = if pad.thru_hole {
                all_layers_mask
            } else {
                1u32 << (fp_layer & 31)
            };
            pads.push(PadInfo {
                x: wx,
                y: wy,
                radius,
                net_id: pad.net_id,
                layer_mask,
                default_layer: fp_layer,
            });
        }
    }

    // 2. Build Delaunay triangulation of all pads + sparse background Steiner points.
    let mut tri_verts: Vec<TriVertex> = pads
        .iter()
        .enumerate()
        .map(|(idx, p)| TriVertex {
            pos: Point2::new(p.x, p.y),
            pad_idx: Some(idx),
            radius: p.radius,
            layer_mask: p.layer_mask,
        })
        .collect();

    // Add a ~1.15 mm background Steiner grid in open space for denser planar escape & via sites.
    let steiner_step = 1.15f64;
    let margin = 0.6f64;
    let mut y = board.outline.y0 + margin;
    while y <= board.outline.y1 - margin {
        let mut x = board.outline.x0 + margin;
        while x <= board.outline.x1 - margin {
            let too_close = pads
                .iter()
                .any(|p| (p.x - x).hypot(p.y - y) < p.radius + 0.55);
            if !too_close {
                tri_verts.push(TriVertex {
                    pos: Point2::new(x, y),
                    pad_idx: None,
                    radius: 0.0,
                    layer_mask: 0,
                });
            }
            x += steiner_step;
        }
        y += steiner_step;
    }

    let dt = DelaunayTriangulation::<TriVertex>::bulk_load_stable(tri_verts)
        .map_err(|e| PnrError::Drc(format!("Delaunay triangulation failed: {e}")))?;

    // Map each inner face to a dense index `0..nfaces` and compute centroids + via clearance.
    let mut face_idx_by_handle: HashMap<usize, usize> = HashMap::new();
    let mut face_xy: Vec<(f64, f64)> = Vec::new();
    let mut face_via_ok: Vec<bool> = Vec::new();
    let via_req = 0.5 * knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.05;

    for face in dt.inner_faces() {
        let [v0, v1, v2] = face.vertices();
        let p0 = v0.data().pos;
        let p1 = v1.data().pos;
        let p2 = v2.data().pos;
        let cx = (p0.x + p1.x + p2.x) / 3.0;
        let cy = (p0.y + p1.y + p2.y) / 3.0;
        let inside = cx >= board.outline.x0 + 0.55
            && cx <= board.outline.x1 - 0.55
            && cy >= board.outline.y0 + 0.55
            && cy <= board.outline.y1 - 0.55;
        let in_via_keepout = board.keepouts.iter().any(|ko| {
            ko.no_vias
                && cx >= ko.rect.x0 - via_req
                && cx <= ko.rect.x1 + via_req
                && cy >= ko.rect.y0 - via_req
                && cy <= ko.rect.y1 + via_req
        });
        let via_ok = inside
            && !in_via_keepout
            && [v0.data(), v1.data(), v2.data()].iter().all(|v| {
                v.pad_idx.is_none() || (cx - v.pos.x).hypot(cy - v.pos.y) >= v.radius + via_req
            });
        let idx = face_xy.len();
        face_idx_by_handle.insert(face.fix().index(), idx);
        face_xy.push((cx, cy));
        face_via_ok.push(via_ok);
    }

    // Collect undirected Delaunay edges as routing "gates" between adjacent inner faces.
    let mut gates: Vec<GateGeom> = Vec::new();
    let mut gate_faces: Vec<(usize, usize)> = Vec::new();
    let mut gate_layer_cap: Vec<Vec<u16>> = Vec::new();
    let pitch_track = knobs.route.trace_width_mm + knobs.route.clearance_mm;

    for edge in dt.undirected_edges() {
        let [va, vb] = edge.vertices();
        let dir = edge.as_directed();
        let f1 = dir.face().as_inner().and_then(|f| face_idx_by_handle.get(&f.fix().index()).copied());
        let f2 = dir.rev().face().as_inner().and_then(|f| face_idx_by_handle.get(&f.fix().index()).copied());
        let (Some(f1), Some(f2)) = (f1, f2) else {
            continue;
        };
        let da = va.data();
        let db = vb.data();
        let dist = (da.pos.x - db.pos.x).hypot(da.pos.y - db.pos.y);

        let mx_gate = 0.5 * (da.pos.x + db.pos.x);
        let my_gate = 0.5 * (da.pos.y + db.pos.y);
        let mut caps = Vec::with_capacity(nlayers);
        for (l, lname) in layers.iter().enumerate() {
            let blocked_by_keepout = board.keepouts.iter().any(|ko| {
                ko.no_tracks
                    && (ko.layers.is_empty()
                        || ko.layers.iter().any(|kl| kl == lname || kl == "*.Cu"))
                    && mx_gate >= ko.rect.x0
                    && mx_gate <= ko.rect.x1
                    && my_gate >= ko.rect.y0
                    && my_gate <= ko.rect.y1
            });
            if blocked_by_keepout {
                caps.push(0);
                continue;
            }
            let lbit = 1u32 << (l & 31);
            let ra = if (da.layer_mask & lbit) != 0 { da.radius } else { 0.0 };
            let rb = if (db.layer_mask & lbit) != 0 { db.radius } else { 0.0 };
            let raw_gap = (dist - ra - rb).max(0.0);
            let open = (raw_gap - knobs.route.clearance_mm).max(0.0);
            let mut cap = (open / pitch_track).floor().clamp(0.0, 64.0) as u16;
            // Allow 1 necked-down escape track through tight BGA/QFP/connector gaps (>= 0.16 mm open).
            if cap == 0 && raw_gap >= 0.16 {
                cap = 1;
            }
            caps.push(cap);
        }

        gates.push(GateGeom {
            ax: da.pos.x,
            ay: da.pos.y,
            bx: db.pos.x,
            by: db.pos.y,
            ra: da.radius,
            rb: db.radius,
            open_len: (dist - da.radius - db.radius).max(0.0),
        });
        gate_faces.push((f1, f2));
        gate_layer_cap.push(caps);
    }

    // Map each pad to its incident inner faces so pads escape directly into surrounding triangles.
    let mut pad_faces: Vec<Vec<usize>> = vec![Vec::new(); pads.len()];
    for v in dt.vertices() {
        let Some(pidx) = v.data().pad_idx else {
            continue;
        };
        for out_edge in v.out_edges() {
            if let Some(f) = out_edge.face().as_inner()
                && let Some(&fidx) = face_idx_by_handle.get(&f.fix().index())
            {
                pad_faces[pidx].push(fidx);
            }
        }
    }

    // 3. Assemble 3D CSR routing graph:
    //    Per layer `l`:
    //      [0 .. npads)                 -> pad nodes
    //      [npads .. npads + nfaces)    -> triangle centroid nodes
    //      [npads + nfaces .. per_layer)-> gate nodes
    let npads = pads.len();
    let nfaces = face_xy.len();
    let ngates = gates.len();
    let per_layer = npads + nfaces + ngates;
    let total_nodes = per_layer * nlayers;

    let pad_node = |l: usize, p: usize| l * per_layer + p;
    let face_node = |l: usize, f: usize| l * per_layer + npads + f;
    let gate_node = |l: usize, g: usize| l * per_layer + npads + nfaces + g;

    let mut node_xy: Vec<(f64, f64)> = vec![(0.0, 0.0); total_nodes];
    let mut node_cap: Vec<u16> = vec![u16::MAX; total_nodes];
    let mut node_pad_net: Vec<u32> = vec![0; total_nodes];
    let mut adj: Vec<Vec<(usize, u32)>> = vec![Vec::new(); total_nodes];

    for l in 0..nlayers {
        let lbit = 1u32 << (l & 31);
        for (p, info) in pads.iter().enumerate() {
            let u = pad_node(l, p);
            node_xy[u] = (info.x, info.y);
            node_pad_net[u] = if info.net_id == 0 { u32::MAX } else { info.net_id };
            if (info.layer_mask & lbit) != 0 {
                for &f in &pad_faces[p] {
                    let v = face_node(l, f);
                    let d = ((info.x - face_xy[f].0).hypot(info.y - face_xy[f].1) * 100.0).round() as u32;
                    let w = d.max(1);
                    adj[u].push((v, w));
                    adj[v].push((u, w));
                }
            }
        }
        for (f, &(fx, fy)) in face_xy.iter().enumerate() {
            let u = face_node(l, f);
            node_xy[u] = (fx, fy);
            // Capacity 1 per triangle per layer guarantees strictly planar, crossing-free routing.
            node_cap[u] = 1;
        }
        for (g, (geom, caps)) in gates.iter().zip(gate_layer_cap.iter()).enumerate() {
            let u = gate_node(l, g);
            let mx = 0.5 * (geom.ax + geom.bx);
            let my = 0.5 * (geom.ay + geom.by);
            node_xy[u] = (mx, my);
            let cap = caps[l];
            node_cap[u] = cap;
            if cap == 0 {
                continue;
            }
            let (f1, f2) = gate_faces[g];
            let v1 = face_node(l, f1);
            let v2 = face_node(l, f2);
            let hv_weight = |x0: f64, y0: f64, x1: f64, y1: f64| -> u32 {
                let dx = (x1 - x0).abs();
                let dy = (y1 - y0).abs();
                let base = dx.hypot(dy) * 100.0;
                // Mild H/V layer preference (even layers prefer H, odd layers prefer V).
                let wrong_dir = if l % 2 == 0 { dy > dx } else { dx > dy };
                let mul = if wrong_dir { 1.25 } else { 1.0 };
                (base * mul).round().max(1.0) as u32
            };
            let d1 = hv_weight(mx, my, face_xy[f1].0, face_xy[f1].1);
            let d2 = hv_weight(mx, my, face_xy[f2].0, face_xy[f2].1);
            adj[u].push((v1, d1));
            adj[v1].push((u, d1));
            adj[u].push((v2, d2));
            adj[v2].push((u, d2));
        }
    }

    // Add via transitions between adjacent layers at cleared triangle centroids.
    // Keep via cost low enough that PathFinder prefers layer changes over planar crossings.
    let via_cost = (knobs.route.via_cost.min(2.5) * 100.0).round() as u32;
    for (f, &ok) in face_via_ok.iter().enumerate() {
        if !ok {
            continue;
        }
        for l in 0..(nlayers.saturating_sub(1)) {
            let u = face_node(l, f);
            let v = face_node(l + 1, f);
            adj[u].push((v, via_cost));
            adj[v].push((u, via_cost));
        }
    }

    // 4. Identify copper-pour power/ground plane nets (internal plane or >= 2 poured layers).
    //    These get short local fanout stubs + stitching vias instead of giant signal spiderwebs.
    let ignored: HashSet<&str> = knobs.route.ignore_nets.iter().map(String::as_str).collect();
    let mut plane_nets: HashSet<u32> = HashSet::new();
    for (&net_id, z_layers) in &board.zone_layers_by_net {
        let has_internal = z_layers.iter().any(|l| l.starts_with("In"));
        if has_internal || z_layers.len() >= 2 {
            plane_nets.insert(net_id);
        }
    }
    for net in &board.nets {
        if ignored.contains(net.name.as_str()) {
            plane_nets.insert(net.id);
        }
    }

    // Build Prim-MST 2-pin connections per non-plane signal net (BTreeMap for determinism).
    let mut net_pads: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (pidx, info) in pads.iter().enumerate() {
        if info.net_id == 0 || plane_nets.contains(&info.net_id) {
            continue;
        }
        net_pads.entry(info.net_id).or_default().push(pidx);
    }

    let mut connections: Vec<Connection> = Vec::new();
    for (net_id, p_list) in net_pads {
        if p_list.len() < 2 {
            continue;
        }
        let mut in_tree = vec![false; p_list.len()];
        in_tree[0] = true;
        for _ in 1..p_list.len() {
            let mut best = (f64::INFINITY, 0usize, 0usize);
            for i in 0..p_list.len() {
                if !in_tree[i] {
                    continue;
                }
                for j in 0..p_list.len() {
                    if in_tree[j] {
                        continue;
                    }
                    let pa = &pads[p_list[i]];
                    let pb = &pads[p_list[j]];
                    let d = (pa.x - pb.x).hypot(pa.y - pb.y);
                    if d < best.0 {
                        best = (d, i, j);
                    }
                }
            }
            in_tree[best.2] = true;
            let pa = &pads[p_list[best.1]];
            let pb = &pads[p_list[best.2]];
            connections.push(Connection {
                net_id,
                src_node: pad_node(pa.default_layer, p_list[best.1]),
                dst_node: pad_node(pb.default_layer, p_list[best.2]),
                src_world: (pa.x, pa.y),
                dst_world: (pb.x, pb.y),
            });
        }
    }

    connections.sort_by(|a, b| {
        let da = (a.src_world.0 - a.dst_world.0).hypot(a.src_world.1 - a.dst_world.1);
        let db = (b.src_world.0 - b.dst_world.0).hypot(b.src_world.1 - b.dst_world.1);
        da.total_cmp(&db)
    });

    // Precompute spatial via-conflict neighborhoods (faces whose centroids are within via spacing).
    let via_spacing = knobs.route.via_diameter_mm + knobs.route.clearance_mm + 0.12;
    let bucket_sz = via_spacing.max(0.5);
    let mut via_buckets: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (f, &ok) in face_via_ok.iter().enumerate() {
        if !ok {
            continue;
        }
        let bx = (face_xy[f].0 / bucket_sz).floor() as i32;
        let by = (face_xy[f].1 / bucket_sz).floor() as i32;
        via_buckets.entry((bx, by)).or_default().push(f);
    }
    let mut face_via_conflicts: Vec<Vec<usize>> = vec![Vec::new(); nfaces];
    for (f, &ok) in face_via_ok.iter().enumerate() {
        if !ok {
            continue;
        }
        let (fx, fy) = face_xy[f];
        let bx = (fx / bucket_sz).floor() as i32;
        let by = (fy / bucket_sz).floor() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(cands) = via_buckets.get(&(bx + dx, by + dy)) {
                    for &f2 in cands {
                        if (fx - face_xy[f2].0).hypot(fy - face_xy[f2].1) < via_spacing {
                            face_via_conflicts[f].push(f2);
                        }
                    }
                }
            }
        }
    }

    // 5. Planar crossing-aware negotiated-congestion PathFinder on the Delaunay gate graph.
    let mut occ = vec![0u16; total_nodes];
    let mut hist = vec![0u32; total_nodes];
    let mut face_via_occ = vec![0u16; nfaces];
    let mut face_via_net = vec![0u32; nfaces];
    let mut face_chords: Vec<Vec<FaceChord>> = vec![Vec::new(); nlayers * nfaces];
    let mut paths: Vec<Vec<usize>> = vec![Vec::new(); connections.len()];
    let mut scratch = AstarScratch::new(total_nodes);
    let max_iters = knobs.route.max_iterations.max(1);
    let mut iterations = 0usize;
    let mut remaining_overuse = 0usize;

    // 5a. Zone-aware power/ground plane fanout:
    //     Drop short local stubs + stitching vias from SMD pads on plane_nets to nearest
    //     cleared triangle centroid so they connect cleanly to internal power/GND planes.
    let mut plane_segments: Vec<TrackSegment> = Vec::new();
    let mut plane_vias: Vec<Via> = Vec::new();
    for info in &pads {
        if !plane_nets.contains(&info.net_id) {
            continue;
        }
        // Through-hole pads already connect to internal planes directly.
        if info.layer_mask == all_layers_mask && nlayers > 1 {
            continue;
        }
        let pad_layer_name = &layers[info.default_layer];
        // Only skip stitching if the net has NO internal plane and is poured on the pad's own layer.
        // When an internal plane exists (e.g. In1.Cu GND), always stitch SMD pads down so
        // F.Cu/B.Cu tracks cannot isolate pads into disconnected pour islands.
        let has_internal_plane = board
            .zone_layers_by_net
            .get(&info.net_id)
            .is_some_and(|zl| zl.iter().any(|l| l.starts_with("In")));
        if !has_internal_plane
            && board
                .zone_layers_by_net
                .get(&info.net_id)
                .is_some_and(|zl| zl.iter().any(|l| l == pad_layer_name))
        {
            continue;
        }
        // Find nearest cleared, unoccupied via face within 3.5 mm.
        let bx = (info.x / bucket_sz).floor() as i32;
        let by = (info.y / bucket_sz).floor() as i32;
        let mut best: Option<(f64, usize)> = None;
        for dy in -3..=3 {
            for dx in -3..=3 {
                if let Some(cands) = via_buckets.get(&(bx + dx, by + dy)) {
                    for &f in cands {
                        if face_via_occ[f] > 0 {
                            continue;
                        }
                        let d = (info.x - face_xy[f].0).hypot(info.y - face_xy[f].1);
                        if d <= 3.5 && best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, f));
                        }
                    }
                }
            }
        }
        if let Some((_, f)) = best {
            let (fx, fy) = face_xy[f];
            plane_segments.push(TrackSegment {
                x0: info.x,
                y0: info.y,
                x1: fx,
                y1: fy,
                width: knobs.route.trace_width_mm,
                layer: pad_layer_name.clone(),
                net_id: info.net_id,
            });
            plane_vias.push(Via {
                x: fx,
                y: fy,
                size: knobs.route.via_diameter_mm,
                drill: knobs.route.via_drill_mm,
                net_id: info.net_id,
            });
            for &fc in &face_via_conflicts[f] {
                face_via_occ[fc] = face_via_occ[fc].saturating_add(1);
                face_via_net[fc] = info.net_id;
            }
            occ[face_node(info.default_layer, f)] =
                occ[face_node(info.default_layer, f)].saturating_add(1);
        }
    }

    let path_has_crossing = |path: &[usize], net_id: u32, fc: &[Vec<FaceChord>]| -> bool {
        for w in path.windows(3) {
            let (u, f_node, v) = (w[0], w[1], w[2]);
            let l = f_node / per_layer;
            if u / per_layer != l || v / per_layer != l {
                continue;
            }
            let local = f_node % per_layer;
            if local < npads || local >= npads + nfaces {
                continue;
            }
            let f_idx = local - npads;
            if fc[l * nfaces + f_idx]
                .iter()
                .any(|c| c.net_id != net_id && chords_cross(u, v, c.u, c.v, &node_xy))
            {
                return true;
            }
        }
        false
    };

    for iter in 0..max_iters {
        iterations = iter + 1;
        let pres_fac = 140u32 + (iter as u32) * 220u32;

        for idx in 0..connections.len() {
            let conn = &connections[idx];
            let needs_route = paths[idx].is_empty()
                || paths[idx].iter().any(|&u| occ[u] > node_cap[u])
                || paths[idx].windows(2).any(|w| {
                    let l0 = w[0] / per_layer;
                    let l1 = w[1] / per_layer;
                    if l0 != l1 {
                        let f = (w[0] % per_layer).saturating_sub(npads);
                        f < nfaces && face_via_occ[f] > 1
                    } else {
                        false
                    }
                })
                || path_has_crossing(&paths[idx], conn.net_id, &face_chords);
            if !needs_route {
                continue;
            }

            // Rip up old path, vias, and triangle chords.
            for &u in &paths[idx] {
                occ[u] = occ[u].saturating_sub(1);
            }
            for w in paths[idx].windows(2) {
                if w[0] / per_layer != w[1] / per_layer {
                    let f = (w[0] % per_layer).saturating_sub(npads);
                    if f < nfaces {
                        for &fc in &face_via_conflicts[f] {
                            face_via_occ[fc] = face_via_occ[fc].saturating_sub(1);
                            if face_via_occ[fc] == 0 {
                                face_via_net[fc] = 0;
                            }
                        }
                    }
                }
            }
            for w in paths[idx].windows(3) {
                let f_node = w[1];
                let l = f_node / per_layer;
                if w[0] / per_layer == l && w[2] / per_layer == l {
                    let local = f_node % per_layer;
                    if local >= npads && local < npads + nfaces {
                        let f_idx = local - npads;
                        face_chords[l * nfaces + f_idx].retain(|c| c.conn_idx != idx);
                    }
                }
            }
            paths[idx].clear();

            if let Some(p) = astar_delaunay(
                &mut scratch,
                &adj,
                &node_xy,
                &node_cap,
                &node_pad_net,
                &occ,
                &hist,
                &face_via_occ,
                &face_via_net,
                &face_chords,
                per_layer,
                npads,
                nfaces,
                pres_fac,
                conn.net_id,
                conn.src_node,
                conn.dst_node,
            ) {
                for &u in &p {
                    occ[u] = occ[u].saturating_add(1);
                }
                for w in p.windows(2) {
                    if w[0] / per_layer != w[1] / per_layer {
                        let f = (w[0] % per_layer).saturating_sub(npads);
                        if f < nfaces {
                            for &fc in &face_via_conflicts[f] {
                                face_via_occ[fc] = face_via_occ[fc].saturating_add(1);
                                face_via_net[fc] = conn.net_id;
                            }
                        }
                    }
                }
                for w in p.windows(3) {
                    let f_node = w[1];
                    let l = f_node / per_layer;
                    if w[0] / per_layer == l && w[2] / per_layer == l {
                        let local = f_node % per_layer;
                        if local >= npads && local < npads + nfaces {
                            let f_idx = local - npads;
                            face_chords[l * nfaces + f_idx].push(FaceChord {
                                conn_idx: idx,
                                net_id: conn.net_id,
                                u: w[0],
                                v: w[2],
                            });
                        }
                    }
                }
                paths[idx] = p;
            }
        }

        let mut crossing_count = 0usize;
        for (lf, chords) in face_chords.iter().enumerate() {
            for i in 0..chords.len() {
                for j in (i + 1)..chords.len() {
                    if chords[i].net_id != chords[j].net_id
                        && chords_cross(chords[i].u, chords[i].v, chords[j].u, chords[j].v, &node_xy)
                    {
                        crossing_count += 1;
                        let l = lf / nfaces;
                        let f = lf % nfaces;
                        let fn_id = face_node(l, f);
                        hist[fn_id] = hist[fn_id].saturating_add(200);
                    }
                }
            }
        }

        remaining_overuse = occ
            .iter()
            .zip(node_cap.iter())
            .filter(|&(&o, &c)| o > c)
            .count()
            + face_via_occ.iter().filter(|&&o| o > 1).count()
            + crossing_count;
        let unrouted = paths.iter().filter(|p| p.is_empty()).count();
        if remaining_overuse == 0 && unrouted == 0 {
            break;
        }
        for (u, (&o, &c)) in occ.iter().zip(node_cap.iter()).enumerate() {
            if o > c {
                hist[u] = hist[u].saturating_add(150 * (o - c) as u32);
            }
        }
    }

    // 6. Strip non-via triangle centroid nodes so traces take direct Gate-to-Gate chords
    //    across convex triangles instead of colliding at shared centroid points.
    let chord_paths: Vec<Vec<usize>> = paths
        .iter()
        .map(|path| {
            if path.len() <= 2 {
                return path.clone();
            }
            let mut out = Vec::with_capacity(path.len());
            for (i, &u) in path.iter().enumerate() {
                let local = u % per_layer;
                let is_face = local >= npads && local < npads + nfaces;
                if is_face && i > 0 && i + 1 < path.len() {
                    let l_prev = path[i - 1] / per_layer;
                    let l_cur = u / per_layer;
                    let l_next = path[i + 1] / per_layer;
                    if l_prev == l_cur && l_cur == l_next {
                        continue;
                    }
                }
                out.push(u);
            }
            out
        })
        .collect();

    // 7. Planar slot ordering + 8-pass adjacent-swap gate sifting to untangle braid crossings.
    let mut gate_users: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (p_idx, path) in chord_paths.iter().enumerate() {
        for (step_idx, &u) in path.iter().enumerate() {
            let local = u % per_layer;
            if local >= npads + nfaces {
                gate_users.entry(u).or_default().push((p_idx, step_idx));
            }
        }
    }

    let slot_xy_for = |u: usize, slot: usize, k: usize| -> (f64, f64) {
        let g = (u % per_layer) - (npads + nfaces);
        let geom = &gates[g];
        if k <= 1 || geom.open_len <= 1e-3 {
            return node_xy[u];
        }
        let total_d = (geom.bx - geom.ax).hypot(geom.by - geom.ay).max(1e-6);
        let ux = (geom.bx - geom.ax) / total_d;
        let uy = (geom.by - geom.ay) / total_d;
        let start_d = geom.ra + 0.5 * knobs.route.clearance_mm;
        let span_d = (total_d - geom.ra - geom.rb - knobs.route.clearance_mm).max(0.0);
        let frac = (slot as f64 + 1.0) / (k as f64 + 1.0);
        let d = start_d + frac * span_d;
        (geom.ax + ux * d, geom.ay + uy * d)
    };

    let mut gate_orders: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut slot_pos: HashMap<(usize, usize), (f64, f64)> = HashMap::new();

    // Initial 2-pass projection sort.
    for _pass in 0..2 {
        let prev_slots = slot_pos.clone();
        for (&u, users) in &gate_users {
            let g = (u % per_layer) - (npads + nfaces);
            let geom = &gates[g];
            let k = users.len();
            if k <= 1 || geom.open_len <= 1e-3 {
                continue;
            }
            let total_d = (geom.bx - geom.ax).hypot(geom.by - geom.ay).max(1e-6);
            let ux = (geom.bx - geom.ax) / total_d;
            let uy = (geom.by - geom.ay) / total_d;

            let mut ordered: Vec<(f64, usize, usize)> = users
                .iter()
                .map(|&(p_idx, step_idx)| {
                    let path = &chord_paths[p_idx];
                    let p_prev = if step_idx > 0 {
                        prev_slots
                            .get(&(p_idx, step_idx - 1))
                            .copied()
                            .unwrap_or(node_xy[path[step_idx - 1]])
                    } else {
                        node_xy[u]
                    };
                    let p_next = if step_idx + 1 < path.len() {
                        prev_slots
                            .get(&(p_idx, step_idx + 1))
                            .copied()
                            .unwrap_or(node_xy[path[step_idx + 1]])
                    } else {
                        node_xy[u]
                    };
                    let mx = 0.5 * (p_prev.0 + p_next.0);
                    let my = 0.5 * (p_prev.1 + p_next.1);
                    let proj = (mx - geom.ax) * ux + (my - geom.ay) * uy;
                    (proj, p_idx, step_idx)
                })
                .collect();
            ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let order_vec: Vec<(usize, usize)> =
                ordered.iter().map(|&(_, p, s)| (p, s)).collect();
            for (slot, &(p_idx, step_idx)) in order_vec.iter().enumerate() {
                slot_pos.insert((p_idx, step_idx), slot_xy_for(u, slot, k));
            }
            gate_orders.insert(u, order_vec);
        }
    }

    // 8-pass adjacent-swap gate sifting: untangles braid crossings directly on slotted chords.
    let segs_cross = |a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)| -> bool {
        let o1 = orient2d(a, b, c);
        let o2 = orient2d(a, b, d);
        let o3 = orient2d(c, d, a);
        let o4 = orient2d(c, d, b);
        (o1 * o2 < -1e-9) && (o3 * o4 < -1e-9)
    };
    let get_pt = |sp: &HashMap<(usize, usize), (f64, f64)>, p_idx: usize, step_idx: usize| -> (f64, f64) {
        sp.get(&(p_idx, step_idx))
            .copied()
            .unwrap_or(node_xy[chord_paths[p_idx][step_idx]])
    };

    let multi_gates: Vec<usize> = gate_orders.keys().copied().collect();
    for _pass in 0..8 {
        let mut swapped_any = false;
        for &u in &multi_gates {
            let k = gate_orders[&u].len();
            if k < 2 {
                continue;
            }
            for s in 0..(k - 1) {
                let (pa, sa) = gate_orders[&u][s];
                let (pb, sb) = gate_orders[&u][s + 1];
                let pos_s = slot_xy_for(u, s, k);
                let pos_s1 = slot_xy_for(u, s + 1, k);

                let a_prev = (sa > 0).then(|| get_pt(&slot_pos, pa, sa - 1));
                let a_next = (sa + 1 < chord_paths[pa].len()).then(|| get_pt(&slot_pos, pa, sa + 1));
                let b_prev = (sb > 0).then(|| get_pt(&slot_pos, pb, sb - 1));
                let b_next = (sb + 1 < chord_paths[pb].len()).then(|| get_pt(&slot_pos, pb, sb + 1));

                let pair_cost = |pos_a: (f64, f64), pos_b: (f64, f64)| -> (usize, f64) {
                    let mut xings = 0usize;
                    let mut len = 0.0f64;
                    let a_segs: Vec<((f64, f64), (f64, f64))> =
                        [a_prev.map(|p| (p, pos_a)), a_next.map(|n| (pos_a, n))]
                            .into_iter()
                            .flatten()
                            .collect();
                    let b_segs: Vec<((f64, f64), (f64, f64))> =
                        [b_prev.map(|p| (p, pos_b)), b_next.map(|n| (pos_b, n))]
                            .into_iter()
                            .flatten()
                            .collect();
                    for &(p1, q1) in &a_segs {
                        len += (p1.0 - q1.0).hypot(p1.1 - q1.1);
                        for &(p2, q2) in &b_segs {
                            if segs_cross(p1, q1, p2, q2) {
                                xings += 1;
                            }
                        }
                    }
                    for &(p2, q2) in &b_segs {
                        len += (p2.0 - q2.0).hypot(p2.1 - q2.1);
                    }
                    (xings, len)
                };

                let cur_cost = pair_cost(pos_s, pos_s1);
                let alt_cost = pair_cost(pos_s1, pos_s);
                if alt_cost.0 < cur_cost.0
                    || (alt_cost.0 == cur_cost.0 && alt_cost.1 + 1e-4 < cur_cost.1)
                {
                    gate_orders.get_mut(&u).unwrap().swap(s, s + 1);
                    slot_pos.insert((pa, sa), pos_s1);
                    slot_pos.insert((pb, sb), pos_s);
                    swapped_any = true;
                }
            }
        }
        if !swapped_any {
            break;
        }
    }

    // 8. Emit clean KiCad segments and vias from direct chord paths + power-plane fanout.
    let mut segments = plane_segments;
    let mut vias = plane_vias;
    let mut routed_connections = 0usize;

    for (p_idx, (conn, path)) in connections.iter().zip(chord_paths.iter()).enumerate() {
        if path.len() < 2 {
            continue;
        }
        routed_connections += 1;
        for step in 0..(path.len() - 1) {
            let u = path[step];
            let v = path[step + 1];
            let l0 = u / per_layer;
            let l1 = v / per_layer;
            let (x0, y0) = slot_pos.get(&(p_idx, step)).copied().unwrap_or(node_xy[u]);
            let (x1, y1) = slot_pos.get(&(p_idx, step + 1)).copied().unwrap_or(node_xy[v]);
            if l0 != l1 {
                vias.push(Via {
                    x: x0,
                    y: y0,
                    size: knobs.route.via_diameter_mm,
                    drill: knobs.route.via_drill_mm,
                    net_id: conn.net_id,
                });
            } else if (x1 - x0).hypot(y1 - y0) > 1e-4 {
                segments.push(TrackSegment {
                    x0,
                    y0,
                    x1,
                    y1,
                    width: knobs.route.trace_width_mm,
                    layer: layers[l0].clone(),
                    net_id: conn.net_id,
                });
            }
        }
    }

    // Deduplicate vias at the same (x, y) within 0.05 mm (eliminates same-net holes_co_located).
    let mut seen_vias: HashSet<(i32, i32)> = HashSet::new();
    vias.retain(|v| {
        let qx = (v.x * 20.0).round() as i32;
        let qy = (v.y * 20.0).round() as i32;
        seen_vias.insert((qx, qy))
    });

    let segments_added = segments.len();
    let vias_added = vias.len();
    board.append_routes(segments, vias);

    Ok(RouteSummary {
        backend: "delaunay-gate-pathfinder".into(),
        grid_dims: [nfaces, ngates, nlayers],
        total_connections: connections.len(),
        routed_connections,
        iterations,
        remaining_overuse,
        segments_added,
        vias_added,
        route_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn astar_delaunay(
    scratch: &mut AstarScratch,
    adj: &[Vec<(usize, u32)>],
    node_xy: &[(f64, f64)],
    node_cap: &[u16],
    node_pad_net: &[u32],
    occ: &[u16],
    hist: &[u32],
    face_via_occ: &[u16],
    face_via_net: &[u32],
    face_chords: &[Vec<FaceChord>],
    per_layer: usize,
    npads: usize,
    nfaces: usize,
    pres_fac: u32,
    net_id: u32,
    src: usize,
    dst: usize,
) -> Option<Vec<usize>> {
    let (dx_dst, dy_dst) = node_xy[dst];
    let heuristic = |u: usize| -> u32 {
        let (x, y) = node_xy[u];
        ((x - dx_dst).hypot(y - dy_dst) * 100.0) as u32
    };

    let epoch = scratch.reset();
    scratch.seen_epoch[src] = epoch;
    scratch.g_score[src] = 0;
    scratch.heap.push(Reverse((heuristic(src), src)));

    let mut pops = 0usize;
    const MAX_POPS: usize = 35_000;

    while let Some(Reverse((_f, u))) = scratch.heap.pop() {
        if u == dst {
            let mut path = Vec::new();
            let mut cur = dst;
            while cur != src {
                path.push(cur);
                cur = scratch.parent[cur] as usize;
            }
            path.push(src);
            path.reverse();
            return Some(path);
        }
        pops += 1;
        if pops > MAX_POPS {
            return None;
        }

        let gu = scratch.g_score[u];
        let lu = u / per_layer;
        let local_u = u % per_layer;
        let u_is_face = local_u >= npads && local_u < npads + nfaces;
        let prev_u = if u != src {
            Some(scratch.parent[u] as usize)
        } else {
            None
        };

        for &(v, edge_cost) in &adj[u] {
            let local_v = v % per_layer;
            // Never step onto a foreign pad node.
            if local_v < npads && v != dst && node_pad_net[v] != net_id {
                continue;
            }
            let lv = v / per_layer;
            let via_pen = if lu != lv {
                let f = local_v.saturating_sub(npads);
                if f < nfaces && face_via_occ[f] > 0 {
                    pres_fac * 6 * (face_via_occ[f] as u32)
                } else {
                    0
                }
            } else {
                0
            };

            // Penalize geometric chord crossings & foreign via collisions inside triangle `u`.
            let mut cross_pen = 0u32;
            if u_is_face && lu == lv {
                let f_idx = local_u - npads;
                if face_via_occ[f_idx] > 0 && face_via_net[f_idx] != net_id {
                    cross_pen = cross_pen.saturating_add(pres_fac * 4);
                }
                if let Some(pu) = prev_u
                    && pu / per_layer == lu
                {
                    let crossings = face_chords[lu * nfaces + f_idx]
                        .iter()
                        .filter(|c| c.net_id != net_id && chords_cross(pu, v, c.u, c.v, node_xy))
                        .count() as u32;
                    if crossings > 0 {
                        cross_pen = cross_pen.saturating_add(pres_fac * 10 * crossings);
                    }
                }
            }

            let pres_pen = if occ[v] >= node_cap[v] {
                pres_fac * ((occ[v] - node_cap[v] + 1) as u32)
            } else {
                0
            };
            let ng = gu
                .saturating_add(edge_cost)
                .saturating_add(hist[v])
                .saturating_add(pres_pen)
                .saturating_add(via_pen)
                .saturating_add(cross_pen);
            let prev_g = if scratch.seen_epoch[v] == epoch {
                scratch.g_score[v]
            } else {
                u32::MAX
            };
            if ng < prev_g {
                scratch.seen_epoch[v] = epoch;
                scratch.g_score[v] = ng;
                scratch.parent[v] = u as u32;
                scratch.heap.push(Reverse((ng.saturating_add(heuristic(v)), v)));
            }
        }
    }
    None
}
