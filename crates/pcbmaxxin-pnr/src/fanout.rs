use std::collections::HashSet;

use pcbmaxxin_core::geometry::{
    point_segment_distance, segment_box_distance, segment_segment_distance,
};
use pcbmaxxin_core::{Board, Knobs, PadCopper, Side, TrackSegment, Via};
use rstar::{AABB, RTree, RTreeObject};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
struct ObsBox {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    radius: f64,
    net_id: u32,
    layer_mask: u32,
}

impl RTreeObject for ObsBox {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.x0, self.y0], [self.x1, self.y1])
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EscapePort {
    pub fp_refdes: String,
    pub pad_name: String,
    pub net_id: u32,
    pub layer: String,
    pub x: f64,
    pub y: f64,
    pub dir: (f64, f64),
    pub has_via: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FanoutSummary {
    pub power_stubs: usize,
    pub power_vias: usize,
    pub signal_escapes: usize,
    pub escape_ports: usize,
}

pub struct FanoutResult {
    pub segments: Vec<TrackSegment>,
    pub vias: Vec<Via>,
    /// Optional dogbone fanout vias for trapped dense QFP/QFN signal pins (paired with `EscapePort::has_via`).
    pub signal_vias: Vec<Via>,
    pub ports: Vec<EscapePort>,
    pub summary: FanoutSummary,
}

/// Deterministic Stage-1 Template Fanout (hard-DRC verified via `rstar`):
/// 1. Power/ground SMD pads on internal planes -> shortest axial stub + stitching via.
/// 2. Multi-pin IC/header SMD signal pads -> strict 0/90-deg outward axial escape stubs to ordered ports.
pub fn run_template_fanout(board: &Board, knobs: &Knobs) -> FanoutResult {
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

    // Build R*-tree of all pads and board keepout zones.
    let mut obs: Vec<ObsBox> = Vec::new();
    for fp in &board.footprints {
        for pad in &fp.pads {
            let (wx, wy) = fp.pad_world_pos(pad);
            let (pw, ph) = pad.world_size();
            let hw = 0.5 * pw;
            let hh = 0.5 * ph;
            let mask = match pad.copper {
                PadCopper::Through => all_layers_mask,
                PadCopper::Smd(Side::Front) => 1u32 << 0,
                PadCopper::Smd(Side::Back) => 1u32 << ((nlayers - 1) & 31),
            };
            obs.push(ObsBox {
                x0: wx - hw,
                y0: wy - hh,
                x1: wx + hw,
                y1: wy + hh,
                radius: pad.corner_radius,
                net_id: pad.net_id,
                layer_mask: mask,
            });
        }
    }
    for ko in &board.keepouts {
        if !ko.no_tracks && !ko.no_vias {
            continue;
        }
        obs.push(ObsBox {
            x0: ko.rect.x0,
            y0: ko.rect.y0,
            x1: ko.rect.x1,
            y1: ko.rect.y1,
            radius: 0.0,
            net_id: u32::MAX,
            layer_mask: all_layers_mask,
        });
    }
    let tree = RTree::bulk_load(obs);

    // Identify internal-plane power/GND nets ONLY when the board actually has a copper zone
    // plane for that net (prevents dangling power vias on 2-layer boards without power planes!).
    let mut plane_nets: HashSet<u32> = HashSet::new();
    for (&net_id, z_layers) in &board.zone_layers_by_net {
        if z_layers.iter().any(|l| l.starts_with("In")) || z_layers.len() >= 2 {
            plane_nets.insert(net_id);
        }
    }

    let clr = knobs.route.clearance_mm;
    let tw = knobs.route.trace_width_mm;
    let via_r = 0.5 * knobs.route.via_diameter_mm;
    let via_pad_clr = via_r + clr + 0.005;
    let seg_clr = 0.5 * tw + clr + 0.005;

    let mut segments: Vec<TrackSegment> = Vec::new();
    let mut vias: Vec<Via> = Vec::new();
    let mut ports: Vec<EscapePort> = Vec::new();
    let mut power_stubs = 0usize;
    let mut power_vias = 0usize;
    let mut signal_escapes = 0usize;

    let in_board = |x: f64, y: f64, m: f64| -> bool {
        x >= board.outline.x0 + m
            && x <= board.outline.x1 - m
            && y >= board.outline.y0 + m
            && y <= board.outline.y1 - m
    };

    let via_clear =
        |x: f64, y: f64, net_id: u32, placed_vias: &[Via], placed_segs: &[TrackSegment]| -> bool {
            if !in_board(x, y, 0.55 + via_r) {
                return false;
            }
            if board.edge_cuts.iter().any(|&(ax, ay, bx, by)| {
                point_segment_distance((x, y), (ax, ay), (bx, by)) < 0.52 + via_r
            }) {
                return false;
            }
            if placed_vias
                .iter()
                .chain(board.vias.iter())
                .any(|v| (v.x - x).hypot(v.y - y) < via_r + 0.5 * v.size + clr + 0.02)
            {
                return false;
            }
            if placed_segs.iter().chain(board.segments.iter()).any(|s| {
                s.net_id != net_id
                    && point_segment_distance((x, y), (s.x0, s.y0), (s.x1, s.y1))
                        < via_r + 0.5 * s.width + clr + 0.02
            }) {
                return false;
            }
            let env = AABB::from_corners(
                [x - via_pad_clr, y - via_pad_clr],
                [x + via_pad_clr, y + via_pad_clr],
            );
            for o in tree.locate_in_envelope_intersecting(env) {
                if o.net_id == net_id {
                    continue;
                }
                let dx = ((o.x0 - x).max(x - o.x1) + o.radius).max(0.0);
                let dy = ((o.y0 - y).max(y - o.y1) + o.radius).max(0.0);
                let dist = dx.hypot(dy) - o.radius;
                if dist < via_pad_clr {
                    return false;
                }
            }
            true
        };

    let seg_clear_with_vias = |x0: f64,
                               y0: f64,
                               x1: f64,
                               y1: f64,
                               net_id: u32,
                               layer_name: &str,
                               lbit: u32,
                               placed_vias: &[Via],
                               placed_segs: &[TrackSegment]|
     -> bool {
        if !in_board(x1, y1, 0.55 + 0.5 * tw) {
            return false;
        }
        if placed_vias.iter().chain(board.vias.iter()).any(|v| {
            v.net_id != net_id
                && point_segment_distance((v.x, v.y), (x0, y0), (x1, y1))
                    < 0.5 * v.size + seg_clr + 0.02
        }) {
            return false;
        }
        if placed_segs.iter().chain(board.segments.iter()).any(|s| {
            s.net_id != net_id
                && s.layer == layer_name
                && segment_segment_distance((x0, y0), (x1, y1), (s.x0, s.y0), (s.x1, s.y1))
                    < 0.5 * s.width + seg_clr
        }) {
            return false;
        }
        let env = AABB::from_corners(
            [x0.min(x1) - seg_clr, y0.min(y1) - seg_clr],
            [x0.max(x1) + seg_clr, y0.max(y1) + seg_clr],
        );
        for o in tree.locate_in_envelope_intersecting(env) {
            if o.net_id == net_id || (o.layer_mask & lbit) == 0 {
                continue;
            }
            if segment_box_distance((x0, y0), (x1, y1), o.x0, o.y0, o.x1, o.y1) < seg_clr {
                return false;
            }
        }
        true
    };

    // Pass 1: Power/GND plane stitching vias (placed first & frozen).
    for fp in &board.footprints {
        let rad = fp.rot_deg.to_radians();

        for pad in &fp.pads {
            let PadCopper::Smd(side) = pad.copper else {
                continue;
            };
            if !plane_nets.contains(&pad.net_id) {
                continue;
            }
            let pad_layer = match side {
                Side::Front => 0usize,
                Side::Back => nlayers - 1,
            };
            let lbit = 1u32 << (pad_layer & 31);
            let (wx, wy) = fp.pad_world_pos(pad);
            let (ux, uy) = outward_axial_dir(fp.x, fp.y, wx, wy, pad.size_x, pad.size_y, rad);

            // Try outward axial, then +/-45 deg, then inward axial.
            let s45 = std::f64::consts::FRAC_1_SQRT_2;
            let dirs = [
                (ux, uy),
                (s45 * (ux - uy), s45 * (ux + uy)),
                (s45 * (ux + uy), s45 * (-ux + uy)),
                (-uy, ux),
                (uy, -ux),
                (-ux, -uy),
            ];
            let pad_layer_name = &layers[pad_layer];
            let zone_hit_other_layer = |x: f64, y: f64| -> bool {
                board.pours.get(&pad.net_id).is_some_and(|zs| {
                    zs.iter()
                        .any(|z| z.layer != *pad_layer_name && z.contains_disk(x, y, via_r))
                })
            };
            let mut best_cand: Option<(f64, f64, f64)> = None;
            for dist in [0.56, 0.65, 0.90, 1.15, 1.45, 1.80] {
                for &(dx, dy) in &dirs {
                    let vx = wx + dx * dist;
                    let vy = wy + dy * dist;
                    if zone_hit_other_layer(vx, vy)
                        && via_clear(vx, vy, pad.net_id, &vias, &segments)
                        && seg_clear_with_vias(
                            wx,
                            wy,
                            vx,
                            vy,
                            pad.net_id,
                            pad_layer_name,
                            lbit,
                            &vias,
                            &segments,
                        )
                    {
                        // Prefer placing the power via on the open side away from nearby foreign pads!
                        let probe = 1.6;
                        let env =
                            AABB::from_corners([vx - probe, vy - probe], [vx + probe, vy + probe]);
                        let mut min_clr = probe;
                        for o in tree.locate_in_envelope_intersecting(env) {
                            if o.net_id == pad.net_id {
                                continue;
                            }
                            let ddx = ((o.x0 - vx).max(0.0)).max((vx - o.x1).max(0.0));
                            let ddy = ((o.y0 - vy).max(0.0)).max((vy - o.y1).max(0.0));
                            min_clr = min_clr.min(ddx.hypot(ddy));
                        }
                        let score = min_clr - 0.15 * dist;
                        if best_cand.is_none_or(|(bs, _, _)| score > bs) {
                            best_cand = Some((score, vx, vy));
                        }
                    }
                }
                if best_cand.is_some() {
                    break;
                }
            }
            if let Some((_, vx, vy)) = best_cand {
                segments.push(TrackSegment {
                    x0: wx,
                    y0: wy,
                    x1: vx,
                    y1: vy,
                    width: tw,
                    layer: layers[pad_layer].clone(),
                    net_id: pad.net_id,
                });
                vias.push(Via {
                    x: vx,
                    y: vy,
                    size: knobs.route.via_diameter_mm,
                    drill: knobs.route.via_drill_mm,
                    net_id: pad.net_id,
                });
                power_stubs += 1;
                power_vias += 1;
            }
        }
    }

    // Pass 2: Multi-pin SMD IC/header strict 0/90-deg axial signal escape stubs
    // + dogbone fanout vias to opposite layer for trapped dense QFP/QFN pins.
    let mut signal_vias: Vec<Via> = Vec::new();
    let mut all_placed_vias: Vec<Via> = vias.clone();

    for fp in &board.footprints {
        if fp.pads.len() < 4 {
            continue;
        }
        let rad = fp.rot_deg.to_radians();

        // Detect real BGA footprint (>= 36 SMD pads with >= 12 interior balls strictly inside the
        // perimeter, excluding perimeter-only QFPs/QFNs!) and emit quadrant-ordered 45-deg dogbones.
        let smd_coords: Vec<(f64, f64)> = fp
            .pads
            .iter()
            .filter(|p| !p.is_thru_hole())
            .map(|p| fp.pad_world_pos(p))
            .collect();
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &(x, y) in &smd_coords {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let bw = max_x - min_x;
        let bh = max_y - min_y;
        let interior_balls = if smd_coords.len() >= 36 && bw > 1.0 && bh > 1.0 {
            smd_coords
                .iter()
                .filter(|&&(x, y)| {
                    x > min_x + 0.15 * bw
                        && x < max_x - 0.15 * bw
                        && y > min_y + 0.15 * bh
                        && y < max_y - 0.15 * bh
                })
                .count()
        } else {
            0
        };
        let is_bga = interior_balls >= 12;
        if is_bga {
            let uniq_x: HashSet<i32> = smd_coords
                .iter()
                .map(|&(x, _)| (x * 10.0).round() as i32)
                .collect();
            // Estimate BGA ball pitch from sorted unique X coordinates.
            let mut xs: Vec<f64> = uniq_x.iter().map(|&v| v as f64 / 10.0).collect();
            xs.sort_by(|a, b| a.total_cmp(b));
            let mut diffs: Vec<f64> = xs
                .windows(2)
                .map(|w| w[1] - w[0])
                .filter(|&d| (0.35..=1.5).contains(&d))
                .collect();
            diffs.sort_by(|a, b| a.total_cmp(b));
            let bga_pitch = diffs.get(diffs.len() / 2).copied().unwrap_or(0.80);
            let half_p = 0.5 * bga_pitch;

            for pad in &fp.pads {
                let PadCopper::Smd(side) = pad.copper else {
                    continue;
                };
                if pad.net_id == 0 || plane_nets.contains(&pad.net_id) {
                    continue;
                }
                let pad_layer = match side {
                    Side::Front => 0usize,
                    Side::Back => nlayers - 1,
                };
                let alt_layer = if pad_layer == 0 { nlayers - 1 } else { 0 };
                let lbit = 1u32 << (pad_layer & 31);
                let (wx, wy) = fp.pad_world_pos(pad);
                // Outermost BGA ring can escape directly on its face without a dogbone via.
                let on_outer_ring = (wx - min_x).abs() < 0.25 * bga_pitch
                    || (max_x - wx).abs() < 0.25 * bga_pitch
                    || (wy - min_y).abs() < 0.25 * bga_pitch
                    || (max_y - wy).abs() < 0.25 * bga_pitch;
                if on_outer_ring {
                    continue;
                }
                let qx = if wx >= fp.x { 1.0 } else { -1.0 };
                let qy = if wy >= fp.y { 1.0 } else { -1.0 };
                let quad_dirs = [(qx, qy), (qx, -qy), (-qx, qy), (-qx, -qy)];
                for &(dx, dy) in &quad_dirs {
                    let vx = wx + dx * half_p;
                    let vy = wy + dy * half_p;
                    if via_clear(vx, vy, pad.net_id, &all_placed_vias, &segments)
                        && seg_clear_with_vias(
                            wx,
                            wy,
                            vx,
                            vy,
                            pad.net_id,
                            &layers[pad_layer],
                            lbit,
                            &all_placed_vias,
                            &segments,
                        )
                    {
                        segments.push(TrackSegment {
                            x0: wx,
                            y0: wy,
                            x1: vx,
                            y1: vy,
                            width: tw,
                            layer: layers[pad_layer].clone(),
                            net_id: pad.net_id,
                        });
                        let dv = Via {
                            x: vx,
                            y: vy,
                            size: knobs.route.via_diameter_mm,
                            drill: knobs.route.via_drill_mm,
                            net_id: pad.net_id,
                        };
                        all_placed_vias.push(dv.clone());
                        signal_vias.push(dv);
                        ports.push(EscapePort {
                            fp_refdes: fp.refdes.clone(),
                            pad_name: pad.name.clone(),
                            net_id: pad.net_id,
                            x: vx,
                            y: vy,
                            layer: layers[alt_layer].clone(),
                            dir: (dx, dy),
                            has_via: true,
                        });
                        signal_escapes += 1;
                        break;
                    }
                }
            }
            continue;
        }

        for (pad_idx, pad) in fp.pads.iter().enumerate() {
            let PadCopper::Smd(side) = pad.copper else {
                continue;
            };
            if pad.net_id == 0 || plane_nets.contains(&pad.net_id) {
                continue;
            }
            let pad_layer = match side {
                Side::Front => 0usize,
                Side::Back => nlayers - 1,
            };
            let alt_layer = if pad_layer == 0 { nlayers - 1 } else { 0 };
            let lbit = 1u32 << (pad_layer & 31);
            let (wx, wy) = fp.pad_world_pos(pad);
            let (ux, uy) = outward_axial_dir(fp.x, fp.y, wx, wy, pad.size_x, pad.size_y, rad);
            let pad_long = pad.size_x.max(pad.size_y);

            // Stagger alternating pins on dense multi-pin ICs (QFP/QFN) so adjacent escape
            // ports are separated diagonally by >= 0.85 mm instead of colliding at 0.50 mm pitch.
            let extras: &[f64] = if fp.pads.len() >= 16 && pad_idx % 2 == 1 {
                &[1.25, 0.95, 0.65, 0.35]
            } else {
                &[0.55, 0.40, 0.25]
            };
            let stub_w = tw;
            let mut placed_escape = false;

            // Try staggered axial stub on the pad's face first; only drop a dogbone via when blocked.
            for &extra in extras {
                let len = 0.5 * pad_long + extra;
                let ex = wx + ux * len;
                let ey = wy + uy * len;
                if seg_clear_with_vias(
                    wx,
                    wy,
                    ex,
                    ey,
                    pad.net_id,
                    &layers[pad_layer],
                    lbit,
                    &all_placed_vias,
                    &segments,
                ) {
                    segments.push(TrackSegment {
                        x0: wx,
                        y0: wy,
                        x1: ex,
                        y1: ey,
                        width: stub_w,
                        layer: layers[pad_layer].clone(),
                        net_id: pad.net_id,
                    });
                    ports.push(EscapePort {
                        fp_refdes: fp.refdes.clone(),
                        pad_name: pad.name.clone(),
                        net_id: pad.net_id,
                        layer: layers[pad_layer].clone(),
                        x: ex,
                        y: ey,
                        dir: (ux, uy),
                        has_via: false,
                    });
                    signal_escapes += 1;
                    placed_escape = true;
                    break;
                }
            }

            // Dogbone fanout via to opposite layer ONLY if axial stub was blocked!
            if !placed_escape && fp.pads.len() >= 16 && nlayers > 1 {
                let s45 = std::f64::consts::FRAC_1_SQRT_2;
                let dirs = [
                    (ux, uy),
                    (-ux, -uy),
                    (s45 * (ux - uy), s45 * (ux + uy)),
                    (s45 * (ux + uy), s45 * (-ux + uy)),
                ];
                'via_search: for &(dx, dy) in &dirs {
                    for dist in [0.95, 1.25, 1.55, 1.85] {
                        let vx = wx + dx * dist;
                        let vy = wy + dy * dist;
                        if via_clear(vx, vy, pad.net_id, &all_placed_vias, &segments)
                            && seg_clear_with_vias(
                                wx,
                                wy,
                                vx,
                                vy,
                                pad.net_id,
                                &layers[pad_layer],
                                lbit,
                                &all_placed_vias,
                                &segments,
                            )
                        {
                            let v = Via {
                                x: vx,
                                y: vy,
                                size: knobs.route.via_diameter_mm,
                                drill: knobs.route.via_drill_mm,
                                net_id: pad.net_id,
                            };
                            segments.push(TrackSegment {
                                x0: wx,
                                y0: wy,
                                x1: vx,
                                y1: vy,
                                width: stub_w,
                                layer: layers[pad_layer].clone(),
                                net_id: pad.net_id,
                            });
                            signal_vias.push(v.clone());
                            all_placed_vias.push(v);
                            ports.push(EscapePort {
                                fp_refdes: fp.refdes.clone(),
                                pad_name: pad.name.clone(),
                                net_id: pad.net_id,
                                layer: layers[alt_layer].clone(),
                                x: vx,
                                y: vy,
                                dir: (dx, dy),
                                has_via: true,
                            });
                            signal_escapes += 1;
                            break 'via_search;
                        }
                    }
                }
            }
        }
    }

    let summary = FanoutSummary {
        power_stubs,
        power_vias,
        signal_escapes,
        escape_ports: ports.len(),
    };
    FanoutResult {
        segments,
        vias,
        signal_vias,
        ports,
        summary,
    }
}

/// Strict 0/90-deg outward unit vector along the pad's long axis away from footprint center.
fn outward_axial_dir(
    fp_x: f64,
    fp_y: f64,
    pad_x: f64,
    pad_y: f64,
    size_x: f64,
    size_y: f64,
    rot_rad: f64,
) -> (f64, f64) {
    let rx = pad_x - fp_x;
    let ry = pad_y - fp_y;
    // Determine world-space long axis of rectangular pad (snapped to X or Y).
    let (lx, ly) = if (size_x - size_y).abs() >= 0.05 {
        let (ax, ay) = if size_x > size_y {
            (rot_rad.cos(), -rot_rad.sin())
        } else {
            (rot_rad.sin(), rot_rad.cos())
        };
        if ax.abs() >= ay.abs() {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        }
    } else if rx.abs() >= ry.abs() {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let dot = rx * lx + ry * ly;
    if dot >= 0.0 { (lx, ly) } else { (-lx, -ly) }
}
