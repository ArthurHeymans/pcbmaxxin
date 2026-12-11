use std::collections::HashSet;

use pcbmaxxin_core::{Board, Knobs, Side, TrackSegment, Via};
use rstar::{AABB, RTree, RTreeObject};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
struct ObsBox {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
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
        let fp_layer = match fp.side {
            Side::Front => 0u32,
            Side::Back => (nlayers - 1) as u32,
        };
        let rad = fp.rot_deg.to_radians();
        let c_r = rad.cos().abs();
        let s_r = rad.sin().abs();
        for pad in &fp.pads {
            let (wx, wy) = fp.pad_world_pos(pad);
            let hw = 0.5 * (pad.size_x * c_r + pad.size_y * s_r);
            let hh = 0.5 * (pad.size_x * s_r + pad.size_y * c_r);
            let mask = if pad.thru_hole {
                all_layers_mask
            } else {
                1u32 << (fp_layer & 31)
            };
            obs.push(ObsBox {
                x0: wx - hw,
                y0: wy - hh,
                x1: wx + hw,
                y1: wy + hh,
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
            net_id: u32::MAX,
            layer_mask: all_layers_mask,
        });
    }
    let tree = RTree::bulk_load(obs);

    // Identify internal-plane power/GND nets.
    let ignored: HashSet<&str> = knobs.route.ignore_nets.iter().map(String::as_str).collect();
    let mut plane_nets: HashSet<u32> = HashSet::new();
    for (&net_id, z_layers) in &board.zone_layers_by_net {
        if z_layers.iter().any(|l| l.starts_with("In")) || z_layers.len() >= 2 {
            plane_nets.insert(net_id);
        }
    }
    for net in &board.nets {
        if ignored.contains(net.name.as_str()) {
            plane_nets.insert(net.id);
        }
    }

    let clr = knobs.route.clearance_mm;
    let tw = knobs.route.trace_width_mm;
    let via_r = 0.5 * knobs.route.via_diameter_mm;
    let via_pad_clr = via_r + clr + 0.03;
    let via_via_clr = knobs.route.via_diameter_mm + clr + 0.08;
    let seg_clr = 0.5 * tw + clr + 0.02;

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

    let via_clear = |x: f64, y: f64, net_id: u32, placed_vias: &[Via]| -> bool {
        if !in_board(x, y, 0.55) {
            return false;
        }
        if placed_vias
            .iter()
            .any(|v| (v.x - x).hypot(v.y - y) < via_via_clr)
        {
            return false;
        }
        let env = AABB::from_corners([x - via_pad_clr, y - via_pad_clr], [x + via_pad_clr, y + via_pad_clr]);
        for o in tree.locate_in_envelope_intersecting(env) {
            if o.net_id == net_id {
                continue;
            }
            let dx = ((o.x0 - x).max(0.0)).max((x - o.x1).max(0.0));
            let dy = ((o.y0 - y).max(0.0)).max((y - o.y1).max(0.0));
            if dx.hypot(dy) < via_pad_clr {
                return false;
            }
        }
        true
    };

    let seg_clear = |x0: f64, y0: f64, x1: f64, y1: f64, net_id: u32, lbit: u32| -> bool {
        if !in_board(x1, y1, 0.45) {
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
            // Check 3 interior points along the stub (skipping pad center at t=0).
            for t in [0.4, 0.7, 1.0] {
                let px = x0 + (x1 - x0) * t;
                let py = y0 + (y1 - y0) * t;
                let dx = ((o.x0 - px).max(0.0)).max((px - o.x1).max(0.0));
                let dy = ((o.y0 - py).max(0.0)).max((py - o.y1).max(0.0));
                if dx.hypot(dy) < seg_clr {
                    return false;
                }
            }
        }
        true
    };

    // Pass 1: Power/GND plane stitching vias (placed first & frozen).
    for fp in &board.footprints {
        let fp_layer = match fp.side {
            Side::Front => 0usize,
            Side::Back => nlayers - 1,
        };
        let lbit = 1u32 << (fp_layer & 31);
        let rad = fp.rot_deg.to_radians();

        for pad in &fp.pads {
            if pad.thru_hole || !plane_nets.contains(&pad.net_id) {
                continue;
            }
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
            let mut placed = false;
            'search: for &(dx, dy) in &dirs {
                for dist in [0.65, 0.90, 1.15, 1.45, 1.80] {
                    let vx = wx + dx * dist;
                    let vy = wy + dy * dist;
                    if via_clear(vx, vy, pad.net_id, &vias)
                        && seg_clear(wx, wy, vx, vy, pad.net_id, lbit)
                    {
                        segments.push(TrackSegment {
                            x0: wx,
                            y0: wy,
                            x1: vx,
                            y1: vy,
                            width: tw,
                            layer: layers[fp_layer].clone(),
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
                        placed = true;
                        break 'search;
                    }
                }
            }
            let _ = placed;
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
        let fp_layer = match fp.side {
            Side::Front => 0usize,
            Side::Back => nlayers - 1,
        };
        let alt_layer = if fp_layer == 0 { nlayers - 1 } else { 0 };
        let lbit = 1u32 << (fp_layer & 31);
        let rad = fp.rot_deg.to_radians();

        for (pad_idx, pad) in fp.pads.iter().enumerate() {
            if pad.thru_hole || pad.net_id == 0 || plane_nets.contains(&pad.net_id) {
                continue;
            }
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

            // On dense >= 32-pin ICs (QFP-64 / QFN-32), try dogbone fanout via on every 3rd pin
            // (or any pin whose F.Cu axial stub is blocked) to split escape density across F.Cu & B.Cu!
            let prefer_via = fp.pads.len() >= 32 && nlayers > 1 && pad_idx % 3 == 2;
            if !prefer_via {
                for &extra in extras {
                    let len = 0.5 * pad_long + extra;
                    let ex = wx + ux * len;
                    let ey = wy + uy * len;
                    if seg_clear(wx, wy, ex, ey, pad.net_id, lbit)
                        && !all_placed_vias
                            .iter()
                            .any(|v| v.net_id != pad.net_id && (v.x - ex).hypot(v.y - ey) < via_r + seg_clr)
                    {
                        segments.push(TrackSegment {
                            x0: wx,
                            y0: wy,
                            x1: ex,
                            y1: ey,
                            width: stub_w,
                            layer: layers[fp_layer].clone(),
                            net_id: pad.net_id,
                        });
                        ports.push(EscapePort {
                            fp_refdes: fp.refdes.clone(),
                            pad_name: pad.name.clone(),
                            net_id: pad.net_id,
                            layer: layers[fp_layer].clone(),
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
            }

            // Dogbone fanout via to opposite layer (tries outward axial, +/-45 deg, and inward into QFP belly!).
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
                        if via_clear(vx, vy, pad.net_id, &all_placed_vias)
                            && seg_clear(wx, wy, vx, vy, pad.net_id, lbit)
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
                                layer: layers[fp_layer].clone(),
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
                            placed_escape = true;
                            break 'via_search;
                        }
                    }
                }
            }

            // Fallback to F.Cu axial stub if prefer_via couldn't fit a via.
            if !placed_escape && prefer_via {
                for &extra in extras {
                    let len = 0.5 * pad_long + extra;
                    let ex = wx + ux * len;
                    let ey = wy + uy * len;
                    if seg_clear(wx, wy, ex, ey, pad.net_id, lbit)
                        && !all_placed_vias
                            .iter()
                            .any(|v| v.net_id != pad.net_id && (v.x - ex).hypot(v.y - ey) < via_r + seg_clr)
                    {
                        segments.push(TrackSegment {
                            x0: wx,
                            y0: wy,
                            x1: ex,
                            y1: ey,
                            width: stub_w,
                            layer: layers[fp_layer].clone(),
                            net_id: pad.net_id,
                        });
                        ports.push(EscapePort {
                            fp_refdes: fp.refdes.clone(),
                            pad_name: pad.name.clone(),
                            net_id: pad.net_id,
                            layer: layers[fp_layer].clone(),
                            x: ex,
                            y: ey,
                            dir: (ux, uy),
                            has_via: false,
                        });
                        signal_escapes += 1;
                        break;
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
