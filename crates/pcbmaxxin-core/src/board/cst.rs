//! Lossless KiCad CST extractors for courtyards, keepouts, zones, pads, and outlines.

use std::collections::{HashMap, HashSet};

use kiutils_sexpr::{Atom, Node};

use super::{Footprint, KeepoutZone, Pad, Pour, Rect, net_code_to_id};
use crate::CoreError;
use crate::sexpr::{atom_str, children, list_head, node_xy};

pub(super) fn format_mm(v: f64) -> String {
    let rounded = (v * 1_000_000.0).round() / 1_000_000.0;
    if rounded.abs() < 1e-9 {
        "0".into()
    } else {
        format!("{rounded}")
    }
}

pub(super) fn copper_locked(items: &[Node]) -> bool {
    items.iter().any(|n| atom_str(n) == Some("locked"))
        || children(items, "locked").any(|c| c.get(1).and_then(atom_str) != Some("no"))
}

pub(super) fn extract_courtyards_from_cst(root: Option<&Node>) -> Vec<Option<(f64, f64)>> {
    let Some(Node::List { items, .. }) = root else {
        return Vec::new();
    };
    items
        .iter()
        .filter(|n| list_head(n) == Some("footprint"))
        .map(|fp_node| {
            let Node::List { items: children, .. } = fp_node else {
                return None;
            };
            let mut max_x = 0.0f64;
            let mut max_y = 0.0f64;
            for child in children {
                if !matches!(list_head(child), Some("fp_line" | "fp_rect")) {
                    continue;
                }
                let Node::List { items: g_items, .. } = child else {
                    continue;
                };
                let is_crtyd = g_items.iter().any(|sub| {
                    list_head(sub) == Some("layer")
                        && matches!(sub, Node::List { items, .. } if items.get(1).and_then(atom_str).is_some_and(|l| l.ends_with(".CrtYd")))
                });
                if !is_crtyd {
                    continue;
                }
                for sub in g_items {
                    if matches!(list_head(sub), Some("start" | "end"))
                        && let Some((x, y)) = node_xy(sub)
                    {
                        max_x = max_x.max(x.abs());
                        max_y = max_y.max(y.abs());
                    }
                }
            }
            (max_x > 1e-3 && max_y > 1e-3).then_some((max_x, max_y))
        })
        .collect()
}

fn parse_keepout_zone(node: &Node) -> Option<KeepoutZone> {
    let Node::List { items: z_items, .. } = node else {
        return None;
    };
    let ko_node = z_items.iter().find(|c| list_head(c) == Some("keepout"))?;
    let Node::List {
        items: ko_items, ..
    } = ko_node
    else {
        return None;
    };
    let mut no_tracks = false;
    let mut no_vias = false;
    for item in ko_items {
        if let Node::List { items: sub, .. } = item {
            let val = sub.get(1).and_then(atom_str);
            match list_head(item) {
                Some("tracks") if val == Some("not_allowed") => no_tracks = true,
                Some("vias") if val == Some("not_allowed") => no_vias = true,
                _ => {}
            }
        }
    }
    if !no_tracks && !no_vias {
        return None;
    }

    let mut layers = Vec::new();
    for c in z_items {
        match list_head(c) {
            Some("layer") => {
                if let Node::List { items: li, .. } = c
                    && let Some(l) = li.get(1).and_then(atom_str)
                {
                    layers.push(l.to_owned());
                }
            }
            Some("layers") => {
                if let Node::List { items: li, .. } = c {
                    for l in li.iter().skip(1).filter_map(atom_str) {
                        layers.push(l.to_owned());
                    }
                }
            }
            _ => {}
        }
    }

    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut contours = Vec::new();
    for c in z_items {
        if list_head(c) != Some("polygon") {
            continue;
        }
        let Node::List { items: p_items, .. } = c else {
            continue;
        };
        for sub in p_items {
            if list_head(sub) != Some("pts") {
                continue;
            }
            let Node::List { items: pts, .. } = sub else {
                continue;
            };
            let mut contour = Vec::new();
            for pt in pts {
                if list_head(pt) == Some("xy")
                    && let Some((wx, wy)) = node_xy(pt)
                {
                    // Board files store zone vertices in board coordinates,
                    // including zones nested in a rotated footprint.
                    contour.push((wx, wy));
                    x0 = x0.min(wx);
                    y0 = y0.min(wy);
                    x1 = x1.max(wx);
                    y1 = y1.max(wy);
                }
            }
            if contour.len() >= 3 {
                contours.push(contour);
            }
        }
    }

    (x0.is_finite() && x1 > x0 && y1 > y0).then_some(KeepoutZone {
        rect: Rect { x0, y0, x1, y1 },
        layers,
        no_tracks,
        no_vias,
        contours,
    })
}

pub(super) fn extract_keepouts_from_cst(root: Option<&Node>) -> Vec<KeepoutZone> {
    let mut out = Vec::new();
    let Some(Node::List { items, .. }) = root else {
        return out;
    };
    for node in items.iter().chain(children(items, "footprint").flatten()) {
        if list_head(node) == Some("zone")
            && let Some(zone) = parse_keepout_zone(node)
        {
            out.push(zone);
        }
    }
    out
}

pub(super) fn is_teardrop_zone(node: &Node) -> bool {
    let Node::List { items, .. } = node else {
        return false;
    };
    items.iter().any(|c| {
        list_head(c) == Some("attr")
            && matches!(c, Node::List { items: ai, .. } if ai.iter().any(|a| list_head(a) == Some("teardrop")))
    })
}

pub struct ZoneRemnant {
    pub outline: Vec<(f64, f64)>,
    pub fill: Vec<(f64, f64)>,
}

pub(super) fn zone_id(zone: &[Node]) -> Option<&str> {
    children(zone, "uuid")
        .chain(children(zone, "tstamp"))
        .find_map(|args| args.get(1).and_then(atom_str))
}

/// KiCad zone island removal behavior (`island_removal_mode` + `island_area_min`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum IslandRemoval {
    /// Mode 0: remove all disconnected copper islands.
    #[default]
    Always,
    /// Mode 1: keep all disconnected copper islands.
    Never,
    /// Mode 2: remove disconnected copper islands below this area (mm^2).
    BelowArea(f64),
}

/// Fill and island-removal rules parsed from a KiCad copper zone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZoneRules {
    pub clearance: f64,
    pub min_thickness: f64,
    pub island_removal: IslandRemoval,
}

pub(super) fn zone_rules(zone: &[Node]) -> ZoneRules {
    let clearance = children(zone, "connect_pads")
        .flat_map(|cp| children(cp, "clearance"))
        .find_map(|args| args.get(1).and_then(atom_str)?.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.)
        .unwrap_or(0.);
    let min_thickness = children(zone, "min_thickness")
        .find_map(|args| args.get(1).and_then(atom_str)?.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.)
        .unwrap_or(0.);
    let mode = children(zone, "fill")
        .flat_map(|f| children(f, "island_removal_mode"))
        .find_map(|args| args.get(1).and_then(atom_str)?.parse::<u8>().ok())
        .unwrap_or(0);
    let area_min = children(zone, "fill")
        .flat_map(|f| children(f, "island_area_min"))
        .find_map(|args| args.get(1).and_then(atom_str)?.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.)
        .unwrap_or(10.);
    let island_removal = match mode {
        1 => IslandRemoval::Never,
        2 => IslandRemoval::BelowArea(area_min),
        _ => IslandRemoval::Always,
    };
    ZoneRules {
        clearance,
        min_thickness,
        island_removal,
    }
}

/// The body of a quoted KiCad token with `\n` decoded as a line break.
/// Other escapes keep their next character, which can only widen a label.
pub(super) fn unescape(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some(next) => out.push(next),
                None => {}
            },
            c => out.push(c),
        }
    }
    out
}

type ZoneMap = (
    HashSet<u32>,
    HashMap<u32, Vec<String>>,
    HashMap<u32, Vec<Pour>>,
);

pub(super) fn extract_zone_layers_from_cst(
    root: Option<&Node>,
    net_id_by_name: &HashMap<String, u32>,
) -> Result<ZoneMap, CoreError> {
    let mut copper_nets = HashSet::new();
    let mut map: HashMap<u32, Vec<String>> = HashMap::new();
    let mut pours: HashMap<u32, Vec<Pour>> = HashMap::new();
    let Some(Node::List { items, .. }) = root else {
        return Ok((copper_nets, map, pours));
    };
    for node in items {
        if list_head(node) != Some("zone") {
            continue;
        }
        let Node::List { items: z_items, .. } = node else {
            continue;
        };
        // Skip keepout zones and teardrop zones.
        if z_items.iter().any(|c| list_head(c) == Some("keepout")) || is_teardrop_zone(node) {
            continue;
        }
        // Keep local copper in the net inventory without routing to it as a plane.
        let contours: Vec<Vec<_>> = children(z_items, "polygon")
            .flat_map(|poly| children(poly, "pts"))
            .map(|pts| {
                pts.iter()
                    .filter(|n| list_head(n) == Some("xy"))
                    .filter_map(node_xy)
                    .collect::<Vec<_>>()
            })
            .filter(|ring| ring.len() >= 3)
            .collect();
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for &(x, y) in contours.iter().flatten() {
            lo = [lo[0].min(x), lo[1].min(y)];
            hi = [hi[0].max(x), hi[1].max(y)];
        }
        let local = hi[0] - lo[0] < 6.0 && hi[1] - lo[1] < 6.0;
        // Extract net ID (KiCad 10: `(net "Name")`, KiCad 8/9: `(net 1)` + `(net_name "Name")`).
        let mut net_id = 0u32;
        for c in z_items {
            match list_head(c) {
                Some("net_name") => {
                    if let Node::List { items: ni, .. } = c
                        && let Some(name) = ni.get(1).and_then(atom_str)
                        && let Some(&id) = net_id_by_name.get(name)
                    {
                        net_id = id;
                    }
                }
                Some("net") => {
                    if let Node::List { items: ni, .. } = c {
                        match ni.get(1) {
                            // KiCad 10 stores quoted net names (including numeric-looking names).
                            Some(Node::Atom {
                                atom: Atom::Quoted(name),
                                ..
                            }) => {
                                if let Some(&id) = net_id_by_name.get(name) {
                                    net_id = id;
                                }
                            }
                            Some(Node::Atom {
                                atom: Atom::Symbol(tok),
                                ..
                            }) => {
                                if let Ok(code) = tok.parse::<i32>() {
                                    let id = net_code_to_id(code)?;
                                    if id > 0 && net_id == 0 {
                                        net_id = id;
                                    }
                                } else {
                                    let digits = tok.strip_prefix('-').unwrap_or(tok);
                                    if !digits.is_empty()
                                        && digits.bytes().all(|b| b.is_ascii_digit())
                                    {
                                        return Err(CoreError::Board(format!(
                                            "invalid KiCad zone net code: {tok}"
                                        )));
                                    } else if let Some(&id) = net_id_by_name.get(tok) {
                                        net_id = id;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if net_id == 0 {
            continue;
        }
        for c in z_items {
            if matches!(list_head(c), Some("layer" | "layers"))
                && let Node::List { items: li, .. } = c
            {
                for lname in li.iter().skip(1).filter_map(atom_str) {
                    if !lname.ends_with(".Cu") {
                        continue;
                    }
                    copper_nets.insert(net_id);
                    if local {
                        continue;
                    }
                    let entry = map.entry(net_id).or_default();
                    if !entry.iter().any(|l| l == lname) {
                        entry.push(lname.to_owned());
                    }
                    let priority = children(z_items, "priority")
                        .next()
                        .and_then(|items| items.get(1))
                        .and_then(atom_str)
                        .and_then(|s| s.parse().ok())
                        .unwrap_or_default();
                    let rules = zone_rules(z_items);
                    pours.entry(net_id).or_default().push(Pour {
                        zone_id: zone_id(z_items).map(str::to_owned),
                        layer: lname.to_owned(),
                        priority,
                        rules,
                        contours: contours.clone(),
                    });
                }
            }
        }
    }
    Ok((copper_nets, map, pours))
}

pub(super) fn custom_pad_bounds(root: Option<&Node>) -> HashMap<(usize, usize), [f64; 2]> {
    let mut result = HashMap::new();
    let Some(Node::List { items, .. }) = root else {
        return result;
    };
    for (fi, fp) in children(items, "footprint").enumerate() {
        for (pi, pad) in children(fp, "pad").enumerate() {
            // An eccentric through-hole pad has its anchor at the drill,
            // not the center of the copper. Keep the drill as the terminal
            // and bound both sides of the shifted land in pad coordinates.
            // A trapezoid's delta widens one end of each axis by half its
            // value (KiCad TransformTrapezoidToPolygon). Bound the corners.
            let offset = children(pad, "drill")
                .flatten()
                .find(|n| list_head(n) == Some("offset"))
                .and_then(node_xy);
            let delta = pad
                .iter()
                .find(|n| list_head(n) == Some("rect_delta"))
                .and_then(node_xy);
            if (offset.is_some() || delta.is_some())
                && let Some((w, h)) = pad
                    .iter()
                    .find(|n| list_head(n) == Some("size"))
                    .and_then(node_xy)
            {
                let (ox, oy) = offset.unwrap_or_default();
                let (dx, dy) = delta.unwrap_or_default();
                result.insert(
                    (fi, pi),
                    [
                        w / 2. + ox.abs() + dy.abs() / 2.,
                        h / 2. + oy.abs() + dx.abs() / 2.,
                    ],
                );
            }
            // Custom QFN lands often extend a rectangular anchor with a
            // circular toe. Include the stroke and the off-center radius.
            for circle in children(pad, "primitives").flat_map(|p| children(p, "gr_circle")) {
                let point = |key| {
                    circle
                        .iter()
                        .find(|n| list_head(n) == Some(key))
                        .and_then(node_xy)
                };
                if let (Some((x, y)), Some((u, v))) = (point("center"), point("end")) {
                    let stroke = children(circle, "width")
                        .next()
                        .and_then(|w| w.get(1))
                        .and_then(atom_str)
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or_default();
                    let radius = (x - u).hypot(y - v) + stroke * 0.5;
                    let size = result.entry((fi, pi)).or_insert([0.0_f64; 2]);
                    size[0] = size[0].max(x.abs() + radius);
                    size[1] = size[1].max(y.abs() + radius);
                }
            }
            // Rectangles store opposite corners. A line's stroke covers both ends.
            for shape in ["gr_rect", "gr_line"] {
                for part in children(pad, "primitives").flat_map(|p| children(p, shape)) {
                    let half = children(part, "width")
                        .next()
                        .and_then(|w| w.get(1))
                        .and_then(atom_str)
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or_default()
                        * 0.5;
                    let size = result.entry((fi, pi)).or_insert([0.0_f64; 2]);
                    for (x, y) in part
                        .iter()
                        .filter(|n| matches!(list_head(n), Some("start" | "end")))
                        .filter_map(node_xy)
                    {
                        size[0] = size[0].max(x.abs() + half);
                        size[1] = size[1].max(y.abs() + half);
                    }
                }
            }
            for polygon in children(pad, "primitives").flat_map(|p| children(p, "gr_poly")) {
                let half = children(polygon, "width")
                    .next()
                    .and_then(|w| w.get(1))
                    .and_then(atom_str)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or_default()
                    * 0.5;
                let size = result.entry((fi, pi)).or_insert([0.0_f64; 2]);
                for (x, y) in children(polygon, "pts").flatten().filter_map(node_xy) {
                    size[0] = size[0].max(x.abs() + half);
                    size[1] = size[1].max(y.abs() + half);
                }
            }
        }
    }
    result
}

pub(super) fn extract_pad_rots_from_cst(root: Option<&Node>) -> Vec<Vec<f64>> {
    let Some(Node::List { items, .. }) = root else {
        return Vec::new();
    };
    items
        .iter()
        .filter(|n| list_head(n) == Some("footprint"))
        .map(|fp_node| {
            let Node::List {
                items: children, ..
            } = fp_node
            else {
                return Vec::new();
            };
            children
                .iter()
                .filter(|c| list_head(c) == Some("pad"))
                .map(|pad_node| {
                    let Node::List { items: p_items, .. } = pad_node else {
                        return 0.0;
                    };
                    p_items
                        .iter()
                        .find_map(|sub| {
                            if list_head(sub) != Some("at") {
                                return None;
                            }
                            let Node::List { items: a_items, .. } = sub else {
                                return None;
                            };
                            a_items
                                .get(3)
                                .and_then(atom_str)
                                .and_then(|s| s.parse::<f64>().ok())
                        })
                        .unwrap_or(0.0)
                })
                .collect()
        })
        .collect()
}

pub(super) enum PadNet {
    Quoted(String),
    LegacyName(String),
}

pub(super) fn extract_pad_nets_from_cst(root: Option<&Node>) -> Vec<Vec<Option<PadNet>>> {
    let Some(Node::List { items, .. }) = root else {
        return Vec::new();
    };
    items
        .iter()
        .filter(|n| list_head(n) == Some("footprint"))
        .map(|fp_node| {
            let Node::List {
                items: children, ..
            } = fp_node
            else {
                return Vec::new();
            };
            children
                .iter()
                .filter(|c| list_head(c) == Some("pad"))
                .map(|pad_node| {
                    let Node::List { items: p_items, .. } = pad_node else {
                        return None;
                    };
                    p_items.iter().find_map(|sub| {
                        if list_head(sub) != Some("net") {
                            return None;
                        }
                        let Node::List { items: n_items, .. } = sub else {
                            return None;
                        };
                        // KiCad 10: (net "NetName"); KiCad 8/9: (net 3 "NetName")
                        if n_items.len() == 2 {
                            match &n_items[1] {
                                Node::Atom {
                                    atom: Atom::Quoted(name),
                                    ..
                                } => Some(PadNet::Quoted(name.clone())),
                                other => atom_str(other).map(|s| PadNet::LegacyName(s.to_owned())),
                            }
                        } else if n_items.len() >= 3 {
                            atom_str(&n_items[2]).map(|s| PadNet::LegacyName(s.to_owned()))
                        } else {
                            None
                        }
                    })
                })
                .collect()
        })
        .collect()
}

pub(super) fn pad_half_extents(pads: &[Pad]) -> (f64, f64) {
    let (mx, my) = pads.iter().fold((0.5f64, 0.5f64), |(mx, my), p| {
        (
            mx.max(p.local_x.abs() + 0.5 * p.size_x),
            my.max(p.local_y.abs() + 0.5 * p.size_y),
        )
    });
    (mx, my)
}

pub(super) const EDGE_SAGITTA_MM: f64 = 0.001;
/// Retained copper can leave a lane with no room to spare, so its chords
/// must stay well inside KiCad's 0.0005 mm clearance tolerance.
pub(super) const COPPER_SAGITTA_MM: f64 = 0.0001;

/// Approximate a three-point arc by chords with about this sagitta.
/// Preserve exact endpoints so closed-contour parity still works.
pub(super) fn append_arc(
    cuts: &mut Vec<(f64, f64, f64, f64)>,
    sagitta: f64,
    a: (f64, f64),
    m: (f64, f64),
    b: (f64, f64),
) {
    use std::f64::consts::TAU;
    let (x, y) = (m.0 - a.0, m.1 - a.1);
    let (u, v) = (b.0 - a.0, b.1 - a.1);
    let det = 2. * (x * v - y * u);
    if det.abs() < 1e-12 {
        cuts.push((a.0, a.1, b.0, b.1));
        return;
    }
    let (s, t) = (x * x + y * y, u * u + v * v);
    let cx = a.0 + (s * v - t * y) / det;
    let cy = a.1 + (t * x - s * u) / det;
    let radius = (a.0 - cx).hypot(a.1 - cy);
    let start = (a.1 - cy).atan2(a.0 - cx);
    let mut sweep = ((b.1 - cy).atan2(b.0 - cx) - start).rem_euclid(TAU);
    if det < 0. {
        sweep -= TAU;
    }
    // r * (1 - cos(theta/2)) <= r * theta² / 8.
    let steps = ((sweep.abs() * (radius / (8. * sagitta)).sqrt()).ceil() as usize).clamp(2, 8192);
    let mut prev = a;
    for i in 1..=steps {
        let angle = start + sweep * i as f64 / steps as f64;
        let next = if i == steps {
            b
        } else {
            (cx + radius * angle.cos(), cy + radius * angle.sin())
        };
        cuts.push((prev.0, prev.1, next.0, next.1));
        prev = next;
    }
}

pub(super) fn extract_outline(ast: &kiutils_kicad::PcbAst) -> Option<Rect> {
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;

    for g in &ast.graphics {
        if g.layer.as_deref() != Some("Edge.Cuts") {
            continue;
        }
        if g.token == "gr_circle"
            && let (Some([cx, cy]), Some([u, v])) = (g.center, g.end)
        {
            let r = (u - cx).hypot(v - cy);
            x0 = x0.min(cx - r);
            y0 = y0.min(cy - r);
            x1 = x1.max(cx + r);
            y1 = y1.max(cy + r);
            continue;
        }
        for pt in [g.start, g.end, g.center].into_iter().flatten() {
            x0 = x0.min(pt[0]);
            y0 = y0.min(pt[1]);
            x1 = x1.max(pt[0]);
            y1 = y1.max(pt[1]);
        }
    }

    (x0.is_finite() && x1 > x0 && y1 > y0).then_some(Rect { x0, y0, x1, y1 })
}

pub(super) fn extract_outline_from_cst(root: Option<&Node>) -> Option<Rect> {
    let Node::List { items, .. } = root? else {
        return None;
    };
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;

    for node in items {
        if list_head(node) != Some("gr_poly") {
            continue;
        }
        let Node::List { items: g_items, .. } = node else {
            continue;
        };
        let is_edge = g_items.iter().any(|sub| {
            list_head(sub) == Some("layer")
                && matches!(sub, Node::List { items, .. } if items.get(1).and_then(atom_str) == Some("Edge.Cuts"))
        });
        if !is_edge {
            continue;
        }
        for sub in g_items {
            if list_head(sub) == Some("pts")
                && let Node::List { items: pts, .. } = sub
            {
                for pt in pts {
                    if list_head(pt) == Some("xy")
                        && let Some((x, y)) = node_xy(pt)
                    {
                        x0 = x0.min(x);
                        y0 = y0.min(y);
                        x1 = x1.max(x);
                        y1 = y1.max(y);
                    }
                }
            }
        }
    }

    (x0.is_finite() && x1 > x0 && y1 > y0).then_some(Rect { x0, y0, x1, y1 })
}

pub(super) fn fallback_outline(footprints: &[Footprint]) -> Rect {
    if footprints.is_empty() {
        return Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 100.0,
            y1: 100.0,
        };
    }
    let (x0, y0, x1, y1) = footprints.iter().fold(
        (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |(x0, y0, x1, y1), fp| {
            let b = fp.world_bbox(2.0);
            (x0.min(b.x0), y0.min(b.y0), x1.max(b.x1), y1.max(b.y1))
        },
    );
    Rect { x0, y0, x1, y1 }
}
