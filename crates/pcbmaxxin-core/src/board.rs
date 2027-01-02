use std::collections::{HashMap, HashSet};
use std::path::Path;

use kiutils_kicad::{PcbDocument, PcbFile};
use kiutils_sexpr::{Atom, Node, Span};
use serde::{Deserialize, Serialize};

use crate::CoreError;
use crate::geometry::{rounded_box_sdf, segment_segment_distance};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Front,
    Back,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    pub fn width(self) -> f64 {
        (self.x1 - self.x0).max(0.0)
    }

    pub fn height(self) -> f64 {
        (self.y1 - self.y0).max(0.0)
    }

    pub fn center(self) -> (f64, f64) {
        (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))
    }

    pub fn overlap_area(self, other: Self) -> f64 {
        let ox = (self.x1.min(other.x1) - self.x0.max(other.x0)).max(0.0);
        let oy = (self.y1.min(other.y1) - self.y0.max(other.y0)).max(0.0);
        ox * oy
    }

    pub fn intersect(self, other: Self) -> Option<Self> {
        let rect = Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        };
        (rect.x0 < rect.x1 && rect.y0 < rect.y1).then_some(rect)
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopperLayer {
    pub id: i32,
    pub name: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Net {
    pub id: u32,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pad {
    pub name: String,
    pub local_x: f64,
    pub local_y: f64,
    pub size_x: f64,
    pub size_y: f64,
    /// Radius of the Minkowski disk for circles, ovals and rounded rectangles.
    #[serde(default)]
    pub corner_radius: f64,
    #[serde(default)]
    pub heatsink: bool,
    #[serde(default)]
    pub mask_margin: f64,
    /// A footprint can carry an SMD land on the opposite face.
    #[serde(default)]
    pub copper_side: Option<Side>,
    #[serde(default)]
    pub clearance: f64,
    /// Conservative local obstacle extents, separate from a custom pad's
    /// conductive anchor. Never infer contact from a polygon bounding box.
    #[serde(default)]
    pub polygon_half_size: [f64; 2],
    /// KiCad absolute world rotation of the pad in degrees (3rd arg of `(pad ... (at x y [rot]))`, default 0).
    #[serde(default)]
    pub rot_deg: f64,
    pub net_id: u32,
    pub thru_hole: bool,
}

/// Copper face attachment of a pad, resolved against its parent footprint's side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadCopper {
    Through,
    Smd(Side),
}

impl Pad {
    /// World-space bounding `(width, height)` of the pad using its exact KiCad world rotation.
    pub fn world_size(&self) -> (f64, f64) {
        let rad = self.rot_deg.to_radians();
        let rc = rad.cos().abs();
        let rs = rad.sin().abs();
        (
            self.size_x * rc + self.size_y * rs,
            self.size_x * rs + self.size_y * rc,
        )
    }

    /// Resolve whether this pad is through-hole or SMD on a specific copper face.
    pub fn copper(&self, footprint_side: Side) -> PadCopper {
        if self.thru_hole {
            PadCopper::Through
        } else {
            PadCopper::Smd(self.copper_side.unwrap_or(footprint_side))
        }
    }

    /// Signed distance from `p` to this rotated rounded-rectangle pad centered at `center`.
    pub fn sdf_from_center(&self, center: (f64, f64), p: (f64, f64)) -> f64 {
        let (sin, cos) = self.rot_deg.to_radians().sin_cos();
        let (x, y) = (p.0 - center.0, p.1 - center.1);
        rounded_box_sdf(
            cos * x - sin * y,
            sin * x + cos * y,
            self.size_x * 0.5,
            self.size_y * 0.5,
            self.corner_radius,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Footprint {
    pub index: usize,
    pub refdes: String,
    pub value: String,
    pub lib_id: String,
    pub side: Side,
    pub x: f64,
    pub y: f64,
    pub rot_deg: f64,
    #[serde(default)]
    pub locked: bool,
    /// Half-extents in footprint-local frame (from courtyard CST or pad extents).
    pub half_w: f64,
    pub half_h: f64,
    pub pads: Vec<Pad>,
}

impl Footprint {
    /// Update footprint rotation and shift each pad's absolute KiCad world rotation by the same delta.
    pub fn set_rotation(&mut self, rot_deg: f64) {
        let delta = rot_deg - self.rot_deg;
        self.rot_deg = rot_deg;
        if delta.abs() > 1e-9 {
            for pad in &mut self.pads {
                pad.rot_deg = (pad.rot_deg + delta).rem_euclid(360.0);
            }
        }
    }
    /// World-space AABB accounting for rotation and optional courtyard margin.
    pub fn world_bbox(&self, margin_mm: f64) -> Rect {
        let rad = self.rot_deg.to_radians();
        let c = rad.cos().abs();
        let s = rad.sin().abs();
        let hw = self.half_w * c + self.half_h * s + margin_mm;
        let hh = self.half_w * s + self.half_h * c + margin_mm;
        Rect {
            x0: self.x - hw,
            y0: self.y - hh,
            x1: self.x + hw,
            y1: self.y + hh,
        }
    }

    /// World-space coordinates of a pad on this footprint (KiCad Y-down, CCW positive).
    pub fn pad_world_pos(&self, pad: &Pad) -> (f64, f64) {
        let rad = self.rot_deg.to_radians();
        let c = rad.cos();
        let s = rad.sin();
        let wx = self.x + pad.local_x * c + pad.local_y * s;
        let wy = self.y - pad.local_x * s + pad.local_y * c;
        (wx, wy)
    }
    /// Signed distance from world point `p` to `pad` on this footprint.
    pub fn pad_sdf(&self, pad: &Pad, p: (f64, f64)) -> f64 {
        pad.sdf_from_center(self.pad_world_pos(pad), p)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackSegment {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub width: f64,
    pub layer: String,
    pub net_id: u32,
}

impl TrackSegment {
    pub fn length(&self) -> f64 {
        (self.x1 - self.x0).hypot(self.y1 - self.y0)
    }

    pub fn ends(&self) -> ((f64, f64), (f64, f64)) {
        ((self.x0, self.y0), (self.x1, self.y1))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Via {
    pub x: f64,
    pub y: f64,
    pub size: f64,
    pub drill: f64,
    pub net_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeepoutZone {
    pub rect: Rect,
    pub layers: Vec<String>,
    pub no_tracks: bool,
    pub no_vias: bool,
    #[serde(default)]
    contours: Vec<Vec<(f64, f64)>>,
}

impl KeepoutZone {
    /// A disk must be entirely outside a keepout. Interior cutouts are
    /// usable; a board-wide guard ring is not a board-wide obstacle.
    pub fn intersects_disk(&self, x: f64, y: f64, radius: f64) -> bool {
        if self.contours.is_empty() {
            let dx = (self.rect.x0 - x).max(x - self.rect.x1).max(0.);
            let dy = (self.rect.y0 - y).max(y - self.rect.y1).max(0.);
            return dx.hypot(dy) <= radius;
        }
        !matches!(
            disk_location(&self.contours, x, y, radius),
            DiskLocation::Outside
        )
    }

    pub fn matches_layer(&self, layer: &str) -> bool {
        self.layers.is_empty()
            || self.layers.iter().any(|s| {
                s == layer || s == "*.Cu" || (s == "F&B.Cu" && matches!(layer, "F.Cu" | "B.Cu"))
            })
    }

    /// A swept track or via must stay outside a keepout. Testing only the
    /// endpoints misses a diagonal step that clips a corner between cells.
    pub fn intersects_segment(&self, a: (f64, f64), b: (f64, f64), radius: f64) -> bool {
        if self.contours.is_empty() {
            let r = &self.rect;
            let inside = |p: (f64, f64)| p.0 >= r.x0 && p.0 <= r.x1 && p.1 >= r.y0 && p.1 <= r.y1;
            if inside(a) || inside(b) {
                return true;
            }
            return [
                ((r.x0, r.y0), (r.x1, r.y0)),
                ((r.x1, r.y0), (r.x1, r.y1)),
                ((r.x1, r.y1), (r.x0, r.y1)),
                ((r.x0, r.y1), (r.x0, r.y0)),
            ]
            .into_iter()
            .any(|(c, d)| segment_segment_distance(a, b, c, d) <= radius);
        }
        if matches!(
            disk_location(&self.contours, a.0, a.1, 0.),
            DiskLocation::Inside
        ) || matches!(
            disk_location(&self.contours, b.0, b.1, 0.),
            DiskLocation::Inside
        ) {
            return true;
        }
        self.contours.iter().any(|ring| {
            ring.iter()
                .zip(ring.iter().cycle().skip(1))
                .any(|(&c, &d)| segment_segment_distance(a, b, c, d) <= radius)
        })
    }
}

/// Copper artwork requires electrical clearance. Mask graphics instead
/// expose copper underneath their stroke, including rounded line caps.
pub enum Artwork {
    Copper(Rect),
    // A footprint can explicitly allow a common mask opening over its
    // jumper lands. The window still excludes drills in that case.
    Window {
        bounds: Rect,
        owner: Option<u32>,
    },
    Aperture {
        start: (f64, f64),
        end: (f64, f64),
        radius: f64,
    },
}

/// Extracted PCB IR backed by a lossless `kiutils_kicad::PcbDocument`.
#[derive(Debug, Clone)]
pub struct Board {
    pub doc: PcbDocument,
    pub outline: Rect,
    /// Raw `Edge.Cuts` line segments `(x0, y0, x1, y1)` for non-rectangular board cutouts.
    pub edge_cuts: Vec<(f64, f64, f64, f64)>,
    pub copper_layers: Vec<CopperLayer>,
    pub nets: Vec<Net>,
    pub net_name_by_id: HashMap<u32, String>,
    /// Nets with copper zones of any size, including local pad heatsinks.
    pub copper_zone_nets: HashSet<u32>,
    /// Plane-sized zones only. Excludes keepouts and teardrops.
    pub zone_layers_by_net: HashMap<u32, Vec<String>>,
    /// Intended pours. Only KiCad's refill can confirm actual plane connectivity.
    pub pours: HashMap<u32, Vec<Pour>>,
    /// Board-level and footprint-level keepout zones (world coordinates).
    pub keepouts: Vec<KeepoutZone>,
    pub footprints: Vec<Footprint>,
    pub segments: Vec<TrackSegment>,
    pub vias: Vec<Via>,
    copper_edit: CopperEdit,
    appended_segments: Vec<TrackSegment>,
    appended_vias: Vec<Via>,
}

#[derive(Clone, Debug)]
enum CopperEdit {
    Keep,
    Strip,
    Selected(std::collections::HashSet<usize>),
}

impl CopperEdit {
    fn removes(&self, node: &Node) -> bool {
        match self {
            Self::Keep => false,
            Self::Strip => true,
            Self::Selected(offsets) => offsets.contains(&node_span(node).start),
        }
    }
}

/// Selected indices of original straight segments and vias to strip from a board.
#[derive(Default, Clone, PartialEq, Eq)]
pub struct CopperSelection {
    pub segments: std::collections::HashSet<usize>,
    pub vias: std::collections::HashSet<usize>,
}

impl CopperSelection {
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty() && self.vias.is_empty()
    }
}

/// Maximum legal net ID. `0` is unconnected and `u32::MAX` is reserved as the
/// routing grid's obstacle wall sentinel.
pub const MAX_NET_ID: u32 = u32::MAX - 1;

fn parse_net_code(code: i32) -> Option<u32> {
    u32::try_from(code).ok().filter(|&id| id <= MAX_NET_ID)
}

fn net_code_to_id(code: i32) -> Result<u32, CoreError> {
    parse_net_code(code).ok_or_else(|| CoreError::Board(format!("invalid KiCad net code: {code}")))
}

fn next_net_id(next: &mut u32) -> Option<u32> {
    let id = *next;
    if id == 0 || id > MAX_NET_ID {
        return None;
    }
    *next = id.saturating_add(1);
    Some(id)
}

fn alloc_net_id(next: &mut u32) -> Result<u32, CoreError> {
    next_net_id(next).ok_or_else(|| CoreError::Board("net ID space exhausted".into()))
}

impl Board {
    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let doc = PcbFile::read(path)?;
        Self::from_doc(doc)
    }

    pub fn from_doc(doc: PcbDocument) -> Result<Self, CoreError> {
        let ast = doc.ast();
        if let Some(Node::List { items, .. }) = doc.cst().nodes.first()
            && items.iter().any(|n| list_head(n) == Some("module"))
        {
            return Err(CoreError::Board(
                "legacy KiCad module syntax: save a copy in KiCad 8 or later before routing".into(),
            ));
        }

        let copper_layers: Vec<CopperLayer> = ast
            .layers
            .iter()
            .filter_map(|l| {
                let name = l.name.as_deref()?;
                if !name.ends_with(".Cu") {
                    return None;
                }
                Some(CopperLayer {
                    id: l.ordinal.unwrap_or(0),
                    name: name.to_owned(),
                    kind: l.layer_type.clone().unwrap_or_else(|| "signal".into()),
                })
            })
            .collect();

        let mut nets = Vec::new();
        let mut net_id_by_name: HashMap<String, u32> = HashMap::new();
        let mut quoted_top_level_nets: Vec<String> = Vec::new();
        // Read top-level (net ...) declarations from the CST because kiutils_kicad
        // strips quotes when parsing codes, turning KiCad 10 `(net "123")` into code 123.
        if let Some(Node::List { items, .. }) = doc.cst().nodes.first() {
            for net_node in children(items, "net") {
                match net_node.get(1) {
                    Some(Node::Atom {
                        atom: Atom::Quoted(name),
                        ..
                    }) => {
                        if !name.is_empty() {
                            quoted_top_level_nets.push(name.clone());
                        }
                    }
                    Some(Node::Atom {
                        atom: Atom::Symbol(tok),
                        ..
                    }) => {
                        if let Ok(code) = tok.parse::<i32>() {
                            let id = net_code_to_id(code)?;
                            let name = net_node
                                .get(2)
                                .and_then(atom_str)
                                .unwrap_or_default()
                                .to_owned();
                            if !name.is_empty() {
                                net_id_by_name.insert(name.clone(), id);
                            }
                            nets.push(Net { id, name });
                        } else {
                            let digits = tok.strip_prefix('-').unwrap_or(tok);
                            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                                return Err(CoreError::Board(format!(
                                    "invalid KiCad net code: {tok}"
                                )));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut next_net_id: u32 = nets
            .iter()
            .map(|n| n.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let mut intern_net = |name: &str| -> Result<u32, CoreError> {
            if name.is_empty() {
                return Ok(0);
            }
            if let Some(&id) = net_id_by_name.get(name) {
                return Ok(id);
            }
            let id = alloc_net_id(&mut next_net_id)?;
            net_id_by_name.insert(name.to_owned(), id);
            nets.push(Net {
                id,
                name: name.to_owned(),
            });
            Ok(id)
        };
        for name in quoted_top_level_nets {
            intern_net(&name)?;
        }

        // Extract per-footprint courtyard extents and KiCad 10 string pad nets from the lossless CST.
        let cst_courtyards = extract_courtyards_from_cst(doc.cst().nodes.first());
        let cst_pad_nets = extract_pad_nets_from_cst(doc.cst().nodes.first());
        let cst_pad_rots = extract_pad_rots_from_cst(doc.cst().nodes.first());
        let custom = custom_pad_bounds(doc.cst().nodes.first());
        // The PCB AST exposes pad overrides but not the footprint default.
        let local_clearances: Vec<Option<f64>> = match doc.cst().nodes.first() {
            Some(Node::List { items, .. }) => children(items, "footprint")
                .map(|fp| {
                    let value = children(fp, "clearance").next()?.get(1)?;
                    atom_str(value)?.parse().ok()
                })
                .collect(),
            _ => Vec::new(),
        };

        let mut footprints = Vec::with_capacity(ast.footprints.len());
        for (index, fp) in ast.footprints.iter().enumerate() {
            let [x, y] = fp.at.unwrap_or([0.0, 0.0]);
            let rot_deg = fp.rotation.unwrap_or(0.0);
            let side = match fp.layer.as_deref() {
                Some("B.Cu") => Side::Back,
                _ => Side::Front,
            };
            let fp_clearance = local_clearances.get(index).copied().flatten();
            let fp_cst_nets = cst_pad_nets.get(index);
            let fp_cst_rots = cst_pad_rots.get(index);
            let mut pads = Vec::with_capacity(fp.pads.len());
            for (pad_idx, p) in fp
                .pads
                .iter()
                .enumerate()
                // Paste stencil apertures inside exposed pads have no copper.
                // Keep the original CST index and retain mechanical drills.
                .filter(|(_, p)| {
                    p.drill.is_some()
                        || p.layers.is_empty()
                        || p.layers.iter().any(|layer| layer.ends_with(".Cu"))
                })
            {
                let [local_x, local_y] = p.at.unwrap_or([0.0, 0.0]);
                let [size_x, size_y] = p.size.unwrap_or([0.5, 0.5]);
                let pad_rot = fp_cst_rots
                    .and_then(|v| v.get(pad_idx).copied())
                    .unwrap_or(0.0);
                let thru_hole = matches!(
                    p.pad_type.as_deref(),
                    Some("thru_hole") | Some("np_thru_hole")
                );
                let cst_net = fp_cst_nets.and_then(|v| v.get(pad_idx)).and_then(Option::as_ref);
                let net_id = if let Some(PadNet::Quoted(name)) = cst_net {
                    intern_net(name)?
                } else if let Some(code) = p.net.as_ref().and_then(|n| n.code) {
                    net_code_to_id(code)?
                } else if let Some(name) = p.net.as_ref().and_then(|n| n.name.as_deref()) {
                    intern_net(name)?
                } else if let Some(PadNet::LegacyName(name)) = cst_net {
                    intern_net(name)?
                } else {
                    0
                };
                pads.push(Pad {
                    name: p.number.clone().unwrap_or_default(),
                    local_x,
                    local_y,
                    size_x,
                    size_y,
                    corner_radius: size_x.min(size_y)
                        * match p.shape.as_deref() {
                            Some("circle" | "oval") => 0.5,
                            Some("roundrect") => p.roundrect_rratio.unwrap_or(0.0).clamp(0.0, 0.5),
                            _ => 0.0,
                        },
                    heatsink: p.property.as_deref() == Some("pad_prop_heatsink"),
                    mask_margin: p.solder_mask_margin.unwrap_or_default(),
                    copper_side: p.layers.iter().find_map(|l| match l.as_str() {
                        "F.Cu" => Some(Side::Front),
                        "B.Cu" => Some(Side::Back),
                        _ => None,
                    }),
                    clearance: p.clearance.or(fp_clearance).unwrap_or_default(),
                    polygon_half_size: custom
                        .get(&(index, pad_idx))
                        .copied()
                        .unwrap_or_default(),
                    rot_deg: pad_rot,
                    net_id,
                    thru_hole,
                });
            }

            let (half_w, half_h) = cst_courtyards
                .get(index)
                .copied()
                .flatten()
                .unwrap_or_else(|| pad_half_extents(&pads));

            footprints.push(Footprint {
                index,
                refdes: fp
                    .reference
                    .clone()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("FP{index}")),
                value: fp.value.clone().unwrap_or_default(),
                lib_id: fp.lib_id.clone().unwrap_or_default(),
                side,
                x,
                y,
                rot_deg,
                locked: fp.locked,
                half_w,
                half_h,
                pads,
            });
        }

        // The AST exposes only numeric segment and via nets. KiCad 10 stores
        // quoted names (including names that look like numbers) instead.
        let mut route_nets = |kind: &str| -> Result<Vec<Option<u32>>, CoreError> {
            let Some(Node::List { items, .. }) = doc.cst().nodes.first() else {
                return Ok(Vec::new());
            };
            let mut out = Vec::new();
            for object in children(items, kind) {
                let net = match children(object, "net").next().and_then(|n| n.get(1)) {
                    Some(Node::Atom {
                        atom: Atom::Quoted(name),
                        ..
                    }) => Some(intern_net(name)?),
                    _ => None,
                };
                out.push(net);
            }
            Ok(out)
        };
        let segment_nets = route_nets("segment")?;
        let via_nets = route_nets("via")?;
        let net_name_by_id: HashMap<u32, String> =
            nets.iter().map(|n| (n.id, n.name.clone())).collect();
        let (copper_zone_nets, zone_layers_by_net, pours) =
            extract_zone_layers_from_cst(doc.cst().nodes.first(), &net_id_by_name)?;
        let keepouts = extract_keepouts_from_cst(doc.cst().nodes.first());

        let mut segments = Vec::with_capacity(ast.segments.len());
        for (i, s) in ast.segments.iter().enumerate() {
            let (Some([x0, y0]), Some([x1, y1])) = (s.start, s.end) else {
                continue;
            };
            let net_id = match segment_nets.get(i).copied().flatten() {
                Some(id) => id,
                None => net_code_to_id(s.net.unwrap_or(0))?,
            };
            segments.push(TrackSegment {
                x0,
                y0,
                x1,
                y1,
                width: s.width.unwrap_or(0.15),
                layer: s.layer.clone().unwrap_or_else(|| "F.Cu".into()),
                net_id,
            });
        }

        let mut vias = Vec::with_capacity(ast.vias.len());
        for (i, v) in ast.vias.iter().enumerate() {
            let Some([x, y]) = v.at else {
                continue;
            };
            let net_id = match via_nets.get(i).copied().flatten() {
                Some(id) => id,
                None => net_code_to_id(v.net.unwrap_or(0))?,
            };
            vias.push(Via {
                x,
                y,
                size: v.size.unwrap_or(0.5),
                drill: v.drill.unwrap_or(0.25),
                net_id,
            });
        }

        let mut edge_cuts = Vec::new();
        for g in ast
            .graphics
            .iter()
            .filter(|g| g.layer.as_deref() == Some("Edge.Cuts"))
        {
            // A circle stores its centre and one rim point, not a start.
            if g.token == "gr_circle"
                && let (Some([cx, cy]), Some([u, v])) = (g.center, g.end)
            {
                let rim = (u, v);
                let opposite = (2. * cx - u, 2. * cy - v);
                let quarter = |s: f64| (cx - s * (v - cy), cy + s * (u - cx));
                append_arc(&mut edge_cuts, EDGE_SAGITTA_MM, rim, quarter(1.), opposite);
                append_arc(&mut edge_cuts, EDGE_SAGITTA_MM, opposite, quarter(-1.), rim);
                continue;
            }
            let (Some([x, y]), Some([u, v])) = (g.start, g.end) else {
                continue;
            };
            // gr_rect stores opposite corners. The diagonal is not a cut.
            if g.token == "gr_rect" {
                edge_cuts.extend([(x, y, u, y), (u, y, u, v), (u, v, x, v), (x, v, x, y)]);
            } else if g.token != "gr_arc" {
                edge_cuts.push((x, y, u, v));
            }
        }
        // PcbGraphic exposes start/end but not the midpoint of a KiCad arc.
        if let Some(Node::List { items, .. }) = doc.cst().nodes.first() {
            // Board-edge connectors can supply part of the actual outline
            // as footprint-local lines and arcs, e.g. a recessed USB port.
            let local = footprints
                .iter()
                .zip(children(items, "footprint"))
                .flat_map(|(fp, nodes)| {
                    children(nodes, "fp_line")
                        .chain(children(nodes, "fp_arc"))
                        .map(move |line| (Some(fp), line))
                });
            // A polygon outline is a closed loop of its points. Without it a
            // circular hole would be the only closed contour on the board.
            for poly in children(items, "gr_poly") {
                let layer = children(poly, "layer")
                    .next()
                    .and_then(|n| n.get(1))
                    .and_then(atom_str);
                if layer != Some("Edge.Cuts") {
                    continue;
                }
                let pts: Vec<_> = children(poly, "pts")
                    .flat_map(|pts| pts.iter().filter(|n| list_head(n) == Some("xy")))
                    .filter_map(node_xy)
                    .collect();
                for (a, b) in pts.iter().zip(pts.iter().cycle().skip(1)) {
                    edge_cuts.push((a.0, a.1, b.0, b.1));
                }
            }
            let global = children(items, "gr_arc").map(|arc| (None, arc));
            for (part, arc) in global.chain(local) {
                let layer = children(arc, "layer")
                    .next()
                    .and_then(|n| n.get(1))
                    .and_then(atom_str);
                if layer != Some("Edge.Cuts") {
                    continue;
                }
                let point = |key| {
                    let (x, y) = arc
                        .iter()
                        .find(|c| list_head(c) == Some(key))
                        .and_then(node_xy)?;
                    Some(part.map_or((x, y), |fp| {
                        let (s, c) = fp.rot_deg.to_radians().sin_cos();
                        (fp.x + x * c + y * s, fp.y - x * s + y * c)
                    }))
                };
                if let (Some(a), Some(b)) = (point("start"), point("end")) {
                    if let Some(m) = point("mid") {
                        append_arc(&mut edge_cuts, EDGE_SAGITTA_MM, a, m, b);
                    } else {
                        edge_cuts.push((a.0, a.1, b.0, b.1));
                    }
                }
            }
        }
        let mut outline = extract_outline(ast)
            .or_else(|| extract_outline_from_cst(doc.cst().nodes.first()))
            .unwrap_or_else(|| fallback_outline(&footprints));
        for &(x, y, _, _) in &edge_cuts {
            outline.x0 = outline.x0.min(x);
            outline.y0 = outline.y0.min(y);
            outline.x1 = outline.x1.max(x);
            outline.y1 = outline.y1.max(y);
        }

        Ok(Self {
            doc,
            outline,
            edge_cuts,
            copper_layers,
            nets,
            net_name_by_id,
            copper_zone_nets,
            zone_layers_by_net,
            pours,
            keepouts,
            footprints,
            segments,
            vias,
            copper_edit: CopperEdit::Keep,
            appended_segments: Vec::new(),
            appended_vias: Vec::new(),
        })
    }

    /// Unnetted artwork in the current placement. A mask graphic opens a
    /// window on the corresponding outer copper layer, not a new terminal.
    pub fn copper_graphics(&self) -> Vec<(String, Artwork)> {
        let Some(Node::List { items, .. }) = self.doc.cst().nodes.first() else {
            return vec![];
        };
        let mut result = Vec::new();
        // The parser keeps only the letter of an escape, so `\n` reads as
        // `n`. Decode each label and its justification from its source;
        // both lists hold the top-level gr_text items in file order.
        let raw = &self.doc.cst().raw;
        let labels = children(items, "gr_text").map(|item| {
            // KiCad 9 also writes `gr_text locked "..."` and bare words.
            let text = item.iter().skip(1).find_map(|n| match n {
                Node::Atom {
                    atom: Atom::Quoted(_),
                    span,
                } => Some(unescape(&raw[span.start + 1..span.end - 1])),
                Node::Atom {
                    atom: Atom::Symbol(s),
                    ..
                } if s != "locked" => Some(s.clone()),
                _ => None,
            });
            let justify: Vec<&str> = children(item, "effects")
                .flat_map(|e| children(e, "justify"))
                .flat_map(|j| j.iter().skip(1).filter_map(atom_str))
                .collect();
            (text, justify)
        });
        let texts = self
            .doc
            .ast()
            .graphics
            .iter()
            .filter(|g| g.token == "gr_text");
        // Copper labels are obstacles too. KiCad's stroke font is
        // proportional; use a conservative rotated box, not text outlines.
        for (g, (text, justify)) in texts.zip(labels) {
            let (Some(layer), Some(text), Some([x, y]), Some([h, w])) =
                (&g.layer, text, g.at, g.font_size)
            else {
                continue;
            };
            if !layer.ends_with(".Cu") {
                continue;
            }
            // Extra lines stack at KiCad's 1.62 spacing. Estimate conservative
            // proportional NewStroke advances instead of 1.4*w for every glyph.
            let lines = text.lines().count().max(1);
            let char_units = |ch: char| match ch {
                'I' | 'i' | 'l' | '1' | '.' | ',' | '!' | '|' | '\'' | ':' | ';' => 0.60,
                'W' | 'M' | 'm' | 'w' | '@' => 1.35,
                c if c.is_ascii_lowercase() => 0.95,
                c if c.is_ascii_uppercase() || c.is_ascii_digit() => 1.05,
                _ => 1.15,
            };
            let max_units = text
                .lines()
                .map(|l| l.chars().map(char_units).sum::<f64>())
                .fold(0.0_f64, f64::max);
            let has_descender = text
                .chars()
                .any(|c| matches!(c, 'g' | 'j' | 'p' | 'q' | 'y' | '_' | ',' | ';'));
            let stroke = g.font_thickness.unwrap_or_default();
            let a = 0.5 * w * max_units + 0.70 * stroke;
            let b = (if has_descender { 0.72 } else { 0.62 }) * h
                + 0.81 * h * (lines - 1) as f64
                + 0.70 * stroke;
            // A justified block starts at the anchor and extends away from
            // it along the text axes; mirrored text runs the other way.
            let has = |word| justify.contains(&word);
            let mut along = (has("left") as i8 - has("right") as i8) as f64;
            if has("mirror") {
                along = -along;
            }
            let down = (has("top") as i8 - has("bottom") as i8) as f64;
            // Strokes and descenders reach past the anchor on its own side.
            let (a_shift, b_shift) = (
                (a - 0.70 * stroke).max(0.),
                (b - 0.3 * h - 0.70 * stroke).max(0.),
            );
            let (s, c) = g.angle.unwrap_or_default().to_radians().sin_cos();
            // On screen, y points down and KiCad angles turn counterclockwise.
            let x = x + along * a_shift * c + down * b_shift * s;
            let y = y - along * a_shift * s + down * b_shift * c;
            let (dx, dy) = (a * c.abs() + b * s.abs(), a * s.abs() + b * c.abs());
            result.push((
                layer.clone(),
                Artwork::Copper(Rect {
                    x0: x - dx,
                    y0: y - dy,
                    x1: x + dx,
                    y1: y + dy,
                }),
            ));
        }
        // Board artwork is already in world space. Footprint artwork
        // must follow the current placement, including the back face.
        let local = self
            .footprints
            .iter()
            .zip(children(items, "footprint"))
            .map(|(fp, nodes)| (Some(fp), nodes));
        for (part, nodes) in local.chain(std::iter::once((None, items.as_slice()))) {
            let (ox, oy, angle) = part.map_or((0., 0., 0.), |fp| (fp.x, fp.y, fp.rot_deg));
            let (sin, cos) = angle.to_radians().sin_cos();
            let world = |(u, v): (f64, f64)| (ox + u * cos + v * sin, oy - u * sin + v * cos);
            for poly in [
                "fp_poly",
                "fp_rect",
                "fp_line",
                "fp_arc",
                "fp_circle",
                "gr_poly",
                "gr_rect",
                "gr_line",
                "gr_arc",
                "gr_circle",
            ]
            .into_iter()
            .flat_map(|key| children(nodes, key))
            {
                let Some(layer) = children(poly, "layer")
                    .next()
                    .and_then(|n| n.get(1))
                    .and_then(atom_str)
                else {
                    continue;
                };
                if !layer.ends_with(".Cu") && !layer.ends_with(".Mask") {
                    continue;
                }
                let half = children(poly, "stroke")
                    .flat_map(|s| children(s, "width"))
                    .chain(children(poly, "width"))
                    .next()
                    .and_then(|w| w.get(1))
                    .and_then(atom_str)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or_default()
                    * 0.5;
                if let Some(side) = layer.strip_suffix(".Mask") {
                    let point = |key| {
                        poly.iter()
                            .find(|c| list_head(c) == Some(key))
                            .and_then(node_xy)
                            .map(world)
                    };
                    let mut aperture = |start, end, radius| {
                        result.push((
                            format!("{side}.Cu"),
                            Artwork::Aperture { start, end, radius },
                        ));
                    };
                    if let (Some(center), Some(end)) = (point("center"), point("end")) {
                        // Reserve the entire disk, including the interior of a stroked ring.
                        aperture(
                            center,
                            center,
                            half + (end.0 - center.0).hypot(end.1 - center.1),
                        );
                        continue;
                    }
                    if !matches!(poly.first().and_then(atom_str), Some("fp_rect" | "gr_rect"))
                        && let (Some(start), Some(end)) = (point("start"), point("end"))
                    {
                        if let Some(mid) = point("mid") {
                            let mut chords = Vec::new();
                            append_arc(&mut chords, EDGE_SAGITTA_MM, start, mid, end);
                            for (x, y, u, v) in chords {
                                aperture((x, y), (u, v), half + 0.001);
                            }
                        } else {
                            aperture(start, end, half);
                        }
                        continue;
                    }
                } else if matches!(
                    poly.first().and_then(atom_str),
                    Some("fp_circle" | "gr_circle" | "fp_arc" | "gr_arc")
                ) {
                    continue;
                }
                let mut bounds = Rect {
                    x0: f64::INFINITY,
                    y0: f64::INFINITY,
                    x1: f64::NEG_INFINITY,
                    y1: f64::NEG_INFINITY,
                };
                let points = children(poly, "pts").flatten().chain(
                    poly.iter()
                        .filter(|n| matches!(list_head(n), Some("start" | "end"))),
                );
                for (u, v) in points.filter_map(node_xy) {
                    let (x, y) = world((u, v));
                    bounds.x0 = bounds.x0.min(x - half);
                    bounds.x1 = bounds.x1.max(x + half);
                    bounds.y0 = bounds.y0.min(y - half);
                    bounds.y1 = bounds.y1.max(y + half);
                }
                if bounds.x0.is_finite() {
                    if let Some(side) = layer.strip_suffix(".Mask") {
                        // Some packages draw their mask openings separately
                        // from the copper land. Its own trace must be able to
                        // reach the terminal. Board logos have no owner.
                        let (x, y) = bounds.center();
                        let owner = part
                            .and_then(|fp| {
                                fp.pads.iter().find(|pad| {
                                    let (u, v) = fp.pad_world_pos(pad);
                                    let front = pad.copper_side.unwrap_or(fp.side) == Side::Front;
                                    (pad.thru_hole || front == (side == "F"))
                                        && (x - u).hypot(y - v) < 1e-5
                                })
                            })
                            .map_or(0, |pad| pad.net_id);
                        let shared = part.is_some()
                            && children(nodes, "attr")
                                .flatten()
                                .any(|n| atom_str(n) == Some("allow_soldermask_bridges"));
                        result.push((
                            format!("{side}.Cu"),
                            Artwork::Window {
                                bounds,
                                owner: (!shared).then_some(owner),
                            },
                        ));
                    } else {
                        result.push((layer.to_owned(), Artwork::Copper(bounds)));
                    }
                }
            }
        }
        result
    }

    /// Stackup of an outer trace and its immediately adjacent copper layer.
    /// Reject composite substrates instead of silently choosing one ply.
    pub fn microstrip(&self, layer: &str) -> Option<crate::electrical::Microstrip> {
        let Some(Node::List { items, .. }) = self.doc.cst().nodes.first() else {
            return None;
        };
        let setup = children(items, "setup").next()?;
        let stack = children(setup, "stackup").next()?;
        let mut layers: Vec<_> = children(stack, "layer").collect();
        match layer {
            "F.Cu" => {}
            "B.Cu" => layers.reverse(),
            _ => return None,
        }
        let start = layers
            .iter()
            .position(|row| row.get(1).and_then(atom_str) == Some(layer))?;
        let [trace, substrate, plane] = layers.get(start..start + 3)? else {
            return None;
        };
        let field = |row, key| {
            let mut fields = children(row, key);
            let value = fields.next()?.get(1).and_then(atom_str)?;
            fields.next().is_none().then_some(value)
        };
        if field(trace, "type")? != "copper"
            || field(plane, "type")? != "copper"
            || !matches!(field(substrate, "type")?, "core" | "prepreg")
        {
            return None;
        }
        Some(crate::electrical::Microstrip {
            layer: layer.into(),
            adjacent: atom_str(plane.get(1)?)?.into(),
            thickness_mm: field(trace, "thickness")?.parse().ok()?,
            height_mm: field(substrate, "thickness")?.parse().ok()?,
            epsilon_r: field(substrate, "epsilon_r")?.parse().ok()?,
        })
    }

    /// Read individual copper islands, not the zone outline. These polygons are
    /// valid only for the board as last refilled and saved by KiCad.
    pub fn saved_fills(&self) -> Vec<(String, Pour)> {
        let Some(Node::List { items, .. }) = self.doc.cst().nodes.first() else {
            return vec![];
        };
        let mut fills = vec![];
        for zone in children(items, "zone") {
            let Some(name) = children(zone, "net_name")
                .chain(children(zone, "net"))
                .find_map(|args| args.get(1).and_then(atom_str))
            else {
                continue;
            };
            let id = zone_id(zone);
            let rules = zone_rules(zone);
            for polygon in children(zone, "filled_polygon") {
                let layer = children(polygon, "layer")
                    .chain(children(zone, "layer"))
                    .find_map(|args| args.get(1).and_then(atom_str));
                let Some(layer) = layer else {
                    continue;
                };
                let contours: Vec<_> = children(polygon, "pts")
                    .map(|nodes| {
                        nodes
                            .iter()
                            .filter(|n| list_head(n) == Some("xy"))
                            .filter_map(node_xy)
                            .collect::<Vec<_>>()
                    })
                    .filter(|ring| ring.len() >= 3)
                    .collect();
                if !contours.is_empty() {
                    fills.push((
                        name.to_owned(),
                        Pour {
                            zone_id: id.map(str::to_owned),
                            layer: layer.to_owned(),
                            priority: 0,
                            rules,
                            contours,
                        },
                    ));
                }
            }
        }
        fills
    }

    /// Match a KiCad isolated-copper finding on a freshly refilled board.
    /// Its position is the first outline vertex, not a point in the fill.
    /// Skip ambiguous, multilayer and multi-contour zones.
    pub fn zone_remnant(&self, name: &str, layer: &str, anchor: (f64, f64)) -> Option<ZoneRemnant> {
        let Node::List { items, .. } = self.doc.cst().nodes.first()? else {
            return None;
        };
        let mut matches = children(items, "zone").filter(|zone| {
            let net = children(zone, "net_name")
                .chain(children(zone, "net"))
                .find_map(|args| args.get(1).and_then(atom_str));
            let side = children(zone, "layer").find_map(|args| args.get(1).and_then(atom_str));
            net == Some(name)
                && side == Some(layer)
                && children(zone, "keepout").next().is_none()
                && children(zone, "polygon")
                    .flat_map(|p| children(p, "pts"))
                    .filter_map(|pts| pts.iter().find_map(node_xy))
                    .any(|p| (anchor.0 - p.0).hypot(anchor.1 - p.1) <= 1e-6)
        });
        let zone = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        fn ring(nodes: &[Node]) -> Option<Vec<(f64, f64)>> {
            let mut rings = children(nodes, "pts");
            let points = rings
                .next()?
                .iter()
                .skip(1)
                .map(node_xy)
                .collect::<Option<Vec<_>>>()?;
            (rings.next().is_none() && points.len() >= 3).then_some(points)
        }
        let mut outlines = children(zone, "polygon");
        let outline = ring(outlines.next()?)?;
        let mut fills = children(zone, "filled_polygon");
        let fill = ring(fills.next()?)?;
        (outlines.next().is_none() && fills.next().is_none())
            .then_some(ZoneRemnant { outline, fill })
    }

    /// Refresh the fill marker and polygons from KiCad's checked copy of this
    /// exact export. Keep the source version, tracks, rule areas and outlines.
    pub fn with_checked_fills(&self, checked: &Board) -> Result<Vec<u8>, CoreError> {
        fn zones(board: &Board) -> Result<HashMap<&str, &Node>, CoreError> {
            let mut zones = HashMap::new();
            let Some(Node::List { items, .. }) = board.doc.cst().nodes.first() else {
                return Err(CoreError::Board("missing board".into()));
            };
            if children(items, "footprint")
                .flat_map(|fp| children(fp, "zone"))
                .any(|zone| children(zone, "keepout").next().is_none())
            {
                return Err(CoreError::Board(
                    "regional export cannot refresh footprint copper zones".into(),
                ));
            }
            for zone in items.iter().filter(|n| list_head(n) == Some("zone")) {
                let Node::List { items, .. } = zone else {
                    unreachable!()
                };
                if children(items, "keepout").next().is_some() {
                    continue;
                }
                let id = zone_id(items)
                    .ok_or_else(|| CoreError::Board("missing zone identity".into()))?;
                if zones.insert(id, zone).is_some() {
                    return Err(CoreError::Board("duplicate zone identity".into()));
                }
            }
            Ok(zones)
        }
        fn polygons(zone: &Node) -> impl Iterator<Item = Span> {
            let Node::List { items, .. } = zone else {
                unreachable!()
            };
            items
                .iter()
                .filter(|n| list_head(n) == Some("filled_polygon"))
                .map(node_span)
        }
        let source = self.doc.cst().to_lossless_string();
        let filled = checked.doc.cst().to_lossless_string();
        let mut refreshed = zones(checked)?;
        let mut edits = Vec::new();
        for (id, zone) in zones(self)? {
            let replacement = refreshed
                .remove(id)
                .ok_or_else(|| CoreError::Board("unmatched refilled zone".into()))?;
            for span in polygons(zone) {
                edits.push((span.start, span.end, String::new()));
            }
            let mut insert = String::new();
            // KiCad stores IsFilled separately from the cached polygons.
            // Keep the original thermal, hatch and island settings intact.
            let Node::List { items: fresh, .. } = replacement else {
                unreachable!()
            };
            let Node::List {
                items: original, ..
            } = zone
            else {
                unreachable!()
            };
            let filled_now = children(fresh, "fill")
                .next()
                .and_then(|f| f.get(1))
                .and_then(atom_str)
                == Some("yes");
            if let Some(fields) = children(original, "fill").next() {
                let marker = fields
                    .get(1)
                    .filter(|n| matches!(atom_str(n), Some("yes" | "no")));
                if filled_now != (marker.and_then(atom_str) == Some("yes")) {
                    if let Some(node) = marker {
                        let span = node_span(node);
                        edits.push((
                            span.start,
                            span.end,
                            if filled_now {
                                "yes".to_owned()
                            } else {
                                String::new()
                            },
                        ));
                    } else {
                        let at = node_span(&fields[0]).end;
                        edits.push((at, at, " yes".to_owned()));
                    }
                }
            } else if filled_now {
                insert.push_str("\n\t\t(fill yes)");
            }
            for span in polygons(replacement) {
                insert.push_str("\n\t\t");
                insert.push_str(&filled[span.start..span.end]);
            }
            let at = node_span(zone).end - 1;
            edits.push((at, at, insert));
        }
        if !refreshed.is_empty() {
            return Err(CoreError::Board("unexpected refilled zone".into()));
        }
        edits.sort_by_key(|e| e.0);
        let mut out = Vec::new();
        let mut from = 0;
        for (start, end, replace) in edits {
            out.extend_from_slice(&source.as_bytes()[from..start]);
            out.extend_from_slice(replace.as_bytes());
            from = end;
        }
        out.extend_from_slice(&source.as_bytes()[from..]);
        Ok(out)
    }

    /// Mark existing `(segment ...)` and `(via ...)` nodes for removal on save.
    pub fn strip_routes(&mut self) {
        self.segments.clear();
        self.vias.clear();
        self.appended_segments.clear();
        self.appended_vias.clear();
        self.copper_edit = CopperEdit::Strip;
    }

    /// Remove only selected nets from a freshly loaded board. Preserve original
    /// records for all other tracks and vias, including IDs and lock flags.
    pub fn strip_nets(&mut self, ids: &std::collections::HashSet<u32>) -> Result<(), CoreError> {
        self.select_copper(
            |_, s| ids.contains(&s.net_id),
            |_, v| ids.contains(&v.net_id),
            ids,
        )
    }

    /// Whether any original copper (segments, vias, or arcs) was stripped from
    /// this board, making saved fills from the input file stale.
    pub fn stripped_copper(&self) -> bool {
        match &self.copper_edit {
            CopperEdit::Keep => false,
            CopperEdit::Strip => true,
            CopperEdit::Selected(removed) => !removed.is_empty(),
        }
    }

    /// Locks are not part of TrackSegment. Use the same CST check as removal.
    pub fn locked_segments(&self) -> std::collections::HashSet<usize> {
        let Some(Node::List { items, .. }) = self.doc.cst().nodes.first() else {
            return Default::default();
        };
        children(items, "segment")
            .enumerate()
            .filter_map(|(i, fields)| copper_locked(fields).then_some(i))
            .collect()
    }

    /// Locks are not part of Via. Use the same CST check as removal.
    pub fn locked_vias(&self) -> std::collections::HashSet<usize> {
        let Some(Node::List { items, .. }) = self.doc.cst().nodes.first() else {
            return Default::default();
        };
        children(items, "via")
            .enumerate()
            .filter_map(|(i, fields)| copper_locked(fields).then_some(i))
            .collect()
    }

    /// Remove only these original straight tracks and vias. All other records,
    /// including arcs on the same net, retain their original CST spans.
    pub fn strip_copper(&mut self, cut: &CopperSelection) -> Result<(), CoreError> {
        if cut.segments.iter().any(|&i| i >= self.segments.len()) {
            return Err(CoreError::Board("bad segment selection".into()));
        }
        if cut.vias.iter().any(|&i| i >= self.vias.len()) {
            return Err(CoreError::Board("bad via selection".into()));
        }
        self.select_copper(
            |i, _| cut.segments.contains(&i),
            |i, _| cut.vias.contains(&i),
            &Default::default(),
        )
    }

    fn select_copper(
        &mut self,
        select_seg: impl Fn(usize, &TrackSegment) -> bool,
        select_via: impl Fn(usize, &Via) -> bool,
        strip_arcs: &std::collections::HashSet<u32>,
    ) -> Result<(), CoreError> {
        if !matches!(self.copper_edit, CopperEdit::Keep)
            || !self.appended_segments.is_empty()
            || !self.appended_vias.is_empty()
        {
            return Err(CoreError::Board("select nets before editing copper".into()));
        }
        let Some(Node::List { items, .. }) = self.doc.cst().nodes.first() else {
            return Err(CoreError::Board("missing board".into()));
        };
        let mut segments = self.segments.iter().enumerate();
        let mut vias = self.vias.iter().enumerate();
        let mut removed = std::collections::HashSet::new();
        let mut arc_obstacles = Vec::new();
        let names: HashMap<_, _> = self.nets.iter().map(|n| (n.name.as_str(), n.id)).collect();
        let mismatch = || CoreError::Board("cannot map original copper records".into());
        for node in items {
            let id = match list_head(node) {
                Some("segment") => {
                    let (i, s) = segments.next().ok_or_else(mismatch)?;
                    if !select_seg(i, s) {
                        continue;
                    }
                    s.net_id
                }
                Some("via") => {
                    let (i, v) = vias.next().ok_or_else(mismatch)?;
                    if !select_via(i, v) {
                        continue;
                    }
                    v.net_id
                }
                Some("arc") => {
                    let Node::List { items, .. } = node else {
                        return Err(mismatch());
                    };
                    let child = |key| items.iter().find(|c| list_head(c) == Some(key));
                    let field = |key| match child(key)? {
                        Node::List { items, .. } => items.get(1),
                        _ => None,
                    };
                    let id = match field("net") {
                        Some(Node::Atom {
                            atom: Atom::Quoted(name),
                            ..
                        }) => names.get(name.as_str()).copied(),
                        Some(n) => atom_str(n)
                            .and_then(|s| s.parse::<i32>().ok())
                            .and_then(parse_net_code),
                        None => Some(0),
                    }
                    .ok_or_else(mismatch)?;
                    if !strip_arcs.contains(&id) {
                        let point = |key| child(key).and_then(node_xy).ok_or_else(mismatch);
                        let width: f64 = field("width")
                            .and_then(atom_str)
                            .and_then(|s| s.parse().ok())
                            .ok_or_else(mismatch)?;
                        let layer = field("layer").and_then(atom_str).ok_or_else(mismatch)?;
                        let mut chords = Vec::new();
                        append_arc(&mut chords, COPPER_SAGITTA_MM, point("start")?, point("mid")?, point("end")?);
                        // Inflate by the chord error on both sides. These are
                        // search obstacles only; save keeps the original arc.
                        arc_obstacles.extend(chords.into_iter().map(|(x0, y0, x1, y1)| {
                            TrackSegment {
                                x0,
                                y0,
                                x1,
                                y1,
                                width: width + 2. * COPPER_SAGITTA_MM,
                                layer: layer.into(),
                                net_id: id,
                            }
                        }));
                        continue;
                    }
                    id
                }
                Some("zone") if is_teardrop_zone(node) => {
                    return Err(CoreError::Board(
                        "remove teardrops before incremental routing".into(),
                    ));
                }
                _ => continue,
            };
            if let Node::List { items, .. } = node
                && copper_locked(items)
            {
                return Err(CoreError::Board(format!("locked copper on net {id}")));
            }
            removed.insert(node_span(node).start);
        }
        if segments.next().is_some() || vias.next().is_some() {
            return Err(mismatch());
        }
        self.copper_edit = CopperEdit::Selected(removed);
        let mut index = 0;
        self.segments.retain(|s| {
            let keep = !select_seg(index, s);
            index += 1;
            keep
        });
        self.segments.extend(arc_obstacles);
        let mut via_index = 0;
        self.vias.retain(|v| {
            let keep = !select_via(via_index, v);
            via_index += 1;
            keep
        });
        Ok(())
    }

    /// Append routed segments and vias.
    pub fn append_routes(&mut self, segments: Vec<TrackSegment>, vias: Vec<Via>) {
        self.segments.extend(segments.iter().cloned());
        self.vias.extend(vias.iter().cloned());
        self.appended_segments.extend(segments);
        self.appended_vias.extend(vias);
    }

    /// Strip all copper for `net_id` when every track and via on the board
    /// is newly appended (no retained CST copper).
    pub fn strip_appended_net(&mut self, net_id: u32) -> bool {
        if self.segments.len() != self.appended_segments.len()
            || self.vias.len() != self.appended_vias.len()
        {
            return false;
        }
        self.segments.retain(|s| s.net_id != net_id);
        self.vias.retain(|v| v.net_id != net_id);
        self.appended_segments.retain(|s| s.net_id != net_id);
        self.appended_vias.retain(|v| v.net_id != net_id);
        true
    }

    /// Write a lossless, minimal-diff `.kicad_pcb` by applying surgical byte-span edits
    /// to the original `kiutils_sexpr::CstDocument` buffer.
    pub fn save(&self, path: &Path) -> Result<(), CoreError> {
        let raw = self.doc.cst().to_lossless_string();
        let Some(root) = self.doc.cst().nodes.first() else {
            return Err(CoreError::Board("empty CST document".into()));
        };
        let Node::List {
            items,
            span: root_span,
        } = root
        else {
            return Err(CoreError::Board("root CST node is not a list".into()));
        };

        // Collect disjoint byte-span replacements: (start, end, replacement).
        let mut edits: Vec<(usize, usize, String)> = Vec::new();
        let mut fp_idx = 0usize;

        for node in items {
            match list_head(node) {
                Some("footprint") => {
                    if let Some(fp) = self.footprints.get(fp_idx) {
                        let orig_rot = self
                            .doc
                            .ast()
                            .footprints
                            .get(fp_idx)
                            .and_then(|src| src.rotation)
                            .unwrap_or_default();
                        let rot_delta = fp.rot_deg - orig_rot;
                        let moved_or_rotated = self.doc.ast().footprints.get(fp_idx).is_none_or(|src| {
                            src.at != Some([fp.x, fp.y]) || rot_delta.abs() > 1e-6
                        });
                        if (!matches!(self.copper_edit, CopperEdit::Selected(_))
                            || moved_or_rotated)
                            && let Some(at_span) = find_child_span(node, "at")
                        {
                            let replacement = if fp.rot_deg.abs() > 1e-6 {
                                format!(
                                    "(at {} {} {})",
                                    format_mm(fp.x),
                                    format_mm(fp.y),
                                    format_mm(fp.rot_deg)
                                )
                            } else {
                                format!("(at {} {})", format_mm(fp.x), format_mm(fp.y))
                            };
                            edits.push((at_span.start, at_span.end, replacement));
                        }
                        // KiCad stores pad rotations in absolute world degrees, so rotating a
                        // footprint must also shift each pad's `(at x y [rot])`.
                        if rot_delta.abs() > 1e-6
                            && let Node::List { items: fp_items, .. } = node
                        {
                            for pad_items in children(fp_items, "pad") {
                                if let Some(pad_at) = pad_items.iter().find(|c| list_head(c) == Some("at"))
                                    && let Node::List { items: at_items, span: pad_at_span } = pad_at
                                    && let (Some(px), Some(py)) = (
                                        at_items.get(1).and_then(atom_str).and_then(|s| s.parse::<f64>().ok()),
                                        at_items.get(2).and_then(atom_str).and_then(|s| s.parse::<f64>().ok()),
                                    )
                                {
                                    let orig_pad_rot = at_items
                                        .get(3)
                                        .and_then(atom_str)
                                        .and_then(|s| s.parse::<f64>().ok())
                                        .unwrap_or(0.0);
                                    let new_pad_rot = (orig_pad_rot + rot_delta).rem_euclid(360.0);
                                    let repl = if new_pad_rot.abs() > 1e-6 {
                                        format!(
                                            "(at {} {} {})",
                                            format_mm(px),
                                            format_mm(py),
                                            format_mm(new_pad_rot)
                                        )
                                    } else {
                                        format!("(at {} {})", format_mm(px), format_mm(py))
                                    };
                                    edits.push((pad_at_span.start, pad_at_span.end, repl));
                                }
                            }
                        }
                    }
                    fp_idx += 1;
                }
                Some("segment" | "via" | "arc") if self.copper_edit.removes(node) => {
                    let s = node_span(node);
                    edits.push((s.start, s.end, String::new()));
                }
                Some("zone")
                    if matches!(self.copper_edit, CopperEdit::Strip) && is_teardrop_zone(node) =>
                {
                    let s = node_span(node);
                    edits.push((s.start, s.end, String::new()));
                }
                _ => {}
            }
        }

        // Insert newly routed segments & vias right before the closing `)` of `(kicad_pcb ...)`.
        if !self.appended_segments.is_empty() || !self.appended_vias.is_empty() {
            let start_layer = self
                .copper_layers
                .first()
                .map(|l| l.name.as_str())
                .unwrap_or("F.Cu");
            let end_layer = self
                .copper_layers
                .last()
                .map(|l| l.name.as_str())
                .unwrap_or("B.Cu");

            let kicad10_string_nets = self.doc.ast().version.unwrap_or(0) >= 2026_0000;
            let fmt_net = |net_id: u32| -> String {
                if kicad10_string_nets && let Some(name) = self.net_name_by_id.get(&net_id) {
                    // A single backslash would escape the following character
                    // on reload, separating emitted copper from its pad net.
                    format!(
                        "(net \"{}\")",
                        name.replace('\\', "\\\\").replace('"', "\\\"")
                    )
                } else {
                    format!("(net {net_id})")
                }
            };

            let mut inserted = String::new();
            for seg in &self.appended_segments {
                inserted.push_str(&format!(
                    "\n\t(segment (start {} {}) (end {} {}) (width {}) (layer \"{}\") {})",
                    format_mm(seg.x0),
                    format_mm(seg.y0),
                    format_mm(seg.x1),
                    format_mm(seg.y1),
                    format_mm(seg.width),
                    seg.layer,
                    fmt_net(seg.net_id),
                ));
            }
            for via in &self.appended_vias {
                inserted.push_str(&format!(
                    "\n\t(via (at {} {}) (size {}) (drill {}) (layers \"{}\" \"{}\") {})",
                    format_mm(via.x),
                    format_mm(via.y),
                    format_mm(via.size),
                    format_mm(via.drill),
                    start_layer,
                    end_layer,
                    fmt_net(via.net_id),
                ));
            }
            inserted.push('\n');
            let insert_pos = root_span.end.saturating_sub(1);
            edits.push((insert_pos, insert_pos, inserted));
        }

        // All spans refer to the original document. Copy each untouched
        // range once instead of moving the board tail for every old trace.
        edits.sort_by_key(|&(start, end, _)| (start, end));
        let mut out = String::with_capacity(raw.len());
        let mut cursor = 0;
        for (start, end, repl) in edits {
            if start < cursor {
                return Err(CoreError::Board("overlapping KiCad edits".into()));
            }
            out.push_str(&raw[cursor..start]);
            out.push_str(&repl);
            cursor = end;
        }
        out.push_str(&raw[cursor..]);

        std::fs::write(path, out)?;
        Ok(())
    }

    pub fn footprint_index_by_refdes(&self) -> HashMap<&str, usize> {
        self.footprints
            .iter()
            .enumerate()
            .map(|(i, fp)| (fp.refdes.as_str(), i))
            .collect()
    }
}

fn format_mm(v: f64) -> String {
    let rounded = (v * 1_000_000.0).round() / 1_000_000.0;
    if rounded.abs() < 1e-9 {
        "0".into()
    } else {
        format!("{rounded}")
    }
}

fn copper_locked(items: &[Node]) -> bool {
    items.iter().any(|n| atom_str(n) == Some("locked"))
        || children(items, "locked").any(|c| c.get(1).and_then(atom_str) != Some("no"))
}

fn node_span(node: &Node) -> Span {
    match node {
        Node::List { span, .. } | Node::Atom { span, .. } => *span,
    }
}

fn atom_str(node: &Node) -> Option<&str> {
    match node {
        Node::Atom {
            atom: Atom::Symbol(s) | Atom::Quoted(s),
            ..
        } => Some(s.as_str()),
        _ => None,
    }
}

fn list_head(node: &Node) -> Option<&str> {
    match node {
        Node::List { items, .. } => items.first().and_then(atom_str),
        _ => None,
    }
}

fn find_child_span(node: &Node, name: &str) -> Option<Span> {
    let Node::List { items, .. } = node else {
        return None;
    };
    items
        .iter()
        .find(|child| list_head(child) == Some(name))
        .map(node_span)
}

fn node_xy(node: &Node) -> Option<(f64, f64)> {
    let Node::List { items, .. } = node else {
        return None;
    };
    let x = items.get(1).and_then(atom_str)?.parse::<f64>().ok()?;
    let y = items.get(2).and_then(atom_str)?.parse::<f64>().ok()?;
    Some((x, y))
}

fn extract_courtyards_from_cst(root: Option<&Node>) -> Vec<Option<(f64, f64)>> {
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

fn extract_keepouts_from_cst(root: Option<&Node>) -> Vec<KeepoutZone> {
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

fn is_teardrop_zone(node: &Node) -> bool {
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

fn zone_id(zone: &[Node]) -> Option<&str> {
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

fn zone_rules(zone: &[Node]) -> ZoneRules {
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

#[derive(Clone, Debug)]
pub struct Pour {
    /// All filled islands of a zone share its KiCad identifier.
    pub zone_id: Option<String>,
    pub layer: String,
    pub priority: u32,
    pub rules: ZoneRules,
    contours: Vec<Vec<(f64, f64)>>,
}

fn clip_span(left: f64, right: f64, x0: f64, pitch: f64, width: usize) -> (usize, usize) {
    let column = |x: f64| {
        if x.is_nan() {
            return None;
        }
        let c = (x - x0) / pitch;
        if c.is_nan() {
            return None;
        }
        if c <= 0. {
            return Some(0);
        }
        let ceil = c.ceil();
        if ceil >= width as f64 {
            return Some(width);
        }
        Some(ceil as usize)
    };
    let (Some(a), Some(b)) = (column(left), column(right)) else {
        return (0, 0);
    };
    if a <= b { (a, b) } else { (b, a) }
}

fn clip_rows(b: f64, v: f64, y0: f64, pitch: f64, height: usize) -> (usize, usize) {
    if b.is_nan() || v.is_nan() {
        return (0, 0);
    }
    let lo_f = ((b.min(v) - y0) / pitch).floor();
    let hi_f = ((b.max(v) - y0) / pitch).ceil();
    if lo_f.is_nan() || hi_f.is_nan() {
        return (0, 0);
    }
    let to_idx = |f: f64| {
        if f <= 0. {
            0
        } else if f >= height as f64 {
            height
        } else {
            f as usize
        }
    };
    let lo = to_idx(lo_f).min(height);
    let hi = to_idx(hi_f).saturating_add(1).min(height);
    if lo <= hi { (lo, hi) } else { (hi, lo) }
}

impl Pour {
    /// Rasterize filled copper using the same even-odd rule as disk queries.
    /// Only edges crossing a scanline contribute, including those of cutouts.
    pub fn rasterize(&self, origin: (f64, f64), pitch: f64, width: usize, pixels: &mut [bool]) {
        let (x0, y0) = origin;
        if width == 0
            || !pitch.is_finite()
            || pitch <= 0.
            || !x0.is_finite()
            || !y0.is_finite()
        {
            return;
        }
        let height = pixels.len() / width;
        let mut rows = vec![Vec::new(); height];
        for ring in &self.contours {
            for (&(a, b), &(u, v)) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                if !a.is_finite() || !u.is_finite() {
                    continue;
                }
                let (lo, hi) = clip_rows(b, v, y0, pitch, height);
                for (offset, row) in rows[lo..hi].iter_mut().enumerate() {
                    let y = y0 + (lo + offset) as f64 * pitch;
                    if (b > y) != (v > y) {
                        let t = (y - b) / (v - b);
                        let cut = a * (1.0 - t) + u * t;
                        if !cut.is_nan() {
                            row.push(cut);
                        }
                    }
                }
            }
        }
        for (row, mut cuts) in pixels.chunks_exact_mut(width).zip(rows) {
            cuts.sort_by(f64::total_cmp);
            for &[left, right] in cuts.as_chunks::<2>().0 {
                let (lo, hi) = clip_span(left, right, x0, pitch, width);
                row[lo..hi].fill(true);
            }
        }
    }

    /// Even-odd containment handles concavity and interior cutouts. Require the
    /// whole annulus to fit, not just its center.
    pub fn contains_disk(&self, x: f64, y: f64, radius: f64) -> bool {
        matches!(
            disk_location(&self.contours, x, y, radius),
            DiskLocation::Inside
        )
    }

    pub fn contours(&self) -> &[Vec<(f64, f64)>] {
        &self.contours
    }

    pub fn bounds(&self) -> Option<Rect> {
        let mut pts = self.contours.iter().flatten().copied();
        let (x, y) = pts.next()?;
        let mut r = Rect {
            x0: x,
            y0: y,
            x1: x,
            y1: y,
        };
        for (x, y) in pts {
            r.x0 = r.x0.min(x);
            r.y0 = r.y0.min(y);
            r.x1 = r.x1.max(x);
            r.y1 = r.y1.max(y);
        }
        Some(r)
    }

    pub fn area(&self) -> f64 {
        self.contours
            .iter()
            .filter(|pts| pts.len() >= 3)
            .map(|pts| {
                let sum: f64 = pts
                    .iter()
                    .zip(pts.iter().cycle().skip(1))
                    .map(|(&(x0, y0), &(x1, y1))| x0 * y1 - x1 * y0)
                    .sum();
                sum.abs() * 0.5
            })
            .sum()
    }
}

enum DiskLocation {
    Inside,
    Outside,
    Crossing,
}

fn disk_location(contours: &[Vec<(f64, f64)>], x: f64, y: f64, radius: f64) -> DiskLocation {
    let mut inside = false;
    for ring in contours {
        for (&(ax, ay), &(bx, by)) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let (dx, dy) = (bx - ax, by - ay);
            let length2 = dx * dx + dy * dy;
            if length2 == 0.0 {
                continue;
            }
            if radius > 0. && y >= ay.min(by) - radius && y <= ay.max(by) + radius {
                let t = (((x - ax) * dx + (y - ay) * dy) / length2).clamp(0.0, 1.0);
                if (x - ax - t * dx).hypot(y - ay - t * dy) < radius {
                    return DiskLocation::Crossing;
                }
            }
            if (ay > y) != (by > y) && x < ax + dx * (y - ay) / dy {
                inside = !inside;
            }
        }
    }
    if inside {
        DiskLocation::Inside
    } else {
        DiskLocation::Outside
    }
}

fn children<'a>(nodes: &'a [Node], head: &'a str) -> impl Iterator<Item = &'a [Node]> {
    nodes.iter().filter_map(move |n| match n {
        Node::List { items, .. } if list_head(n) == Some(head) => Some(items.as_slice()),
        _ => None,
    })
}

/// The body of a quoted KiCad token with `\n` decoded as a line break.
/// Other escapes keep their next character, which can only widen a label.
fn unescape(body: &str) -> String {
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

type ZoneMap = (HashSet<u32>, HashMap<u32, Vec<String>>, HashMap<u32, Vec<Pour>>);

fn extract_zone_layers_from_cst(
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

fn custom_pad_bounds(root: Option<&Node>) -> HashMap<(usize, usize), [f64; 2]> {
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

fn extract_pad_rots_from_cst(root: Option<&Node>) -> Vec<Vec<f64>> {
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

enum PadNet {
    Quoted(String),
    LegacyName(String),
}

fn extract_pad_nets_from_cst(root: Option<&Node>) -> Vec<Vec<Option<PadNet>>> {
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

fn pad_half_extents(pads: &[Pad]) -> (f64, f64) {
    let (mx, my) = pads.iter().fold((0.5f64, 0.5f64), |(mx, my), p| {
        (
            mx.max(p.local_x.abs() + 0.5 * p.size_x),
            my.max(p.local_y.abs() + 0.5 * p.size_y),
        )
    });
    (mx, my)
}

const EDGE_SAGITTA_MM: f64 = 0.001;
/// Retained copper can leave a lane with no room to spare, so its chords
/// must stay well inside KiCad's 0.0005 mm clearance tolerance.
const COPPER_SAGITTA_MM: f64 = 0.0001;

/// Approximate a three-point arc by chords with about this sagitta.
/// Preserve exact endpoints so closed-contour parity still works.
fn append_arc(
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

fn extract_outline(ast: &kiutils_kicad::PcbAst) -> Option<Rect> {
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

fn extract_outline_from_cst(root: Option<&Node>) -> Option<Rect> {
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

fn fallback_outline(footprints: &[Footprint]) -> Rect {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn rect_zone(x0: f64, y0: f64, x1: f64, y1: f64) -> KeepoutZone {
        KeepoutZone {
            rect: Rect { x0, y0, x1, y1 },
            layers: vec!["F.Cu".into()],
            no_tracks: true,
            no_vias: true,
            contours: vec![],
        }
    }

    #[test]
    fn a_swept_segment_must_clear_a_keepout_corner() {
        // Reproduced from the Orin rejected export: both endpoints clear the
        // 0.0625 mm track radius, but the sweep passes the corner at 0.04384 mm.
        let zone = rect_zone(123.5, 94.3, 125.1, 95.2);
        let a = (125.0903, 95.2717);
        let b = (125.1853, 95.1767);
        let radius = 0.0625;
        assert!(!zone.intersects_disk(a.0, a.1, radius));
        assert!(!zone.intersects_disk(b.0, b.1, radius));
        assert!(zone.intersects_segment(a, b, radius));
        assert!(zone.intersects_segment((123.0, 94.5), (126.0, 94.5), 0.01));
        assert!(!zone.intersects_segment((120.0, 95.0), (121.0, 95.0), radius));
    }

    #[test]
    fn a_segment_inside_a_keepout_cutout_stays_usable() {
        let mut zone = rect_zone(50.0, 71.0, 130.0, 120.0);
        zone.contours = vec![
            vec![(50.0, 71.0), (130.0, 71.0), (130.0, 120.0), (50.0, 120.0)],
            vec![
                (51.7, 90.9),
                (51.7, 100.1),
                (51.7, 118.3),
                (77.6, 118.3),
                (77.6, 72.7),
                (51.7, 72.7),
                (51.7, 90.9),
            ],
        ];
        assert!(!zone.intersects_segment((60.0, 100.0), (70.0, 105.0), 0.1));
        assert!(zone.intersects_segment((50.5, 100.0), (60.0, 100.0), 0.1));
        assert!(zone.intersects_segment((50.2, 80.0), (50.3, 80.5), 0.01));
    }

    #[test]
    fn kicad10_quoted_numeric_net_names_share_one_id_and_reject_negative_codes() {
        let load_str = |name: &str, text: &str| {
            let path = std::env::temp_dir()
                .join(format!("pcbmaxxin-test-{}-{name}.kicad_pcb", std::process::id()));
            std::fs::write(&path, text).unwrap();
            let result = Board::load(&path);
            let _ = std::fs::remove_file(&path);
            result
        };
        let board = r#"(kicad_pcb (version 20260206) (generator "pcbnew")
  (layers (0 "F.Cu" signal) (2 "B.Cu" signal))
  (net "123")
  (net "-1")
  (footprint "R" (layer "F.Cu") (at 0 0)
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net "123"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net "-1")))
  (segment (start 0 0) (end 1 0) (width 0.2) (layer "F.Cu") (net "123"))
  (via (at 1 0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "123"))
  (zone (net "123") (layer "F.Cu")
    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10))))
)"#;
        let parsed = load_str("quoted-numeric", board).unwrap();
        let pad_id = parsed.footprints[0].pads[0].net_id;
        assert_ne!(pad_id, 0);
        assert!(pad_id <= MAX_NET_ID);
        assert_eq!(parsed.net_name_by_id[&pad_id], "123");
        assert_eq!(parsed.segments[0].net_id, pad_id);
        assert_eq!(parsed.vias[0].net_id, pad_id);
        assert!(parsed.zone_layers_by_net.contains_key(&pad_id));
        let neg_id = parsed.footprints[0].pads[1].net_id;
        assert_ne!(neg_id, 0);
        assert_ne!(neg_id, pad_id);
        assert_eq!(parsed.net_name_by_id[&neg_id], "-1");
        assert_eq!(parsed.nets.len(), 2);

        let bad = r#"(kicad_pcb (version 20240108) (generator "pcbnew")
  (layers (0 "F.Cu" signal) (2 "B.Cu" signal))
  (net -1 "BAD")
)"#;
        assert!(load_str("negative-code", bad).is_err());

        let bad_zone = r#"(kicad_pcb (version 20240108) (generator "pcbnew")
  (layers (0 "F.Cu" signal) (2 "B.Cu" signal))
  (zone (net 4294967295) (layer "F.Cu")
    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10))))
)"#;
        assert!(load_str("overflow-zone", bad_zone).is_err());
    }

    #[test]
    fn pour_rasterize_matches_containment_and_ignores_invalid_inputs() {
        let pour = Pour {
            zone_id: None,
            layer: "F.Cu".into(),
            priority: 0,
            rules: ZoneRules::default(),
            contours: vec![
                vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
                vec![(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)],
            ],
        };
        // Width 10, height 10, trailing 3 pixels must stay untouched.
        let mut pixels = vec![false; 103];
        pour.rasterize((0.0, 0.0), 1.0, 10, &mut pixels);
        for y in 1..10 {
            if y == 3 || y == 7 {
                continue;
            }
            for x in 1..10 {
                if x == 3 || x == 7 {
                    continue;
                }
                let inside = pour.contains_disk(x as f64, y as f64, 0.05);
                assert_eq!(pixels[y * 10 + x], inside, "({x}, {y})");
            }
        }
        // Cutout interior must stay false.
        assert!(!pixels[5 * 10 + 5]);
        assert_eq!(&pixels[100..], &[false, false, false]);
        // Invalid calls must not panic or modify pixels.
        let snapshot = pixels.clone();
        pour.rasterize((f64::NAN, 0.0), 1.0, 10, &mut pixels);
        pour.rasterize((0.0, 0.0), f64::INFINITY, 10, &mut pixels);
        pour.rasterize((0.0, 0.0), -1.0, 10, &mut pixels);
        pour.rasterize((0.0, 0.0), 1.0, 0, &mut pixels);
        let bad_pour = Pour {
            zone_id: None,
            layer: "F.Cu".into(),
            priority: 0,
            rules: ZoneRules::default(),
            contours: vec![vec![(f64::NAN, 0.0), (f64::INFINITY, 5.0), (5.0, f64::NEG_INFINITY)]],
        };
        bad_pour.rasterize((0.0, 0.0), 1.0, 10, &mut pixels);
        assert_eq!(pixels, snapshot);
        // Overflow to +inf must clamp to limit, never 0.
        assert_eq!(clip_span(5.0, 1e308, 0.0, 1e-10, 10), (10, 10));
        assert_eq!(clip_span(0.5, 1e308, 0.0, 1.0, 10), (1, 10));
        assert_eq!(clip_rows(-5.0, 1e308, 0.0, 1e-10, 10), (0, 10));
        assert_eq!(clip_rows(5e-10, 1e308, 0.0, 1e-10, 10), (5, 10));
        // Finite triangle whose huge x-span used to overflow `(u - a) * (y - b) / (v - b)`.
        let tri = Pour {
            zone_id: None,
            layer: "F.Cu".into(),
            priority: 0,
            rules: ZoneRules::default(),
            contours: vec![vec![(0.0, 0.0), (1e308, 10.0), (0.0, 10.0)]],
        };
        let mut row_pixels = vec![false; 10 * 5];
        tri.rasterize((0.0, 0.0), 1.0, 10, &mut row_pixels);
        assert!(row_pixels[2 * 10..3 * 10].iter().all(|&p| p));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn net_code_never_returns_wall_sentinel() {
        let code: i32 = kani::any();
        match parse_net_code(code) {
            Some(id) => {
                assert!(code >= 0);
                assert_eq!(id, code as u32);
                assert!(id <= MAX_NET_ID);
                assert_ne!(id, u32::MAX);
            }
            None => {
                assert!(code < 0);
            }
        }
    }

    #[kani::proof]
    fn alloc_net_id_reserves_zero_and_wall() {
        let mut next: u32 = kani::any();
        let before = next;
        match next_net_id(&mut next) {
            Some(id) => {
                assert!(id >= 1 && id <= MAX_NET_ID);
                assert_eq!(id, before);
                assert_eq!(next, before + 1);
            }
            None => {
                assert!(before == 0 || before > MAX_NET_ID);
                assert_eq!(next, before);
            }
        }
    }

    #[kani::proof]
    fn raster_clip_indices_always_in_bounds() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let origin: f64 = kani::any();
        let pitch: f64 = kani::any();
        let limit: usize = kani::any();
        kani::assume(pitch.is_finite() && pitch > 0. && origin.is_finite());
        let (lo, hi) = clip_span(a, b, origin, pitch, limit);
        assert!(lo <= hi && hi <= limit);
        let (rlo, rhi) = clip_rows(a, b, origin, pitch, limit);
        assert!(rlo <= rhi && rhi <= limit);
        // Overflow to +inf must saturate to `limit`, never wrap/reset to 0.
        if limit > 0 {
            let (ilo, ihi) = clip_span(origin, f64::INFINITY, origin, pitch, limit);
            assert_eq!((ilo, ihi), (0, limit));
            let (ir0, ir1) = clip_rows(origin, f64::INFINITY, origin, pitch, limit);
            assert_eq!((ir0, ir1), (0, limit));
        }
    }
}
