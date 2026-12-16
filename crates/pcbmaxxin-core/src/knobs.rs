use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use kiutils_kicad::SchematicFile;
use serde::{Deserialize, Serialize};

use crate::{Board, CoreError};

/// Declarative AI/human steering knobs for placement and routing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Knobs {
    pub place: PlaceKnobs,
    pub route: RouteKnobs,
    pub anchors: Vec<Anchor>,
    pub clusters: Vec<Cluster>,
    pub pin_bindings: Vec<PinBinding>,
    pub repulsions: Vec<Repulsion>,
    pub keepouts: Vec<Keepout>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PlaceKnobs {
    pub iterations: usize,
    pub wirelength_weight: f64,
    pub overlap_weight: f64,
    pub boundary_weight: f64,
    pub learning_rate: f64,
    pub courtyard_margin_mm: f64,
    pub allow_side_flip: bool,
}

impl Default for PlaceKnobs {
    fn default() -> Self {
        Self {
            iterations: 400,
            wirelength_weight: 1.0,
            overlap_weight: 8.0,
            boundary_weight: 25.0,
            learning_rate: 0.15,
            courtyard_margin_mm: 0.25,
            allow_side_flip: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteKnobs {
    pub grid_pitch_mm: f64,
    pub trace_width_mm: f64,
    pub clearance_mm: f64,
    pub via_diameter_mm: f64,
    pub via_drill_mm: f64,
    pub via_cost: f32,
    pub max_iterations: usize,
    pub ignore_nets: Vec<String>,
    pub locked_nets: Vec<String>,
}

impl Default for RouteKnobs {
    fn default() -> Self {
        Self {
            grid_pitch_mm: 0.35,
            trace_width_mm: 0.20,
            clearance_mm: 0.20,
            via_diameter_mm: 0.60,
            via_drill_mm: 0.30,
            via_cost: 15.0,
            max_iterations: 50,
            ignore_nets: vec!["GND".into(), "GNDD".into(), "GNDA".into()],
            locked_nets: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Anchor {
    pub refdes: String,
    pub x_mm: Option<f64>,
    pub y_mm: Option<f64>,
    pub rot_deg: Option<f64>,
    pub edge: Option<BoardEdge>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BoardEdge {
    Top,
    Bottom,
    Left,
    Right,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cluster {
    pub name: String,
    pub members: Vec<String>,
    #[serde(default = "default_cluster_weight")]
    pub weight: f64,
}

fn default_cluster_weight() -> f64 {
    2.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinBinding {
    pub part: String,
    pub target_part: String,
    pub target_pin: Option<String>,
    #[serde(default = "default_pin_max_dist")]
    pub max_dist_mm: f64,
    #[serde(default = "default_pin_weight")]
    pub weight: f64,
}

fn default_pin_max_dist() -> f64 {
    2.5
}

fn default_pin_weight() -> f64 {
    6.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Repulsion {
    pub group_a: String,
    pub group_b: String,
    pub min_dist_mm: f64,
    #[serde(default = "default_repulsion_weight")]
    pub weight: f64,
}

fn default_repulsion_weight() -> f64 {
    5.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Keepout {
    pub name: String,
    pub x0_mm: f64,
    pub y0_mm: f64,
    pub x1_mm: f64,
    pub y1_mm: f64,
}

impl Knobs {
    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let text = std::fs::read_to_string(path)?;
        toml::from_str(&text).map_err(|e| CoreError::Knobs(e.to_string()))
    }

    pub fn save(&self, path: &Path) -> Result<(), CoreError> {
        let text = toml::to_string_pretty(self).map_err(|e| CoreError::Knobs(e.to_string()))?;
        std::fs::write(path, text)?;
        Ok(())
    }

    /// Generate a sensible starter knobs template from a board:
    /// - anchors connectors/mounting holes/buttons/USB at their current positions,
    /// - infers crystal + load-cap clusters,
    /// - infers decoupling cap -> nearest IC power-pin bindings.
    pub fn starter_from_board(board: &Board) -> Self {
        let anchors: Vec<Anchor> = board
            .footprints
            .iter()
            .filter(|fp| {
                let r = fp.refdes.to_uppercase();
                r.starts_with('J')
                    || r.starts_with('H')
                    || r.starts_with("SW")
                    || r.starts_with("USB")
                    || r.starts_with("CON")
            })
            .map(|fp| Anchor {
                refdes: fp.refdes.clone(),
                x_mm: Some(fp.x),
                y_mm: Some(fp.y),
                rot_deg: Some(fp.rot_deg),
                edge: None,
            })
            .collect();

        // Infer decoupling cap -> nearest IC power-pin bindings.
        let is_gnd = |net_id: u32| -> bool {
            board
                .net_name_by_id
                .get(&net_id)
                .is_some_and(|n| {
                    let u = n.to_uppercase();
                    u == "GND" || u == "GNDD" || u == "GNDA" || u.ends_with("/GND")
                })
        };
        let ics: Vec<&crate::Footprint> = board
            .footprints
            .iter()
            .filter(|fp| fp.refdes.to_uppercase().starts_with('U') && fp.pads.len() >= 4)
            .collect();

        let mut pin_bindings = Vec::new();
        for fp in &board.footprints {
            if !fp.refdes.to_uppercase().starts_with('C') || fp.pads.len() != 2 {
                continue;
            }
            let n0 = fp.pads[0].net_id;
            let n1 = fp.pads[1].net_id;
            let rail = if is_gnd(n0) && n1 != 0 && !is_gnd(n1) {
                n1
            } else if is_gnd(n1) && n0 != 0 && !is_gnd(n0) {
                n0
            } else {
                continue;
            };
            // Bind to nearest IC pad on the same power rail within 15 mm.
            let mut best: Option<(f64, &str, &str)> = None;
            for ic in &ics {
                for pad in &ic.pads {
                    if pad.net_id != rail {
                        continue;
                    }
                    let (px, py) = ic.pad_world_pos(pad);
                    let d = (fp.x - px).hypot(fp.y - py);
                    if d < 15.0 && best.is_none_or(|(bd, _, _)| d < bd) {
                        best = Some((d, ic.refdes.as_str(), pad.name.as_str()));
                    }
                }
            }
            if let Some((_, ic_ref, pin_name)) = best {
                pin_bindings.push(PinBinding {
                    part: fp.refdes.clone(),
                    target_part: ic_ref.to_owned(),
                    target_pin: Some(pin_name.to_owned()),
                    max_dist_mm: 3.0,
                    weight: 6.0,
                });
            }
        }

        // Infer crystal clusters (Y* / X* + directly connected caps & IC).
        let mut clusters = Vec::new();
        for fp in &board.footprints {
            let r = fp.refdes.to_uppercase();
            if !(r.starts_with('Y') || r.starts_with('X')) {
                continue;
            }
            let xtal_nets: Vec<u32> = fp
                .pads
                .iter()
                .map(|p| p.net_id)
                .filter(|&n| n != 0 && !is_gnd(n))
                .collect();
            if xtal_nets.is_empty() {
                continue;
            }
            let mut members = vec![fp.refdes.clone()];
            for other in &board.footprints {
                if other.index == fp.index {
                    continue;
                }
                if other
                    .pads
                    .iter()
                    .any(|p| xtal_nets.contains(&p.net_id))
                {
                    members.push(other.refdes.clone());
                }
            }
            if members.len() >= 2 {
                clusters.push(Cluster {
                    name: format!("xtal_{}", fp.refdes),
                    members,
                    weight: 4.0,
                });
            }
        }

        Self {
            anchors,
            clusters,
            pin_bindings,
            ..Self::default()
        }
    }

    /// Enrich starter knobs by walking a KiCad `.kicad_sch` hierarchy:
    /// - each hierarchical sub-sheet becomes a functional placement `Cluster`
    ///   containing all board-present footprints instantiated on that sheet,
    /// - returns the number of sheet clusters added.
    pub fn enrich_from_schematic(
        &mut self,
        board: &Board,
        root_sch: &Path,
    ) -> Result<usize, CoreError> {
        let board_refs: HashSet<&str> = board
            .footprints
            .iter()
            .map(|fp| fp.refdes.as_str())
            .collect();
        let mut visited: HashSet<PathBuf> = HashSet::new();
        let mut sheet_clusters: Vec<(String, Vec<String>)> = Vec::new();
        collect_schematic_sheets(root_sch, None, &board_refs, &mut visited, &mut sheet_clusters)?;

        let existing_names: HashSet<String> =
            self.clusters.iter().map(|c| c.name.clone()).collect();
        let mut added = 0usize;
        for (name, members) in sheet_clusters {
            if members.len() < 2 || existing_names.contains(&name) {
                continue;
            }
            self.clusters.push(Cluster {
                name,
                members,
                weight: 2.5,
            });
            added += 1;
        }
        Ok(added)
    }

    /// Auto-detect per-board routing design rules (`trace_width_mm`, `clearance_mm`,
    /// `via_diameter_mm`, `via_drill_mm`) from a sibling `.kicad_pro` file if present,
    /// or from the board's existing copper segments and vias (for standalone `.kicad_pcb`
    /// benchmarks like `ulx3s.kicad_pcb`).
    pub fn infer_from_board(&mut self, board: &Board, board_path: &Path) {
        let pro_path = board_path.with_extension("kicad_pro");
        if let Ok(raw) = std::fs::read_to_string(&pro_path)
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(cls) = v
                .get("net_settings")
                .and_then(|ns| ns.get("classes"))
                .and_then(|c| c.as_array())
                .and_then(|a| a.iter().find(|c| c["name"] == "Default").or(a.first()))
        {
            // Fine-pitch projects legitimately use widths and gaps below
            // 0.09 mm. Rules::resolve still applies the board minima.
            if let Some(tw) = cls.get("track_width").and_then(|x| x.as_f64())
                && (0.025..=0.35).contains(&tw)
            {
                self.route.trace_width_mm = tw;
            }
            if let Some(clr) = cls.get("clearance").and_then(|x| x.as_f64())
                && (0.025..=0.35).contains(&clr)
            {
                self.route.clearance_mm = clr;
            }
            if let Some(vd) = cls.get("via_diameter").and_then(|x| x.as_f64())
                && (0.35..=0.80).contains(&vd)
            {
                self.route.via_diameter_mm = vd;
            }
            if let Some(dr) = cls.get("via_drill").and_then(|x| x.as_f64())
                && (0.15..=0.45).contains(&dr)
            {
                self.route.via_drill_mm = dr;
            }
            return;
        }

        // Fallback for standalone `.kicad_pcb` files without `.kicad_pro`:
        // infer signal track width & BGA/signal via size from existing routed copper.
        if let Some(min_w) = board
            .segments
            .iter()
            .map(|s| s.width)
            .filter(|&w| (0.09..=0.30).contains(&w))
            .min_by(|a, b| a.total_cmp(b))
        {
            self.route.trace_width_mm = min_w;
            self.route.clearance_mm = min_w.clamp(0.10, 0.20);
        }
        if let Some((vd, dr)) = board
            .vias
            .iter()
            .filter(|v| (0.35..=0.80).contains(&v.size) && (0.15..=0.45).contains(&v.drill))
            .map(|v| (v.size, v.drill))
            .min_by(|a, b| a.0.total_cmp(&b.0))
        {
            self.route.via_diameter_mm = vd;
            self.route.via_drill_mm = dr;
        }
    }
}

fn collect_schematic_sheets(
    sch_path: &Path,
    sheet_label: Option<&str>,
    board_refs: &HashSet<&str>,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<(String, Vec<String>)>,
) -> Result<(), CoreError> {
    let canonical = sch_path
        .canonicalize()
        .unwrap_or_else(|_| sch_path.to_path_buf());
    if !visited.insert(canonical) {
        return Ok(());
    }

    let doc = SchematicFile::read(sch_path)?;
    let ast = doc.ast();

    if let Some(label) = sheet_label {
        let members: Vec<String> = ast
            .symbols
            .iter()
            .filter(|s| !s.dnp && s.on_board != Some(false))
            .filter_map(|s| s.reference.as_deref())
            .filter(|r| !r.starts_with('#') && board_refs.contains(r))
            .map(ToOwned::to_owned)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if members.len() >= 2 {
            let slug: String = label
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            let clean = slug.trim_matches('_');
            if !clean.is_empty() {
                out.push((format!("sheet_{clean}"), members));
            }
        }
    }

    let parent_dir = sch_path.parent().unwrap_or_else(|| Path::new("."));
    for sheet in &ast.sheets {
        let Some(filename) = sheet.filename.as_deref() else {
            continue;
        };
        let child_path = parent_dir.join(filename);
        if !child_path.exists() {
            continue;
        }
        let label = sheet
            .name
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| Path::new(filename).file_stem().and_then(|s| s.to_str()))
            .unwrap_or("subsheet");
        collect_schematic_sheets(&child_path, Some(label), board_refs, visited, out)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knobs_toml_roundtrip() {
        let knobs = Knobs {
            anchors: vec![Anchor {
                refdes: "J1".into(),
                x_mm: Some(10.0),
                y_mm: Some(20.0),
                rot_deg: Some(90.0),
                edge: None,
            }],
            clusters: vec![Cluster {
                name: "buck".into(),
                members: vec!["U1".into(), "L1".into(), "C1".into()],
                weight: 4.0,
            }],
            ..Knobs::default()
        };
        let s = toml::to_string_pretty(&knobs).unwrap();
        let parsed: Knobs = toml::from_str(&s).unwrap();
        assert_eq!(parsed.anchors.len(), 1);
        assert_eq!(parsed.clusters[0].name, "buck");
        assert_eq!(parsed.route.max_iterations, 50);
    }
}
