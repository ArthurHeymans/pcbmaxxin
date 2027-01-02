//! Typed parser for sibling KiCad `.kicad_pro` design rules and net classes.

use std::path::Path;

use serde::{Deserialize, Deserializer};

use crate::CoreError;

/// Deserialize an optional numeric KiCad field, treating nonnumeric values
/// (such as `"unset"` or `null`) as `None` to match KiCad's own reader.
fn opt_f64<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<f64>, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(value.as_f64())
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProjectFile {
    pub board: ProjectBoard,
    pub net_settings: ProjectNetSettings,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProjectBoard {
    pub design_settings: ProjectDesignSettings,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProjectDesignSettings {
    pub rules: ProjectRules,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProjectRules {
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_track_width: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_connection: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_clearance: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_through_hole_diameter: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_via_diameter: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_via_annular_width: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_hole_clearance: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_hole_to_hole: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub min_copper_edge_clearance: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProjectNetSettings {
    pub classes: Vec<ProjectNetClass>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProjectNetClass {
    pub name: String,
    #[serde(default, deserialize_with = "opt_f64")]
    pub track_width: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub clearance: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub via_diameter: Option<f64>,
    #[serde(default, deserialize_with = "opt_f64")]
    pub via_drill: Option<f64>,
}

impl ProjectFile {
    /// Load the sibling `.kicad_pro` file for `board_path`, returning `Ok(None)` if absent.
    pub fn load_for_board(board_path: &Path) -> Result<Option<Self>, CoreError> {
        let pro_path = board_path.with_extension("kicad_pro");
        if !pro_path.try_exists()? {
            return Ok(None);
        }
        let bytes = std::fs::read(&pro_path)?;
        let parsed = serde_json::from_slice(&bytes)
            .map_err(|e| CoreError::Board(format!("failed parsing {}: {e}", pro_path.display())))?;
        Ok(Some(parsed))
    }

    /// Deserialize a `ProjectFile` from an already-parsed JSON document.
    pub fn from_json(value: &serde_json::Value) -> Result<Self, CoreError> {
        serde_json::from_value(value.clone())
            .map_err(|e| CoreError::Board(format!("failed parsing .kicad_pro: {e}")))
    }

    pub fn default_class(&self) -> Option<&ProjectNetClass> {
        self.net_settings
            .classes
            .iter()
            .find(|c| c.name == "Default")
    }
}
