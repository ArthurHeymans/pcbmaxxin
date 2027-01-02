//! Typed parser for sibling KiCad `.kicad_pro` design rules and net classes.

use std::path::Path;

use serde::Deserialize;

use crate::CoreError;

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
    pub min_track_width: f64,
    pub min_connection: f64,
    pub min_clearance: f64,
    pub min_through_hole_diameter: f64,
    pub min_via_diameter: f64,
    pub min_via_annular_width: f64,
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
    pub track_width: Option<f64>,
    pub clearance: Option<f64>,
    pub via_diameter: Option<f64>,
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

    pub fn default_class(&self) -> Option<&ProjectNetClass> {
        self.net_settings
            .classes
            .iter()
            .find(|c| c.name == "Default")
    }

    pub fn max_class_clearance(&self) -> f64 {
        self.net_settings
            .classes
            .iter()
            .filter_map(|c| c.clearance)
            .fold(self.board.design_settings.rules.min_clearance, f64::max)
    }
}
