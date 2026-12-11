use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::PnrError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrcReport {
    pub violation_count: usize,
    pub unconnected_count: usize,
    pub schematic_parity_count: usize,
    pub by_type: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
struct RawDrc {
    violations: Vec<RawItem>,
    unconnected_items: Vec<RawItem>,
    #[serde(default)]
    schematic_parity: Vec<RawItem>,
}

#[derive(Deserialize)]
struct RawItem {
    #[serde(rename = "type", default)]
    kind: String,
}

/// Run `kicad-cli pcb drc --format json` and parse violation counts.
pub fn run_kicad_drc(board_path: &Path) -> Result<DrcReport, PnrError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir().join(format!(
        "pcbmaxxin-drc-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    // Never consume an old report after a failed invocation.
    std::fs::File::create_new(&tmp).map_err(|e| PnrError::Drc(e.to_string()))?;
    let status = Command::new("kicad-cli")
        .args([
            "pcb",
            "drc",
            "--format",
            "json",
            "--severity-all",
            "--refill-zones",
            "-o",
        ])
        .arg(&tmp)
        .arg(board_path)
        .output();
    let text = std::fs::read_to_string(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let status = status.map_err(|e| PnrError::Drc(format!("failed to invoke kicad-cli: {e}")))?;
    if !status.status.success() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(PnrError::Drc(format!(
            "kicad-cli failed ({}): {stderr}",
            status.status
        )));
    }
    let text = text.map_err(|e| PnrError::Drc(format!("failed to read DRC json: {e}")))?;

    let raw: RawDrc =
        serde_json::from_str(&text).map_err(|e| PnrError::Drc(format!("invalid DRC json: {e}")))?;

    let mut by_type = BTreeMap::new();
    for item in &raw.violations {
        *by_type.entry(item.kind.clone()).or_insert(0) += 1;
    }

    Ok(DrcReport {
        violation_count: raw.violations.len(),
        unconnected_count: raw.unconnected_items.len(),
        schematic_parity_count: raw.schematic_parity.len(),
        by_type,
    })
}
