use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::PnrError;

pub(crate) fn is_timeout_error(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(pnr) = e.downcast_ref::<PnrError>() {
            return matches!(pnr, PnrError::DrcTimeout(_));
        }
        cur = e.source();
    }
    false
}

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
    #[serde(default)]
    severity: String,
    #[serde(default)]
    description: String,
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    items: Vec<DrcItem>,
}

#[derive(Deserialize)]
struct DrcItem {
    uuid: Option<String>,
    description: String,
    pos: Option<Position>,
}

#[derive(Clone)]
pub(crate) enum Endpoint {
    Contact(f64, f64),
    Zone,
    Unknown,
}

impl DrcItem {
    fn net(&self) -> Option<&str> {
        let (_, tail) = self.description.split_once('[')?;
        Some(tail.rsplit_once(']')?.0)
    }

    fn endpoint(&self) -> Endpoint {
        // Zone positions are outline corners, not points on the island.
        match &self.pos {
            _ if self.description.starts_with("Zone ") => Endpoint::Zone,
            Some(p) => Endpoint::Contact(p.x, p.y),
            None => Endpoint::Unknown,
        }
    }
}

#[derive(Deserialize)]
struct Position {
    x: f64,
    y: f64,
}

#[derive(Clone)]
pub(crate) struct Thermal {
    pub zone_id: Option<String>,
    pub isolated: bool,
    pub layer: String,
    pub center: (f64, f64),
    pub item: String,
}

type Findings = BTreeMap<(String, Vec<String>), usize>;

#[derive(Clone)]
pub(crate) struct Island {
    pub net: String,
    pub layer: String,
    pub anchor: (f64, f64),
}

/// Capture the original input before a plan strips or replaces its copper.
#[derive(Clone, Copy)]
pub(crate) enum PlanInput {
    Bare,
    WithRoutes,
}

impl From<&pcbmaxxin_core::Board> for PlanInput {
    fn from(board: &pcbmaxxin_core::Board) -> Self {
        if board.segments.is_empty() && board.vias.is_empty() && board.doc.ast().arcs.is_empty() {
            Self::Bare
        } else {
            Self::WithRoutes
        }
    }
}

#[derive(Clone)]
pub(crate) struct Checked {
    islands: BTreeMap<Vec<String>, Island>,
    pub report: DrcReport,
    pub open_items: BTreeMap<String, Vec<[Endpoint; 2]>>,
    pub thermals: Vec<Thermal>,
    /// The project raises isolated copper from a warning to an error.
    island_errors: bool,
    violations: Findings,
    blocking: Findings,
}

impl Checked {
    // Compare fresh refills, not just totals. A translated reference and its
    // library warning move with the part; only translate those two anchors.
    pub(crate) fn validate_translation(
        &self,
        before: &Self,
        reference: &str,
        dx: f64,
        dy: f64,
    ) -> Result<(), PnrError> {
        self.validate_against(before)?;
        let mut allowed = before.violations.clone();
        for ((kind, objects), n) in &self.violations {
            let prefix = match kind.as_str() {
                "lib_footprint_issues" => Some(format!("Footprint {reference} at ")),
                "text_height" => Some(format!("Reference field of {reference} at ")),
                _ => None,
            };
            let mut key = objects.clone();
            if let Some(prefix) = prefix {
                for item in &mut key {
                    if let Some((x, y)) = item.strip_prefix(&prefix).and_then(|s| s.split_once(','))
                        && let (Ok(x), Ok(y)) = (x.parse::<f64>(), y.parse::<f64>())
                    {
                        let nm = |v: f64| (v * 1e6).round() / 1e6;
                        *item = format!("{prefix}{},{}", nm(x - dx), nm(y - dy));
                    }
                }
                key.sort();
            }
            let count = allowed.entry((kind.clone(), key)).or_default();
            *count = count
                .checked_sub(*n)
                .ok_or_else(|| PnrError::Drc(format!("new {kind}: {}", objects.join(", "))))?;
        }
        Ok(())
    }

    pub(crate) fn checkpoint_digest(&self) -> String {
        let mut h = blake3::Hasher::new();
        for entries in [&self.violations, &self.blocking] {
            let entries: Vec<_> = entries.iter().collect();
            serde_json::to_writer(&mut h, &entries).expect("serializable findings");
        }
        for (net, pairs) in &self.open_items {
            serde_json::to_writer(&mut h, &(net, pairs.len())).expect("serializable opens");
        }
        h.finalize().to_hex().to_string()
    }

    pub(crate) fn repair_layers(&mut self) -> impl Iterator<Item = &mut String> {
        self.thermals
            .iter_mut()
            .map(|t| &mut t.layer)
            .chain(self.islands.values_mut().map(|i| &mut i.layer))
    }

    pub(crate) fn island_counts(&self) -> BTreeMap<&str, usize> {
        let mut counts = BTreeMap::new();
        for ((kind, objects), n) in &self.violations {
            if kind == "isolated_copper"
                && let Some(island) = self.islands.get(objects)
            {
                *counts.entry(island.net.as_str()).or_default() += n;
            }
        }
        counts
    }

    pub(crate) fn islands_above<'a>(
        &'a self,
        before: Option<&'a Self>,
    ) -> impl Iterator<Item = &'a Island> {
        self.islands.iter().filter_map(move |(objects, island)| {
            let keep = match before {
                Some(prev) => {
                    let key = ("isolated_copper".to_owned(), objects.clone());
                    self.violations.get(&key) > prev.violations.get(&key)
                }
                None => true,
            };
            keep.then_some(island)
        })
    }

    fn more_opens<'a>(&'a self, before: &'a Self) -> impl Iterator<Item = &'a str> {
        self.open_items
            .iter()
            .filter(|(net, pairs)| pairs.len() > before.open_items.get(*net).map_or(0, Vec::len))
            .map(|(net, _)| net.as_str())
    }

    /// Nets whose poured copper this refill left open or in more pieces.
    pub(crate) fn broken_pours<'a>(
        &'a self,
        before: &'a Self,
    ) -> std::collections::BTreeSet<&'a str> {
        self.more_opens(before)
            .chain(
                self.islands_above(Some(before))
                    .map(|island| island.net.as_str()),
            )
            .collect()
    }

    /// Pads that only this refill left with too few thermal spokes. Both
    /// reports must use the same layer names.
    pub(crate) fn newly_starved<'a>(
        &'a self,
        before: &'a Self,
    ) -> impl Iterator<Item = &'a Thermal> {
        self.thermals.iter().filter(|t| {
            !before
                .thermals
                .iter()
                .any(|b| (&b.layer, b.center, &b.item) == (&t.layer, t.center, &t.item))
        })
    }

    pub(crate) fn validate_against(&self, before: &Self) -> Result<(), PnrError> {
        if self.report.unconnected_count != 0 {
            return Err(PnrError::Drc(format!(
                "{} open connections after refill: {:?}",
                self.report.unconnected_count,
                self.open_items.keys().take(6).collect::<Vec<_>>()
            )));
        }
        for (item, count) in &self.blocking {
            if *count > before.blocking.get(item).copied().unwrap_or(0) {
                return Err(PnrError::Drc(format!(
                    "new {}: {}",
                    item.0,
                    item.1.join(", ")
                )));
            }
        }
        Ok(())
    }

    /// Known ends of each open connection. A zone has none: KiCad reports a
    /// corner of its outline.
    pub(crate) fn open_ends(&self) -> impl Iterator<Item = Vec<(f64, f64)>> + '_ {
        self.open_items.values().flatten().map(|pair| {
            pair.iter()
                .filter_map(|end| match end {
                    Endpoint::Contact(x, y) => Some((*x, *y)),
                    Endpoint::Zone | Endpoint::Unknown => None,
                })
                .collect()
        })
    }

    /// The first open or blocking finding that `before` did not have.
    /// Unlike `validate_against`, this tolerates opens already there.
    pub(crate) fn new_blocking(&self, before: &Self) -> Option<String> {
        if let Some(net) = self.more_opens(before).next() {
            return Some(format!("new open on {net}"));
        }
        self.blocking.iter().find_map(|(item, n)| {
            (*n > before.blocking.get(item).copied().unwrap_or(0))
                .then(|| format!("new {}: {}", item.0, item.1.join(", ")))
        })
    }

    /// Whether a complete route can stand in for `other`: no net has more
    /// opens, no error is new and the pours have no more loose islands.
    /// Reroutes move islands around, so those compare by total only.
    pub(crate) fn replaces(&self, other: &Self) -> bool {
        let islands = |c: &Self| {
            c.report
                .by_type
                .get("isolated_copper")
                .copied()
                .unwrap_or(0)
        };
        self.open_items.iter().all(|(net, pairs)| {
            other
                .open_items
                .get(net)
                .is_some_and(|prior| pairs.len() <= prior.len())
        }) && self.new_errors(other).next().is_none()
            && islands(self) <= islands(other)
    }

    /// Blocking findings that `before` did not have, except islands the
    /// project only warns about.
    pub(crate) fn new_errors(&self, before: &Self) -> impl Iterator<Item = &(String, Vec<String>)> {
        self.blocking.iter().filter_map(|(item, n)| {
            ((self.island_errors || item.0 != "isolated_copper")
                && *n > before.blocking.get(item).copied().unwrap_or(0))
            .then_some(item)
        })
    }

    // Only completed nets can supply a reference for island multiplicity.
    // An open with no identifiable net cannot establish that any net was complete.
    pub(crate) fn validate_plan(&self, before: &Self, input: PlanInput) -> Result<(), PnrError> {
        self.validate_against(before)?;
        for (kind, items) in self.blocking.keys() {
            if kind != "isolated_copper" {
                continue;
            }
            if matches!(input, PlanInput::Bare)
                || before.open_items.contains_key("")
                || self
                    .islands
                    .get(items)
                    .is_none_or(|island| before.open_items.contains_key(&island.net))
            {
                return Err(PnrError::Drc(format!(
                    "isolated_copper without a connected input net: {}",
                    items.join(", ")
                )));
            }
        }
        Ok(())
    }

    /// Quality mode always starts from an unrouted input. Existing unrelated
    /// blockers such as a courtyard error can remain, but no islands can.
    pub(crate) fn clean_route_from(&self, input: &Self) -> bool {
        self.report.unconnected_count == 0
            && !self.report.by_type.contains_key("isolated_copper")
            && !self.report.by_type.contains_key("net_conflict")
            && self
                .blocking
                .iter()
                .all(|(item, n)| *n <= input.blocking.get(item).copied().unwrap_or(0))
    }

    pub fn improves(&self, before: &Self) -> bool {
        (self.report.unconnected_count < before.report.unconnected_count
            || (self.report.unconnected_count == before.report.unconnected_count
                && self.thermals.len() < before.thermals.len()))
            && self.open_items.iter().all(|(net, pairs)| {
                before
                    .open_items
                    .get(net)
                    .is_some_and(|prior| pairs.len() <= prior.len())
            })
            && self.new_findings(before).next().is_none()
    }

    pub(crate) fn reject_new_findings(&self, before: &Self) -> Result<(), PnrError> {
        let findings: Vec<_> = self
            .new_findings(before)
            .take(8)
            .map(|(kind, items)| format!("{kind}: {}", items.join(", ")))
            .collect();
        if findings.is_empty() {
            return Ok(());
        }
        Err(PnrError::Drc(format!(
            "routing introduced new KiCad findings: {}",
            findings.join("; ")
        )))
    }

    pub(crate) fn new_findings(
        &self,
        before: &Self,
    ) -> impl Iterator<Item = &(String, Vec<String>)> {
        self.violations.iter().filter_map(|(item, n)| {
            (*n > before.violations.get(item).copied().unwrap_or(0)).then_some(item)
        })
    }
}

// KiCad can create .kicad_prl next to the file it checks. Keep analysis
// commands read-only and preserve the board stem for project resolution.
pub(crate) fn isolated_check(
    path: &Path,
    all_tracks: bool,
    cancel: Option<&AtomicBool>,
) -> Result<Checked, PnrError> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(PnrError::DrcCancelled);
    }
    let io = |e: std::io::Error| PnrError::Drc(e.to_string());
    let dir = tempfile::tempdir().map_err(io)?;
    let copy = dir.path().join(
        path.file_name()
            .ok_or_else(|| PnrError::Drc("missing board name".into()))?,
    );
    std::fs::copy(path, &copy).map_err(io)?;
    for ext in ["kicad_pro", "kicad_dru"] {
        let rules = path.with_extension(ext);
        if rules.try_exists().map_err(io)? {
            std::fs::copy(rules, copy.with_extension(ext)).map_err(io)?;
        }
    }
    run_check_with_timeout(
        &copy,
        Refill::ReportOnly,
        all_tracks,
        default_timeout(&copy),
        cancel,
    )
}

pub fn score_report(board: &Path) -> Result<serde_json::Value, PnrError> {
    let checked = isolated_check(board, false, None)?;
    let mut report =
        serde_json::to_value(&checked.report).map_err(|e| PnrError::Drc(e.to_string()))?;
    report["opens_by_net"] = serde_json::json!(
        checked
            .open_items
            .iter()
            .map(|(name, pairs)| (name, pairs.len()))
            .collect::<BTreeMap<_, _>>()
    );
    Ok(report)
}

/// Report individual regressions even when other findings of the same kind disappeared.
pub fn compare(before: &Path, after: &Path) -> Result<serde_json::Value, PnrError> {
    use serde_json::json;
    fn extra(a: &Findings, b: &Findings) -> Vec<serde_json::Value> {
        a.iter()
            .filter_map(|(key, n)| {
                let count = n.saturating_sub(b.get(key).copied().unwrap_or_default());
                (count > 0).then(|| json!({"kind":key.0,"items":key.1,"count":count}))
            })
            .collect()
    }
    let a = isolated_check(before, true, None)?;
    let b = isolated_check(after, true, None)?;
    let opens = |report: &Checked| {
        report
            .open_items
            .iter()
            .map(|(name, pairs)| (name.clone(), pairs.len()))
            .collect::<BTreeMap<_, _>>()
    };
    Ok(
        json!({"before":a.report,"after":b.report,"opens_before":opens(&a),"opens_after":opens(&b),
        "added":extra(&b.violations,&a.violations),"removed":extra(&a.violations,&b.violations),
        "new_blocking":extra(&b.blocking,&a.blocking)}),
    )
}

pub(crate) fn default_timeout(board_path: &Path) -> Duration {
    const BASE_SECS: u64 = 90;
    const MAX_SECS: u64 = 420;
    const BYTES_PER_EXTRA_SEC: u64 = 400_000;
    let extra = std::fs::metadata(board_path)
        .map(|m| m.len() / BYTES_PER_EXTRA_SEC)
        .unwrap_or(0);
    Duration::from_secs(BASE_SECS.saturating_add(extra).min(MAX_SECS))
}

/// Run `kicad-cli pcb drc --format json` and parse violation counts.
pub fn run_kicad_drc(board_path: &Path) -> Result<DrcReport, PnrError> {
    Ok(run_check_with_timeout(
        board_path,
        Refill::ReportOnly,
        false,
        default_timeout(board_path),
        None,
    )?
    .report)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refill {
    ReportOnly,
    /// KiCad rewrites the board. Only use on a scratch copy.
    SaveBoard,
}

// By default KiCad names one error per track, and not always the same one.
// Another error of a retained track would then look new, so compare them all.
pub(crate) fn refill_copy(path: &Path) -> Result<Checked, PnrError> {
    run_check_with_timeout(path, Refill::SaveBoard, true, default_timeout(path), None)
}

pub(crate) fn check(board_path: &Path) -> Result<Checked, PnrError> {
    run_check_with_timeout(
        board_path,
        Refill::ReportOnly,
        true,
        default_timeout(board_path),
        None,
    )
}

pub(crate) fn check_routes_until(
    board_path: &Path,
    timeout: Duration,
    refill: Refill,
) -> Result<Checked, PnrError> {
    run_check_with_timeout(board_path, refill, true, timeout, None)
}

fn drain_pipe(
    rx: mpsc::Receiver<Vec<u8>>,
    deadline: Instant,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u8>, PnrError> {
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(PnrError::DrcCancelled);
        }
        let step = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(20));
        match rx.recv_timeout(step) {
            Ok(buf) => return Ok(buf),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(Vec::new()),
            Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() >= deadline => {
                return Err(PnrError::DrcTimeout(format!(
                    "kicad-cli timed out after {}s",
                    timeout.as_secs()
                )));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

fn run_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<Output, PnrError> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(PnrError::DrcCancelled);
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| PnrError::Drc(format!("failed to invoke kicad-cli: {e}")))?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let (out_tx, out_rx) = mpsc::sync_channel(1);
    let (err_tx, err_rx) = mpsc::sync_channel(1);
    let _out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        let _ = out_tx.send(buf);
    });
    let _err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        let _ = err_tx.send(buf);
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child
            .try_wait()
            .map_err(|e| PnrError::Drc(format!("failed waiting on kicad-cli: {e}")))?
        {
            Some(status) => break status,
            None if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(PnrError::DrcCancelled);
            }
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(PnrError::DrcTimeout(format!(
                    "kicad-cli timed out after {}s",
                    timeout.as_secs()
                )));
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    // Keep cancellation and the deadline active while draining pipes so a
    // descendant holding stdout/stderr FDs cannot wedge past cancellation.
    let stdout = drain_pipe(out_rx, deadline, timeout, cancel)?;
    let stderr = drain_pipe(err_rx, deadline, timeout, cancel)?;
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

#[derive(Clone, Copy)]
struct DrcCliCaps {
    refill_zones: bool,
    save_board: bool,
}

fn drc_cli_caps(cancel: Option<&AtomicBool>) -> Result<DrcCliCaps, PnrError> {
    use std::sync::OnceLock;
    static CAPS: OnceLock<DrcCliCaps> = OnceLock::new();
    if let Some(&cached) = CAPS.get() {
        return Ok(cached);
    }
    let mut cmd = Command::new("kicad-cli");
    cmd.args(["pcb", "drc", "--help"]);
    let out = run_with_timeout(&mut cmd, Duration::from_secs(15), cancel)?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(PnrError::Drc(format!(
            "kicad-cli pcb drc --help failed ({}): {stderr}",
            out.status
        )));
    }
    let help = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let caps = DrcCliCaps {
        refill_zones: help.contains("--refill-zones"),
        save_board: help.contains("--save-board"),
    };
    // Only cache after a successful probe so a transient timeout cannot poison
    // the process for all later calls.
    let _ = CAPS.set(caps);
    Ok(caps)
}

fn run_check_with_timeout(
    board_path: &Path,
    refill: Refill,
    all_tracks: bool,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<Checked, PnrError> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(PnrError::DrcCancelled);
    }
    let caps = drc_cli_caps(cancel)?;
    if refill == Refill::SaveBoard && (!caps.refill_zones || !caps.save_board) {
        let board =
            pcbmaxxin_core::Board::load(board_path).map_err(|e| PnrError::Drc(e.to_string()))?;
        if board.doc.ast().zones.iter().any(|z| !z.has_keepout) {
            return Err(PnrError::Drc(
                "kicad-cli lacks --refill-zones/--save-board required to refill board zones".into(),
            ));
        }
    }
    let scratch = tempfile::tempdir().map_err(|e| PnrError::Drc(e.to_string()))?;
    let tmp = scratch.path().join("drc.json");
    let mut cmd = Command::new("kicad-cli");
    cmd.args(["pcb", "drc", "--format", "json", "--severity-all"])
        .args(caps.refill_zones.then_some("--refill-zones"))
        .args(all_tracks.then_some("--all-track-errors"))
        .args(
            (refill == Refill::SaveBoard && caps.refill_zones && caps.save_board)
                .then_some("--save-board"),
        )
        .arg("-o")
        .arg(&tmp)
        .arg(board_path);
    let output = run_with_timeout(&mut cmd, timeout, cancel)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(PnrError::Drc(format!(
            "kicad-cli failed ({}): {stderr}",
            output.status
        )));
    }
    let text = std::fs::read_to_string(&tmp)
        .map_err(|e| PnrError::Drc(format!("failed to read DRC json: {e}")))?;

    parse_report(&text)
}

pub(crate) fn parse_report(text: &str) -> Result<Checked, PnrError> {
    let raw: RawDrc =
        serde_json::from_str(text).map_err(|e| PnrError::Drc(format!("invalid DRC json: {e}")))?;

    let mut by_type = BTreeMap::new();
    let mut violations = BTreeMap::new();
    let mut blocking = BTreeMap::new();
    let mut thermals = Vec::new();
    let mut islands = BTreeMap::new();
    for item in &raw.violations {
        if item.kind == "starved_thermal"
            && let Some((_, tail)) = item.description.split_once("(layer ")
            && let Some((layer, _)) = tail.split_once(';')
            && let Some(pad) = item.items.iter().find(|i| {
                i.description.starts_with("Pad ") || i.description.starts_with("PTH pad ")
            })
            && let Some(p) = &pad.pos
        {
            let zone = item
                .items
                .iter()
                .find(|i| i.description.starts_with("Zone "));
            thermals.push(Thermal {
                zone_id: zone.and_then(|z| z.uuid.clone()),
                isolated: item.description.contains("connected to isolated island"),
                layer: layer.to_owned(),
                center: (p.x, p.y),
                item: pad.description.clone(),
            });
        }
        *by_type.entry(item.kind.clone()).or_insert(0) += 1;
        let mut objects: Vec<_> = item
            .items
            .iter()
            .map(|x| match &x.pos {
                Some(p) => format!("{} at {},{}", x.description, p.x, p.y),
                None => x.description.clone(),
            })
            .collect();
        objects.sort();
        if item.kind == "isolated_copper"
            && let Some(zone) = item
                .items
                .iter()
                .find(|i| i.description.starts_with("Zone "))
            && let Some(pos) = &zone.pos
            && let Some(net) = zone.net().filter(|name| !name.is_empty())
            && let Some((_, tail)) = zone.description.rsplit_once("] on ")
            && let Some(layer) = tail.split(',').next()
        {
            islands.insert(
                objects.clone(),
                Island {
                    net: net.to_owned(),
                    layer: layer.to_owned(),
                    anchor: (pos.x, pos.y),
                },
            );
        }
        // KiCad reports isolated fill once per island, often with identical
        // zone anchors. Keep the multiplicity, not just the set of zones.
        if item.severity != "warning"
            || matches!(
                item.kind.as_str(),
                "track_dangling" | "via_dangling" | "isolated_copper"
            )
        {
            *blocking
                .entry((item.kind.clone(), objects.clone()))
                .or_insert(0) += 1;
        }
        *violations.entry((item.kind.clone(), objects)).or_insert(0) += 1;
    }

    // KiCad can return the same thermal violations in different orders.
    // Keep spoke placement, batch splits and the exported trace order stable.
    thermals.sort_by(|a, b| {
        a.layer
            .cmp(&b.layer)
            .then_with(|| a.center.0.total_cmp(&b.center.0))
            .then_with(|| a.center.1.total_cmp(&b.center.1))
            .then_with(|| a.item.cmp(&b.item))
            .then_with(|| a.zone_id.cmp(&b.zone_id))
    });
    let report = DrcReport {
        violation_count: raw.violations.len(),
        unconnected_count: raw.unconnected_items.len(),
        schematic_parity_count: raw.schematic_parity.len(),
        by_type,
    };
    let mut open_items = BTreeMap::<String, Vec<_>>::new();
    for open in raw.unconnected_items {
        let net = open.items.iter().find_map(DrcItem::net).unwrap_or_default();
        let pair = match open.items.as_slice() {
            [a, b] => [a.endpoint(), b.endpoint()],
            _ => [Endpoint::Unknown, Endpoint::Unknown],
        };
        open_items.entry(net.to_owned()).or_default().push(pair);
    }
    Ok(Checked {
        islands,
        report,
        thermals,
        island_errors: raw
            .violations
            .iter()
            .any(|v| v.kind == "isolated_copper" && v.severity != "warning"),
        open_items,
        violations,
        blocking,
    })
}

#[test]
fn fixing_ground_must_not_split_another_plane() {
    // KiCad 10 ULX3S open records, trimmed to endpoint descriptions and positions.
    let before = parse_report(
        r#"{"violations":[],"unconnected_items":[
        {"type":"unconnected_items","items":[
            {"description":"PTH pad 1 [GND] of LCD1","pos":{"x":147.92,"y":100.79}},
            {"description":"Zone [GND] on B.Cu, priority 0","pos":{"x":94.1,"y":61.42}}]},
        {"type":"unconnected_items","items":[
            {"description":"Track [GND] on F.Cu, length 0.1000 mm","pos":{"x":131.68,"y":89.0}},
            {"description":"Track [GND] on F.Cu, length 0.2828 mm","pos":{"x":131.68,"y":86.7}}]}
    ]}"#,
    )
    .unwrap();
    let after = parse_report(
        r#"{"violations":[],"unconnected_items":[
        {"type":"unconnected_items","items":[
            {"description":"Pad 1 [+3V3] of R32 on B.Cu","pos":{"x":130.58,"y":98.7875}},
            {"description":"Track [+3V3] on F.Cu, length 0.8000 mm","pos":{"x":131.68,"y":93.0}}]}
    ]}"#,
    )
    .unwrap();
    assert!(matches!(before.open_items["GND"][0][1], Endpoint::Zone));
    assert!(!after.improves(&before));
}

#[test]
#[ignore = "set DEMOS to the KiCad 10.0.8 demo directory; requires kicad-cli"]
fn bare_input_cannot_grandfather_isolated_copper() {
    use pcbmaxxin_core::Board;
    let input = std::path::PathBuf::from(std::env::var_os("DEMOS").expect("DEMOS"))
        .join("cm5_minima/CM5_MINIMA_3.kicad_pcb");
    let board = Board::load(&input).unwrap();
    let routed = isolated_check(&input, true, None).unwrap();
    assert_eq!(routed.report.unconnected_count, 0);
    assert!(routed.islands.values().any(|island| island.net == "GND"));
    assert!(
        routed
            .validate_plan(&routed, PlanInput::from(&board))
            .is_ok()
    );
    assert!(!routed.clean_route_from(&routed));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partial.kicad_pcb");
    std::fs::copy(
        input.with_extension("kicad_pro"),
        path.with_extension("kicad_pro"),
    )
    .unwrap();
    let mut bare = board.clone();
    bare.strip_routes();
    bare.save(&path).unwrap();
    let bare = Board::load(&path).unwrap();
    assert!(
        routed
            .validate_plan(&routed, PlanInput::from(&bare))
            .is_err()
    );

    // Both partial boards retain the same GND zone warning. Only the one
    // with an unrelated PCIe open has a completed GND reference.
    for (name, allowed) in [("GND", false), ("/CM5/PCIE_PI.RX_P", true)] {
        let mut partial = board.clone();
        let id = board.nets.iter().find(|n| n.name == name).unwrap().id;
        partial.strip_nets(&[id].into()).unwrap();
        partial.save(&path).unwrap();
        let before = check(&path).unwrap();
        assert!(before.open_items.contains_key(name));
        assert!(routed.validate_against(&before).is_ok());
        assert_eq!(
            routed
                .validate_plan(&before, PlanInput::from(&partial))
                .is_ok(),
            allowed,
            "{name}"
        );
    }
}

#[test]
fn drc_policy_distinguishes_multiplicity_severity_and_net_conflict() {
    let base = parse_report(
        r#"{"violations":[
            {"type":"clearance","severity":"error","items":[{"description":"Track [A] on F.Cu","pos":{"x":1.0,"y":2.0}}]},
            {"type":"silk_overlap","severity":"warning","items":[{"description":"Ref R1","pos":{"x":3.0,"y":4.0}}]}
        ],"unconnected_items":[
            {"type":"unconnected_items","items":[{"description":"Pad 1 [A]","pos":{"x":0.0,"y":0.0}},{"description":"Pad 2 [A]","pos":{"x":1.0,"y":0.0}}]}
        ]}"#,
    )
    .unwrap();
    // Preserving the exact pre-existing blocker passes both validators once opens close.
    let same_blocker = parse_report(
        r#"{"violations":[
            {"type":"clearance","severity":"error","items":[{"description":"Track [A] on F.Cu","pos":{"x":1.0,"y":2.0}}]},
            {"type":"silk_overlap","severity":"warning","items":[{"description":"Ref R1","pos":{"x":3.0,"y":4.0}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(same_blocker.validate_against(&base).is_ok());
    assert!(same_blocker.clean_route_from(&base));

    // Raising multiplicity of the same blocking finding from 1 -> 2 is rejected by both.
    let doubled = parse_report(
        r#"{"violations":[
            {"type":"clearance","severity":"error","items":[{"description":"Track [A] on F.Cu","pos":{"x":1.0,"y":2.0}}]},
            {"type":"clearance","severity":"error","items":[{"description":"Track [A] on F.Cu","pos":{"x":1.0,"y":2.0}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(doubled.validate_against(&base).is_err());
    assert!(!doubled.clean_route_from(&base));

    // A warning-severity net_conflict is vetoed by clean_route_from but not validate_against.
    let net_conflict = parse_report(
        r#"{"violations":[
            {"type":"net_conflict","severity":"warning","items":[{"description":"Pad 1 [A]","pos":{"x":0.0,"y":0.0}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(net_conflict.validate_against(&base).is_ok());
    assert!(!net_conflict.clean_route_from(&base));

    // Escalating severity (warning -> error) on an identical finding key passes improves
    // (which tracks violations) but fails validate_against and clean_route_from (blocking).
    let escalated = parse_report(
        r#"{"violations":[
            {"type":"silk_overlap","severity":"error","items":[{"description":"Ref R1","pos":{"x":3.0,"y":4.0}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(escalated.improves(&base));
    assert!(escalated.validate_against(&base).is_err());
    assert!(!escalated.clean_route_from(&base));

    // A new ordinary non-blocking warning passes both blockers checks but fails improves.
    let new_warning = parse_report(
        r#"{"violations":[
            {"type":"silk_overlap","severity":"warning","items":[{"description":"Ref R9","pos":{"x":5.0,"y":6.0}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(new_warning.validate_against(&base).is_ok());
    assert!(new_warning.clean_route_from(&base));
    assert!(!new_warning.improves(&base));

    // track_dangling and via_dangling are treated as blocking even at warning severity.
    for kind in ["track_dangling", "via_dangling"] {
        let dangling = parse_report(&format!(
            r#"{{"violations":[
                {{"type":"{kind}","severity":"warning","items":[{{"description":"Track [A] on F.Cu","pos":{{"x":2.0,"y":2.0}}}}]}}
            ],"unconnected_items":[]}}"#
        ))
        .unwrap();
        assert!(dangling.validate_against(&base).is_err(), "{kind}");
        assert!(!dangling.clean_route_from(&base), "{kind}");
    }

    // Even a pre-existing warning-severity net_conflict stays vetoed by clean_route_from.
    let base_with_conflict = parse_report(
        r#"{"violations":[
            {"type":"net_conflict","severity":"warning","items":[{"description":"Pad 1 [A]","pos":{"x":0.0,"y":0.0}}]}
        ],"unconnected_items":[
            {"type":"unconnected_items","items":[{"description":"Pad 1 [A]","pos":{"x":0.0,"y":0.0}},{"description":"Pad 2 [A]","pos":{"x":1.0,"y":0.0}}]}
        ]}"#,
    )
    .unwrap();
    assert!(net_conflict.validate_against(&base_with_conflict).is_ok());
    assert!(!net_conflict.clean_route_from(&base_with_conflict));
}

#[test]
fn validate_translation_consumes_each_baseline_anchor_at_most_once() {
    let before = parse_report(
        r#"{"violations":[
            {"type":"text_height","severity":"warning","items":[{"description":"Reference field of R2","pos":{"x":10.0,"y":20.0}}]},
            {"type":"text_height","severity":"warning","items":[{"description":"Reference field of R20","pos":{"x":10.0,"y":20.0}}]},
            {"type":"silk_overlap","severity":"warning","items":[{"description":"Reference field of R2","pos":{"x":10.0,"y":20.0}}]},
            {"type":"lib_footprint_issues","severity":"warning","items":[
                {"description":"Footprint R2","pos":{"x":8.5,"y":20.0}},
                {"description":"Footprint R2","pos":{"x":9.5,"y":20.0}}
            ]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    // Moving R2 by (+1, -0.5) shifts both whitelisted kinds and flips the
    // lexicographic order of identical-prefix items ("10.5" < "9.5").
    let moved_once = parse_report(
        r#"{"violations":[
            {"type":"text_height","severity":"warning","items":[{"description":"Reference field of R2","pos":{"x":11.0,"y":19.5}}]},
            {"type":"lib_footprint_issues","severity":"warning","items":[
                {"description":"Footprint R2","pos":{"x":9.5,"y":19.5}},
                {"description":"Footprint R2","pos":{"x":10.5,"y":19.5}}
            ]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(
        moved_once
            .validate_translation(&before, "R2", 1.0, -0.5)
            .is_ok()
    );

    // Prefix boundary: moving R2 must not translate R20 or non-whitelisted silk_overlap,
    // even when matching baseline findings exist at the unshifted position.
    let wrong_ref = parse_report(
        r#"{"violations":[
            {"type":"text_height","severity":"warning","items":[{"description":"Reference field of R20","pos":{"x":11.0,"y":19.5}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(
        wrong_ref
            .validate_translation(&before, "R2", 1.0, -0.5)
            .is_err()
    );
    let wrong_kind = parse_report(
        r#"{"violations":[
            {"type":"silk_overlap","severity":"warning","items":[{"description":"Reference field of R2","pos":{"x":11.0,"y":19.5}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(
        wrong_kind
            .validate_translation(&before, "R2", 1.0, -0.5)
            .is_err()
    );

    // Two distinct coordinates that round to the same baseline anchor must not both consume it.
    let collision = parse_report(
        r#"{"violations":[
            {"type":"text_height","severity":"warning","items":[{"description":"Reference field of R2","pos":{"x":11.0,"y":19.5}}]},
            {"type":"text_height","severity":"warning","items":[{"description":"Reference field of R2","pos":{"x":11.0000001,"y":19.5}}]}
        ],"unconnected_items":[]}"#,
    )
    .unwrap();
    assert!(
        collision
            .validate_translation(&before, "R2", 1.0, -0.5)
            .is_err()
    );
}
