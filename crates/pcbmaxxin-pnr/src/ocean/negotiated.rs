//! Board-wide negotiated routing. Each net owns its paths and the exact set
//! of lattice resources they reserve. A round revisits only competing nets.
//! Temporary overlap is allowed during search, never during legalization.
pub mod checkpoint;
mod custom;
mod escape;
mod grid;
pub(super) mod islands;
mod local;
pub mod plan;
pub mod quality;
mod round;
mod search;
mod toll;
mod widen;
pub use widen::{Targets, Widened, widen};
use super::{Board, Circuit, Knobs, OceanSummary, Pin2Pin, TrackSegment, Via};
pub use escape::shift_passives;
use grid::{CopperRef, Grid, Resource, Step};
use pcbmaxxin_core::{
    Rect, Side,
    metrics::{PairMetrics, differential_pairs},
};
use search::{Mode, ProbeCosts, ProbePolicy, RouteFailure, Search};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

type Point = (f64, f64);

/// Only the copper ring may overlap its own SMD pad. The drill must
/// remain outside the opening unless this is an exposed thermal land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Annulus {
    Separate,
    AllowContact,
}

#[derive(Clone, Copy, Debug)]
enum SearchOrder {
    Alternate,
    EscapeDenseArray,
}

/// The copper one net is routed with and the clearance it keeps from
/// other nets' copper. Two nets keep the larger of their two gaps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Profile {
    pub width: f64,
    pub diameter: f64,
    pub drill: f64,
    pub gap: f64,
}

impl Profile {
    fn max(self, other: Self) -> Self {
        Self {
            width: self.width.max(other.width),
            diameter: self.diameter.max(other.diameter),
            drill: self.drill.max(other.drill),
            gap: self.gap.max(other.gap),
        }
    }
}

// What a net's single non-default class declares for coupled pairs. This must
// not change grid selection until a task explicitly declares both legs.
#[derive(Clone, Debug)]
struct PairClass {
    name: String,
    width: Option<f64>,
    gap: Option<f64>,
}
type PairClasses = BTreeMap<u32, PairClass>;

// Nets whose class differs from Default, sorted by net ID.
#[derive(Clone)]
struct NetClasses {
    normal: Profile,
    exceptions: std::sync::Arc<[(u32, Profile)]>,
}

impl std::fmt::Debug for NetClasses {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map()
            .entry(&"default", &self.normal)
            .entries(self.assigned())
            .finish()
    }
}

/// True when `s` contains a KiCad bus group `{A B}` (whitespace inside braces)
/// or unbalanced braces outside `~{...}` overbars.
fn has_bus_group(s: &str) -> bool {
    let mut rest = s;
    while let Some(i) = rest.find('{') {
        let Some(j) = rest[i + 1..].find('}') else {
            return true;
        };
        let inside = &rest[i + 1..i + 1 + j];
        if inside.contains('{') || inside.chars().any(char::is_whitespace) {
            return true;
        }
        rest = &rest[i + 2 + j..];
    }
    rest.contains('}')
}

/// Validate that every `{...}` in `pattern` is a KiCad `~{...}` overbar (never
/// a bus group or regex quantifier) and return whether Tcl `wxRegEx` accepts it.
fn check_braces(pattern: &str) -> Option<bool> {
    if !pattern.contains(['{', '}']) {
        return Some(true);
    }
    let bytes = pattern.as_bytes();
    let mut i = 0;
    let mut tcl_regex_ok = true;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if i == 0 || bytes[i - 1] != b'~' {
                    return None;
                }
                let close = pattern[i + 1..].find('}')? + i + 1;
                let inside = &pattern[i + 1..close];
                if inside.contains('{') || inside.chars().any(char::is_whitespace) {
                    return None;
                }
                // In Tcl ARE (wxRegEx), `{` followed by a digit starts a bound
                // quantifier (valid like `{2}` or syntax error like `{3CY}`).
                // Refuse valid bounds; treat invalid `{3CY}` as wildcard-only.
                if inside.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    if inside.bytes().all(|b| b.is_ascii_digit() || b == b',') {
                        return None;
                    }
                    tcl_regex_ok = false;
                }
                i = close + 1;
            }
            b'}' => return None,
            _ => i += 1,
        }
    }
    Some(tcl_regex_ok)
}

/// The regexes that together match at least every net KiCad 9 assigns
/// with `pattern`. KiCad tries an anchored regex and an anchored wildcard
/// (EDA_COMBINED_MATCHER, CTX_NETCLASS). `None` when KiCad could match
/// more than these can show: it expands bus vectors and groups first, and
/// its Tcl regex syntax differs on escapes, numeric braces, brackets and
/// lookaround. Keep `\d` intact for the regex and literal for the wildcard.
fn net_selector(pattern: &str) -> Option<Vec<String>> {
    if pattern.is_empty()
        || pattern.contains(['[', ']'])
        || pattern.contains("(?")
        || pattern.split(r"\d").any(|part| part.contains('\\'))
    {
        return None;
    }
    let tcl_regex_ok = check_braces(pattern)?;
    let mut wildcard = String::from("^");
    for c in pattern.chars() {
        match c {
            '?' => wildcard.push('.'),
            '*' => wildcard.push_str(".*"),
            c => wildcard.push_str(&regex::escape(&c.to_string())),
        }
    }
    wildcard.push('$');
    let mut selector = vec![wildcard];
    // Tcl rejects a leading quantifier ('+5V') and `{<digit><non-digit>}`
    // overbars like `~{3CY}`, so only the wildcard applies there.
    if tcl_regex_ok && !pattern.starts_with(['*', '+', '?']) {
        let escaped = pattern.replace('{', "\\{").replace('}', "\\}");
        let head = if escaped.starts_with('^') { "" } else { "^" };
        let tail = if escaped.ends_with('$') { "" } else { "$" };
        let anchored = format!("{head}{escaped}{tail}");
        regex::Regex::new(&anchored).ok()?;
        selector.push(anchored);
    }
    Some(selector)
}

struct Resolved {
    classes: NetClasses,
    non_default: std::sync::Arc<[u32]>,
    pairs: PairClasses,
    targets: widen::Targets,
}

impl NetClasses {
    fn assigned(&self) -> impl Iterator<Item = (u32, Profile)> + '_ {
        self.exceptions.iter().copied()
    }

    fn view_count(&self) -> usize {
        self.views_for(None)
    }

    pub(super) fn profile(&self, net: u32) -> Profile {
        self.exception(net).unwrap_or(self.normal)
    }

    /// If every active net shares one profile, return it so a single view
    /// suffices without widening. Returns `None` for full-board (`None`) or
    /// multi-profile active sets.
    pub(super) fn single_profile(&self, active_nets: Option<&HashSet<u32>>) -> Option<Profile> {
        let set = active_nets?;
        let mut single: Option<Profile> = None;
        for &id in set {
            let p = self.profile(id);
            match single {
                None => single = Some(p),
                Some(prev) if prev == p => {}
                Some(_) => return None,
            }
        }
        Some(single.unwrap_or(self.normal))
    }

    /// Number of routing views required to give every active class profile its
    /// own unmerged view.
    pub(super) fn views_for(&self, active_nets: Option<&HashSet<u32>>) -> usize {
        if self.single_profile(active_nets).is_some() {
            return 1;
        }
        let mut distinct = Vec::new();
        for (id, profile) in self.assigned() {
            if active_nets.is_none_or(|set| set.contains(&id)) && !distinct.contains(&profile) {
                distinct.push(profile);
            }
        }
        1 + distinct.len()
    }

    fn exception(&self, net: u32) -> Option<Profile> {
        let i = self
            .exceptions
            .binary_search_by_key(&net, |&(id, _)| id)
            .ok()?;
        Some(self.exceptions[i].1)
    }

    /// `None` when KiCad could assign a class this router cannot see.
    fn resolve(
        board: &Board,
        settings: &serde_json::Value,
        normal: Profile,
        class: impl Fn(&serde_json::Value) -> Profile,
        taper: &[String],
    ) -> Option<Resolved> {
        let classes = settings["classes"].as_array()?;
        // A tapered class starts at the Default width and is widened later.
        let tapered: Vec<_> = classes
            .iter()
            .map(|c| c["name"].as_str().is_some_and(|n| taper.iter().any(|t| t == n)))
            .collect();
        let mut targets = widen::Targets::new();
        let class = |i: usize| {
            let p = class(&classes[i]);
            if tapered[i] { Profile { width: p.width.min(normal.width), ..p } } else { p }
        };
        let full_width = |i: usize| classes[i]["track_width"].as_f64();
        // Lower numbers win. Before schema 4 KiCad ranks them in file order.
        let rank = |i: usize| (classes[i]["priority"].as_i64().unwrap_or(i as i64), classes[i]["name"].as_str());
        let index = |value: &serde_json::Value| {
            let name = value.as_str().filter(|&s| !s.is_empty() && s != "Default")?;
            classes.iter().position(|c| c["name"].as_str() == Some(name))
        };
        // Schema 3 replaced the classes' member lists with patterns.
        // Older projects have only member lists, which KiCad migrates to
        // patterns and which then replace any saved ones. Newer projects
        // may still carry member lists, but KiCad ignores them.
        let schema = settings["meta"]["version"].as_u64().unwrap_or(0);
        let mut rows = Vec::new();
        if schema < 3 {
            for class in classes.iter().filter(|c| !c["nets"].is_null()) {
                for name in class["nets"].as_array()? {
                    rows.push((name.as_str()?, &class["name"]));
                }
            }
        } else if !settings["netclass_patterns"].is_null() {
            for entry in settings["netclass_patterns"].as_array()? {
                rows.push((entry["pattern"].as_str()?, &entry["netclass"]));
            }
        }
        let mut selectors = Vec::new();
        let mut indices = Vec::new();
        for (pattern, name) in rows {
            let Some(i) = index(name) else { continue };
            // KiCad saves empty rows from its pattern table unchanged.
            if pattern.is_empty() {
                continue;
            }
            // Schema 0 wrote overbars as ~X, which KiCad rewrites to ~{X}
            // before matching. Leave that migration to KiCad.
            if schema == 0 && pattern.contains('~') {
                return None;
            }
            for regex in net_selector(pattern)? {
                selectors.push(regex);
                indices.push(i);
            }
        }
        let selectors = regex::RegexSet::new(&selectors).ok()?;
        let assignments = &settings["netclass_assignments"];
        if !assignments.is_null() && !assignments.is_object() {
            return None;
        }
        // A bus net without its own class inherits one from its members
        // (GetEffectiveNetClass). Not modelled here.
        if board
            .net_name_by_id
            .values()
            .any(|n| (n.contains("..") && n.contains('[')) || has_bus_group(n))
        {
            return None;
        }
        let mut exceptions = Vec::new();
        let mut non_default = Vec::new();
        let mut pairs = PairClasses::new();
        for (&id, name) in &board.net_name_by_id {
            // A class may match as both a wildcard and a regular expression.
            let mut hits: BTreeSet<_> = selectors.matches(name).iter().map(|i| indices[i]).collect();
            if let Some(assigned) = assignments.get(name) {
                hits.extend(assigned.as_array()?.iter().filter_map(index));
            }
            if id == 0 || hits.is_empty() {
                continue;
            }
            non_default.push(id);
            let target = hits.iter().filter(|&&i| tapered[i]).filter_map(|&i| full_width(i));
            if let Some(target) = target.reduce(f64::max).filter(|&w| w > normal.width) {
                targets.insert(name.clone(), target);
            }
            if let Some(&i) = hits.first().filter(|_| hits.len() == 1) {
                let c = &classes[i];
                let size = |key: &str| c[key].as_f64().filter(|w| (0.01..=5.).contains(w));
                pairs.insert(
                    id,
                    PairClass {
                        name: c["name"].as_str().unwrap_or_default().into(),
                        width: size("diff_pair_width"),
                        gap: size("diff_pair_gap"),
                    },
                );
            }
            // KiCad takes the width from the highest-priority class that
            // sets one, and from Default only if none does. Keep the
            // conservative maximum for via dimensions and clearance.
            let width = hits
                .iter()
                .filter(|&&i| full_width(i).is_some_and(|w| w > 0.))
                .min_by_key(|&&i| rank(i))
                .map_or(normal.width, |&i| class(i).width);
            let p = Profile { width, ..hits.iter().fold(normal, |p, &i| p.max(class(i))) };
            if p != normal {
                exceptions.push((id, p));
            }
        }
        non_default.sort_unstable();
        exceptions.sort_unstable_by_key(|&(id, _)| id);
        Some(Resolved {
            classes: Self { normal, exceptions: exceptions.into() },
            non_default: non_default.into(),
            pairs,
            targets,
        })
    }
}

// Retry increasingly direct escapes through the remaining signal layers.
// Weights are in tenths. Via costs are equivalent wire lengths in mm.
// These are search prices, never changes to copper dimensions or spacing.
#[derive(Debug)]
struct Detour {
    target_weight: u32,
    neighbor_weight: u32,
    via_mm: f64,
    via_pressure: u32,
    prices: &'static [u32],
    max_blockers: usize,
    expansions: [usize; 2],
    budget: usize,
    layers: Channels,
}

#[derive(Debug, Clone, Copy)]
enum Channels {
    AvoidSplitPlanes,
    AvoidLargePlanes,
}

// Share coarse pour coverage between layer pricing and detour selection.
fn layer_pour_coverage(board: &Board, layer: &str) -> f64 {
    let span = board.outline.width().max(board.outline.height());
    if span <= 0. {
        return 0.;
    }
    let pitch = span / 64.;
    let width = (board.outline.width() / pitch).ceil().max(1.) as usize;
    let height = (board.outline.height() / pitch).ceil().max(1.) as usize;
    let origin = (board.outline.x0 + pitch / 2., board.outline.y0 + pitch / 2.);
    let mut cells = vec![false; width * height];
    for pour in board.pours.values().flatten().filter(|p| p.layer == layer) {
        pour.rasterize(origin, pitch, width, &mut cells);
    }
    cells.iter().filter(|&&b| b).count() as f64 / cells.len() as f64
}

// A small local pour does not turn an otherwise usable signal layer into
// a plane. Sample the outline at coarse pitch only to choose search lanes;
// the ordinary grid still decides whether each step and drill is legal.
fn detour_channels(grid: &Grid, board: &Board) -> Option<(u32, u32)> {
    if grid.views().count() != 1 {
        return None;
    }
    let mut free = false;
    let mut split = 0;
    let mut large = 0;
    for (i, layer) in grid.layers.iter().enumerate() {
        if matches!(layer.as_str(), "F.Cu" | "B.Cu") {
            continue;
        }
        let mut owners = board
            .zone_layers_by_net
            .values()
            .filter(|ls| ls.contains(layer));
        if owners.next().is_none() {
            free = true;
        } else if owners.next().is_some() {
            split |= 1 << i;
        } else if layer_pour_coverage(board, layer) >= 0.5 {
            large |= 1 << i;
        }
    }
    (free && split != 0).then_some((split, split | large))
}

#[derive(Clone, Copy, Debug)]
struct SearchCosts {
    weight: u32,
    via_pressure: u32,
    blocked_layers: u32,
    smd_via_penalty: u32,
}

const DETOURS: &[Detour] = &[
    Detour {
        target_weight: 18,
        neighbor_weight: 15,
        via_mm: 1.235,
        via_pressure: 3,
        prices: &[35, 100, 170],
        max_blockers: 4,
        expansions: [100_000, 80_000],
        budget: 80_000_000,
        layers: Channels::AvoidSplitPlanes,
    },
    Detour {
        target_weight: 30,
        neighbor_weight: 24,
        via_mm: 2.0,
        via_pressure: 10,
        prices: &[110, 250, 450],
        max_blockers: 4,
        expansions: [85_000, 60_000],
        budget: 48_000_000,
        layers: Channels::AvoidSplitPlanes,
    },
    Detour {
        target_weight: 40,
        neighbor_weight: 25,
        via_mm: 0.71,
        via_pressure: 2,
        prices: &[35, 80, 170, 290, 450],
        max_blockers: 6,
        expansions: [65_000, 70_000],
        budget: 60_000_000,
        layers: Channels::AvoidSplitPlanes,
    },
    Detour {
        target_weight: 50,
        neighbor_weight: 30,
        via_mm: 0.475,
        via_pressure: 1,
        prices: &[20, 50, 100, 200, 400, 700],
        max_blockers: 8,
        expansions: [50_000, 55_000],
        budget: 44_000_000,
        layers: Channels::AvoidLargePlanes,
    },
];

/// Cells one search may expand on a grid of `holes`. Routes on a large board
/// are longer and pass more cells, so the cap grows there, to about 2.7
/// million at `MAX_HOLES`.
fn expansion_cap(holes: usize) -> usize {
    (holes.saturating_sub(grid::LARGE_HOLES) / 3).max(400_000)
}

/// How a layer change is priced in search. `Default` prices a via as 2 mm of
/// wire travel and permits post-route via reduction; `Length` honors an
/// explicit via price without running via-reduction polish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ViaCost {
    Default,
    Length(f64),
}

/// Whether poured inner layers carry the strong plane surcharge (`Strict`,
/// keeping signals off planes) or the legacy low surcharge (`Relaxed`, used as
/// a completion fallback when `Strict` leaves opens on congested boards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlanePolicy {
    Strict,
    Relaxed,
}

/// Escape-lead policy for elongated surface lands.
#[derive(Clone, Debug)]
pub(super) enum PadExits {
    /// Custom `.kicad_dru` rules exist: disable pad-exit leads.
    Disabled,
    /// Only full-width leads (explicit width override or unresolved net classes).
    FullWidth,
    /// Default-class nets may neck down to `floor`; any net explicitly assigned
    /// to a non-Default class (`protected`, sorted by net ID) keeps full width.
    NeckDefault {
        floor: f64,
        protected: std::sync::Arc<[u32]>,
    },
}

impl PadExits {
    pub(super) fn neck_floor_for(&self, net: u32) -> Option<f64> {
        match self {
            Self::Disabled | Self::FullWidth => None,
            Self::NeckDefault { floor, protected } => {
                protected.binary_search(&net).err().map(|_| *floor)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Rules {
    search: SearchCosts,
    classes: Option<NetClasses>,
    pairs: std::sync::Arc<PairClasses>,
    pad_floor: f64,
    lead_phase: [Option<f64>; 2],
    order: SearchOrder,
    pair_gap: Option<f64>,
    annulus: Annulus,
    pub(super) plane_policy: PlanePolicy,
    pub(super) pad_exits: PadExits,
    fitted_power_targets: widen::Targets,
    pub(super) width: f64,
    pub(super) clearance: f64,
    pub(super) diameter: f64,
    pub(super) drill: f64,
    edge: f64,
    pub(super) hole_clearance: f64,
    drill_spacing: f64,
    pub(super) pitch: f64,
    pub(super) via_cost: ViaCost,
    expansions: usize,
    /// How far short of its clearance a track may pass retained copper.
    pub(super) tolerance: f64,
}

/// Where trace and via dimensions come from.
#[derive(Clone, Copy, PartialEq)]
enum Dimensions {
    /// Edit a routed board in place: match its narrowest existing tracks.
    FromBoard,
    /// Route a board anew: keep the width each net class declares.
    Declared,
    Explicit,
    Repair,
}

struct ArrayWindow {
    track: f64,
    diagonal: f64,
}

fn dense_array_windows(board: &Board, gap: f64) -> (bool, Vec<ArrayWindow>) {
    let mut has_dense = false;
    let mut windows = Vec::new();
    for f in &board.footprints {
        let balls: Vec<_> = f
            .pads
            .iter()
            .filter(|p| {
                p.corner_radius > 0.
                    && (p.size_x - p.size_y).abs() < 1e-6
                    && (p.size_x - 2. * p.corner_radius).abs() < 1e-6
                    && !p.thru_hole
            })
            .collect();
        if balls.len() < 36 {
            continue;
        }
        has_dense = true;
        let pos: Vec<_> = balls.iter().map(|p| f.pad_world_pos(p)).collect();
        let mut track = f64::INFINITY;
        let mut diagonal = f64::INFINITY;
        for (i, p) in balls.iter().enumerate() {
            if p.net_id == 0 {
                continue;
            }
            // Use each ball's nearest foreign neighbor as the local array pitch
            // and track orthogonal and diagonal escape windows per footprint.
            let mut nearest: Option<(f64, f64)> = None;
            for (j, q) in balls.iter().enumerate() {
                if i == j || q.net_id == 0 || q.net_id == p.net_id {
                    continue;
                }
                let d = (pos[i].0 - pos[j].0).hypot(pos[i].1 - pos[j].1);
                if d < 0.25 {
                    continue;
                }
                if nearest.is_none_or(|(best_d, _)| d < best_d) {
                    nearest = Some((d, p.size_x.max(q.size_x)));
                }
            }
            if let Some((ball_pitch, ball_dia)) = nearest {
                track = track.min(ball_pitch - ball_dia - 2. * gap);
                diagonal =
                    diagonal.min(ball_pitch * std::f64::consts::SQRT_2 - ball_dia - 2. * gap);
            }
        }
        if track.is_finite() && diagonal.is_finite() {
            windows.push(ArrayWindow { track, diagonal });
        }
    }
    (has_dense, windows)
}

#[derive(Clone, Copy, Debug)]
struct FabFloor {
    track: f64,
    via: f64,
    drill: f64,
    ring: f64,
}

fn fit_dense_array(base: Profile, windows: &[ArrayWindow], floor: FabFloor) -> Profile {
    let mut out = base;
    if let Some(track_window) = windows
        .iter()
        .map(|w| w.track)
        .filter(|&w| w >= floor.track)
        .reduce(f64::min)
        && out.width > track_window + 1e-6
    {
        let target = ((track_window - 0.05).max(floor.track) * 100. + 1e-9).floor() / 100.;
        out.width = out.width.min(target.max(floor.track));
    }
    if let Some(diag_window) = windows
        .iter()
        .map(|w| w.diagonal)
        .filter(|&w| w >= floor.via)
        .reduce(f64::min)
        && out.diameter > diag_window + 1e-6
    {
        let target_dia = ((diag_window - 0.10).max(floor.via) * 20. + 1e-9).floor() / 20.;
        out.diameter = out.diameter.min(target_dia.max(floor.via));
        let target_drill =
            (((out.diameter - 2. * floor.ring).min(out.diameter * 0.55)) * 20. + 1e-9).floor()
                / 20.;
        out.drill = out.drill.min(target_drill).max(floor.drill);
        out.diameter = out.diameter.max(floor.via).max(out.drill + 2. * floor.ring);
    }
    out
}

impl Rules {
    // KiCad lets a positive SMD override replace the class clearance, but
    // never the board minimum or an explicit routing constraint.
    pub(super) fn pad_clearance(&self, pad: &pcbmaxxin_core::Pad, class: f64) -> f64 {
        if pad.thru_hole {
            let hole = if pad.net_id == 0 {
                self.hole_clearance
            } else {
                0.
            };
            class.max(pad.clearance).max(hole)
        } else if pad.clearance > 0. {
            self.pad_floor.max(pad.clearance)
        } else {
            class
        }
    }

    /// Use the project's routing dimensions as defaults, not as fabrication
    /// limits. Never shrink an explicit knob or lower a clearance. For an
    /// already routed input, the smallest used trace and via dimensions are
    /// candidates, not paths: no trace geometry survives into the search.
    pub fn for_project(
        board: &Board,
        knobs: &Knobs,
        project: &std::path::Path,
        requested_pitch: f64,
        explicit: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let source = if explicit {
            Dimensions::Explicit
        } else {
            Dimensions::Declared
        };
        Ok(Self::resolve(board, knobs, project, requested_pitch, source, &[])?.0)
    }

    /// Rules for a local edit that must fit between existing tracks.
    pub(super) fn for_routed(
        board: &Board,
        knobs: &Knobs,
        project: &std::path::Path,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self::resolve(board, knobs, project, 0.25, Dimensions::FromBoard, &[])?.0)
    }

    /// Like `for_project`, but route the named net classes no wider than
    /// Default. The returned targets are the class widths to `widen` to.
    pub fn for_tapered(
        board: &Board,
        knobs: &Knobs,
        project: &std::path::Path,
        requested_pitch: f64,
        taper: &[String],
    ) -> Result<(Self, Targets), Box<dyn std::error::Error>> {
        let (rules, targets) =
            Self::resolve(board, knobs, project, requested_pitch, Dimensions::Declared, taper)?;
        if targets.is_empty() {
            return Err(format!("no net is in any of the classes {taper:?}").into());
        }
        Ok((rules, targets))
    }

    fn pair_class(&self, a: u32, b: u32) -> Option<&PairClass> {
        let pair = self.pairs.get(&a)?;
        (pair.name == self.pairs.get(&b)?.name).then_some(pair)
    }

    /// Smallest edge gap two declared legs may run at. KiCad lets a class
    /// set this below its clearance, but not below the board minimum.
    fn coupled_floor(&self, a: u32, b: u32) -> f64 {
        let own = self.net_gap(a).max(self.net_gap(b));
        self.pair_class(a, b)
            .and_then(|c| c.gap)
            .map_or(own, |gap| gap.max(self.pad_floor).min(own))
    }

    fn net_gap(&self, net: u32) -> f64 {
        self.classes.as_ref().map_or(self.clearance, |c| c.profile(net).gap)
    }

    /// The clearance most nets keep, and the nets that keep another one.
    pub(super) fn net_gaps(&self) -> (f64, std::collections::HashMap<u32, f64>) {
        self.classes.as_ref().map_or((self.clearance, Default::default()), |c| {
            // Like the grid, reserve the maximum around unassigned pads.
            let special = std::iter::once((0, self.clearance));
            (c.normal.gap, special.chain(c.assigned().map(|(id, p)| (id, p.gap))).collect())
        })
    }

    /// Apply partial task overrides without downgrading unoverridden netclass
    /// dimensions to the Default class or altering unrelated `Rules` fields.
    pub(super) fn with_task_overrides(
        &self,
        project: &std::path::Path,
        width_mm: Option<f64>,
        via: Option<[f64; 2]>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if width_mm.is_none() && via.is_none() {
            return Ok(self.clone());
        }
        let pro = project.with_extension("kicad_pro");
        let json: serde_json::Value = if pro.try_exists()? {
            serde_json::from_slice(&std::fs::read(pro)?)?
        } else {
            serde_json::Value::Null
        };
        let limits = &json["board"]["design_settings"]["rules"];
        let min = |key: &str, default: f64| limits[key].as_f64().unwrap_or(default);
        let min_width = min("min_track_width", 0.).max(min("min_connection", 0.));
        let min_drill = min("min_through_hole_diameter", 0.3);
        let min_ring = min("min_via_annular_width", 0.1);
        let min_dia = min("min_via_diameter", 0.4);
        let width = width_mm.unwrap_or(self.width);
        let [diameter, drill] = via.unwrap_or([self.diameter, self.drill]);
        if !(0.01..=5.).contains(&width)
            || !(0.01..=5.).contains(&drill)
            || !(0.05..=10.).contains(&diameter)
            || width < min_width
            || drill < min_drill
            || diameter <= drill
            || diameter < min_dia
            || diameter + 1e-8 < drill + 2. * min_ring
        {
            return Err(format!(
                "invalid routing dimensions or dimensions below fabrication limits: requested width {width}, via {diameter}/{drill} mm; minimum width {min_width}, via {min_dia}, drill {min_drill}, annular ring {min_ring} mm"
            )
            .into());
        }
        let mut rules = self.clone();
        rules.width = width;
        rules.diameter = diameter;
        rules.drill = drill;
        let close = 0.5 * (diameter - drill) + 1e-7 < rules.clearance;
        rules.annulus = if close {
            Annulus::AllowContact
        } else {
            Annulus::Separate
        };
        rules.hole_clearance =
            min("min_hole_clearance", 0.25).max(if close { rules.clearance } else { 0. });
        if let Some(classes) = &self.classes {
            let patch = |p: Profile| Profile {
                width: width_mm.unwrap_or(p.width),
                diameter: via.map_or(p.diameter, |[d, _]| d),
                drill: via.map_or(p.drill, |[_, d]| d),
                gap: p.gap,
            };
            let normal = patch(classes.normal);
            let exceptions: Vec<(u32, Profile)> = classes
                .assigned()
                .filter_map(|(id, p)| {
                    let q = patch(p);
                    (q != normal).then_some((id, q))
                })
                .collect();
            rules.classes = (!exceptions.is_empty()).then(|| NetClasses {
                normal,
                exceptions: exceptions.into(),
            });
        }
        if width_mm.is_some() {
            if !matches!(rules.pad_exits, PadExits::Disabled) {
                rules.pad_exits = PadExits::FullWidth;
            }
            let gap = rules.classes.as_ref().map_or(rules.clearance, |c| c.normal.gap);
            let limit = (width + gap) * 0.999;
            if rules.pitch > limit {
                rules.pitch = limit;
                rules.lead_phase = [None; 2];
            }
        }
        Ok(rules)
    }

    fn resolve(
        board: &Board,
        knobs: &Knobs,
        project: &std::path::Path,
        requested_pitch: f64,
        source: Dimensions,
        taper: &[String],
    ) -> Result<(Self, Targets), Box<dyn std::error::Error>> {
        let inferred = matches!(source, Dimensions::FromBoard | Dimensions::Declared);
        let k = &knobs.route;
        let pro = project.with_extension("kicad_pro");
        let json: serde_json::Value = if pro.try_exists()? {
            serde_json::from_slice(&std::fs::read(pro)?)?
        } else {
            serde_json::Value::Null
        };
        let limits = &json["board"]["design_settings"]["rules"];
        // Standalone boards use KiCad's default 0.20 mm width and gap.
        // Existing copper is not evidence that smaller widths are legal.
        let standalone = !matches!(source, Dimensions::Explicit) && json.is_null();
        let default_min = if standalone { 0.20 } else { 0. };
        let min = |key: &str, default: f64| limits[key].as_f64().unwrap_or(default);
        let min_drill = min("min_through_hole_diameter", 0.3);
        let min_ring = min("min_via_annular_width", 0.1);
        let min_dia = min("min_via_diameter", 0.4);
        let mut width = k.trace_width_mm;
        let mut diameter = k.via_diameter_mm;
        let mut drill = k.via_drill_mm;
        if inferred {
            // One narrow neck on the input must not shrink every Default
            // track of a new route below the width its class declares.
            if source == Dimensions::FromBoard || json.is_null() {
                for s in &board.segments {
                    if s.width >= 0.1 {
                        width = width.min(s.width);
                    }
                }
            }
            for v in &board.vias {
                if v.size >= diameter {
                    continue;
                }
                if v.drill >= 0.15 {
                    diameter = v.size;
                    drill = v.drill;
                } else if v.drill > 0. && v.size >= min_dia && !json.is_null() {
                    // A tiny placeholder drill is not a usable through hole.
                    // Reuse the land size only, with the project drill floor
                    // and annulus check below. Never turn it into a microvia.
                    diameter = v.size;
                    drill = min_drill;
                }
            }
        }
        if !matches!(source, Dimensions::Explicit) {
            width = width
                .max(min("min_track_width", default_min))
                .max(min("min_connection", 0.));
            drill = drill.max(min_drill);
            // A disabled annular-width check is not permission to emit
            // a via with no copper ring after raising the drill floor.
            let ring = if min_ring > 0. { min_ring } else { 0.1 };
            diameter = diameter.max(min_dia).max(drill + 2. * ring);
        }
        if !(0.01..=5.).contains(&width)
            || !(0.01..=5.).contains(&drill)
            || !(0.05..=10.).contains(&diameter)
            || !(0.01..=5.).contains(&k.clearance_mm)
            || requested_pitch <= 0.
            || !requested_pitch.is_finite()
            || width < min("min_track_width", 0.)
            || drill < min_drill
            || diameter <= drill
            || diameter < min_dia
            || diameter + 1e-8 < drill + 2. * min_ring
        {
            return Err(format!(
                "invalid routing dimensions or dimensions below fabrication limits: requested width {width}, via {diameter}/{drill} mm; minimum width {}, via {min_dia}, drill {min_drill}, annular ring {min_ring} mm",
                min("min_track_width", 0.)
            ).into());
        }
        let has_custom_dru = project.with_extension("kicad_dru").try_exists()?;
        let floor = min("min_clearance", default_min);
        let ring = if min_ring > 0. { min_ring } else { 0.1 };
        let gap = k.clearance_mm.max(floor);
        let fab_min_width = min("min_track_width", default_min).max(min("min_connection", 0.));
        // Zero project minima disable KiCad's checks; keep safe fabrication
        // floors so neither dense-array fitting nor trapped leads emit
        // unmanufacturable tracks or microvias.
        let fab_floor = {
            let track = if fab_min_width > 0. {
                fab_min_width.max(0.075)
            } else {
                0.10
            };
            let drill = if min_drill > 0. {
                min_drill.max(0.15)
            } else {
                0.20
            };
            let via = (if min_dia > 0. {
                min_dia.max(0.35)
            } else {
                0.40
            })
            .max(drill + 2. * ring);
            FabFloor {
                track,
                via,
                drill,
                ring,
            }
        };
        let (dense, array_windows) = dense_array_windows(board, gap);
        let mut fitted_from_width: Option<f64> = None;
        // For whole-board solves with declared project fabrication limits where
        // the Default class cannot physically escape a dense ball/land array,
        // fit Default within the array's escape channels independent of any
        // prior copper on the input board. Never bypass a custom .kicad_dru.
        if source == Dimensions::Declared && !json.is_null() && !array_windows.is_empty() {
            if has_custom_dru {
                eprintln!(
                    "[rules] skipped dense array escape fit and pad-exit leads: custom .kicad_dru present"
                );
            } else {
                let base = Profile {
                    width,
                    diameter,
                    drill,
                    gap,
                };
                let fitted = fit_dense_array(base, &array_windows, fab_floor);
                if fitted != base {
                    eprintln!(
                        "[rules] dense array escape fit: Default track {:.3} -> {:.3} mm, via {:.3}/{:.3} -> {:.3}/{:.3} mm",
                        base.width, fitted.width, base.diameter, base.drill, fitted.diameter, fitted.drill
                    );
                    if fitted.width + 1e-6 < base.width {
                        fitted_from_width = Some(base.width);
                    }
                    width = fitted.width;
                    diameter = fitted.diameter;
                    drill = fitted.drill;
                }
            }
        } else if has_custom_dru && source != Dimensions::Repair {
            eprintln!("[rules] skipped pad-exit leads: custom .kicad_dru present");
        }
        let normal = Profile {
            width,
            diameter,
            drill,
            gap,
        };
        let classes = json["net_settings"]["classes"].as_array();
        let widest = classes
            .into_iter()
            .flatten()
            .filter_map(|class| class["clearance"].as_f64())
            .fold(normal.gap, f64::max);
        // A field a class leaves unset comes from Default. Routing below
        // the board minima is never allowed.
        let class = |c: &serde_json::Value| {
            let rule =
                |key: &str, default: f64| c[key].as_f64().filter(|&v| v > 0.).unwrap_or(default);
            let drill = rule("via_drill", drill).max(min_drill);
            Profile {
                width: rule("track_width", width)
                    .max(min("min_track_width", 0.))
                    .max(min("min_connection", 0.))
                    .max(0.01),
                diameter: rule("via_diameter", diameter)
                    .max(min_dia)
                    .max(drill + 2. * ring),
                drill,
                gap: rule("clearance", normal.gap),
            }
        };
        let (resolved, non_default, pairs, targets) = match source {
            Dimensions::FromBoard | Dimensions::Declared | Dimensions::Repair => {
                NetClasses::resolve(board, &json["net_settings"], normal, class, taper)
            }
            Dimensions::Explicit => None,
        }
        .map_or_else(Default::default, |r| {
            (Some(r.classes), Some(r.non_default), r.pairs, r.targets)
        });
        let mut fitted_power_targets = widen::Targets::new();
        if let (Some(base_width), Some(protected)) = (fitted_from_width, non_default.as_ref()) {
            let diff_pairs: HashSet<u32> = differential_pairs(board)
                .into_iter()
                .flat_map(|(a, b)| [a, b])
                .collect();
            for net in &board.nets {
                if net.id == 0
                    || pairs.contains_key(&net.id)
                    || diff_pairs.contains(&net.id)
                    || protected.binary_search(&net.id).is_ok()
                {
                    continue;
                }
                let is_power = board.zone_layers_by_net.contains_key(&net.id)
                    || quality::polish::is_power_net(&net.name);
                if is_power {
                    fitted_power_targets.insert(net.name.clone(), base_width);
                }
            }
        }
        let pad_exits = if has_custom_dru {
            PadExits::Disabled
        } else if source == Dimensions::Explicit {
            PadExits::FullWidth
        } else if let Some(protected) = non_default {
            PadExits::NeckDefault {
                floor: fab_floor.track,
                protected,
            }
        } else if json.is_null() {
            PadExits::NeckDefault {
                floor: fab_floor.track,
                protected: std::sync::Arc::from([]),
            }
        } else {
            PadExits::FullWidth
        };
        for name in taper {
            let mut found = json["net_settings"]["classes"].as_array().into_iter().flatten();
            let Some(wide) = found.find(|c| c["name"] == **name) else {
                return Err(format!("the project has no net class {name:?}").into());
            };
            if wide["track_width"].as_f64().is_none_or(|w| w <= normal.width) {
                return Err(format!("net class {name:?} is no wider than Default").into());
            }
        }
        if !taper.is_empty() && resolved.is_none() {
            return Err("cannot tell which nets are in a class: unsupported net class patterns".into());
        }
        // Without per-net classes every net shares one profile. A project
        // whose assignments this router cannot read routes every net with
        // the largest class dimensions.
        let (shared, classes) = match resolved {
            Some(c) if c.exceptions.is_empty() => (normal, None),
            Some(classes) => {
                let shared = classes.assigned().fold(normal, |p, (_, e)| p.max(e));
                // Plane repair uses the shared profile for board-wide passes;
                // keep the widest assigned class dimensions there so a power
                // net never shrinks to Default.
                let profile = if source == Dimensions::Repair {
                    shared
                } else {
                    Profile {
                        gap: shared.gap,
                        ..normal
                    }
                };
                (profile, Some(classes))
            }
            // Plane repair bridges any net with one width, so it takes the
            // largest too. Only a class some selector names can be assigned.
            // Every class's clearance still bounds the gap, as before.
            None if !matches!(source, Dimensions::Explicit) => {
                let settings = &json["net_settings"];
                let named = |c: &&serde_json::Value| {
                    let name = &c["name"];
                    let rows = settings["netclass_patterns"]
                        .as_array()
                        .into_iter()
                        .flatten();
                    let assigned = settings["netclass_assignments"].as_object().into_iter();
                    rows.clone().any(|p| p["netclass"] == *name)
                        || assigned.flatten().any(|(_, v)| {
                            *v == *name || v.as_array().is_some_and(|a| a.contains(name))
                        })
                        || c["nets"].as_array().is_some_and(|n| !n.is_empty())
                };
                let used = classes.into_iter().flatten().filter(named);
                let shared = used.fold(normal, |p, c| p.max(normal.max(class(c))));
                (
                    Profile {
                        gap: widest,
                        ..shared
                    },
                    None,
                )
            }
            None => (
                Profile {
                    gap: widest,
                    ..normal
                },
                None,
            ),
        };
        let Profile {
            width,
            diameter,
            drill,
            gap: clearance,
        } = shared;
        // Sample at least five positions across a drill land. Dense ball
        // arrays need the 0.1 mm lattice to keep 0.8 mm channels centered.
        // When a stricter class sets the shared clearance, sample the
        // narrower escape channels more finely. Never enlarge the grid
        // past the existing memory budget just to improve resolution.
        let fine = diameter / 6.;
        let cells = ((board.outline.width() / fine).ceil() + 1.)
            * ((board.outline.height() / fine).ceil() + 1.)
            * board.copper_layers.len() as f64;
        let samples = if clearance > k.clearance_mm && cells <= 16_000_000. {
            if dense && cells * 49. / 36. <= 16_000_000. {
                7.
            } else {
                6.
            }
        } else {
            5.
        };
        let pitch_limit = classes.as_ref().map_or(normal.width + normal.gap, |c| {
            c.assigned().map(|(_, p)| p.width + p.gap).fold(normal.width + normal.gap, f64::min)
        }) * 0.999;
        let pitch = requested_pitch
            .min(if dense { 0.1 } else { 0.095 })
            .min(((diameter / samples) * 1e6).round() / 1e6)
            .max(0.025)
            // Two diagonal steps cross between four cells. Keep the
            // closest legal pair of centerlines more than a cell apart.
            .min(pitch_limit);
        // Parallel Default tracks pack at exactly their width plus gap only
        // when that spacing is a whole number of cells. Dense ball arrays
        // keep the lattice that centers their channels.
        let spacing = normal.width + normal.gap;
        // Round up: a lane just below the spacing costs a whole cell.
        let aligned = (spacing / (spacing / pitch - 1e-9).ceil() * 1e6).ceil() / 1e6;
        let aligned_cells = ((board.outline.width() / aligned).ceil() + 1.)
            * ((board.outline.height() / aligned).ceil() + 1.)
            * board.copper_layers.len() as f64;
        let pitch = if inferred
            && !dense
            && aligned >= 0.025
            && aligned <= pitch_limit
            && aligned_cells <= 8_000_000.
        {
            aligned
        } else {
            pitch
        };
        // On large multi-class boards, gently coarsen pitch within legal
        // spacing bounds so at least 2-3 views fit inside the 16M cell budget
        // instead of collapsing Default signals into the widest power class.
        // Repair grids only build one physical view at a time, so keep fine pitch.
        let pitch = if inferred
            && !dense
            && source != Dimensions::Repair
            && let Some(c) = classes.as_ref()
        {
            let routing_layers = Grid::routing_layers(board).count();
            let max_pitch = pitch_limit.min(diameter / 3.5);
            let desired = c.view_count().min(3);
            let mut chosen = pitch;
            for views in (2..=desired).rev() {
                let budget = grid::MAX_HOLES / views;
                if Grid::fits_region(board.outline, routing_layers, pitch, budget) {
                    break;
                }
                if let Some(coarse) = coarsen_pitch(
                    board.outline,
                    routing_layers,
                    pitch,
                    spacing,
                    max_pitch,
                    budget,
                ) {
                    chosen = coarse;
                    break;
                }
            }
            chosen
        } else {
            pitch
        };
        let close = 0.5 * (diameter - drill) + 1e-7 < clearance;
        // Keep the conservative floor on unresolved class assignments.
        let pad_floor = if inferred
            && (classes.is_some() || clearance <= k.clearance_mm.max(floor))
        {
            floor
        } else {
            clearance
        };
        // Sample narrow lead escapes at least twice per trace width, but
        // preserve the pitch selected for dense ball arrays.
        let fine_leads = !dense
            && classes.as_ref().is_some_and(|c| {
                board.footprints.iter().any(|fp| {
                    fp.pads
                        .iter()
                        .filter(|p| {
                            !p.thru_hole
                                && p.clearance > 0.
                                && p.clearance.max(pad_floor) < c.normal.gap
                                && p.size_x.min(p.size_y) < width + pitch
                        })
                        .count()
                        >= 2
                })
            });
        // Polygon lands can have a sub-grid anchor. Avoid wasting an
        // extra cell of clearance in their escape channels. Round up to nm.
        let small_anchor = board.footprints.iter().flat_map(|fp| &fp.pads).any(|p| {
            !p.thru_hole && p.size_x.max(p.size_y) < pitch && p.polygon_half_size != [0., 0.]
        });
        let pitch = if fine_leads || small_anchor {
            let spacing = width + clearance;
            let aligned = if fine_leads {
                width * 0.5
            } else {
                (spacing / (spacing / pitch).ceil() * 1e6).ceil() / 1e6
            };
            // A finer lattice can merge a narrow supply into a wider class.
            // Coarsen only to preserve a view, never past the pitch limits.
            let capacity = Grid::view_capacity(board, aligned);
            if aligned < 0.025 || capacity < 2 {
                pitch
            } else if fine_leads && let Some(c) = &classes {
                let required = c.view_count();
                let current = Grid::view_capacity(board, pitch).min(required);
                match capacity.min(required).cmp(&current) {
                    std::cmp::Ordering::Greater if aligned <= requested_pitch.min(diameter / 3.5) => aligned,
                    std::cmp::Ordering::Less => pitch,
                    _ => pitch.min(aligned),
                }
            } else {
                pitch.min(aligned)
            }
        } else {
            pitch
        };
        let mut lead_phase = [None; 2];
        let mut pitch = pitch.min(pitch_limit);
        if inferred
            && !dense
            && let Some((aligned, phase)) = escape::align_leads(
                board,
                pitch,
                width,
                clearance,
                pad_floor,
                classes.as_ref(),
            )
        {
            pitch = aligned;
            lead_phase = phase;
        }
        Ok((Self {
            pad_floor,
            lead_phase,
            classes,
            pairs: pairs.into(),
            pair_gap: None,
            order: if dense || fine_leads {
                SearchOrder::EscapeDenseArray
            } else {
                SearchOrder::Alternate
            },
            annulus: if close {
                Annulus::AllowContact
            } else {
                Annulus::Separate
            },
            plane_policy: PlanePolicy::Strict,
            pad_exits,
            fitted_power_targets,
            width,
            clearance,
            diameter,
            drill,
            // Keep copper at least a clearance from the outline even when
            // the project disables its edge check.
            edge: min("min_copper_edge_clearance", 0.5).max(normal.gap),
            hole_clearance: min("min_hole_clearance", 0.25).max(if close { clearance } else { 0. }),
            drill_spacing: min("min_hole_to_hole", 0.25),
            pitch,
            search: SearchCosts {
                weight: 12,
                via_pressure: 10,
                blocked_layers: 0,
                smd_via_penalty: 0,
            },
            via_cost: ViaCost::Default,
            // A grid past MAX_HOLES is coarsened to fit before routing.
            expansions: expansion_cap(
                Grid::window_holes(board, pitch, board.outline).unwrap_or(grid::MAX_HOLES),
            ),
            tolerance: 1e-7,
        }, targets))
    }
    pub(super) fn for_repair(
        board: &Board,
        knobs: &Knobs,
        project: &std::path::Path,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Don't shrink a requested repair to match narrower existing traces.
        Ok(Self::resolve(board, knobs, project, 0.05, Dimensions::Repair, &[])?.0)
    }

    /// Enable geometric pair refinement without lowering any spacing rule.
    pub fn refine_pairs(&mut self, gap: f64) -> Result<(), &'static str> {
        if !(0.0..=2.0).contains(&gap) {
            return Err("pair gap must be in [0, 2] mm");
        }
        self.pair_gap = Some(gap.max(self.clearance));
        Ok(())
    }

    fn trace_via(&self) -> f64 {
        self.width * 0.5
            + (self.diameter * 0.5 + self.clearance).max(self.drill * 0.5 + self.hole_clearance)
    }

    /// Coarsen pitch within legal spacing limits so `views` views of `region`
    /// fit inside the grid cell budget.
    pub(super) fn fit_budget(&self, board: &Board, region: Rect, views: usize) -> Option<Self> {
        let region = region.intersect(board.outline)?;
        let layers = Grid::routing_layers(board).count();
        let (min_spacing, normal_spacing) = self.classes.as_ref().map_or(
            (self.width + self.clearance, self.width + self.clearance),
            |c| {
                let normal = c.normal.width + c.normal.gap;
                let min = c.assigned().map(|(_, p)| p.width + p.gap).fold(normal, f64::min);
                (min, normal)
            },
        );
        let max_pitch = (min_spacing * 0.999).min(self.diameter / 3.5);
        let pitch = coarsen_pitch(
            region,
            layers,
            self.pitch,
            normal_spacing,
            max_pitch,
            grid::MAX_HOLES / views.max(1),
        )?;
        Some(Self {
            pitch,
            lead_phase: [None; 2],
            ..self.clone()
        })
    }
    pub(super) fn via_sep(&self, p: Profile) -> f64 {
        (p.diameter + p.gap)
            .max(0.5 * (p.diameter + p.drill) + self.hole_clearance)
            .max(p.drill + self.drill_spacing)
    }

    fn via_via(&self) -> f64 {
        self.via_sep(Profile {
            width: self.width,
            diameter: self.diameter,
            drill: self.drill,
            gap: self.clearance,
        })
    }

    pub(in crate::ocean) fn net_profile(&self, net_id: u32) -> Profile {
        self.classes
            .as_ref()
            .map(|c| c.profile(net_id))
            .unwrap_or(Profile {
                width: self.width,
                diameter: self.diameter,
                drill: self.drill,
                gap: self.clearance,
            })
    }

    /// Default-class power and poured nets narrowed by dense-array fitting,
    /// mapped to their declared Default track width for post-route widening.
    pub fn fitted_power_targets(&self) -> &widen::Targets {
        &self.fitted_power_targets
    }

    pub(super) fn layer_plane_cost(&self, board: &Board, name: &str) -> u32 {
        let inner_idx = |l: &str| l.strip_prefix("In")?.strip_suffix(".Cu")?.parse::<u32>().ok();
        let Some(inner_num) = inner_idx(name) else {
            return 0;
        };
        // On 6+ layer stacks, the inner layers directly adjacent to F.Cu and
        // B.Cu carry surface return current. Price them above interior poured
        // layers so unavoidable inner jumpers land in the interior first.
        let outer_adj = board.copper_layers.len() >= 6 && {
            let mut bounds: Option<(u32, u32)> = None;
            for l in &board.copper_layers {
                if let Some(k) = inner_idx(&l.name) {
                    bounds = Some(match bounds {
                        Some((lo, hi)) => (lo.min(k), hi.max(k)),
                        None => (k, k),
                    });
                }
            }
            bounds.is_some_and(|(lo, hi)| inner_num == lo || inner_num == hi)
        };
        // Keep signals off poured inner planes unless outer/signal layers are
        // blocked; a detour across a split supply layer is even more likely to
        // sever a narrow neck. Small local pours do not turn a signal layer
        // into a plane.
        let (single, split) = match self.plane_policy {
            PlanePolicy::Strict if outer_adj => (60, 65),
            PlanePolicy::Strict => (30, 50),
            PlanePolicy::Relaxed if outer_adj => (8, 9),
            PlanePolicy::Relaxed => (4, 9),
        };
        let owners = board
            .zone_layers_by_net
            .values()
            .filter(|ls| ls.iter().any(|l| l == name))
            .count();
        match owners {
            0 => 0,
            1 => {
                if layer_pour_coverage(board, name) >= 0.5 {
                    single
                } else {
                    4
                }
            }
            _ => {
                if layer_pour_coverage(board, name) >= 0.25 {
                    split
                } else {
                    9
                }
            }
        }
    }

    pub(super) fn has_high_plane_cost(&self, board: &Board) -> bool {
        self.plane_policy == PlanePolicy::Strict
            && Grid::routing_layers(board)
                .any(|i| self.layer_plane_cost(board, &board.copper_layers[i].name) > 9)
    }

    pub(super) fn via_steps(&self) -> u32 {
        let mm = match self.via_cost {
            ViaCost::Default => 2.0,
            ViaCost::Length(mm) => mm,
        };
        (10. * mm / self.pitch).round().max(1.) as u32
    }

    fn in_plane(&self, board: &Board, net: u32, (x, y): Point) -> bool {
        let Some(pours) = board.pours.get(&net) else {
            return false;
        };
        pours.iter().any(|p| {
            p.layer.starts_with("In")
                && p.contains_disk(x, y, self.diameter / 2.)
                && !board.pours.iter().any(|(&n, others)| {
                    n != net
                        && others.iter().any(|o| {
                            o.layer == p.layer
                                && o.priority > p.priority
                                && o.contains_disk(x, y, 0.)
                        })
                })
        })
    }
}

#[derive(Clone, Copy)]
struct Pin {
    center: Point,
    terminal_mask: u32,
    cell: usize,
    mask: u32,
}
#[derive(Clone, Copy)]
enum Goal {
    Pin(Pin),
    Plane,
}
#[derive(Clone, Copy)]
struct Job {
    net: u32,
    start: Pin,
    goal: Goal,
    crossover: Option<Crossover>,
}

// Four interleaved connector lands A B A B cannot both join directly on
// their own face without enclosing a launch. Stagger the two drops for A
// and keep the intervening B pad's exit clear. This is a search preference:
// the normal maze search is still available if the drops cannot be used.
#[derive(Clone, Copy)]
struct Crossover {
    vias: [usize; 2],
    row: usize,
    middle: usize,
    lane: usize,
    span: usize,
    vertical: bool,
    layer: usize,
}

impl Crossover {
    fn for_pair(
        board: &Board,
        grid: &Grid,
        rules: &Rules,
        pair: (u32, u32),
        a: Pin,
        b: Pin,
    ) -> Option<Self> {
        if a.mask != b.mask || !a.mask.is_power_of_two() {
            return None;
        }
        let vertical = (a.center.0 - b.center.0).abs() < 1e-6;
        let axes = |(x, y): Point| if vertical { (y, x) } else { (x, y) };
        let (u, v) = axes(a.center);
        let (w, t) = axes(b.center);
        let span = (w - u).abs();
        if (v - t).abs() > 1e-6 || span < rules.via_via() || span > 3. * rules.diameter {
            return None;
        }
        let mid = (u + w) * 0.5;
        for fp in &board.footprints {
            let land = |net, x: f64| {
                fp.pads.iter().find(|pad| {
                    let (s, h) = axes(fp.pad_world_pos(pad));
                    !pad.thru_hole
                        && pad.net_id == net
                        && (s - x).abs() < 1e-6
                        && (h - v).abs() < 1e-6
                        && (pad.copper_side.unwrap_or(fp.side) == Side::Front) == (a.mask == 1)
                })
            };
            let Some(first) = land(pair.0, u) else {
                continue;
            };
            if land(pair.0, w).is_none() || land(pair.1, mid).is_none() {
                continue;
            }
            let direction = match (land(pair.1, mid + span), land(pair.1, mid - span)) {
                (Some(_), None) => 1.,
                (None, Some(_)) => -1.,
                _ => continue,
            };
            let outward = (v - axes((fp.x, fp.y)).1).signum();
            let (width, height) = axes(first.world_size());
            if height <= width || width >= span * 0.5 {
                continue;
            }
            // With room behind the row the two links can fan out in
            // opposite directions. Do not prescribe vias in that case.
            let own = grid.profile;
            let rear = v - outward * (height * 0.5 + own.gap + own.width * 0.5);
            if !grid.solid[grid.at(axes((mid, rear)))] {
                continue;
            }
            let drop = |x, depth| {
                let p = grid.at(axes((x, v + outward * depth)));
                if (axes(grid.xy(p)).1 - v) * outward + 1e-7 < depth {
                    grid.at(axes((x, axes(grid.xy(p)).1 + outward * grid.pitch)))
                } else {
                    p
                }
            };
            let edge = height * 0.5 + own.gap;
            let vias = [
                drop(
                    mid - direction * (own.width * 0.5 + own.diameter * 0.5 + own.gap),
                    edge + own.diameter * 0.5,
                ),
                drop(mid + direction * span * 0.75, edge + own.diameter),
            ];
            let axis = |cell| {
                if vertical {
                    (cell / grid.nx, cell % grid.nx)
                } else {
                    (cell % grid.nx, cell / grid.nx)
                }
            };
            let (start, row) = axis(a.cell);
            let (end, _) = axis(b.cell);
            return Some(Self {
                vias,
                row,
                middle: (start + end) / 2,
                lane: ((own.width + own.gap) / grid.pitch).ceil() as usize,
                span: (span / grid.pitch).floor() as usize,
                vertical,
                layer: a.mask.trailing_zeros() as usize,
            });
        }
        None
    }
}

enum Elbow {
    Shorten(usize),
    Flip,
}

#[derive(Default, Clone)]
struct Path {
    task: usize,
    nodes: Vec<usize>,
    drills: Vec<usize>,
}
impl Path {
    fn used(&self) -> impl Iterator<Item = usize> + '_ {
        self.nodes.iter().chain(&self.drills).copied()
    }
    fn resources<'a>(&'a self, grid: &'a Grid) -> impl Iterator<Item = Resource> + 'a {
        self.nodes
            .iter()
            .copied()
            .map(Resource::Wire)
            .chain(self.drills.iter().copied().map(Resource::Drill))
            .chain(
                self.nodes
                    .windows(2)
                    .filter_map(|w| Step::from_cells(grid, w[0], w[1]).map(Resource::Step)),
            )
    }
    // Try both shortest octilinear elbows between existing corners. The
    // two runs are monotone between valid endpoints on the same layer.
    fn shortcut(grid: &Grid, net: u32, run: &[usize], edit: Elbow) -> Option<Vec<usize>> {
        let start = run[0];
        let end = *run.last()?;
        let (s, t) = (start % grid.area, end % grid.area);
        let dx = (t % grid.nx) as isize - (s % grid.nx) as isize;
        let dy = (t / grid.nx) as isize - (s / grid.nx) as isize;
        let (u, v) = (dx.signum(), dy.signum());
        let diagonal = dx.abs().min(dy.abs());
        let axial = (dx.abs() - dy.abs()).abs();
        let minimal = diagonal > 0 && axial > 0 && (diagonal + axial) as usize == run.len() - 1;
        match edit {
            Elbow::Shorten(1) if minimal => return None,
            Elbow::Flip if !minimal => return None,
            _ => {}
        }
        let axis = if dx.abs() > dy.abs() { (u, 0) } else { (0, v) };
        let mut parts = [((u, v), diagonal), (axis, axial)];
        let mut result = Vec::new();
        'elbow: for _ in 0..2 {
            let mut id = start;
            result.clear();
            for ((x, y), len) in parts {
                for _ in 0..len {
                    let next = id.wrapping_add_signed(x + y * grid.nx as isize);
                    if !grid.free_for_wire(next, net)
                        || !grid.permits_step(id, next, x, y, net)
                        || (grid.is_reserved(next) && !run.contains(&next))
                    {
                        parts.reverse();
                        continue 'elbow;
                    }
                    result.push(next);
                    id = next;
                }
            }
            debug_assert_eq!(id, end);
            if matches!(edit, Elbow::Flip) && result == run[1..] {
                parts.reverse();
                continue;
            }
            return Some(result);
        }
        None
    }

    fn straighten(&mut self, grid: &Grid, net: u32) {
        let nodes = &self.nodes;
        let mut out = vec![nodes[0]];
        let mut i = 0;
        while i + 1 < nodes.len() {
            // Never shortcut a layer transition: it fixes a physical drill.
            let layer = nodes[i] / grid.area;
            let corners: Vec<_> = (i + 1..nodes.len())
                .take_while(|&j| nodes[j] / grid.area == layer)
                .filter(|&j| j + 1 == nodes.len() || nodes[j + 1] + nodes[j - 1] != 2 * nodes[j])
                .collect();
            let shortcut = corners
                .iter()
                .enumerate()
                .skip(1)
                .rev()
                .find_map(|(bends, &j)| {
                    Self::shortcut(grid, net, &nodes[i..=j], Elbow::Shorten(bends))
                        .map(|path| (j, path))
                });
            if let Some((j, path)) = shortcut {
                out.extend(path);
                i = j;
            } else {
                let j = corners.first().copied().unwrap_or(i + 1);
                out.extend_from_slice(&nodes[i + 1..=j]);
                i = j;
            }
        }
        self.nodes = out;
    }

    /// Copper for this path with the dimensions of the net's view.
    fn emit(
        &self,
        net: u32,
        grid: &Grid,
        tracks: &mut Vec<TrackSegment>,
        vias: &mut Vec<Via>,
        copper: &mut Edges,
    ) {
        // Multiple branches may converge on a via. Emit each piece of
        // copper only once, including partial overlap in reverse direction.
        let mut fresh = |i: usize| {
            let (a, b) = (self.nodes[i], self.nodes[i + 1]);
            copper.pending.remove(&(a.min(b), a.max(b)))
        };
        let own = grid.for_net(net).profile;
        for &id in &self.drills {
            let (x, y) = grid.xy(id);
            vias.push(Via {
                x,
                y,
                net_id: net,
                size: own.diameter,
                drill: own.drill,
            });
        }
        let mut i = 0;
        while i + 1 < self.nodes.len() {
            let layer = self.nodes[i] / grid.area;
            if self.nodes[i + 1] / grid.area != layer || !fresh(i) {
                i += 1;
                continue;
            }
            let delta = self.nodes[i + 1] as isize - self.nodes[i] as isize;
            let mut j = i + 1;
            while j + 1 < self.nodes.len()
                && !copper.junctions.contains(&self.nodes[j])
                && self.nodes[j + 1] as isize - self.nodes[j] as isize == delta
                && fresh(j)
            {
                j += 1;
            }
            let (x0, y0) = grid.xy(self.nodes[i]);
            let (x1, y1) = grid.xy(self.nodes[j]);
            tracks.push(TrackSegment {
                x0,
                y0,
                x1,
                y1,
                layer: grid.layers[layer].clone(),
                width: own.width,
                net_id: net,
            });
            i = j;
        }
    }
}

/// Collinear compression must stop at a T junction, including one created
/// by a later branch. Otherwise KiCad sees a dangling track at its split.
struct Edges {
    pending: HashSet<(usize, usize)>,
    junctions: HashSet<usize>,
}

impl Edges {
    fn new(paths: &[Path]) -> Self {
        let mut pending = HashSet::new();
        let mut degree = BTreeMap::<usize, usize>::new();
        for path in paths {
            for pair in path.nodes.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                if pending.insert((a.min(b), a.max(b))) {
                    *degree.entry(a).or_default() += 1;
                    *degree.entry(b).or_default() += 1;
                }
            }
        }
        let junctions = degree
            .into_iter()
            .filter_map(|(i, d)| (d > 2).then_some(i))
            .collect();
        Self { pending, junctions }
    }
}

#[derive(Default, Clone)]
struct NetRoute {
    paths: Vec<Path>,
    halos: Vec<Vec<u32>>,
    failures: Vec<(usize, RouteFailure)>,
}
impl NetRoute {
    fn used(&self) -> impl Iterator<Item = usize> + '_ {
        self.paths.iter().flat_map(Path::used)
    }
    // A branch may cross layers on a barrel drilled by another branch.
    // Move its dependents too, including any barrels they own in turn.
    fn partition(&self, grid: &Grid, affected: impl Fn(&Path) -> bool) -> (Vec<usize>, Vec<Path>) {
        let mut replace: BTreeSet<_> = self
            .paths
            .iter()
            .filter(|p| affected(p))
            .map(|p| p.task)
            .collect();
        loop {
            let holes: HashSet<_> = self
                .paths
                .iter()
                .filter(|p| replace.contains(&p.task))
                .flat_map(|p| p.drills.iter().map(|d| d - grid.holes))
                .collect();
            let count = replace.len();
            if holes.is_empty() {
                break;
            }
            for path in &self.paths {
                if path.nodes.iter().any(|i| holes.contains(&(i % grid.area))) {
                    replace.insert(path.task);
                }
            }
            if count == replace.len() {
                break;
            }
        }
        let kept = self
            .paths
            .iter()
            .filter(|p| !replace.contains(&p.task))
            .cloned()
            .collect();
        (replace.into_iter().collect(), kept)
    }

    fn occupy(&self, grid: &mut Grid, add: bool) {
        for (cells, halo) in grid.banks_mut().zip(&self.halos) {
            for &id in halo {
                let d = &mut cells[id as usize].demand;
                if add {
                    *d += 1;
                } else {
                    *d -= 1;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PairScore {
    length: f64,
    mismatch: f64,
    parallel: f64,
    vias: usize,
    imbalance: usize,
}

impl PairScore {
    fn new(m: PairMetrics) -> Self {
        let length = m.trace_mm.iter().sum::<f64>();
        Self {
            length,
            mismatch: (m.trace_mm[0] - m.trace_mm[1]).abs(),
            parallel: m.parallel_mm.iter().sum::<f64>() / length.max(1e-9),
            vias: m.vias.iter().sum(),
            imbalance: m.vias[0].abs_diff(m.vias[1]),
        }
    }
    fn improves(self, old: Self) -> bool {
        // Let the shorter leg catch up, never lengthen the longer one.
        // Sum plus absolute mismatch equals twice the longer leg.
        self.length + self.mismatch <= old.length + old.mismatch + 1e-6
            && self.mismatch <= old.mismatch + 1e-6
            && self.parallel + 1e-6 >= old.parallel
            && self.vias <= old.vias
            && self.imbalance <= old.imbalance
            && (self.mismatch + 0.001 < old.mismatch
                || self.parallel > old.parallel + 0.001
                || self.vias < old.vias
                || self.imbalance < old.imbalance)
    }
}

#[derive(Clone)]
struct Net {
    id: u32,
    tasks: Vec<Job>,
    // Task indices with a possible static escape. Reporting still uses
    // the complete task list, including permanently disconnected pins.
    routable: Vec<usize>,
    leads: Vec<quality::access::Lead>,
    route: NetRoute,
    contested: usize,
}

impl Net {
    fn conflicts<'a>(&'a self, grid: &'a Grid) -> impl Iterator<Item = usize> + 'a {
        let cells = &grid.for_net(self.id).cells;
        self.route.used().filter(|&id| cells[id].demand > 1)
    }

    pub(super) fn used_leads(&self) -> impl Iterator<Item = &quality::access::Lead> {
        self.leads
            .iter()
            .filter(|lead| self.route.paths.iter().any(|p| p.nodes.contains(&lead.node)))
    }

    pub(super) fn extend_used_leads(&self, tracks: &mut Vec<TrackSegment>) {
        for lead in self.used_leads() {
            tracks.extend(lead.segments.iter().cloned());
        }
    }
}

fn requests(grid: &Grid, board: &Board, rules: &Rules) -> Vec<Net> {
    selected_requests(grid, board, rules, |_| true)
}

pub(super) fn pad_sdf(center: Point, pad: &pcbmaxxin_core::Pad, p: Point) -> f64 {
    let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
    let (x, y) = (p.0 - center.0, p.1 - center.1);
    let dx = ((cos * x - sin * y).abs() - pad.size_x * 0.5 + pad.corner_radius).max(0.);
    let dy = ((sin * x + cos * y).abs() - pad.size_y * 0.5 + pad.corner_radius).max(0.);
    dx.hypot(dy) - pad.corner_radius
}

fn pt_seg_dist(p: Point, a: Point, b: Point) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let d2 = dx * dx + dy * dy;
    if d2 <= 1e-18 {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / d2).clamp(0., 1.);
    (p.0 - (a.0 + t * dx)).hypot(p.1 - (a.1 + t * dy))
}

fn seg_seg_dist(a: Point, b: Point, c: Point, d: Point) -> f64 {
    let cross = |o: Point, u: Point, v: Point| (u.0 - o.0) * (v.1 - o.1) - (u.1 - o.1) * (v.0 - o.0);
    let (c1, c2) = (cross(a, b, c), cross(a, b, d));
    let (c3, c4) = (cross(c, d, a), cross(c, d, b));
    if c1 * c2 < 0. && c3 * c4 < 0. {
        return 0.;
    }
    pt_seg_dist(a, c, d)
        .min(pt_seg_dist(b, c, d))
        .min(pt_seg_dist(c, a, b))
        .min(pt_seg_dist(d, a, b))
}

/// True when two copper pads of the same footprint physically touch or overlap.
/// Uses exact rounded-OBB distance to avoid false positives on diagonal round
/// pads (e.g. BGA balls) and false negatives on crossing rotated lands.
fn pads_overlap(
    ca: Point,
    a: &pcbmaxxin_core::Pad,
    cb: Point,
    b: &pcbmaxxin_core::Pad,
) -> bool {
    if (ca.0 - cb.0).hypot(ca.1 - cb.1) < 1e-6 {
        return true;
    }
    // Custom or drill-offset pads have copper centers offset from `pad_world_pos`.
    if a.polygon_half_size != [0., 0.] || b.polygon_half_size != [0., 0.] {
        return false;
    }
    let inner_obb = |c: Point, p: &pcbmaxxin_core::Pad| {
        let r = p.corner_radius.min(p.size_x * 0.5).min(p.size_y * 0.5).max(0.);
        let hx = (p.size_x * 0.5 - r).max(0.);
        let hy = (p.size_y * 0.5 - r).max(0.);
        let (sin, cos) = p.rot_deg.to_radians().sin_cos();
        let corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
            .map(|(lx, ly)| (c.0 + cos * lx + sin * ly, c.1 - sin * lx + cos * ly));
        (corners, hx, hy, r, sin, cos)
    };
    let (va, hxa, hya, ra, sina, cosa) = inner_obb(ca, a);
    let (vb, hxb, hyb, rb, sinb, cosb) = inner_obb(cb, b);
    let in_inner = |c: Point, hx: f64, hy: f64, sin: f64, cos: f64, pt: Point| {
        let (dx, dy) = (pt.0 - c.0, pt.1 - c.1);
        (cos * dx - sin * dy).abs() <= hx + 1e-9 && (sin * dx + cos * dy).abs() <= hy + 1e-9
    };
    if in_inner(ca, hxa, hya, sina, cosa, cb) || in_inner(cb, hxb, hyb, sinb, cosb, ca) {
        return true;
    }
    let mut dist = f64::INFINITY;
    for i in 0..4 {
        let ea = (va[i], va[(i + 1) % 4]);
        for j in 0..4 {
            let eb = (vb[j], vb[(j + 1) % 4]);
            dist = dist.min(seg_seg_dist(ea.0, ea.1, eb.0, eb.1));
        }
    }
    dist <= ra + rb + 1e-6
}

fn selected_requests(
    grid: &Grid,
    board: &Board,
    rules: &Rules,
    include: impl Fn(u32) -> bool,
) -> Vec<Net> {
    let pairs = differential_pairs(board);
    let mut groups = BTreeMap::<u32, Vec<Pin>>::new();
    let all = (1 << grid.layers.len()) - 1;
    let pad_mask = |fp: &pcbmaxxin_core::Footprint, pad: &pcbmaxxin_core::Pad| {
        if pad.thru_hole {
            all
        } else if pad.copper_side.unwrap_or(fp.side) == Side::Front {
            1
        } else {
            1 << (grid.layers.len() - 1)
        }
    };
    for fp in &board.footprints {
        // Group physically overlapping same-net copper pads in this footprint
        // (e.g. stacked thermal vias or combo 0805/0603/0402/0201 lands) into
        // one electrical terminal instead of routing impossible internal edges.
        let n = fp.pads.len();
        let centers: Vec<Point> = fp.pads.iter().map(|p| fp.pad_world_pos(p)).collect();
        let masks: Vec<u32> = fp.pads.iter().map(|p| pad_mask(fp, p)).collect();
        // Use the full grid here, before choosing a width-specific view.
        let tips = std::cell::LazyCell::new(|| escape::stagger(fp, grid));
        let mut visited = vec![false; n];
        for start_idx in 0..n {
            if visited[start_idx] {
                continue;
            }
            let net_id = fp.pads[start_idx].net_id;
            if net_id == 0 || !include(net_id) {
                visited[start_idx] = true;
                continue;
            }
            let mut component = Vec::new();
            let mut stack = vec![start_idx];
            visited[start_idx] = true;
            while let Some(i) = stack.pop() {
                component.push(i);
                for j in 0..n {
                    if !visited[j]
                        && fp.pads[j].net_id == net_id
                        && (masks[i] & masks[j]) != 0
                        && pads_overlap(centers[i], &fp.pads[i], centers[j], &fp.pads[j])
                    {
                        visited[j] = true;
                        stack.push(j);
                    }
                }
            }
            let grid = grid.for_net(net_id);
            let mut terminal_mask = 0u32;
            let mut best_pin: Option<(bool, u32, f64, Pin)> = None;
            let free_mask = |i: usize, layer_mask: u32| -> u32 {
                if grid.solid[i] {
                    return 0;
                }
                let mut m = 0u32;
                for l in 0..grid.layers.len() {
                    let owner = grid.cells[l * grid.area + i].owner;
                    if layer_mask & (1 << l) != 0 && (owner == 0 || owner == net_id) {
                        m |= 1 << l;
                    }
                }
                m
            };
            for &pi in &component {
                let pad = &fp.pads[pi];
                let center = centers[pi];
                let mask = masks[pi];
                terminal_mask |= mask;
                let mut cell = grid.at(center);
                // Never punch a start through a neighbouring pad. For blocked
                // leads on a tight row, prefer alternating ends of the lands.
                let mut access = free_mask(cell, mask);
                if access == 0 {
                    let tip = tips[pi];
                    let mut best = (true, f64::INFINITY);
                    let reach = ((pad.size_x.max(pad.size_y) * 0.75 / grid.pitch).ceil() as i32)
                        .clamp(3, 80);
                    for i in -reach..=reach {
                        for j in -reach..=reach {
                            let id = grid.at((
                                center.0 + i as f64 * grid.pitch,
                                center.1 + j as f64 * grid.pitch,
                            ));
                            let p = grid.xy(id);
                            let fm = free_mask(id, mask);
                            if fm == 0 {
                                continue;
                            }
                            let delta = (p.0 - center.0, p.1 - center.1);
                            let (other_end, allowance) = tip.map_or((false, 0.), |end| {
                                end.contact(delta, pad, grid.profile.width)
                            });
                            let rank = (other_end, delta.0.hypot(delta.1));
                            if rank < best && pad_sdf(center, pad, p) <= allowance {
                                best = rank;
                                cell = id;
                                access = fm;
                            }
                        }
                    }
                    // A solder jumper can cover the entire SMD land with fixed
                    // artwork. Enter through an overlapping plated land of the
                    // same pin instead. Never assume equal numbers imply contact.
                    if access == 0
                        && !pad.thru_hole
                        && !pad.name.is_empty()
                        && let Some(hole) = fp.pads.iter().find(|p| {
                            p.thru_hole
                                && p.net_id == net_id
                                && p.name == pad.name
                                && pad_sdf(center, pad, fp.pad_world_pos(p)) + 1e-6
                                    < p.corner_radius
                        })
                    {
                        cell = grid.at(fp.pad_world_pos(hole));
                        access = free_mask(cell, all);
                    }
                }
                let ok = access != 0;
                let pin_mask = if ok { access } else { mask };
                let area_score = pad.size_x * pad.size_y;
                let candidate = Pin {
                    center,
                    terminal_mask: mask,
                    cell,
                    mask: pin_mask,
                };
                let better = best_pin.as_ref().is_none_or(|&(b_ok, b_layers, b_area, _)| {
                    (ok, pin_mask.count_ones(), area_score) > (b_ok, b_layers, b_area)
                });
                if better {
                    best_pin = Some((ok, pin_mask.count_ones(), area_score, candidate));
                }
            }
            let Some((pin_ok, _, _, mut pin)) = best_pin else {
                continue;
            };
            pin.terminal_mask = terminal_mask;
            let pins = groups.entry(net_id).or_default();
            if let Some(existing) = pins.iter_mut().find(|p| {
                (p.center.0 - pin.center.0).hypot(p.center.1 - pin.center.1) < 1e-6
                    && p.terminal_mask & pin.terminal_mask != 0
            }) {
                existing.terminal_mask |= pin.terminal_mask;
                if pin_ok && (pin.mask & !existing.mask) != 0 {
                    existing.cell = pin.cell;
                    existing.mask |= pin.mask;
                }
            } else {
                pins.push(pin);
            }
        }
    }
    let mut nets = Vec::new();
    for (net, pins) in groups {
        let grid = grid.for_net(net);
        if pins.len() < 2 {
            continue;
        }
        let mut tasks = Vec::new();
        let plane = board
            .pours
            .get(&net)
            .is_some_and(|p| p.iter().any(|z| z.layer.starts_with("In")));
        if plane {
            for &start in &pins {
                if start.mask == all && rules.in_plane(board, net, grid.xy(start.cell)) {
                    continue;
                }
                tasks.push(Job {
                    net,
                    start,
                    goal: Goal::Plane,
                    crossover: None,
                });
            }
        } else {
            // Prim's tree, retaining the best incoming edge to each pin.
            let mut dist = vec![f64::INFINITY; pins.len()];
            let mut prev = vec![0usize; pins.len()];
            let mut u = 0;
            for _ in 1..pins.len() {
                dist[u] = -1.;
                let a = grid.xy(pins[u].cell);
                let mut best = f64::INFINITY;
                let mut next = 0;
                for (i, p) in pins.iter().enumerate() {
                    if dist[i] < 0. {
                        continue;
                    }
                    let b = grid.xy(p.cell);
                    let d = (a.0 - b.0).hypot(a.1 - b.1);
                    if d < dist[i] {
                        dist[i] = d;
                        prev[i] = u;
                    }
                    if dist[i] < best {
                        best = dist[i];
                        next = i;
                    }
                }
                tasks.push(Job {
                    net,
                    start: pins[prev[next]],
                    goal: Goal::Pin(pins[next]),
                    crossover: pairs.iter().find(|p| p.0 == net).and_then(|&pair| {
                        Crossover::for_pair(board, grid, rules, pair, pins[prev[next]], pins[next])
                    }),
                });
                u = next;
            }
        }
        if !tasks.is_empty() {
            let mut item = Net {
                id: net,
                routable: Vec::new(),
                tasks,
                leads: Vec::new(),
                route: NetRoute::default(),
                contested: usize::MAX,
            };
            recompute_routable(grid, &mut item);
            nets.push(item);
        }
    }
    nets
}

fn recompute_routable(grid: &Grid, net: &mut Net) {
    let g = grid.for_net(net.id);
    let isolated = |pin: Pin, other: Pin| {
        pin.mask.is_power_of_two()
            && escape::trapped(
                g,
                net.id,
                pin.mask.trailing_zeros() as usize,
                pin.cell,
                (pin.mask & other.mask != 0).then_some(other.cell),
                512,
            )
    };
    net.routable = net
        .tasks
        .iter()
        .enumerate()
        .filter_map(|(i, job)| match job.goal {
            Goal::Pin(other) if isolated(job.start, other) || isolated(other, job.start) => None,
            _ => Some(i),
        })
        .collect();
}

struct Solver<'a> {
    grid: Grid,
    search: Search,
    board: &'a Board,
    rules: &'a Rules,
    scope: &'a RoutingScope,
    on_stall: OnStall,
}

/// What to do once the score has not moved for `STALLED` rounds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OnStall {
    /// Go straight to the restart if it is still ahead, otherwise stop.
    Restart,
    /// Stop, because the caller has a cheaper fallback.
    Stop,
}

/// Resolved grid region, pitch-adjusted rules, and active routed nets shared
/// across solver construction, retries, and failure diagnostics.
#[derive(Clone)]
pub(super) struct RoutingScope {
    bounds: Rect,
    rules: Rules,
    /// When set, class views are built only for exception profiles used by
    /// these routed nets. Fixed-obstacle clearances still read `rules.classes`.
    active_nets: Option<HashSet<u32>>,
}

/// Coarsen `current` within `max_pitch` so `region` with `layers` fits within
/// `max_holes`, snapping to an integer divisor of `normal_spacing` when valid.
fn coarsen_pitch(
    region: Rect,
    layers: usize,
    current: f64,
    normal_spacing: f64,
    max_pitch: f64,
    max_holes: usize,
) -> Option<f64> {
    let needed = Grid::min_pitch(region, layers, max_holes)?;
    if needed <= current || needed > max_pitch {
        return None;
    }
    let divs = (normal_spacing / needed + 1e-9).floor().max(1.);
    let snapped = ((normal_spacing / divs) * 1e6).ceil() / 1e6;
    if snapped >= needed
        && snapped <= max_pitch
        && Grid::fits_region(region, layers, snapped, max_holes)
    {
        Some(snapped)
    } else {
        Some(needed)
    }
}

impl RoutingScope {
    pub(super) fn bounds(&self) -> Rect {
        self.bounds
    }

    pub(super) fn rules(&self) -> &Rules {
        &self.rules
    }

    pub(super) fn active_nets(&self) -> Option<&HashSet<u32>> {
        self.active_nets.as_ref()
    }

    pub(super) fn with_via_cost(&self, via_cost: ViaCost) -> Self {
        let mut next = self.clone();
        next.rules.via_cost = via_cost;
        next
    }

    pub(super) fn full(board: &Board, rules: Rules) -> Self {
        Self {
            bounds: board.outline,
            rules,
            active_nets: None,
        }
    }

    /// Full-board scope that keeps the resolved pitch and `lead_phase`
    /// whenever the board already fits `MAX_HOLES`, coarsening only when needed.
    pub(super) fn for_board(board: &Board, rules: &Rules) -> Option<Self> {
        if Grid::window_holes(board, rules.pitch, board.outline).is_some() {
            return Some(Self::full(board, rules.clone()));
        }
        Some(Self::full(board, rules.fit_budget(board, board.outline, 1)?))
    }

    /// Selective task scope bounded by the active nets' pads (and optional
    /// corridor), preferring unmerged class views over wider windows.
    pub(super) fn for_task(
        board: &Board,
        rules: &Rules,
        active_nets: HashSet<u32>,
        corridor: Option<Rect>,
    ) -> Option<Self> {
        let mut pads_by_net: HashMap<u32, Vec<Rect>> = HashMap::new();
        for fp in &board.footprints {
            for pad in &fp.pads {
                if pad.net_id == 0 || !active_nets.contains(&pad.net_id) {
                    continue;
                }
                let (x, y) = fp.pad_world_pos(pad);
                let (w, h) = pad.world_size();
                let hx = (w * 0.5).max(pad.polygon_half_size[0]);
                let hy = (h * 0.5).max(pad.polygon_half_size[1]);
                pads_by_net.entry(pad.net_id).or_default().push(Rect {
                    x0: x - hx,
                    y0: y - hy,
                    x1: x + hx,
                    y1: y + hy,
                });
            }
        }
        let mut bbox = corridor;
        for pads in pads_by_net.values() {
            if pads.len() < 2 {
                continue;
            }
            for &r in pads {
                bbox = Some(bbox.map_or(r, |acc| acc.union(r)));
            }
        }
        Self::for_bbox(board, rules, active_nets, bbox)
    }

    /// Region-anchored scope (e.g. local repair) where `region` bounds the
    /// window independently of `active_nets` used for class-view selection.
    pub(super) fn for_region(
        board: &Board,
        rules: &Rules,
        region: Rect,
        active_nets: HashSet<u32>,
    ) -> Option<Self> {
        Self::for_bbox(board, rules, active_nets, Some(region))
    }

    fn for_bbox(
        board: &Board,
        rules: &Rules,
        active_nets: HashSet<u32>,
        bbox: Option<Rect>,
    ) -> Option<Self> {
        let needed = rules
            .classes
            .as_ref()
            .map_or(1, |c| c.views_for(Some(&active_nets)));
        let fits = |r: &Rules, rect: Rect, views: usize| {
            Grid::window_holes(board, r.pitch, rect)
                .is_some_and(|h| h <= grid::MAX_HOLES / views.max(1))
        };
        const MARGINS_MM: [f64; 7] = [40., 25., 18., 12., 8., 5., 3.];
        let pad = |r: Rect, m: f64| Rect {
            x0: r.x0 - m,
            y0: r.y0 - m,
            x1: r.x1 + m,
            y1: r.y1 + m,
        };
        let pick_window = |r: &Rules, views: usize| -> Option<Rect> {
            let b = bbox?;
            MARGINS_MM
                .iter()
                .filter_map(|&m| pad(b, m).intersect(board.outline))
                .find(|&rect| fits(r, rect, views))
        };
        for views in (1..=needed).rev() {
            if fits(rules, board.outline, views) {
                return Some(Self {
                    bounds: board.outline,
                    rules: rules.clone(),
                    active_nets: Some(active_nets),
                });
            }
            if let Some(window) = pick_window(rules, views) {
                return Some(Self {
                    bounds: window,
                    rules: rules.clone(),
                    active_nets: Some(active_nets),
                });
            }
            let coarsened = bbox
                .and_then(|b| pad(b, 3.).intersect(board.outline))
                .and_then(|rect| rules.fit_budget(board, rect, views))
                .or_else(|| rules.fit_budget(board, board.outline, views));
            if let Some(coarsened) = coarsened {
                if fits(&coarsened, board.outline, views) {
                    return Some(Self {
                        bounds: board.outline,
                        rules: coarsened,
                        active_nets: Some(active_nets),
                    });
                }
                if let Some(window) = pick_window(&coarsened, views) {
                    return Some(Self {
                        bounds: window,
                        rules: coarsened,
                        active_nets: Some(active_nets),
                    });
                }
            }
        }
        None
    }
}

// Local to a single fixed-placement solve. Never reuse resource indices
// across a change to the board, rules or grid.
struct Seed {
    routes: Vec<NetRoute>,
    history: Vec<u16>,
}

/// Register existing same-net PTH pads inside inner planes so Goal::Plane
/// fanouts can share them instead of drilling a fresh via.
fn register_plane_anchors(
    board: &Board,
    rules: &Rules,
    bounds: Rect,
    grid: &Grid,
    search: &mut Search,
) {
    let mut anchors: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for fp in &board.footprints {
        for p in &fp.pads {
            if !p.thru_hole || p.net_id == 0 {
                continue;
            }
            if !board
                .pours
                .get(&p.net_id)
                .is_some_and(|zones| zones.iter().any(|z| z.layer.starts_with("In")))
            {
                continue;
            }
            let pos = fp.pad_world_pos(p);
            if pos.0 < bounds.x0 || pos.0 > bounds.x1 || pos.1 < bounds.y0 || pos.1 > bounds.y1 {
                continue;
            }
            let g = grid.for_net(p.net_id);
            let xy = g.at(pos);
            if rules.in_plane(board, p.net_id, g.xy(xy)) {
                anchors.entry(p.net_id).or_default().push(xy);
            }
        }
    }
    for (net, centers) in anchors {
        search.plane_anchors_mut().set(net, centers);
    }
}

impl<'a> Solver<'a> {
    fn from_parts(grid: Grid, search: Search, board: &'a Board, scope: &'a RoutingScope) -> Self {
        Self {
            search,
            grid,
            board,
            rules: scope.rules(),
            scope,
            on_stall: OnStall::Restart,
        }
    }

    fn new_in(
        board: &'a Board,
        scope: &'a RoutingScope,
        deadline: Option<Instant>,
    ) -> Option<Self> {
        let grid = Grid::routing_in(board, scope, deadline)?;
        let mut search = Search::new(&grid);
        search.deadline = deadline;
        register_plane_anchors(board, scope.rules(), scope.bounds(), &grid, &mut search);
        Some(Self::from_parts(grid, search, board, scope))
    }

    fn propose(&mut self, net: &Net, mode: Mode, reverse: bool) -> NetRoute {
        self.propose_with_rules(net, mode, reverse, self.rules)
    }

    fn propose_with_rules(
        &mut self,
        net: &Net,
        mode: Mode,
        reverse: bool,
        rules: &Rules,
    ) -> NetRoute {
        let (paths, failures) = self
            .search
            .route_tasks(&self.grid, self.board, rules, net, &net.routable, mode, reverse);
        let mut route = self.stamp_paths(net.id, paths);
        route.failures = failures;
        route
    }

    fn route_tasks(
        &mut self,
        net: &Net,
        tasks: &[usize],
        mode: Mode,
        reverse: bool,
        rules: &Rules,
    ) -> Vec<Path> {
        self.search
            .route_tasks(&self.grid, self.board, rules, net, tasks, mode, reverse)
            .0
    }

    // The old route is off the grid. Retain the drill reservations of
    // every untouched branch until the complete replacement is known.
    fn replace_branches(
        &mut self,
        net: &Net,
        tasks: &[usize],
        kept: &[Path],
        mode: Mode,
        reverse: bool,
        rules: &Rules,
    ) -> Option<NetRoute> {
        for p in kept {
            self.search.reserve(self.grid.for_net(net.id), p, true);
        }
        let mut paths = self.route_tasks(net, tasks, mode, reverse, rules);
        for p in kept {
            self.search.reserve(self.grid.for_net(net.id), p, false);
        }
        if paths.len() != tasks.len() {
            return None;
        }
        paths.extend_from_slice(kept);
        paths.sort_by_key(|p| p.task);
        let mut route = self.stamp_paths(net.id, paths);
        route.failures = net
            .route
            .failures
            .iter()
            .copied()
            .filter(|(t, _)| !route.paths.iter().any(|p| p.task == *t))
            .collect();
        Some(route)
    }

    fn stamp_paths(&mut self, net: u32, paths: Vec<Path>) -> NetRoute {
        self.search.stamp_paths(&self.grid, net, paths)
    }

    // Exact keepout and board-edge clipping is checked on the finalized
    // paths. Avoid changing the base search lattice for unrelated congestion.
    fn repair_forbidden_steps(&mut self, nets: &mut [Net], custom: Option<&custom::Spacing>) {
        let mut routes = custom.map(|c| c.emit_routes(&self.grid, nets));
        for (idx, net) in nets.iter_mut().enumerate() {
            loop {
                let id = net.id;
                if !net.route.paths.iter().any(|p| {
                    self.grid.for_net(id).path_clips(&p.nodes)
                }) {
                    break;
                }
                let mut mask = ProbeCosts::new(self.grid.for_net(id));
                if let (Some(spacing), Some(emitted)) = (custom, routes.as_ref()) {
                    spacing.mask_for_routes(
                        self.grid.for_net(id),
                        self.rules,
                        self.board,
                        emitted,
                        id,
                        &mut mask,
                    );
                }
                self.grid.for_net(id).mark_forbidden(&mut mask);
                let (replace, kept) = {
                    let grid = self.grid.for_net(id);
                    net.route
                        .partition(grid, |p| p.resources(grid).any(|r| mask.contains(r)))
                };
                if replace.is_empty() {
                    break;
                }
                let replace_tasks: std::collections::BTreeSet<usize> =
                    replace.iter().copied().collect();
                net.route.occupy(&mut self.grid, false);
                let mut accepted = false;
                for reverse in [false, true] {
                    let Some(trial) = self.replace_branches(
                        net,
                        &replace,
                        &kept,
                        Mode::Restricted(&mask),
                        reverse,
                        self.rules,
                    ) else {
                        continue;
                    };
                    net.route = trial;
                    accepted = true;
                    break;
                }
                if !accepted {
                    let paths: Vec<Path> = net
                        .route
                        .paths
                        .iter()
                        .filter(|p| !replace_tasks.contains(&p.task))
                        .cloned()
                        .collect();
                    eprintln!(
                        "[keepout] dropped {} branches of {}",
                        replace_tasks.len(),
                        self.board
                            .net_name_by_id
                            .get(&id)
                            .map(String::as_str)
                            .unwrap_or("?")
                    );
                    let mut failures: Vec<(usize, RouteFailure)> = net
                        .route
                        .failures
                        .iter()
                        .copied()
                        .filter(|(t, _)| !replace_tasks.contains(t))
                        .collect();
                    failures.extend(replace_tasks.iter().map(|&t| (t, RouteFailure::KeepoutDrop)));
                    net.route = self.stamp_paths(id, paths);
                    net.route.failures = failures;
                }
                net.route.occupy(&mut self.grid, true);
                if let (Some(spacing), Some(emitted)) = (custom, routes.as_mut()) {
                    emitted[idx] = spacing.emit_one(&self.grid, net);
                }
            }
        }
    }

    fn straighten(&mut self, nets: &mut [Net]) {
        for net in nets {
            // A branch or a plane drop can have other copper attached
            // anywhere along its length. Only move isolated pin pairs.
            if net.tasks.len() != 1
                || !matches!(net.tasks[0].goal, Goal::Pin(_))
                || net.route.paths.is_empty()
            {
                continue;
            }
            net.route.occupy(&mut self.grid, false);
            let mut paths = std::mem::take(&mut net.route.paths);
            paths[0].straighten(self.grid.for_net(net.id), net.id);
            net.route = self.stamp_paths(net.id, paths);
            net.route.occupy(&mut self.grid, true);
        }
    }

    fn pair_score(&self, pair: [&Net; 2]) -> PairScore {
        self.score_paths(pair.map(|net| (net.id, net.route.paths.as_slice())))
    }

    fn score_paths(&self, pair: [(u32, &[Path]); 2]) -> PairScore {
        // Score emitted copper, not grid samples: two branches may share
        // part of a line or an existing via.
        let mut tracks = Vec::new();
        let mut vias = Vec::new();
        for (id, paths) in pair {
            let mut edges = Edges::new(paths);
            for path in paths {
                path.emit(id, &self.grid, &mut tracks, &mut vias, &mut edges);
            }
        }
        PairScore::new(PairMetrics::measure(
            self.board,
            pair.map(|(id, _)| id),
            &tracks,
            &vias,
        ))
    }

    // A diagonal followed by an axial run can be traversed in either
    // order without changing length. Keep both terminals and every via.
    fn flip_elbows(
        &mut self,
        nets: &mut [Net],
        fixed: usize,
        moving: usize,
        mut score: PairScore,
    ) -> PairScore {
        let id = nets[moving].id;
        nets[moving].route.occupy(&mut self.grid, false);
        let grid = self.grid.for_net(id);
        for p in 0..nets[moving].route.paths.len() {
            let mut start = 0;
            let mut attempts = 0;
            loop {
                let nodes = &nets[moving].route.paths[p].nodes;
                if start + 2 >= nodes.len() || attempts == 64 {
                    break;
                }
                let step = |i: usize| nodes[i + 1] as isize - nodes[i] as isize;
                let run_end = |i: usize| {
                    (i + 1..nodes.len() - 1)
                        .find(|&j| step(j) != step(i))
                        .unwrap_or(nodes.len() - 1)
                };
                let corner = run_end(start);
                if corner + 1 >= nodes.len() {
                    break;
                }
                let end = run_end(corner);
                let from = start;
                start = corner;
                let axial =
                    |i| matches!(step(i).unsigned_abs(), 1) || step(i).unsigned_abs() == grid.nx;
                if axial(from) == axial(corner)
                    || nodes[from] / grid.area != nodes[corner] / grid.area
                    || nodes[corner] / grid.area != nodes[end] / grid.area
                {
                    continue;
                }
                let Some(mut trial) = Path::shortcut(grid, id, &nodes[from..=end], Elbow::Flip)
                else {
                    continue;
                };
                attempts += 1;
                let swap = |nets: &mut [Net], trial: &mut [usize]| {
                    nets[moving].route.paths[p].nodes[from + 1..=end].swap_with_slice(trial)
                };
                swap(nets, &mut trial);
                let next = self.pair_score([&nets[fixed], &nets[moving]]);
                if next.improves(score) && next.parallel > score.parallel + 0.001 {
                    score = next;
                    start = from + end - corner;
                } else {
                    swap(nets, &mut trial);
                }
            }
        }
        let paths = std::mem::take(&mut nets[moving].route.paths);
        nets[moving].route = self.stamp_paths(id, paths);
        nets[moving].route.occupy(&mut self.grid, true);
        score
    }

    fn refine_pairs(&mut self, nets: &mut [Net], gap: f64) {
        let pairs = differential_pairs(self.board);
        if pairs.is_empty() {
            return;
        }
        let grid = &self.grid;
        let pitch = grid.pitch;
        let center = (self.rules.width + gap) / pitch;
        let radius = (center + 1.).ceil() as isize;
        let mut offsets = Vec::new();
        for dx in -radius..=radius {
            for dy in -radius..=radius {
                let error = ((dx as f64).hypot(dy as f64) - center).abs();
                if error <= 1. {
                    offsets.push((dx, dy, (4. * error).round() as u8));
                }
            }
        }
        let mut field = vec![10u8; grid.holes];
        let mut touched = Vec::new();
        for (positive, negative) in pairs {
            let find = |id| {
                nets.iter().position(|n| {
                    n.id == id
                        && n.route.paths.len() == n.tasks.len()
                        && n.tasks.len() <= 8
                        && matches!(n.tasks[0].goal, Goal::Pin(_))
                })
            };
            let (Some(a), Some(b)) = (find(positive), find(negative)) else {
                continue;
            };
            let mut score = self.pair_score([&nets[a], &nets[b]]);
            // A straight grid step costs 10. Try an equal penalty for
            // leaving the corridor, then weaker and stronger preferences.
            for (weight, fixed, moving) in
                [10, 3, 18].into_iter().flat_map(|w| [(w, a, b), (w, b, a)])
            {
                for id in nets[fixed]
                    .route
                    .paths
                    .iter()
                    .flat_map(|p| p.nodes.iter().copied())
                {
                    let xy = id % self.grid.area;
                    let (x, y) = (xy % self.grid.nx, xy / self.grid.nx);
                    for &(dx, dy, cost) in &offsets {
                        let (u, v) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                        if u >= self.grid.nx || v >= self.grid.ny {
                            continue;
                        }
                        let next = id - xy + v * self.grid.nx + u;
                        if field[next] == 10 {
                            touched.push(next);
                        }
                        field[next] = field[next].min(cost);
                    }
                }
                for reverse in [false, true] {
                    let net = &mut nets[moving];
                    net.route.occupy(&mut self.grid, false);
                    let trial = self.propose(
                        net,
                        Mode::Follow {
                            field: &field,
                            weight,
                        },
                        reverse,
                    );
                    if trial.paths.len() == net.tasks.len() {
                        let old = std::mem::replace(&mut net.route, trial);
                        let next = self.pair_score([&nets[a], &nets[b]]);
                        if next.improves(score) {
                            score = next;
                        } else {
                            nets[moving].route = old;
                        }
                    }
                    nets[moving].route.occupy(&mut self.grid, true);
                }
                for id in touched.drain(..) {
                    field[id] = 10;
                }
            }
            for (fixed, moving) in [(a, b), (b, a)] {
                score = self.flip_elbows(nets, fixed, moving, score);
            }
        }
    }

    // Outer-layer pours use a pin tree, not the inner-plane fanout jobs.
    // Replace a contested tree edge by a different edge across the same cut.
    // No terminal is discarded and the old path cannot seed a different job.
    fn exchange_tree(&mut self, net: &mut Net, attempt: usize) -> usize {
        if !(2..=512).contains(&net.tasks.len())
            || net.routable.len() != net.tasks.len()
            || net.tasks.iter().any(|j| !matches!(j.goal, Goal::Pin(_)))
        {
            return 0;
        }
        let cells = &self.grid.for_net(net.id).cells;
        let mut contested = Vec::new();
        for &i in &net.routable {
            match net.route.paths.iter().find(|p| p.task == i) {
                None => contested.push((0, i)),
                Some(path) if path.used().any(|id| cells[id].demand > 1) => contested.push((1, i)),
                Some(_) => {}
            }
        }
        contested.sort_unstable();
        contested.truncate(8);
        if contested.is_empty() {
            return 0;
        }
        let key = |p: Pin| (p.cell, p.terminal_mask);
        let mut vertices = BTreeMap::new();
        for job in &net.tasks {
            vertices.insert(key(job.start), job.start);
            if let Goal::Pin(other) = job.goal {
                vertices.insert(key(other), other);
            }
        }
        if vertices.len() != net.tasks.len() + 1 {
            return 0;
        }
        let mut changed = 0;
        for (_, index) in contested {
            let job = net.tasks[index];
            let Goal::Pin(end) = job.goal else {
                continue;
            };
            let mut side = HashSet::from([key(job.start)]);
            loop {
                let size = side.len();
                for (i, j) in net.tasks.iter().enumerate() {
                    if i == index {
                        continue;
                    }
                    let Goal::Pin(p) = j.goal else {
                        continue;
                    };
                    if side.contains(&key(j.start)) || side.contains(&key(p)) {
                        side.extend([key(j.start), key(p)]);
                    }
                }
                if side.len() == size {
                    break;
                }
            }
            if side.contains(&key(end)) {
                continue;
            }
            let mut alternatives = Vec::new();
            for a in vertices.values().filter(|p| side.contains(&key(**p))) {
                for b in vertices.values().filter(|p| !side.contains(&key(**p))) {
                    if key(*a) == key(job.start) && key(*b) == key(end) {
                        continue;
                    }
                    let cost = (a.center.0 - b.center.0).hypot(a.center.1 - b.center.1)
                        + if a.mask & b.mask == 0 {
                            self.rules.diameter * 2.
                        } else {
                            0.
                        };
                    alternatives.push((cost, *a, *b));
                }
            }
            alternatives.sort_by(|a, b| a.0.total_cmp(&b.0));
            // Every pass starts from the original seed. Do not retry the
            // very same tree after a partial improvement on the first pass.
            if let Some(&(_, a, b)) =
                alternatives.get(attempt.min(alternatives.len().saturating_sub(1)))
            {
                net.tasks[index] = Job {
                    net: net.id,
                    start: a,
                    goal: Goal::Pin(b),
                    crossover: None,
                };
                changed += 1;
            }
        }
        if changed > 0 {
            net.route.occupy(&mut self.grid, false);
            net.route = NetRoute::default();
            net.contested = usize::MAX;
        }
        changed
    }

    // KiCad can name different points along the same broken branch after
    // a refill. A nearby unrelated pad is not necessarily its terminal.
    fn add_bridges(&self, nets: &mut [Net], feedback: &PlaneFeedback) -> usize {
        let mut added = 0;
        for net in nets {
            let name = &self.board.net_name_by_id[&net.id];
            let Some(FeedbackWork::Bridge(pairs)) = feedback.work(self.board, net.id) else {
                continue;
            };
            if !matches!(net.tasks[0].goal, Goal::Plane) {
                continue;
            }
            let pin_count = net.tasks.len();
            let mut seen = HashSet::new();
            let mut earlier: Vec<[Point; 2]> = Vec::new();
            for &[src, dst] in pairs {
                // KiCad may report a neighboring track end at the same
                // contact after a refill. Don't request two trunks because
                // an endpoint moved within the diameter of a single land.
                let same = |p: Point, q: Point| (p.0 - q.0).hypot(p.1 - q.1) <= self.rules.diameter;
                if earlier
                    .iter()
                    .any(|&[a, b]| (same(a, src) && same(b, dst)) || (same(a, dst) && same(b, src)))
                {
                    continue;
                }
                earlier.push([src, dst]);
                let nearest = |(x, y): Point| {
                    let distance =
                        |job: &Job| (job.start.center.0 - x).hypot(job.start.center.1 - y);
                    net.tasks[..pin_count]
                        .iter()
                        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
                        .unwrap()
                        .start
                };
                let mut a = nearest(src);
                let mut b = nearest(dst);
                let origin = |point, fallback| {
                    let xy = self.grid.at(point);
                    net.route
                        .paths
                        .iter()
                        .find(|path| path.nodes.iter().any(|id| id % self.grid.area == xy))
                        .map_or(fallback, |path| net.tasks[path.task].start)
                };
                let (from, to) = (origin(src, a), origin(dst, b));
                // Defer ambiguous contacts during the survey. On refinement
                // use their actual paths, treating pads within one land
                // diameter as equivalent candidates at a shared drop.
                if a.cell == b.cell || !same(a.center, from.center) || !same(b.center, to.center) {
                    if feedback.reports == 1 {
                        continue;
                    }
                    (a, b) = (from, to);
                }
                if a.cell == b.cell || !seen.insert((a.cell.min(b.cell), a.cell.max(b.cell))) {
                    continue;
                }
                eprintln!("[feedback] {name} {:?} -> {:?}", a.center, b.center);
                net.routable.push(net.tasks.len());
                net.tasks.push(Job {
                    net: net.id,
                    start: a,
                    goal: Goal::Pin(b),
                    crossover: None,
                });
                added += 1;
            }
        }
        added
    }

    fn negotiate(
        &mut self,
        nets: &mut [Net],
        rounds: usize,
        feedback: &PlaneFeedback,
        seed: Option<&Seed>,
    ) {
        let mut saved = if let Some(seed) = seed {
            for cells in self.grid.banks_mut() {
                for (cell, &history) in cells.iter_mut().zip(&seed.history) {
                    cell.history = history;
                }
            }
            seed.routes.clone()
        } else {
            self.compete(nets, rounds, Phase::Initial)
        };
        if feedback.pending(self.board) {
            self.restart(nets, &saved);
            let mut added = self.add_bridges(nets, feedback);
            for n in nets.iter_mut() {
                if matches!(
                    feedback.work(self.board, n.id),
                    Some(FeedbackWork::ExchangeTree)
                ) {
                    let changed = self.exchange_tree(n, feedback.reports.saturating_sub(1));
                    if changed > 0 {
                        eprintln!(
                            "[feedback] changed {changed} tree edges on {}",
                            self.board.net_name_by_id[&n.id]
                        );
                    }
                    added += changed;
                }
            }
            if added > 0 {
                // The old conflicts describe a different set of jobs. Keep
                // a small tie-breaking bias, not a wall around a new goal.
                for c in self.grid.banks_mut().flatten() {
                    c.history /= 100;
                }
                // Try unambiguous contacts first. A follow-up report lets
                // us spend a larger budget on the harder branch matches.
                saved = if feedback.reports == 1 {
                    self.compete(nets, rounds.min(100), Phase::Survey)
                } else {
                    self.compete(nets, rounds.min(220), Phase::Feedback)
                };
            }
        }
        self.legalize_best(nets, &saved);
    }

    fn restart(&mut self, nets: &mut [Net], saved: &[NetRoute]) {
        self.restore(nets, saved);
        for net in nets {
            net.contested = net.conflicts(&self.grid).count();
        }
    }

    fn compete(&mut self, nets: &mut [Net], rounds: usize, mut phase: Phase) -> Vec<NetRoute> {
        let mut order: Vec<usize> = (0..nets.len()).collect();
        // A stronger goal bias helps long signals cross quality boards and
        // deep (> 8) layer stacks where 400k expansions otherwise cap out,
        // without changing search behavior on congested 2..=8 layer boards.
        let directed = (matches!(phase, Phase::Quality) || self.grid.layers.len() > 8).then(|| {
            let mut rules = self.rules.clone();
            // 1.7 times the octile distance, versus the usual 1.2.
            rules.search.weight = 17;
            rules
        });
        let mut biased = HashSet::new();
        let mut tolls = toll::Tolls::new(nets.len());
        let mut helpers = Vec::new();
        let (mut best, mut saved, first) = if let Phase::Resume(routes) = &mut phase {
            self.restart(nets, routes);
            let missing = nets
                .iter()
                .map(|n| n.tasks.len() - n.route.paths.len())
                .sum::<usize>();
            let active = nets.iter().filter(|n| n.contested != 0).count();
            let penalty = nets.iter().map(|n| n.contested).sum();
            ((active + missing, penalty), std::mem::take(routes), RESTART)
        } else {
            ((usize::MAX, usize::MAX), Vec::new(), 0)
        };
        // Restart from the best topology after the ordinary negotiation
        // budget. Keep history: it records bottlenecks even in rejected
        // rounds. Give the competing nets one cheaper pass to move before
        // ramping the price above the first phase's ceiling.
        let mut prev_score = None;
        let mut flat_rounds = 0usize;
        let mut schedule = first..rounds;
        while let Some(round) = schedule.next() {
            if self.search.deadline.is_some_and(|end| Instant::now() >= end) { break; }
            if round == RESTART && matches!(phase, Phase::Initial | Phase::Quality) {
                self.restart(nets, &saved);
                tolls.clear();
                order.sort_unstable();
            }
            let (price, increment) = match phase {
                Phase::Initial | Phase::Quality if round < RESTART => {
                    ((6 + round as u32 * 3).min(100), 12)
                }
                Phase::Initial | Phase::Quality | Phase::Resume(_) => {
                    ((60 + (round - RESTART) as u32 * 3).min(400), 30)
                }
                Phase::Survey => ((180 + round as u32 * 3).min(400), 30),
                Phase::Feedback => ((250 + round as u32 * 3).min(500), 30),
            };
            let pass = round::Pass {
                mode: Mode::Negotiate(price),
                reverse: round % 2 == 1,
                rules: self.rules,
                directed: directed.as_ref(),
                tolls: &tolls,
            };
            self.round(nets, &order, &pass, &mut biased, &mut helpers);
            let mut penalty = 0;
            let mut incomplete = 0;
            for net in nets.iter_mut() {
                let mut overlap = 0;
                for id in net.route.used() {
                    if self.grid.for_net(net.id).cells[id].demand > 1 {
                        overlap += 1;
                        for cells in self.grid.banks_mut() {
                            let c = &mut cells[id];
                            c.history = c.history.max(c.history.saturating_add(increment).min(grid::MAX_HISTORY));
                        }
                    }
                }
                net.contested = overlap;
                incomplete += net.tasks.len() - net.route.paths.len();
                penalty += overlap;
            }
            tolls.update(nets, &self.grid);
            let active = nets.iter().filter(|n| n.contested > 0).count();
            eprintln!(
                "[negotiate] round {round} missing={incomplete} competing={active} conflicts={penalty}"
            );
            let score = (active + incomplete, penalty);
            if score < best {
                best = score;
                saved = nets.iter().map(|n| n.route.clone()).collect();
            }
            if active == 0 {
                break;
            }
            if prev_score == Some(score) {
                flat_rounds += 1;
                if flat_rounds >= STALLED {
                    // The restart changes both the topology and the price.
                    let restarts = self.on_stall == OnStall::Restart
                        && matches!(phase, Phase::Initial | Phase::Quality)
                        && round < RESTART
                        && rounds > RESTART;
                    if !restarts {
                        eprintln!("[negotiate] stalled at round {round}");
                        break;
                    }
                    eprintln!("[negotiate] stalled at round {round}, restarting");
                    schedule.start = RESTART;
                    flat_rounds = 0;
                    prev_score = None;
                }
            } else {
                prev_score = Some(score);
                flat_rounds = 0;
            }
            order.reverse();
            order.sort_by_key(|&i| std::cmp::Reverse(nets[i].contested));
        }
        saved
    }

    fn legalize_best(&mut self, nets: &mut [Net], saved: &[NetRoute]) {
        let complete = |nets: &[Net], grid: &Grid| {
            nets.iter().all(|n| {
                n.route.paths.len() == n.routable.len() && n.conflicts(grid).next().is_none()
            })
        };
        if complete(nets, &self.grid) {
            return;
        }
        self.restore(nets, saved);
        let forward: Vec<_> = (0..nets.len()).collect();
        let competing = forward
            .iter()
            .filter(|&&i| nets[i].conflicts(&self.grid).next().is_some())
            .count();
        let mut orders = vec![forward];
        if competing > 1 {
            // Greedy legalization depends on which competing net moves first.
            // Try contested-first and reversed orders as well as input order.
            let mut contested: Vec<_> = (0..nets.len()).collect();
            contested.sort_by_cached_key(|&i| {
                let net = &nets[i];
                let excess = net.conflicts(&self.grid).count();
                std::cmp::Reverse(excess * 100 / net.tasks.len())
            });
            let reversed: Vec<_> = (0..nets.len()).rev().collect();
            for candidate in [contested, reversed] {
                if !orders.contains(&candidate) {
                    orders.push(candidate);
                }
            }
        }
        // With hundreds of contenders, rescue dominates the cost of each
        // order. Rank the independent legal topologies first, then spend
        // the rescue budget once. Keep bounded previews on their own grid.
        const LARGE_CONTEST: usize = 128;
        let defer_rescue = competing >= LARGE_CONTEST && self.search.deadline.is_none();
        let cells = self.grid.views().map(|g| g.cells.len()).sum::<usize>();
        // Match the multibank grid limit. Workers share swept steps but
        // keep private demand, history and search buffers.
        if defer_rescue && cells <= 16_000_000 && rayon::current_num_threads() > 1 {
            self.select_parallel(nets, &orders);
            self.rescue(nets);
            return;
        }
        let connected = |routes: &[NetRoute]| routes.iter().map(|r| r.paths.len()).sum::<usize>();
        let mut best: Option<(usize, Vec<NetRoute>)> = None;
        for (pass, order) in orders.iter().enumerate() {
            if self
                .search
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
            {
                break;
            }
            if pass > 0 {
                self.restore(nets, saved);
            }
            self.legalize(nets, order);
            if !defer_rescue {
                self.rescue(nets);
            }
            if complete(nets, &self.grid) {
                return;
            }
            let routes: Vec<_> = nets.iter().map(|n| n.route.clone()).collect();
            let count = connected(&routes);
            if best.as_ref().is_none_or(|(b, _)| count > *b) {
                best = Some((count, routes));
            }
        }
        if let Some((_, routes)) = best {
            self.restore(nets, &routes);
            if defer_rescue {
                self.rescue(nets);
            }
        } else {
            self.restore(nets, saved);
        }
    }

    // Workers own the grid they modify. Break ties in the same order as
    // serial legalization, independent of which worker finishes first.
    fn select_parallel(&mut self, nets: &mut [Net], orders: &[Vec<usize>]) {
        use rayon::prelude::*;
        let (_, _, routes) = orders
            .par_iter()
            .enumerate()
            .map(|(index, order)| {
                let mut worker = Solver::from_parts(
                    self.grid.clone(),
                    self.search.fork(&self.grid),
                    self.board,
                    self.scope,
                );
                let mut trial = nets.to_vec();
                worker.legalize(&mut trial, order);
                let count = trial.iter().map(|n| n.route.paths.len()).sum::<usize>();
                let routes = trial.into_iter().map(|n| n.route).collect::<Vec<_>>();
                (std::cmp::Reverse(count), index, routes)
            })
            .min_by_key(|(count, index, _)| (*count, *index))
            .unwrap();
        self.restore(nets, &routes);
    }

    fn rescue(&mut self, nets: &mut [Net]) {
        for idx in 0..nets.len() {
            if nets[idx].route.paths.len() < nets[idx].routable.len() {
                self.exchange(nets, idx, Exchange::Whole);
            }
        }
    }

    fn rescue_branches(
        &mut self,
        nets: &mut [Net],
        spacing: &custom::Spacing,
        mut checks: custom::Checks,
    ) {
        let fitted: HashSet<_> = if self.rules.pair_gap.is_some() {
            differential_pairs(self.board)
                .into_iter()
                .flat_map(|(a, b)| [a, b])
                .collect()
        } else {
            HashSet::new()
        };
        // Bound the entire tail, not just individual attempts. An expansion
        // budget keeps the selected copper independent of machine load.
        let previous = self.search.remaining;
        let budget = previous.min(300_000_000);
        self.search.remaining = budget;
        self.retry_missing(nets, spacing, &fitted, None, &mut checks);
        if let Some((split, planes)) = detour_channels(&self.grid, self.board) {
            let connected = |nets: &[Net]| nets.iter().map(|n| n.route.paths.len()).sum::<usize>();
            let before = connected(nets);
            for pass in DETOURS {
                let blocked = match pass.layers {
                    Channels::AvoidSplitPlanes => split,
                    Channels::AvoidLargePlanes => planes,
                };
                self.retry_missing(nets, spacing, &fitted, Some((pass, blocked)), &mut checks);
            }
            if self.rules.pair_gap.is_none() && connected(nets) > before {
                let available = self.search.remaining;
                let allowance = available.min(16_000_000);
                self.search.remaining = allowance;
                self.balance_detours(nets, spacing, &mut checks, split);
                self.search.remaining += available - allowance;
            }
        }
        checks.report();
        self.search.remaining = previous - (budget - self.search.remaining);
    }

    // A long recovery path may lock its mate into an equally poor exit.
    // Free both legs but freeze every unrelated route. Keep explicit gap
    // fits out of this pass and share the remaining rescue budget.
    fn balance_detours(
        &mut self,
        nets: &mut [Net],
        spacing: &custom::Spacing,
        checks: &mut custom::Checks,
        split: u32,
    ) {
        let find = |id| {
            nets.iter().position(|n| {
                n.id == id
                    && n.route.paths.len() == n.tasks.len()
                    && n.tasks.len() <= 8
                    && n.tasks.iter().all(|job| matches!(job.goal, Goal::Pin(_)))
            })
        };
        let pairs: Vec<_> = differential_pairs(self.board)
            .into_iter()
            .filter_map(|(a, b)| Some((find(a)?, find(b)?)))
            .collect();
        // Gross outliers only. This is a geometric cleanup threshold,
        // not an electrical delay tolerance or a replacement for pair fits.
        const MIN_MISMATCH_MM: f64 = 10.;
        for (a, b) in pairs {
            if self.search.remaining == 0
                || self.search.deadline.is_some_and(|d| Instant::now() >= d)
            {
                break;
            }
            let mut score = self.pair_score([&nets[a], &nets[b]]);
            if score.mismatch < MIN_MISMATCH_MM {
                continue;
            }
            let initial = score;
            for [first, second] in [[a, b], [b, a]] {
                for i in [first, second] {
                    nets[i].route.occupy(&mut self.grid, false);
                }
                let candidate = self.pair_candidate([&nets[first], &nets[second]], score, split);
                let mut prior = None;
                if let Some(([lead, trail], next)) = candidate
                    && self.same_plane_region([&lead, &trail], split)
                {
                    let old_first = std::mem::replace(&mut nets[first].route, lead);
                    let old_second = std::mem::replace(&mut nets[second].route, trail);
                    prior = Some(([old_first, old_second], next));
                }
                for i in [first, second] {
                    nets[i].route.occupy(&mut self.grid, true);
                }
                if let Some((old, next)) = prior {
                    if [first, second]
                        .iter()
                        .all(|&i| nets[i].conflicts(&self.grid).next().is_none())
                        && spacing.check_exchange(
                            self,
                            nets,
                            [first, second].into_iter(),
                            None,
                            checks,
                        )
                    {
                        score = next;
                    } else {
                        for (i, route) in [first, second].into_iter().zip(old) {
                            nets[i].route.occupy(&mut self.grid, false);
                            route.occupy(&mut self.grid, true);
                            nets[i].route = route;
                        }
                    }
                }
            }
            if score.mismatch + 0.001 < initial.mismatch {
                eprintln!(
                    "[pair] {} mismatch {:.3} -> {:.3} mm",
                    self.board.net_name_by_id[&nets[a].id], initial.mismatch, score.mismatch
                );
            }
        }
    }

    // A layer with multiple pours can still have a continuous region
    // along the pair. Reject samples at a split, in an overlap or outside
    // the zone. Only KiCad refill can determine final plane connectivity.
    fn same_plane_region(&self, pair: [&NetRoute; 2], split: u32) -> bool {
        let mut owner = None;
        for id in pair
            .into_iter()
            .flat_map(|route| &route.paths)
            .flat_map(|path| &path.nodes)
        {
            let layer = id / self.grid.area;
            if split & (1 << layer) == 0 {
                continue;
            }
            let (x, y) = self.grid.xy(*id);
            let mut owners = self.board.pours.iter().filter_map(|(&net, pours)| {
                pours
                    .iter()
                    .any(|p| {
                        p.layer == self.grid.layers[layer]
                            && p.contains_disk(x, y, self.rules.width / 2.)
                    })
                    .then_some(net)
            });
            let Some(net) = owners.next() else {
                return false;
            };
            if owners.next().is_some() || *owner.get_or_insert(net) != net {
                return false;
            }
        }
        true
    }

    fn pair_leg(&mut self, net: &Net, reverse: bool, rules: &Rules) -> Option<Vec<Path>> {
        let mut paths = self.route_tasks(net, &net.routable, Mode::Legal, reverse, rules);
        if paths.len() != net.tasks.len() {
            return None;
        }
        if let [path] = paths.as_mut_slice() {
            path.straighten(self.grid.for_net(net.id), net.id);
        }
        Some(paths)
    }

    fn pair_candidate(
        &mut self,
        [first, second]: [&Net; 2],
        old: PairScore,
        split: u32,
    ) -> Option<([NetRoute; 2], PairScore)> {
        // Start on signal channels. Permit one more inner layer at a time
        // rather than sending both legs across every split supply layer.
        let channels = std::iter::once(split).chain(
            (0..self.grid.layers.len())
                .map(|i| 1 << i)
                .filter(|bit| split & bit != 0)
                .map(|bit| split ^ bit),
        );
        let mut best: Option<([NetRoute; 2], PairScore)> = None;
        let mut rules = self.rules.clone();
        rules.expansions = rules.expansions.min(75_000);
        for blocked in channels {
            rules.search.blocked_layers = blocked;
            for weight in [12, 20, 30] {
                rules.search.weight = weight;
                for reverse in [false, true] {
                    if self.search.remaining == 0
                        || self.search.deadline.is_some_and(|d| Instant::now() >= d)
                    {
                        return best;
                    }
                    let Some(paths) = self.pair_leg(first, reverse, &rules) else {
                        continue;
                    };
                    let lead = self.stamp_paths(first.id, paths);
                    lead.occupy(&mut self.grid, true);
                    for dir in [reverse, !reverse] {
                        let Some(paths) = self.pair_leg(second, dir, &rules) else {
                            continue;
                        };
                        let next = self.score_paths([(first.id, &lead.paths), (second.id, &paths)]);
                        if next.improves(old)
                            && next.length <= old.length + 1e-6
                            && best
                                .as_ref()
                                .is_none_or(|(_, prior)| next.mismatch < prior.mismatch)
                        {
                            best = Some(([lead.clone(), self.stamp_paths(second.id, paths)], next));
                        }
                    }
                    lead.occupy(&mut self.grid, false);
                }
            }
        }
        best
    }

    fn retry_missing(
        &mut self,
        nets: &mut [Net],
        spacing: &custom::Spacing,
        fitted: &HashSet<u32>,
        detour: Option<(&Detour, u32)>,
        checks: &mut custom::Checks,
    ) {
        let previous = self.search.remaining;
        let budget = previous.min(detour.map_or(128_000_000, |(pass, _)| pass.budget));
        self.search.remaining = budget;
        let before: usize = nets.iter().map(|n| n.route.paths.len()).sum();
        'nets: for idx in 0..nets.len() {
            let net = &nets[idx];
            if fitted.contains(&net.id) || net.route.paths.len() == net.routable.len() {
                continue;
            }
            let missing: Vec<_> = net
                .routable
                .iter()
                .copied()
                .filter(|&task| !net.route.paths.iter().any(|p| p.task == task))
                .collect();
            for task in missing {
                if self.search.remaining == 0
                    || !checks.available()
                    || self.search.deadline.is_some_and(|d| Instant::now() >= d)
                {
                    break 'nets;
                }
                self.exchange(
                    nets,
                    idx,
                    Exchange::Branch {
                        task,
                        spacing,
                        fitted,
                        detour,
                        checks,
                    },
                );
            }
        }
        let spent = budget - self.search.remaining;
        self.search.remaining = previous - spent;
        if spent != 0 {
            let after: usize = nets.iter().map(|n| n.route.paths.len()).sum();
            eprintln!(
                "[negotiate] added {} branches in {spent} expansions",
                after - before
            );
        }
    }

    // A speculative path can displace several neighbors. Both demand
    // and routes must roll back together if any replacement fails.
    fn exchange(&mut self, nets: &mut [Net], idx: usize, mut policy: Exchange<'_>) {
        let mut rules = self.rules.clone();
        let mut blocker = rules.clone();
        let mut max_blockers = 4;
        let prices: &[u32] = match policy {
            Exchange::Whole => &[150],
            Exchange::Branch {
                task, detour: None, ..
            } => {
                let capped = nets[idx]
                    .route
                    .failures
                    .iter()
                    .any(|&(t, cause)| t == task && cause == RouteFailure::ExpansionCap);
                rules.expansions = if capped {
                    (self.grid.holes * 2)
                        .min(4 * expansion_cap(self.grid.holes))
                        .max(rules.expansions)
                } else {
                    rules.expansions.div_ceil(4)
                };
                &[60, 150]
            }
            Exchange::Branch {
                detour: Some((pass, blocked_layers)),
                ..
            } => {
                rules.search = SearchCosts {
                    weight: pass.target_weight,
                    via_pressure: pass.via_pressure,
                    blocked_layers,
                    smd_via_penalty: 0,
                };
                rules.via_cost = ViaCost::Length(pass.via_mm);
                rules.expansions = pass.expansions[0];
                blocker = rules.clone();
                blocker.search.weight = pass.neighbor_weight;
                blocker.expansions = pass.expansions[1];
                max_blockers = pass.max_blockers;
                pass.prices
            }
        };
        let late = matches!(
            policy,
            Exchange::Branch {
                detour: Some(_),
                ..
            }
        );
        let mut history = Vec::new();
        for (price, reverse) in prices
            .iter()
            .flat_map(|&price| [(price, false), (price, true)])
        {
            if self.search.remaining == 0
                || self.search.deadline.is_some_and(|d| Instant::now() >= d)
            {
                break;
            }
            let target = &nets[idx];
            target.route.occupy(&mut self.grid, false);
            let (tasks, kept): (&[_], &[_]) = match &policy {
                Exchange::Whole => (&target.routable, &[]),
                Exchange::Branch { task, .. } => (std::slice::from_ref(task), &target.route.paths),
            };
            let Some(trial) =
                self.replace_branches(target, tasks, kept, Mode::Rescue(price), reverse, &rules)
            else {
                target.route.occupy(&mut self.grid, true);
                continue;
            };
            trial.occupy(&mut self.grid, true);
            let mut undo = vec![(idx, std::mem::replace(&mut nets[idx].route, trial))];
            let blockers: Vec<_> = nets
                .iter()
                .enumerate()
                .filter_map(|(i, n)| {
                    (i != idx && n.conflicts(&self.grid).next().is_some()).then_some(i)
                })
                .collect();
            let mut failed = None;
            let mut ok = blockers.len() <= max_blockers
                && match policy {
                    Exchange::Whole => true,
                    Exchange::Branch { fitted, .. } => {
                        blockers.iter().all(|&i| !fitted.contains(&nets[i].id))
                    }
                };
            if ok {
                for i in blockers {
                    let net = &mut nets[i];
                    net.route.occupy(&mut self.grid, false);
                    let (tasks, kept) = match policy {
                        Exchange::Whole => (net.routable.clone(), vec![]),
                        Exchange::Branch { .. } => {
                            let grid = self.grid.for_net(net.id);
                            net.route
                                .partition(grid, |p| p.used().any(|id| grid.cells[id].demand != 0))
                        }
                    };
                    let start = self.search.remaining;
                    let mut replacement =
                        self.replace_branches(net, &tasks, &kept, Mode::Legal, reverse, &blocker);
                    // A long approach can exhaust its budget before it
                    // reaches a narrow exit. Search out of that exit first.
                    if replacement.is_none()
                        && late
                        && start - self.search.remaining >= blocker.expansions
                    {
                        replacement = self.replace_branches(
                            net,
                            &tasks,
                            &kept,
                            Mode::Legal,
                            !reverse,
                            &blocker,
                        );
                    }
                    let Some(replacement) = replacement else {
                        failed = Some(i);
                        net.route.occupy(&mut self.grid, true);
                        ok = false;
                        break;
                    };
                    replacement.occupy(&mut self.grid, true);
                    undo.push((i, std::mem::replace(&mut net.route, replacement)));
                }
            }
            if ok
                && undo.iter().all(|&(i, _)| {
                    nets[i]
                        .route
                        .used()
                        .all(|id| self.grid.for_net(nets[i].id).cells[id].demand == 1)
                })
                && match &mut policy {
                    Exchange::Whole => true,
                    Exchange::Branch {
                        spacing, checks, ..
                    } => {
                        let repair = late.then_some(custom::Retry {
                            rules: Rules {
                                expansions: 80_000,
                                ..rules.clone()
                            },
                            reverse,
                        });
                        spacing.check_exchange(
                            self,
                            nets,
                            undo.iter().map(|&(i, _)| i),
                            repair,
                            checks,
                        )
                    }
                }
            {
                eprintln!(
                    "[negotiate] rescued {} with {} reroutes",
                    self.board.net_name_by_id[&nets[idx].id],
                    undo.len() - 1
                );
                break;
            }
            // Do not repeatedly choose the same blocked pin exit. Charge
            // only the speculative branch where it met the failed blocker.
            if let Exchange::Branch {
                task,
                detour: Some(_),
                ..
            } = policy
            {
                self.charge_exit(
                    &nets[idx].route,
                    task,
                    failed.map(|i| &nets[i].route),
                    &mut history,
                );
            }
            for (i, old) in undo {
                nets[i].route.occupy(&mut self.grid, false);
                old.occupy(&mut self.grid, true);
                nets[i].route = old;
            }
        }
        for (id, prior) in history.into_iter().rev() {
            self.grid.cells[id].history = prior;
        }
    }

    fn charge_exit(
        &mut self,
        route: &NetRoute,
        task: usize,
        failed: Option<&NetRoute>,
        history: &mut Vec<(usize, u16)>,
    ) {
        debug_assert_eq!(self.grid.views().count(), 1);
        let halo = failed.map(|n| n.halos[0].as_slice()).unwrap_or_default();
        for &id in halo {
            self.search.stamp[id as usize] = true;
        }
        for id in route
            .paths
            .iter()
            .filter(|p| p.task == task)
            .flat_map(Path::used)
        {
            let cell = &mut self.grid.cells[id];
            if cell.demand > 1 && (failed.is_none() || self.search.stamp[id]) {
                history.push((id, cell.history));
                cell.history = cell.history.saturating_add(300);
            }
        }
        for &id in halo {
            self.search.stamp[id as usize] = false;
        }
    }

    fn restore(&mut self, nets: &mut [Net], saved: &[NetRoute]) {
        for (net, solution) in nets.iter_mut().zip(saved) {
            net.route.occupy(&mut self.grid, false);
            net.route.clone_from(solution);
            net.route.occupy(&mut self.grid, true);
        }
    }

    fn legalize(&mut self, nets: &mut [Net], order: &[usize]) {
        // Scale the final Legal expansion cap with grid size so large boards
        // don't drop a single long branch after negotiation settles.
        let mut legal_rules = self.rules.clone();
        legal_rules.expansions = (self.grid.holes * 2)
            .min(3_200_000)
            .max(self.rules.expansions);
        // Take out one competing net at a time. Previously legal paths remain
        // untouched. Only demand-free cells may be used for the last pass.
        for &idx in order {
            let net = &mut nets[idx];
            if net.conflicts(&self.grid).next().is_none() {
                continue;
            }
            net.route.occupy(&mut self.grid, false);
            net.route = self.propose_with_rules(net, Mode::Legal, false, &legal_rules);
            net.route.occupy(&mut self.grid, true);
        }
        let attempts: &[(bool, u32)] = if self.grid.layers.len() > 8 {
            &[
                (true, legal_rules.search.weight),
                (false, legal_rules.search.weight),
                (true, 20),
                (false, 20),
            ]
        } else {
            &[(true, legal_rules.search.weight)]
        };
        for net in nets
            .iter_mut()
            .filter(|n| n.routable.len() != n.route.paths.len())
        {
            for &(reverse, weight) in attempts {
                if net.routable.len() == net.route.paths.len() {
                    break;
                }
                let mut attempt = legal_rules.clone();
                attempt.search.weight = weight;
                net.route.occupy(&mut self.grid, false);
                let trial = self.propose_with_rules(net, Mode::Legal, reverse, &attempt);
                if trial.paths.len() > net.route.paths.len() {
                    net.route = trial;
                }
                net.route.occupy(&mut self.grid, true);
            }
        }
    }
}

const RESTART: usize = 160;
/// Rounds in a row with the same score before negotiation gives up. Boards
/// that still converge repeat a score for a few rounds at most.
const STALLED: usize = 30;

enum Exchange<'a> {
    Whole,
    Branch {
        task: usize,
        spacing: &'a custom::Spacing,
        fitted: &'a HashSet<u32>,
        detour: Option<(&'a Detour, u32)>,
        checks: &'a mut custom::Checks,
    },
}

enum Phase {
    Initial,
    Quality,
    Resume(Vec<NetRoute>),
    Survey,
    Feedback,
}

/// Positional hints from prior refilled KiCad reports. They can add a
/// connection between existing terminals, never change the netlist.
#[derive(Default)]
pub struct PlaneFeedback {
    reports: usize,
    open: std::collections::BTreeSet<String>,
    unlocated: std::collections::BTreeSet<String>,
    pairs: BTreeMap<String, Vec<[Point; 2]>>,
}

enum FeedbackWork<'a> {
    ExchangeTree,
    Bridge(&'a [[Point; 2]]),
}

impl PlaneFeedback {
    // Each solve starts from the original seed. Replay earlier inner-plane
    // bridges even if they closed their net. Only a current open should
    // trigger another solve or a new outer-tree exchange.
    fn work(&self, board: &Board, id: u32) -> Option<FeedbackWork<'_>> {
        let name = board.net_name_by_id.get(&id)?;
        let pours = board.pours.get(&id)?;
        if pours.iter().any(|p| p.layer.starts_with("In")) {
            Some(FeedbackWork::Bridge(self.pairs.get(name)?))
        } else {
            self.open
                .contains(name)
                .then_some(FeedbackWork::ExchangeTree)
        }
    }

    fn pending(&self, board: &Board) -> bool {
        board.pours.keys().any(|&id| {
            board
                .net_name_by_id
                .get(&id)
                .is_some_and(|name| self.open.contains(name))
                && self.work(board, id).is_some()
        })
    }

    pub fn add_report(&mut self, text: &str) -> Result<(), crate::PnrError> {
        self.observe(&crate::drc::parse_report(text)?);
        Ok(())
    }

    fn observe(&mut self, report: &crate::drc::Checked) {
        use crate::drc::Endpoint::{Contact, Zone};
        self.reports += 1;
        self.open = report.open_items.keys().cloned().collect();
        self.unlocated.clear();
        for (name, opens) in &report.open_items {
            for pair in opens {
                match *pair {
                    [Contact(x, y), Contact(u, v)] => {
                        self.pairs
                            .entry(name.clone())
                            .or_default()
                            .push([(x, y), (u, v)]);
                    }
                    [Zone, Zone] | [Contact(..), Zone] | [Zone, Contact(..)] => {
                        self.unlocated.insert(name.clone());
                    }
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn outer_tree_uses_latest_open_net_not_only_via_pairs() {
    // Real KiCad records, reduced to the fields used for dispatch. Move
    // the fixture's GND pour between inner and outer copper to test both.
    let mut board = Board::load(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/ulx3s-plane.kicad_pcb"),
    )
    .unwrap();
    let mut hints = PlaneFeedback::default();
    hints
        .add_report(
            r#"{"violations":[],"unconnected_items":[{"items":[
        {"description":"PTH pad 2 [GND] of BAT1","pos":{"x":151.65578,"y":88.53424}},
        {"description":"Zone [GND] on F.Cu, priority 0","pos":{"x":127.0,"y":60.96}}]}]}"#,
        )
        .unwrap();
    assert!(!hints.pending(&board));
    board.pours.get_mut(&1).unwrap()[0].layer = "F.Cu".into();
    assert!(matches!(
        hints.work(&board, 1),
        Some(FeedbackWork::ExchangeTree)
    ));
    hints
        .add_report(
            r#"{"violations":[],"unconnected_items":[{"items":[
        {"description":"Track [GND] on F.Cu, length 0.1000 mm","pos":{"x":147.92,"y":89.0}},
        {"description":"Track [GND] on F.Cu, length 0.2828 mm","pos":{"x":147.68,"y":88.66}}]}]}"#,
        )
        .unwrap();
    assert!(matches!(
        hints.work(&board, 1),
        Some(FeedbackWork::ExchangeTree)
    ));
    board.pours.get_mut(&1).unwrap()[0].layer = "In2.Cu".into();
    assert!(matches!(
        hints.work(&board, 1),
        Some(FeedbackWork::Bridge([_]))
    ));
    hints
        .add_report(r#"{"violations":[],"unconnected_items":[]}"#)
        .unwrap();
    assert!(!hints.pending(&board));
    assert!(matches!(
        hints.work(&board, 1),
        Some(FeedbackWork::Bridge([_]))
    ));
}

/// Start from one negotiated topology, then add supply trunks suggested
/// by each verified refill. Keep the last accepted solution if a later
/// pass cannot improve it. Compare only after thermal repair, since
/// rerouted tracks can change which spokes need restoration.
pub fn route_automatic(
    board: &mut Board,
    rules: &Rules,
    rounds: usize,
    project: &std::path::Path,
    knobs: &Knobs,
) -> Result<OceanSummary, Box<dyn std::error::Error>> {
    let custom = custom::Spacing::load(board, project)?;
    let start = Instant::now();
    let rounds = rounds.clamp(1, 1000);
    let publish = |board: &mut Board, output: Board, mut summary: OceanSummary, routing_ms: f64| {
        summary.power_vias = output.vias.len().saturating_sub(summary.signal_vias);
        summary.total_segments = output.segments.len();
        summary.stage2_ms = routing_ms;
        summary.total_ms = start.elapsed().as_secs_f64() * 1000.;
        *board = output;
        summary
    };
    let strict = route_automatic_pass(board, rules, rounds, project, knobs, &custom);
    // Completion outranks plane integrity: if strict inner-plane surcharges
    // failed or left opens on a congested board, retry with relaxed costs.
    let needs_relaxed = match &strict {
        Err(_) => rules.has_high_plane_cost(board),
        Ok((best, _, high)) => *high && best.state.checked.report.unconnected_count > 0,
    };
    let (mut best, routing_ms) = if needs_relaxed {
        let mut relaxed_rules = rules.clone();
        relaxed_rules.plane_policy = PlanePolicy::Relaxed;
        match &strict {
            Ok((best, _, _)) => eprintln!(
                "[cycle] {} opens under strict plane costs; retrying with relaxed inner-plane costs",
                best.state.checked.report.unconnected_count
            ),
            Err(err) => eprintln!(
                "[cycle] strict plane costs failed ({err}); retrying with relaxed inner-plane costs"
            ),
        }
        match (
            strict,
            route_automatic_pass(board, &relaxed_rules, rounds, project, knobs, &custom),
        ) {
            (Ok((b, ms, _)), Ok((r, extra_ms, _))) => {
                let b_opens = b.state.checked.report.unconnected_count;
                let r_opens = r.state.checked.report.unconnected_count;
                if r_opens < b_opens
                    || (r_opens == b_opens && r.state.checked.improves(&b.state.checked))
                {
                    (r, ms + extra_ms)
                } else {
                    (b, ms + extra_ms)
                }
            }
            (Err(_), Ok((r, extra_ms, _))) => (r, extra_ms),
            (Ok((b, ms, _)), Err(_)) => (b, ms),
            (Err(err), Err(_)) => return Err(err),
        }
    } else {
        let (b, ms, _) = strict?;
        (b, ms)
    };
    if best.state.checked.report.unconnected_count == 0 {
        let mut cleanup = super::planes::CleanupSummary::default();
        if let Err(error) = best.state.clean_floating_islands(
            &mut best.board,
            rules,
            project,
            knobs,
            None,
            &mut cleanup,
        ) {
            eprintln!("[repair] floating-fill cleanup stopped early: {error}");
        }
        best.summary.signal_vias = best
            .summary
            .signal_vias
            .saturating_add_signed(cleanup.signal_via_delta);
    }
    Ok(publish(board, best.board, best.summary, routing_ms))
}

fn route_automatic_pass(
    board: &Board,
    rules: &Rules,
    rounds: usize,
    project: &std::path::Path,
    knobs: &Knobs,
    custom: &custom::Spacing,
) -> Result<(local::Candidate, f64, bool), Box<dyn std::error::Error>> {
    use super::planes::repair_checked;
    let start = Instant::now();
    let scope = RoutingScope::for_board(board, rules)
        .ok_or("unsupported layer stack or grid too large")?;
    let rules = scope.rules();
    let mut verification_ms = 0.;
    let (seed, high_plane_cost) = {
        let mut initial =
            Solver::new_in(board, &scope, None).ok_or("unsupported layer stack or grid too large")?;
        let high_plane_cost = initial.grid.has_high_plane_cost();
        let mut nets = requests(&initial.grid, board, rules);
        quality::access::leads(
            &mut initial,
            &mut nets,
            quality::access::LeadMode::TrappedOnly,
            quality::access::CopperScope::StripInput,
        );
        let mut routes = initial.compete(&mut nets, rounds.min(RESTART), Phase::Initial);
        if rounds > RESTART && nets.iter().any(|n| n.contested != 0) {
            initial.restart(&mut nets, &routes);
            // With just two nets left, legalization may already solve the
            // board. Verify before a restart can trade a repairable plane
            // gap for a stranded signal. Failed trials never seed a retry.
            if nets.iter().filter(|n| n.contested > 0).count() == 2
                && nets.iter().all(|n| n.route.paths.len() == n.tasks.len())
            {
                let early = Seed {
                    routes,
                    history: initial.grid.cells.iter().map(|c| c.history).collect(),
                };
                let mut trial = board.clone();
                if let Some((summary, nets)) = solve(
                    &mut trial,
                    rules,
                    RESTART,
                    Run::Board(&PlaneFeedback::default(), Some(&early)),
                    custom,
                ) {
                    let verify = Instant::now();
                    let original = (trial.segments.len(), trial.vias.len());
                    let state = repair_checked(&mut trial, project, knobs)?;
                    let opens = state.checked.report.unconnected_count;
                    eprintln!("[cycle] before restart: {opens} opens");
                    verification_ms = verify.elapsed().as_secs_f64() * 1000.;
                    if opens == 0 {
                        let repairs = islands::Bridge {
                            tracks: trial.segments[original.0..].to_vec(),
                            vias: trial.vias[original.1..].to_vec(),
                        };
                        let routing_ms = start.elapsed().as_secs_f64() * 1000. - verification_ms;
                        return Ok((
                            local::Candidate {
                                repairs,
                                board: trial,
                                summary,
                                state,
                                nets,
                            },
                            routing_ms,
                            high_plane_cost,
                        ));
                    }
                }
                routes = early.routes;
            }
            routes = initial.compete(&mut nets, rounds, Phase::Resume(routes));
        }
        let history = initial.grid.cells.iter().map(|c| c.history).collect();
        (Seed { routes, history }, high_plane_cost)
    };
    let mut routing_ms = start.elapsed().as_secs_f64() * 1000. - verification_ms;
    let mut feedback = PlaneFeedback::default();
    let mut best: Option<local::Candidate> = None;
    for pass in 0..3 {
        let mut trial = board.clone();
        let Some((summary, nets)) =
            solve(&mut trial, rules, rounds, Run::Board(&feedback, Some(&seed)), custom)
        else {
            break;
        };
        routing_ms += summary.total_ms;
        let original = (trial.segments.len(), trial.vias.len());
        let state = repair_checked(&mut trial, project, knobs)?;
        let opens = state.checked.report.unconnected_count;
        eprintln!(
            "[cycle] pass {pass}: {opens} opens, {:.0} ms routing so far",
            routing_ms
        );
        if best
            .as_ref()
            .is_some_and(|last| !state.checked.improves(&last.state.checked))
        {
            eprintln!("[cycle] rejected non-improving refill");
            break;
        }
        let retry = pass < 2
            && opens != 0
            && trial.pours.keys().any(|id| {
                trial
                    .net_name_by_id
                    .get(id)
                    .is_some_and(|name| state.checked.open_items.contains_key(name))
            });
        if retry {
            feedback.observe(&state.checked);
            // An island-only report has no contact coordinates to try
            // first, so use the accepted polygons on the first pass too.
            if pass == 1 || feedback.pairs.is_empty() {
                feedback.locate_fills(&trial, rules, &state.fills);
            }
        }
        let repairs = islands::Bridge {
            tracks: trial.segments[original.0..].to_vec(),
            vias: trial.vias[original.1..].to_vec(),
        };
        best = Some(local::Candidate {
            repairs,
            board: trial,
            summary,
            state,
            nets,
        });
        if !retry || !feedback.pending(board) {
            break;
        }
    }
    drop(seed);
    let mut best = best.ok_or("no legal routing candidate")?;
    best.repair(&scope, project, rounds, &mut routing_ms)?;
    Ok((best, routing_ms, high_plane_cost))
}

pub fn route(board: &mut Board, rules: &Rules, rounds: usize) -> Option<OceanSummary> {
    route_with_feedback(board, rules, rounds, &PlaneFeedback::default())
}

pub fn route_with_feedback(
    board: &mut Board,
    rules: &Rules,
    rounds: usize,
    feedback: &PlaneFeedback,
) -> Option<OceanSummary> {
    solve(
        board,
        rules,
        rounds,
        Run::Board(feedback, None),
        &custom::Spacing::default(),
    )
    .map(|(summary, _)| summary)
}

/// As route_with_feedback, but read applicable KiCad class clearance rules.
pub fn route_project(
    board: &mut Board,
    rules: &Rules,
    rounds: usize,
    feedback: &PlaneFeedback,
    project: &std::path::Path,
) -> Result<Option<OceanSummary>, Box<dyn std::error::Error>> {
    let custom = custom::Spacing::load(board, project)?;
    Ok(solve(board, rules, rounds, Run::Board(feedback, None), &custom).map(|(summary, _)| summary))
}

#[derive(Clone, Copy)]
enum Run<'a> {
    Board(&'a PlaneFeedback, Option<&'a Seed>),
    Quality,
}

fn solve(
    board: &mut Board,
    rules: &Rules,
    rounds: usize,
    run: Run<'_>,
    custom: &custom::Spacing,
) -> Option<(OceanSummary, Vec<Net>)> {
    if matches!(run, Run::Board(_, Some(_))) || !rules.has_high_plane_cost(board) {
        return solve_once(board, rules, rounds, run, custom);
    }
    let mut strict_board = board.clone();
    let strict = solve_once(&mut strict_board, rules, rounds, run, custom);
    let needs_relaxed = match &strict {
        None => true,
        Some((_, nets)) => nets.iter().any(|n| n.route.paths.len() < n.routable.len()),
    };
    if needs_relaxed {
        let mut relaxed_rules = rules.clone();
        relaxed_rules.plane_policy = PlanePolicy::Relaxed;
        let mut relaxed_board = board.clone();
        if let Some((relaxed_summary, relaxed_nets)) =
            solve_once(&mut relaxed_board, &relaxed_rules, rounds, run, custom)
        {
            let strict_routed = strict.as_ref().map_or(0, |(s, _)| s.routed_connections);
            if strict.is_none() || relaxed_summary.routed_connections > strict_routed {
                *board = relaxed_board;
                return Some((relaxed_summary, relaxed_nets));
            }
        }
    }
    if strict.is_some() {
        *board = strict_board;
    }
    strict
}

fn solve_once(
    board: &mut Board,
    rules: &Rules,
    rounds: usize,
    run: Run<'_>,
    custom: &custom::Spacing,
) -> Option<(OceanSummary, Vec<Net>)> {
    let start = Instant::now();
    let scope = RoutingScope::for_board(board, rules)?;
    let rules = scope.rules();
    let mut solver = Solver::new_in(board, &scope, None)?;
    let mut nets = requests(&solver.grid, board, rules);
    if matches!(run, Run::Board(_, _)) {
        quality::access::leads(
            &mut solver,
            &mut nets,
            quality::access::LeadMode::TrappedOnly,
            quality::access::CopperScope::StripInput,
        );
    }
    let rounds = rounds.clamp(1, 1000);
    match run {
        Run::Board(feedback, seed) => solver.negotiate(&mut nets, rounds, feedback, seed),
        Run::Quality => {
            let phase = if solver.grid.plane_cost.iter().any(|&cost| cost != 0) {
                Phase::Quality
            } else {
                Phase::Initial
            };
            let saved = solver.compete(&mut nets, rounds, phase);
            solver.legalize_best(&mut nets, &saved);
        }
    }
    solver.straighten(&mut nets);
    solver.repair_forbidden_steps(&mut nets, Some(custom));
    if let Some(gap) = rules.pair_gap {
        solver.refine_pairs(&mut nets, gap);
    }
    // A custom spacing mask only adds constraints. Do not spend a pass
    // attempting to legalize a topology with unresolved base conflicts.
    if nets
        .iter()
        .any(|n| n.conflicts(&solver.grid).next().is_some())
    {
        return None;
    }
    if matches!(run, Run::Board(_, _))
        && rules.via_cost == ViaCost::Default
        && custom.is_empty()
        && nets.iter().all(|n| n.route.paths.len() == n.routable.len())
    {
        let watched = quality::watched(board, rules, &[]);
        quality::polish::optimize(
            &mut solver,
            &mut nets,
            &watched,
            quality::polish::Scope::SignalsOnly,
            quality::polish::Topology::BranchIndependent,
            quality::polish::Policy::PerVia {
                mm_per_via: 12.,
                via_mm: 20.,
            },
        );
    }
    let checks = custom.legalize(&mut solver, &mut nets);
    // Automatic refill trials share a seed and already run a separate
    // feedback loop. Only run this final search on standalone solves.
    if !matches!(run, Run::Board(_, Some(_))) {
        solver.rescue_branches(&mut nets, custom, checks);
    }
    // Each path stamps its own clearance once. Anything above one is a
    // contested wire or drill. Fail closed instead of exporting a short.
    if nets
        .iter()
        .any(|n| n.conflicts(&solver.grid).next().is_some())
    {
        return None;
    }
    solver.repair_forbidden_steps(&mut nets, Some(custom));
    // A later window rebuilds demand from the paths. Do not retain the
    // board-wide clearance stencils across KiCad verification.
    for net in &mut nets {
        net.route.halos.clear();
    }
    let summary = emit_routes(board, &solver.grid, rules, &nets, start);
    Some((summary, nets))
}

fn emit_routes(
    board: &mut Board,
    grid: &Grid,
    rules: &Rules,
    nets: &[Net],
    start: Instant,
) -> OceanSummary {
    let mut tracks = Vec::new();
    let mut vias = vec![];
    let mut total = 0;
    let mut goals = Vec::new();
    let mut power_vias = 0;
    for net in nets {
        total += net.tasks.len();
        net.extend_used_leads(&mut tracks);
        let mut edges = Edges::new(&net.route.paths);
        if net.tasks.len() != net.route.paths.len() {
            let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
            let trapped = net.tasks.len().saturating_sub(net.routable.len());
            if trapped > 0 {
                counts.insert("trapped", trapped);
            }
            for &(_, cause) in &net.route.failures {
                *counts.entry(cause.label()).or_default() += 1;
            }
            let detail: Vec<String> = counts
                .into_iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            if detail.is_empty() {
                eprintln!(
                    "[negotiate] incomplete {}: {}/{}",
                    board.net_name_by_id[&net.id],
                    net.route.paths.len(),
                    net.tasks.len()
                );
            } else {
                eprintln!(
                    "[negotiate] incomplete {}: {}/{} ({})",
                    board.net_name_by_id[&net.id],
                    net.route.paths.len(),
                    net.tasks.len(),
                    detail.join(", ")
                );
            }
        }
        for path in &net.route.paths {
            if matches!(net.tasks[0].goal, Goal::Plane) {
                power_vias += path.drills.len();
            }
            path.emit(net.id, grid, &mut tracks, &mut vias, &mut edges);
        }
        for (i, job) in net.tasks.iter().enumerate() {
            let (dst_xy, dst_layers) = match job.goal {
                Goal::Pin(other) => (other.center, other.terminal_mask),
                Goal::Plane => {
                    let Some(end) = net
                        .route
                        .paths
                        .iter()
                        .find(|p| p.task == i)
                        .and_then(|p| p.nodes.last())
                    else {
                        continue;
                    };
                    // A planned anchor must actually have a via. Query the
                    // opposite face so a same-side track alone cannot pass.
                    let last = 1 << (grid.layers.len() - 1);
                    (grid.xy(*end), if *end / grid.area == 0 { last } else { 1 })
                }
            };
            goals.push(Pin2Pin {
                net_id: net.id,
                src_xy: job.start.center,
                src_layers: job.start.terminal_mask,
                dst_xy,
                dst_layers,
                hpwl: 0.,
            });
        }
    }
    let circuit = Circuit::new(board, &grid.layers, &goals);
    let routed = goals.len() - circuit.measure(&tracks, &vias).failed;
    let total_segments = tracks.len();
    let signal_vias = vias.len() - power_vias;
    board.strip_routes();
    board.append_routes(tracks, vias);
    let total_ms = start.elapsed().as_secs_f64() * 1000.;
    OceanSummary {
        coarse_pitch_mm: rules.pitch,
        routed_connections: routed,
        failed_connections: total - routed,
        signal_vias,
        power_vias,
        total_segments,
        all_octilinear: true,
        stage2_ms: total_ms,
        total_ms,
    }
}

#[test]
#[ignore = "set DEMOS to the KiCad 10 demo directory; run in release mode"]
fn tiny_tapeout_full_width_pad_access() {
    let input = std::path::PathBuf::from(std::env::var_os("DEMOS").expect("DEMOS"))
        .join("tiny_tapeout/tinytapeout-demo.kicad_pcb");
    let mut board = Board::load(&input).unwrap();
    board.strip_routes();
    let mut knobs = Knobs::default();
    knobs.infer_from_board(&board, &input);
    let rules = Rules::for_project(&board, &knobs, &input, 0.4, false).unwrap();
    let scope = RoutingScope::full(&board, rules.clone());
    let mut solver = Solver::new_in(&board, &scope, None).unwrap();
    let mut nets = requests(&solver.grid, &board, &rules);
    // Negotiation can move other nets, but cannot undo a static pad trap.
    let trapped: usize = nets.iter().map(|n| n.tasks.len() - n.routable.len()).sum();
    assert_eq!(trapped, 0);
    for (name, width) in [("uio0", 0.245), ("+3V3", 0.25), ("GND", 0.25)] {
        let n = nets.iter().find(|n| board.net_name_by_id[&n.id] == name).unwrap();
        assert_eq!(solver.grid.for_net(n.id).profile.width, width);
    }
    solver.compete(&mut nets, 1, Phase::Quality);
    for net in nets {
        assert_eq!(net.route.paths.len(), net.tasks.len(), "{}", board.net_name_by_id[&net.id]);
    }
}

#[test]
fn net_in_several_classes_takes_the_highest_ranked_width() {
    let board = Board::load(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/bl616-vdd33.kicad_pcb"
    )))
    .unwrap();
    let net = board.nets.iter().find(|n| n.name.contains("VDD33")).unwrap().id;
    let normal = Profile { width: 0.25, diameter: 0.6, drill: 0.3, gap: 0.2 };
    let width = |classes: serde_json::Value| {
        let settings = serde_json::json!({
            "meta": {"version": 4},
            "classes": classes,
            "netclass_patterns": [
                {"pattern": "*VDD*", "netclass": "Rail"},
                {"pattern": "*VDD33*", "netclass": "Fine"},
            ],
        });
        let class = |c: &serde_json::Value| Profile {
            width: c["track_width"].as_f64().unwrap_or(normal.width),
            ..normal
        };
        let classes = NetClasses::resolve(&board, &settings, normal, class, &[]).unwrap().classes;
        classes.exception(net).unwrap_or(normal).width
    };
    let rail = |priority| serde_json::json!({"name": "Rail", "track_width": 0.5, "priority": priority});
    let fine = serde_json::json!({"name": "Fine", "track_width": 0.1525, "priority": 1});
    // Both narrower and wider than Default, in either order.
    assert_eq!(width(serde_json::json!([rail(2), fine])), 0.1525);
    assert_eq!(width(serde_json::json!([rail(0), fine])), 0.5);
    // A class without a width leaves it to the next one.
    let unset = serde_json::json!({"name": "Rail", "priority": 0});
    assert_eq!(width(serde_json::json!([unset, fine])), 0.1525);
}

#[test]
fn net_class_patterns_match_as_kicad_reads_them() {
    // Patterns from PCBench projects. KiCad tries an anchored regex and an
    // anchored wildcard. '+5V' is not a valid Tcl regex, so only the
    // wildcard applies; 'D+' as a regex also takes 'D' and 'DD'. A bus
    // vector expands before matching, so it is refused here.
    let matches = |pattern: &str, net: &str| {
        regex::RegexSet::new(net_selector(pattern).unwrap())
            .unwrap()
            .is_match(net)
    };
    let cases = [
        ("+5V", "+5V", true),
        ("+5V", "5V", false),
        ("Net-(D1-Pad1)", "Net-(D1-Pad1)", true),
        ("/PRU1_1", "/PRU1_10", false),
        ("D+", "D", true),
        ("D+", "DD", true),
        ("+3V?", "+3V3", true),
        ("/CPU/*", "/CPU/~{RESET}", true),
        ("/CPU/~{RESET}", "/CPU/~{RESET}", true),
        ("/CPU/~{RESET}", "/CPU/~{RST}", false),
        ("/Clocks & CRTC/~{3CY}", "/Clocks & CRTC/~{3CY}", true),
        ("/Address decode/~{HIADDR}", "/Address decode/~{HIADDR}", true),
        ("HT", "HT2", false),
        // Tiny Tapeout uses numbered signals and a hierarchy prefix.
        (r"uio\d+", "uio7", true),
        (r"uio\d+", "uio7a", false),
        (r".*out\d+", "SDO{slash}out12", true),
        (r"in\d+", r"in\d+", true),
    ];
    for (pattern, net, expected) in cases {
        assert_eq!(matches(pattern, net), expected, "{pattern} against {net}");
    }
    for refused in [
        "/IN[0..7]",
        "X{A B}",
        "~{A B}",
        "A{2}",
        "USB_(D)\\1",
        r"uio\\d+",
        r"in\d+\s",
        "(?=USB)USB.*",
        "SIG[AB&&BC]",
    ] {
        assert!(net_selector(refused).is_none(), "{refused}");
    }
    assert!(!has_bus_group("/Address decode/~{HIADDR}"));
    assert!(has_bus_group("BUS{A B}"));
}

#[test]
fn expansion_cap_grows_only_on_large_grids() {
    assert_eq!(expansion_cap(1), 400_000);
    assert_eq!(expansion_cap(grid::LARGE_HOLES), 400_000);
    assert_eq!(expansion_cap(grid::MAX_HOLES), 2_666_666);
}
