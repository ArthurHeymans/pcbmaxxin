//! Routing rule resolution, fabrication floors, and dense-array fitting.

use super::{
    Annulus, Board, Grid, Knobs, NetClasses, PairClass, PairClasses, Point, Profile, Rect,
    SearchCosts, SearchOrder, Targets, coarsen_pitch, escape, grid, layer_pour_coverage, quality,
    widen,
};
use pcbmaxxin_core::metrics::differential_pairs;
use std::collections::HashSet;

/// How a layer change is priced in search. `Default` prices a via as 2 mm of
/// wire travel and permits post-route via reduction; `Length` honors an
/// explicit via price without running via-reduction polish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) enum ViaCost {
    Default,
    Length(f64),
}

/// Whether poured inner layers carry the strong plane surcharge (`Strict`,
/// keeping signals off planes) or the legacy low surcharge (`Relaxed`, used as
/// a completion fallback when `Strict` leaves opens on congested boards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum PlanePolicy {
    Strict,
    Relaxed,
}

/// Escape-lead policy for elongated surface lands.
#[derive(Clone, Debug)]
pub(in super::super) enum PadExits {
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
    pub(in super::super) fn neck_floor_for(&self, net: u32) -> Option<f64> {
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
    pub(super) search: SearchCosts,
    pub(super) classes: Option<NetClasses>,
    pub(super) pairs: std::sync::Arc<PairClasses>,
    pub(super) pad_floor: f64,
    pub(super) lead_phase: [Option<f64>; 2],
    pub(super) order: SearchOrder,
    pub(super) pair_gap: Option<f64>,
    pub(super) annulus: Annulus,
    pub(super) plane_policy: PlanePolicy,
    pub(super) pad_exits: PadExits,
    pub(super) fitted_power_targets: widen::Targets,
    pub(super) width: f64,
    pub(in super::super) clearance: f64,
    pub(super) diameter: f64,
    pub(super) drill: f64,
    pub(super) edge: f64,
    pub(in super::super) hole_clearance: f64,
    pub(super) drill_spacing: f64,
    pub(super) pitch: f64,
    pub(super) via_cost: ViaCost,
    pub(super) expansions: usize,
    /// How far short of its clearance a track may pass retained copper.
    pub(in super::super) tolerance: f64,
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
                    && !p.is_thru_hole()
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
    pub(super) drill: f64,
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
    pub(in super::super) fn pad_clearance(&self, pad: &pcbmaxxin_core::Pad, class: f64) -> f64 {
        if pad.is_thru_hole() {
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

    /// Use the project's declared routing dimensions as defaults, not as
    /// fabrication limits. Never shrink an explicit knob or lower a clearance.
    /// Existing vias may still supply a smaller candidate drill/land, while
    /// track widths follow the project's Default class whenever a `.kicad_pro`
    /// is present (including `route_except` plans that preserve narrower nets).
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
    pub(in super::super) fn for_routed(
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
        let (rules, targets) = Self::resolve(
            board,
            knobs,
            project,
            requested_pitch,
            Dimensions::Declared,
            taper,
        )?;
        if targets.is_empty() {
            return Err(format!("no net is in any of the classes {taper:?}").into());
        }
        Ok((rules, targets))
    }

    pub(super) fn pair_class(&self, a: u32, b: u32) -> Option<&PairClass> {
        let pair = self.pairs.get(&a)?;
        (pair.name == self.pairs.get(&b)?.name).then_some(pair)
    }

    /// Smallest edge gap two declared legs may run at. KiCad lets a class
    /// set this below its clearance, but not below the board minimum.
    pub(super) fn coupled_floor(&self, a: u32, b: u32) -> f64 {
        let own = self.net_gap(a).max(self.net_gap(b));
        self.pair_class(a, b)
            .and_then(|c| c.gap)
            .map_or(own, |gap| gap.max(self.pad_floor).min(own))
    }

    pub(super) fn net_gap(&self, net: u32) -> f64 {
        self.classes
            .as_ref()
            .map_or(self.clearance, |c| c.profile(net).gap)
    }

    /// The clearance most nets keep, and the nets that keep another one.
    pub(in super::super) fn net_gaps(&self) -> (f64, std::collections::HashMap<u32, f64>) {
        self.classes
            .as_ref()
            .map_or((self.clearance, Default::default()), |c| {
                // Like the grid, reserve the maximum around unassigned pads.
                let special = std::iter::once((0, self.clearance));
                (
                    c.normal.gap,
                    special
                        .chain(c.assigned().map(|(id, p)| (id, p.gap)))
                        .collect(),
                )
            })
    }

    /// Apply partial task overrides without downgrading unoverridden netclass
    /// dimensions to the Default class or altering unrelated `Rules` fields.
    pub(in super::super) fn with_task_overrides(
        &self,
        project: &std::path::Path,
        width_mm: Option<f64>,
        via: Option<[f64; 2]>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if width_mm.is_none() && via.is_none() {
            return Ok(self.clone());
        }
        let project_file = pcbmaxxin_core::project::ProjectFile::load_for_board(project)?;
        let limits = project_file
            .as_ref()
            .map(|p| &p.board.design_settings.rules);
        let min_width = limits
            .and_then(|r| r.min_track_width)
            .unwrap_or(0.)
            .max(limits.and_then(|r| r.min_connection).unwrap_or(0.));
        let min_drill = limits
            .and_then(|r| r.min_through_hole_diameter)
            .unwrap_or(0.3);
        let min_ring = limits.and_then(|r| r.min_via_annular_width).unwrap_or(0.1);
        let min_dia = limits.and_then(|r| r.min_via_diameter).unwrap_or(0.4);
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
        rules.hole_clearance = limits
            .and_then(|r| r.min_hole_clearance)
            .unwrap_or(0.25)
            .max(if close { rules.clearance } else { 0. });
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
            let gap = rules
                .classes
                .as_ref()
                .map_or(rules.clearance, |c| c.normal.gap);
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
        let (json, project_file) = if pro.try_exists()? {
            let bytes = std::fs::read(&pro)?;
            let json: serde_json::Value = serde_json::from_slice(&bytes)?;
            let parsed: pcbmaxxin_core::project::ProjectFile = serde_json::from_slice(&bytes)?;
            (json, Some(parsed))
        } else {
            (serde_json::Value::Null, None)
        };
        let limits = project_file
            .as_ref()
            .map(|p| &p.board.design_settings.rules);
        // Standalone boards use KiCad's default 0.20 mm width and gap.
        // Existing copper is not evidence that smaller widths are legal.
        let standalone = !matches!(source, Dimensions::Explicit) && project_file.is_none();
        let default_min = if standalone { 0.20 } else { 0. };
        let min_track_width = limits.and_then(|r| r.min_track_width);
        let min_connection = limits.and_then(|r| r.min_connection).unwrap_or(0.);
        let min_drill = limits
            .and_then(|r| r.min_through_hole_diameter)
            .unwrap_or(0.3);
        let min_ring = limits.and_then(|r| r.min_via_annular_width).unwrap_or(0.1);
        let min_dia = limits.and_then(|r| r.min_via_diameter).unwrap_or(0.4);
        let mut width = k.trace_width_mm;
        let mut diameter = k.via_diameter_mm;
        let mut drill = k.via_drill_mm;
        if inferred {
            // One narrow neck on the input must not shrink every Default
            // track of a new route below the width its class declares.
            if source == Dimensions::FromBoard || project_file.is_none() {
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
                } else if v.drill > 0. && v.size >= min_dia && project_file.is_some() {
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
                .max(min_track_width.unwrap_or(default_min))
                .max(min_connection);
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
            || width < min_track_width.unwrap_or(0.)
            || drill < min_drill
            || diameter <= drill
            || diameter < min_dia
            || diameter + 1e-8 < drill + 2. * min_ring
        {
            return Err(format!(
                "invalid routing dimensions or dimensions below fabrication limits: requested width {width}, via {diameter}/{drill} mm; minimum width {}, via {min_dia}, drill {min_drill}, annular ring {min_ring} mm",
                min_track_width.unwrap_or(0.)
            ).into());
        }
        let has_custom_dru = project.with_extension("kicad_dru").try_exists()?;
        let floor = limits.and_then(|r| r.min_clearance).unwrap_or(default_min);
        let ring = if min_ring > 0. { min_ring } else { 0.1 };
        let gap = k.clearance_mm.max(floor);
        let fab_min_width = min_track_width.unwrap_or(default_min).max(min_connection);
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
                        base.width,
                        fitted.width,
                        base.diameter,
                        base.drill,
                        fitted.diameter,
                        fitted.drill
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
                    .max(min_track_width.unwrap_or(0.))
                    .max(min_connection)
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
            let mut found = json["net_settings"]["classes"]
                .as_array()
                .into_iter()
                .flatten();
            let Some(wide) = found.find(|c| c["name"] == **name) else {
                return Err(format!("the project has no net class {name:?}").into());
            };
            if wide["track_width"]
                .as_f64()
                .is_none_or(|w| w <= normal.width)
            {
                return Err(format!("net class {name:?} is no wider than Default").into());
            }
        }
        if !taper.is_empty() && resolved.is_none() {
            return Err(
                "cannot tell which nets are in a class: unsupported net class patterns".into(),
            );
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
            c.assigned()
                .map(|(_, p)| p.width + p.gap)
                .fold(normal.width + normal.gap, f64::min)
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
        let pad_floor = if inferred && (classes.is_some() || clearance <= k.clearance_mm.max(floor))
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
                            !p.is_thru_hole()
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
            !p.is_thru_hole() && p.size_x.max(p.size_y) < pitch && p.polygon_half_size != [0., 0.]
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
                    std::cmp::Ordering::Greater
                        if aligned <= requested_pitch.min(diameter / 3.5) =>
                    {
                        aligned
                    }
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
            && let Some((aligned, phase)) =
                escape::align_leads(board, pitch, width, clearance, pad_floor, classes.as_ref())
        {
            pitch = aligned;
            lead_phase = phase;
        }
        Ok((
            Self {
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
                edge: limits
                    .and_then(|r| r.min_copper_edge_clearance)
                    .unwrap_or(0.5)
                    .max(normal.gap),
                hole_clearance: limits
                    .and_then(|r| r.min_hole_clearance)
                    .unwrap_or(0.25)
                    .max(if close { clearance } else { 0. }),
                drill_spacing: limits.and_then(|r| r.min_hole_to_hole).unwrap_or(0.25),
                pitch,
                search: SearchCosts {
                    weight: 12,
                    via_pressure: 10,
                    blocked_layers: 0,
                    smd_via_penalty: 0,
                },
                via_cost: ViaCost::Default,
                // `RoutingScope` raises this for a large grid.
                expansions: 400_000,
                tolerance: 1e-7,
            },
            targets,
        ))
    }
    pub(in super::super) fn for_repair(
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

    pub(super) fn trace_via(&self) -> f64 {
        self.width * 0.5
            + (self.diameter * 0.5 + self.clearance).max(self.drill * 0.5 + self.hole_clearance)
    }

    /// Coarsen pitch within legal spacing limits so `views` views of `region`
    /// fit inside the grid cell budget.
    pub(in super::super) fn fit_budget(
        &self,
        board: &Board,
        region: Rect,
        views: usize,
    ) -> Option<Self> {
        let region = region.intersect(board.outline)?;
        let layers = Grid::routing_layers(board).count();
        let (min_spacing, normal_spacing) = self.classes.as_ref().map_or(
            (self.width + self.clearance, self.width + self.clearance),
            |c| {
                let normal = c.normal.width + c.normal.gap;
                let min = c
                    .assigned()
                    .map(|(_, p)| p.width + p.gap)
                    .fold(normal, f64::min);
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
    pub(in super::super) fn via_sep(&self, p: Profile) -> f64 {
        (p.diameter + p.gap)
            .max(0.5 * (p.diameter + p.drill) + self.hole_clearance)
            .max(p.drill + self.drill_spacing)
    }

    pub(super) fn via_via(&self) -> f64 {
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

    pub(in super::super) fn layer_plane_cost(&self, board: &Board, name: &str) -> u32 {
        let inner_idx = |l: &str| {
            l.strip_prefix("In")?
                .strip_suffix(".Cu")?
                .parse::<u32>()
                .ok()
        };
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

    pub(in super::super) fn has_high_plane_cost(&self, board: &Board) -> bool {
        self.plane_policy == PlanePolicy::Strict
            && Grid::routing_layers(board)
                .any(|i| self.layer_plane_cost(board, &board.copper_layers[i].name) > 9)
    }

    pub(in super::super) fn via_steps(&self) -> u32 {
        let mm = match self.via_cost {
            ViaCost::Default => 2.0,
            ViaCost::Length(mm) => mm,
        };
        (10. * mm / self.pitch).round().max(1.) as u32
    }

    pub(super) fn in_plane(&self, board: &Board, net: u32, (x, y): Point) -> bool {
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
