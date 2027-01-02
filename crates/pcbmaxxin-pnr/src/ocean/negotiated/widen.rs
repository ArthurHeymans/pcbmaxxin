//! Widen connected tracks into free space after routing. A track keeps its
//! routed width wherever a pad, a neighbour or the outline leaves no room,
//! so a supply can leave a fine-pitch pin narrow and still carry a trunk.
use super::{Circuit, Rules, grid::polygon_boxes};
use crate::ocean::planes::{CheckedPlanes, reload, split_or_lost, verify_local};
use pcbmaxxin_core::board::{self, CopperSelection};
use pcbmaxxin_core::{Board, Knobs, Rect, TrackSegment};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Desired track width in mm by exact net name.
pub type Targets = BTreeMap<String, f64>;

/// Width changes are sampled along a track at this spacing.
const PIECE_MM: f64 = 0.25;
/// Round widths down to this step so neighbouring pieces merge.
const STEP_MM: f64 = 0.05;
/// Clearance beyond the rule, absorbing nanometre export rounding.
const MARGIN_MM: f64 = 0.001;
/// Every trial is a full KiCad refill.
const MAX_TRIALS: usize = 24;

#[derive(Debug, serde::Serialize)]
pub struct Widened {
    pub net: String,
    pub target_mm: f64,
    /// Length divided by width, summed over straight tracks.
    pub track_squares: [f64; 2],
    /// Share of straight track length at the target width or wider.
    pub at_target_percent: f64,
    pub narrowest_mm: f64,
}

/// The wider copper replacing one original track.
struct Edit {
    net: u32,
    index: usize,
    pieces: Vec<TrackSegment>,
}

fn length(s: &TrackSegment) -> f64 {
    (s.x1 - s.x0).hypot(s.y1 - s.y0)
}

fn squares<'a>(tracks: impl Iterator<Item = &'a TrackSegment>) -> f64 {
    tracks.map(|s| length(s) / s.width).sum()
}

fn apply(board: &Board, edits: &[Edit]) -> Result<Board> {
    let mut board = board.clone();
    board.strip_copper(&CopperSelection {
        segments: edits.iter().map(|e| e.index).collect(),
        vias: Default::default(),
    })?;
    board.append_routes(
        edits.iter().flat_map(|e| e.pieces.clone()).collect(),
        vec![],
    );
    Ok(board)
}

/// Copper or exposed artwork that the copper graph does not model.
struct Artwork {
    layer: String,
    /// The net whose own pad opening this is.
    owner: Option<u32>,
    gap: f64,
    rect: Rect,
}

/// Widths are limited only here; the centreline already passed the
/// router's own checks.
pub(super) struct Surroundings {
    art: Vec<Artwork>,
    edge: f64,
}

impl Surroundings {
    pub(super) fn new(board: &Board, rules: &Rules) -> Self {
        let art = board
            .copper_graphics()
            .into_iter()
            .filter_map(|(layer, art)| {
                let (owner, gap, rect) = match art {
                    board::Artwork::Copper(rect) => (None, rules.clearance, rect),
                    // Same treatment as the routing grid: a loose opening can
                    // expose nearby copper, a shared one only excludes drills.
                    board::Artwork::Window { owner: None, .. } => return None,
                    board::Artwork::Window {
                        owner: Some(0),
                        bounds,
                    } => (None, rules.clearance, bounds),
                    board::Artwork::Window { owner, bounds } => (owner, 0., bounds),
                    board::Artwork::Aperture {
                        start: a,
                        end: b,
                        radius,
                    } => {
                        let rect = Rect {
                            x0: a.0.min(b.0) - radius,
                            y0: a.1.min(b.1) - radius,
                            x1: a.0.max(b.0) + radius,
                            y1: a.1.max(b.1) + radius,
                        };
                        (None, 0., rect)
                    }
                };
                Some(Artwork {
                    layer,
                    owner,
                    gap,
                    rect,
                })
            })
            .collect();
        Self {
            art,
            edge: rules.edge,
        }
    }

    /// Largest half width that keeps `s` clear of artwork and the outline.
    fn room(&self, board: &Board, s: &TrackSegment) -> f64 {
        let (a, b) = ((s.x0, s.y0), (s.x1, s.y1));
        let art = self
            .art
            .iter()
            .filter(|art| art.layer == s.layer && art.owner != Some(s.net_id))
            .map(|art| {
                let r = art.rect;
                crate::ocean::seg_box_dist(a, b, r.x0, r.y0, r.x1, r.y1) - art.gap
            });
        let edges = board
            .edge_cuts
            .iter()
            .map(|&(x, y, u, v)| crate::ocean::seg_seg_dist(a, b, (x, y), (u, v)) - self.edge);
        art.chain(edges).fold(f64::INFINITY, f64::min)
    }
}

/// Whether input board copper stays fixed as an obstacle when checking
/// segment clearance.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::ocean::negotiated) enum CopperScope {
    /// Whole-board route that discards prior board copper before emitting.
    StripInput,
    /// Selective or incremental route where existing board copper stays fixed.
    RetainInput,
}

/// Segment clearance oracle combining pads, custom pad extents, optional
/// retained copper, artwork/mask openings, board edges, and keepouts.
pub(super) struct SegmentSpace<'a> {
    board: &'a Board,
    circuit: Circuit<'a>,
    obstacles: crate::ocean::copper::Obstacles,
    around: &'a Surroundings,
}

impl<'a> SegmentSpace<'a> {
    pub(super) fn new(
        board: &'a Board,
        rules: &Rules,
        layers: &'a [String],
        polygons: &BTreeMap<(usize, usize), Rect>,
        around: &'a Surroundings,
        scope: CopperScope,
    ) -> Self {
        let mut circuit = Circuit::for_preview(board, layers, &[], rules);
        if scope == CopperScope::RetainInput {
            circuit.lock(&board.segments, &board.vias);
        }
        for (fi, fp) in board.footprints.iter().enumerate() {
            for (pi, pad) in fp.pads.iter().enumerate() {
                let rect = polygons.get(&(fi, pi)).copied().or_else(|| {
                    let [x, y] = pad.polygon_half_size;
                    (x > 0. || y > 0.).then_some(Rect {
                        x0: -x,
                        y0: -y,
                        x1: x,
                        y1: y,
                    })
                });
                if let Some(rect) = rect {
                    circuit.lock_pad_extent(fp, pad, rect, rules);
                }
            }
        }
        let obstacles = circuit.obstacle_index();
        Self {
            board,
            circuit,
            obstacles,
            around,
        }
    }

    pub(super) fn room(&self, s: &TrackSegment, margin: f64) -> f64 {
        self.obstacles
            .room(&self.circuit, s, margin)
            .min(self.around.room(self.board, s) - margin)
    }

    pub(super) fn keepout_blocked(&self, s: &TrackSegment, radius: f64) -> bool {
        self.board.keepouts.iter().any(|ko| {
            ko.no_tracks
                && ko.matches_layer(&s.layer)
                && ko.intersects_segment((s.x0, s.y0), (s.x1, s.y1), radius)
        })
    }

    pub(super) fn fits(&self, s: &TrackSegment, margin: f64) -> bool {
        let half = s.width * 0.5;
        self.room(s, margin) >= half && !self.keepout_blocked(s, half + margin)
    }
}

/// Propose wider copper for one net against the current board.
fn propose(
    board: &Board,
    rules: &Rules,
    polygons: &BTreeMap<(usize, usize), Rect>,
    around: &Surroundings,
    net: u32,
    target: f64,
    tracks: &[(usize, TrackSegment)],
) -> Vec<Edit> {
    let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
    let space = SegmentSpace::new(
        board,
        rules,
        &layers,
        polygons,
        around,
        CopperScope::RetainInput,
    );
    let width_at = |s: &TrackSegment| {
        let wide = TrackSegment {
            width: target,
            ..s.clone()
        };
        let half = space.room(&wide, MARGIN_MM);
        // Snap down from the target, so an unobstructed track reaches it.
        let missing = ((target - 2. * half).max(0.) / STEP_MM - 1e-9)
            .ceil()
            .max(0.);
        let mut width = (target - missing * STEP_MM).max(s.width);
        // Keepouts answer yes or no rather than giving a distance.
        while width > s.width && space.keepout_blocked(s, width / 2. + MARGIN_MM) {
            width = (width - STEP_MM).max(s.width);
        }
        width
    };
    tracks
        .iter()
        .filter(|(_, s)| s.net_id == net && s.width < target - 1e-6 && length(s) > 0.)
        .filter_map(|(index, s)| {
            let n = (length(s) / PIECE_MM).ceil();
            let at = |i: f64| {
                // Export the original endpoints exactly; bends must still meet.
                let t = i / n;
                (s.x0 + t * (s.x1 - s.x0), s.y0 + t * (s.y1 - s.y0))
            };
            let mut pieces: Vec<TrackSegment> = Vec::new();
            for i in 0..n as usize {
                let ((x0, y0), (x1, y1)) = (at(i as f64), at(i as f64 + 1.));
                let mut piece = TrackSegment {
                    x0,
                    y0,
                    x1,
                    y1,
                    ..s.clone()
                };
                piece.width = width_at(&piece);
                match pieces.last_mut() {
                    Some(last) if (last.width - piece.width).abs() < 1e-9 => {
                        (last.x1, last.y1) = (x1, y1);
                    }
                    _ => pieces.push(piece),
                }
            }
            let last = pieces.last_mut()?;
            (last.x1, last.y1) = (s.x1, s.y1);
            pieces
                .iter()
                .any(|p| p.width > s.width + 1e-9)
                .then_some(Edit {
                    net,
                    index: *index,
                    pieces,
                })
        })
        .collect()
}

/// Why KiCad's refill rules out the wider copper.
struct Regression {
    reason: String,
    /// Copper layer of a split pour.
    layer: Option<String>,
}

fn regression(after: &CheckedPlanes, before: &CheckedPlanes) -> Option<Regression> {
    if let Some(reason) = after.checked.new_blocking(&before.checked) {
        return Some(Regression {
            reason,
            layer: None,
        });
    }
    let (zone, layer) = split_or_lost(&before.fills, &after.fills)?;
    let net = before
        .fills
        .iter()
        .find(|(_, p)| p.zone_id.as_ref() == Some(&zone));
    let reason = format!(
        "{} pour split on {layer}",
        net.map_or("unknown", |(name, _)| name)
    );
    Some(Regression {
        reason,
        layer: Some(layer),
    })
}

/// Separate the likely culprits: tracks on the split layer, then single
/// nets, then halves.
fn split(batch: Vec<Edit>, layer: Option<&str>) -> Vec<Vec<Edit>> {
    if let Some(layer) = layer {
        let on = |e: &Edit| e.pieces.iter().any(|p| p.layer == layer);
        if batch.iter().any(on) && !batch.iter().all(on) {
            let (suspect, clear) = batch.into_iter().partition(on);
            return vec![suspect, clear];
        }
    }
    let mut nets = BTreeMap::<u32, Vec<Edit>>::new();
    for edit in batch {
        nets.entry(edit.net).or_default().push(edit);
    }
    if nets.len() > 1 {
        return nets.into_values().collect();
    }
    let mut left = nets.into_values().next().unwrap_or_default();
    if left.len() < 2 {
        return vec![];
    }
    let right = left.split_off(left.len() / 2);
    vec![left, right]
}

/// Widen the named nets' straight tracks as far as clearances allow. Only
/// copper that adds no open, blocking KiCad finding or pour split is kept.
/// Paths, vias, arcs and locked tracks stay as they are.
pub fn widen(input: &Board, project: &Path, targets: &Targets) -> Result<(Board, Vec<Widened>)> {
    let (result, _, report) = widen_with(input, project, targets, None)?;
    Ok((result, report))
}

/// Shared widening driver. Callers that already hold verified `Rules` and
/// `CheckedPlanes` pass `Some` so a clean widening pass costs one refill and
/// a no-op costs none.
pub(super) fn widen_with(
    input: &Board,
    project: &Path,
    targets: &Targets,
    verified: Option<(&Rules, &CheckedPlanes)>,
) -> Result<(Board, Option<CheckedPlanes>, Vec<Widened>)> {
    let board = reload(input, project)?;
    let owned_rules;
    let (rules, initial_planes) = match verified {
        Some((rules, planes)) => (rules, Some(planes)),
        None => {
            let mut knobs = Knobs::default();
            knobs.infer_from_board(&board, project);
            owned_rules = Rules::for_project(&board, &knobs, project, 0.25, false)?;
            (&owned_rules, None)
        }
    };
    let mut wanted = Vec::new();
    for (name, &target) in targets {
        let net = super::plan::resolve(&board, name)?;
        if !(0.01..=20.).contains(&target) {
            return Err(format!("{name}: width {target} mm is not in 0.01..20").into());
        }
        wanted.push((net, name, target));
    }
    let locked = board.locked_segments();
    let tracks: Vec<_> = board
        .segments
        .iter()
        .cloned()
        .enumerate()
        .filter(|(i, _)| !locked.contains(i))
        .collect();
    let polygons = polygon_boxes(&board);
    let around = Surroundings::new(&board, rules);
    // Later nets see the widened copper of earlier ones.
    let mut edits: Vec<Edit> = Vec::new();
    for &(net, _, target) in &wanted {
        let current = apply(&board, &edits)?;
        edits.extend(propose(
            &current, rules, &polygons, &around, net, target, &tracks,
        ));
    }
    let mut kept: Vec<Edit> = Vec::new();
    let mut result = board.clone();
    let mut pending = Vec::from_iter((!edits.is_empty()).then_some(edits));
    let mut owned_planes: Option<CheckedPlanes> = if !pending.is_empty() && initial_planes.is_none()
    {
        Some(verify_local(&board, project)?)
    } else {
        None
    };
    let mut trials = 0;
    while let Some(mut batch) = pending.pop() {
        let Some(accepted) = owned_planes.as_ref().or(initial_planes) else {
            break;
        };
        if trials == MAX_TRIALS {
            eprintln!("[widen] stopped after {MAX_TRIALS} refills, leaving other tracks as routed");
            break;
        }
        trials += 1;
        let count = batch.len();
        let base = kept.len();
        kept.append(&mut batch);
        let candidate = apply(&board, &kept)?;
        let checked = verify_local(&candidate, project)?;
        if let Some(Regression { reason, layer }) = regression(&checked, accepted) {
            eprintln!("[widen] rejected {count} tracks: {reason}");
            pending.extend(split(kept.split_off(base), layer.as_deref()));
            // Settle the most copper first in case the budget runs out.
            pending.sort_by_key(Vec::len);
        } else {
            eprintln!("[widen] accepted {count} tracks");
            result = candidate;
            owned_planes = Some(checked);
        }
    }
    let edited: BTreeSet<_> = kept.iter().map(|e| e.index).collect();
    let report = wanted
        .into_iter()
        .map(|(net, name, target)| {
            let old: Vec<_> = board.segments.iter().filter(|s| s.net_id == net).collect();
            let new: Vec<_> = board
                .segments
                .iter()
                .enumerate()
                .filter(|(i, _)| !edited.contains(i))
                .map(|(_, s)| s)
                .chain(kept.iter().flat_map(|e| &e.pieces))
                .filter(|s| s.net_id == net)
                .collect();
            let total: f64 = new.iter().map(|s| length(s)).sum();
            let full: f64 = new
                .iter()
                .filter(|s| s.width >= target - 1e-6)
                .map(|s| length(s))
                .sum();
            Widened {
                net: name.clone(),
                target_mm: target,
                track_squares: [squares(old.into_iter()), squares(new.iter().copied())],
                at_target_percent: if total > 0. { 100. * full / total } else { 0. },
                narrowest_mm: new.iter().map(|s| s.width).reduce(f64::min).unwrap_or(0.),
            }
        })
        .collect();
    Ok((
        result,
        (!kept.is_empty()).then_some(owned_planes).flatten(),
        report,
    ))
}
