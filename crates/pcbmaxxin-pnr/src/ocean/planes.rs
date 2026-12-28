//! Connect split pours using planar tracks and through vias. Only KiCad
//! may certify a proposed bridge after the next refill.
use super::negotiated::{
    Rules,
    islands::{Bridge, stitch},
};
use super::bridge::{self, Obstacles, PadShape};
use super::{Board, Circuit, Knobs, TrackSegment};
use crate::octilinear::OctiChain;
use crate::drc::Checked;
use pcbmaxxin_core::Side;
use std::path::{Path, PathBuf};

// DRC descriptions can use KiCad's display name, but saved polygons and
// emitted tracks use the canonical layer name. Never rewrite DRC findings.
pub(super) fn canonical_layers(mut checked: Checked, board: &Board) -> Checked {
    for layer in checked.repair_layers() {
        let mut matches = board.doc.ast().layers.iter().filter(|l| {
            l.user_name.as_deref() == Some(layer.as_str())
                || l.name.as_deref() == Some(layer.as_str())
        });
        if let Some(name) = matches.next().and_then(|l| l.name.as_ref())
            && name.ends_with(".Cu")
            && matches.next().is_none()
        {
            layer.clone_from(name);
        }
    }
    checked
}

/// Save `board` to its private scratch `copy` and run a KiCad refill check,
/// retrying once on a transient KiCad timeout before propagating the error.
pub(super) fn save_and_refill(copy: &Path, board: &Board) -> Result<Checked, crate::PnrError> {
    board.save(copy)?;
    match crate::drc::refill_copy(copy) {
        Ok(checked) => Ok(canonical_layers(checked, board)),
        Err(crate::PnrError::DrcTimeout(msg)) => {
            eprintln!("[repair] refill timed out ({msg}); retrying once");
            board.save(copy)?;
            Ok(canonical_layers(crate::drc::refill_copy(copy)?, board))
        }
        Err(err) => Err(err),
    }
}

fn clear_keepouts(board: &Board, s: &TrackSegment) -> bool {
    let radius = s.width * 0.5 + 0.00001;
    !board.keepouts.iter().any(|ko| {
        ko.no_tracks
            && ko.matches_layer(&s.layer)
            && ko.intersects_segment((s.x0, s.y0), (s.x1, s.y1), radius)
    })
}

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Repair a routed board in memory. All intermediate saves are confined to
/// an isolated project. Never publish KiCad's rewritten scratch document.
pub fn repair_planes(
    board: &mut Board,
    rules_path: &Path,
    knobs: &Knobs,
) -> Result<usize, Box<dyn std::error::Error>> {
    Ok(repair_planes_with_stitches(board, rules_path, knobs, &[])?.segments)
}

pub struct RepairAdded {
    pub segments: usize,
    pub vias: usize,
}

/// Repair opens and thermals as usual. Only named nets may receive extra
/// through vias solely to connect isolated fill on a closed board.
pub fn repair_planes_with_stitches(
    board: &mut Board,
    rules_path: &Path,
    knobs: &Knobs,
    stitch_nets: &[String],
) -> Result<RepairAdded, Box<dyn std::error::Error>> {
    for name in stitch_nets {
        let matches = board.nets.iter().filter(|n| n.id != 0 && n.name == *name);
        if name.is_empty() || matches.count() != 1 {
            return Err(format!("unknown or ambiguous stitch net {name:?}").into());
        }
    }
    let old_segments = board.segments.len();
    let old_vias = board.vias.len();
    let mut state = repair_checked(board, rules_path, knobs)?;
    if !stitch_nets.is_empty() {
        // Unlike a routing plan, standalone repair hasn't stamped arc chords.
        if !board.doc.ast().arcs.is_empty() {
            eprintln!("[repair] skipped floating fill: standalone repair requires straight tracks");
        } else {
            state.stitch_selected(board, rules_path, knobs, stitch_nets)?;
        }
    }
    Ok(RepairAdded {
        segments: board.segments.len() - old_segments,
        vias: board.vias.len() - old_vias,
    })
}

pub(super) fn through_vias(board: &Board) -> bool {
    board.doc.ast().vias.iter().all(|v| {
        matches!(v.via_type.as_deref(), None | Some("through"))
            && matches!(v.layers.as_slice(), [a, b] if (a == "F.Cu" && b == "B.Cu")
                || (a == "B.Cu" && b == "F.Cu"))
    })
}

#[derive(Default, Clone, Copy)]
pub(in crate::ocean) struct CleanupSummary {
    pub stitches: usize,
    pub signal_via_delta: isize,
}

struct Refills<'a> {
    rules_path: &'a Path,
    remaining: usize,
}

impl Refills<'_> {
    fn exhausted(&self) -> bool {
        self.remaining == 0
    }

    fn try_accept(
        &mut self,
        current: &CheckedPlanes,
        candidate: &Board,
    ) -> Result<Option<CheckedPlanes>, Box<dyn std::error::Error>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        let after = verify_local(candidate, self.rules_path)?;
        let clean = after.checked.validate_against(&current.checked).is_ok()
            && after.checked.new_findings(&current.checked).next().is_none()
            && split_or_lost(&current.fills, &after.fills).is_none();
        Ok(clean.then_some(after))
    }
}

impl CheckedPlanes {
    /// Callers must reserve retained arcs as chord obstacles.
    /// Keep the last accepted refill alongside its exact board, including on no-op.
    pub(super) fn stitch_selected(
        &mut self,
        board: &mut Board,
        rules_path: &Path,
        knobs: &Knobs,
        stitch_nets: &[String],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut refills = Refills {
            rules_path,
            remaining: 16,
        };
        let mut added = 0;
        self.stitch_with_budget(board, knobs, stitch_nets, &mut refills, &mut added)
    }

    fn stitch_with_budget(
        &mut self,
        board: &mut Board,
        knobs: &Knobs,
        stitch_nets: &[String],
        refills: &mut Refills<'_>,
        added: &mut usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !through_vias(board) {
            eprintln!("[repair] skipped floating fill: requires through vias");
            return Ok(());
        }
        let mut islands = self.checked.island_counts();
        islands.retain(|net, _| stitch_nets.iter().any(|name| name == net));
        if islands.is_empty() {
            return Ok(());
        }
        if self.checked.report.unconnected_count != 0 {
            eprintln!("[repair] skipped floating fill: open connections remain");
            return Ok(());
        }
        let input = board.doc.ast();
        let zones = input.zones.iter().filter(|z| !z.has_keepout).count();
        let filled: std::collections::BTreeSet<_> = self.fills.iter()
            .filter_map(|(_, p)| p.zone_id.as_deref()).collect();
        if filled.len() != zones || self.fills.iter().any(|(_, p)| p.zone_id.is_none()) {
            eprintln!("[repair] skipped floating fill: need distinct filled zone identities");
            return Ok(());
        }
        let rules = Rules::for_repair(board, knobs, refills.rules_path)?;
        let mut rejected = Vec::<super::negotiated::islands::RejectedSite>::new();
        // First stitch with board-wide clearance so spacious islands accept in
        // one clean batch; only then relax to each net's own class clearance
        // for narrow strips (still enforcing full class gap against wider nets).
        for clearance in [
            super::negotiated::islands::StitchClearance::BoardWide,
            super::negotiated::islands::StitchClearance::NetClass,
        ] {
            for _ in 0..3 {
                if refills.exhausted() {
                    return Ok(());
                }
                let mut islands = self.checked.island_counts();
                islands.retain(|net, _| stitch_nets.iter().any(|name| name == net));
                if islands.is_empty() {
                    break;
                }
                let vias = super::negotiated::islands::floating_vias(
                    board,
                    &rules,
                    &self.fills,
                    islands.into_keys(),
                    &rejected,
                    clearance,
                );
                if vias.is_empty() {
                    break;
                }
                // A refill can increase the polygon count even on the stitched net.
                // Retry smaller batches against the last accepted refill.
                let mut pending: Vec<_> = vias.chunk_by(|a, b| a.net_id == b.net_id).collect();
                pending.sort_by_key(|slice| slice.len());
                let mut trials = 0;
                let mut accepted_any = false;
                while let Some(batch) = pending.pop() {
                    if trials == 8 || refills.exhausted() {
                        break;
                    }
                    let net_id = batch[0].net_id;
                    let name = &board.net_name_by_id[&net_id];
                    let count = batch.len();
                    let remaining = |checked: &Checked| {
                        checked
                            .island_counts()
                            .get(name.as_str())
                            .copied()
                            .unwrap_or(0)
                    };
                    let before = remaining(&self.checked);
                    if before == 0 {
                        continue;
                    }
                    trials += 1;
                    let mut candidate = board.clone();
                    candidate.append_routes(vec![], batch.to_vec());
                    let accepted = refills.try_accept(self, &candidate)?.filter(|after| {
                        let removed = before.saturating_sub(remaining(&after.checked));
                        removed >= count
                            && batch.iter().all(|via| {
                                let mut contacts = after.fills.iter().filter(|(net, fill)| {
                                    net == name && fill.contains_disk(via.x, via.y, via.size / 2.)
                                });
                                contacts.next().is_some_and(|(_, first)| {
                                    contacts.any(|(_, other)| first.layer != other.layer)
                                })
                            })
                    });
                    if let Some(after) = accepted {
                        let removed = before.saturating_sub(remaining(&after.checked));
                        eprintln!(
                            "[repair] {name}: {removed} fewer islands with {count} through vias"
                        );
                        *board = candidate;
                        *self = after;
                        *added += count;
                        accepted_any = true;
                    } else {
                        eprintln!("[repair] {name}: rejected batch of {count} stitches");
                        if count > 1 {
                            let (left, right) = batch.split_at(count / 2);
                            pending.extend([left, right]);
                            pending.sort_by_key(|slice| slice.len());
                        } else {
                            rejected.push(super::negotiated::islands::RejectedSite {
                                net: net_id,
                                clearance,
                                x: batch[0].x,
                                y: batch[0].y,
                            });
                        }
                    }
                }
                if !accepted_any {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Try applying `bridges` as one combined batch, falling back to individual
    /// bridges within `refills` if the batch is rejected. Returns true if at
    /// least one bridge reduced `excess`.
    fn apply_bridges(
        &mut self,
        board: &mut Board,
        refills: &mut Refills<'_>,
        excess: impl Fn(&Checked) -> usize,
        bridges: Vec<Bridge>,
        label: &str,
        stitches: &mut usize,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let bridges: Vec<Bridge> = bridges
            .into_iter()
            .filter(|b| !b.tracks.is_empty() || !b.vias.is_empty())
            .collect();
        if bridges.is_empty() {
            return Ok(false);
        }
        let before = excess(&self.checked);
        if before == 0 || refills.exhausted() {
            return Ok(false);
        }
        let mut trial = board.clone();
        let mut total_tracks = 0;
        let mut total_vias = 0;
        for bridge in &bridges {
            total_tracks += bridge.tracks.len();
            total_vias += bridge.vias.len();
            trial.append_routes(bridge.tracks.clone(), bridge.vias.clone());
        }
        if let Some(after) = refills
            .try_accept(self, &trial)?
            .filter(|after| excess(&after.checked) < before)
        {
            let after_excess = excess(&after.checked);
            eprintln!(
                "[repair] {label}: {before} -> {after_excess} islands (+{total_tracks} tracks, +{total_vias} vias)"
            );
            *board = trial;
            *self = after;
            *stitches += total_vias;
            return Ok(true);
        }
        let mut accepted = false;
        if bridges.len() > 1 {
            for bridge in bridges {
                let cur = excess(&self.checked);
                if cur == 0 || refills.exhausted() {
                    break;
                }
                let added_tracks = bridge.tracks.len();
                let added_vias = bridge.vias.len();
                let mut single = board.clone();
                single.append_routes(bridge.tracks, bridge.vias);
                if let Some(after) = refills
                    .try_accept(self, &single)?
                    .filter(|after| excess(&after.checked) < cur)
                {
                    let after_excess = excess(&after.checked);
                    eprintln!(
                        "[repair] {label}: {cur} -> {after_excess} islands (+{added_tracks} tracks, +{added_vias} vias)"
                    );
                    *board = single;
                    *self = after;
                    *stitches += added_vias;
                    accepted = true;
                }
            }
        }
        Ok(accepted)
    }

    /// Connect floating fill islands on poured nets of a whole-board route,
    /// using one shared refill budget across stitching, planar bridges, routed
    /// fill bridges and single-signal unblocking. Updates `summary` alongside
    /// each accepted board so partial progress survives an early error.
    pub(super) fn clean_floating_islands(
        &mut self,
        board: &mut Board,
        rules: &Rules,
        rules_path: &Path,
        knobs: &Knobs,
        baseline: Option<&Checked>,
        summary: &mut CleanupSummary,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.checked.report.unconnected_count != 0
            || !self.checked.report.by_type.contains_key("isolated_copper")
        {
            return Ok(());
        }
        let base_counts = baseline.map(Checked::island_counts).unwrap_or_default();
        let nets: Vec<String> = self
            .checked
            .island_counts()
            .into_iter()
            .filter(|&(net, count)| {
                count > base_counts.get(net).copied().unwrap_or(0)
                    && board
                        .nets
                        .iter()
                        .any(|n| n.name == net && board.pours.contains_key(&n.id))
            })
            .map(|(net, _)| net.to_owned())
            .collect();
        if nets.is_empty() {
            return Ok(());
        }
        let mut refills = Refills {
            rules_path,
            remaining: 16,
        };
        self.stitch_with_budget(board, knobs, &nets, &mut refills, &mut summary.stitches)?;
        let excess = |checked: &Checked| -> usize {
            let counts = checked.island_counts();
            nets.iter()
                .map(|net| {
                    counts
                        .get(net.as_str())
                        .copied()
                        .unwrap_or(0)
                        .saturating_sub(base_counts.get(net.as_str()).copied().unwrap_or(0))
                })
                .sum()
        };
        for _ in 0..3 {
            if excess(&self.checked) == 0 || refills.exhausted() {
                break;
            }
            let bridges: Vec<Bridge> = reconnect_islands(board, self, baseline, rules.clearance, 8)
                .into_iter()
                .map(|track| Bridge {
                    tracks: vec![track],
                    vias: vec![],
                })
                .collect();
            if !self.apply_bridges(
                board,
                &mut refills,
                excess,
                bridges,
                "planar island bridge",
                &mut summary.stitches,
            )? {
                break;
            }
        }
        // Any remaining floating supply fill (e.g. a corner pour separated by
        // tracks where neither a single via nor a straight chord fits) can be
        // tied back in with a routed track/via bridge verified through KiCad.
        if excess(&self.checked) > 0
            && !refills.exhausted()
            && through_vias(board)
            && board.doc.ast().arcs.is_empty()
        {
            let bridges = super::negotiated::islands::bridge_floating_fills(
                board,
                rules,
                &self.fills,
                &nets,
            );
            self.apply_bridges(
                board,
                &mut refills,
                excess,
                bridges,
                "routed fill bridge",
                &mut summary.stitches,
            )?;
        }
        // Any remaining outer-layer island too narrow for a via may be trapped
        // between two routed signals. Try rerouting a single bordering signal.
        for _ in 0..2 {
            let before_excess = excess(&self.checked);
            if before_excess == 0 || refills.exhausted() {
                break;
            }
            let candidates = super::negotiated::islands::unblock_island_candidates(
                board,
                rules,
                &self.fills,
                &nets,
                4,
            );
            let mut improved = false;
            for (moved_net, mut candidate, via_delta) in candidates {
                let Some(mut after) = refills.try_accept(self, &candidate)? else {
                    continue;
                };
                if after.checked.report.unconnected_count != 0 {
                    continue;
                }
                let mut added_stitches = 0;
                after.stitch_with_budget(
                    &mut candidate,
                    knobs,
                    &nets,
                    &mut refills,
                    &mut added_stitches,
                )?;
                let after_excess = excess(&after.checked);
                if after_excess < before_excess
                    && after.checked.validate_against(&self.checked).is_ok()
                    && after.checked.new_findings(&self.checked).next().is_none()
                    && split_or_lost(&self.fills, &after.fills).is_none()
                {
                    eprintln!(
                        "[repair] unblocked island via {moved_net}: {before_excess} -> {after_excess} islands (+{added_stitches} vias)"
                    );
                    summary.stitches += added_stitches;
                    summary.signal_via_delta += via_delta;
                    *board = candidate;
                    *self = after;
                    improved = true;
                    break;
                }
            }
            if !improved {
                break;
            }
        }
        Ok(())
    }
}

// The scratch document may hold a rejected trial. Keep the report and
// polygons of the last accepted board together, not just its file name.
#[derive(Clone)]
pub(super) struct CheckedPlanes {
    pub checked: Checked,
    pub fills: Vec<(String, pcbmaxxin_core::board::Pour)>,
}

// KiCad can reconnect two fragments through another layer without
// reporting an open. Count the refilled pieces on each layer separately.
pub(super) fn split_or_lost(
    before: &[(String, pcbmaxxin_core::board::Pour)],
    after: &[(String, pcbmaxxin_core::board::Pour)],
) -> Option<(String, String)> {
    fn counts(fills: &[(String, pcbmaxxin_core::board::Pour)]) -> std::collections::BTreeMap<(&str, &str), usize> {
        let mut counts = std::collections::BTreeMap::new();
        for (_, fill) in fills {
            if let Some(id) = fill.zone_id.as_deref() {
                *counts.entry((id, fill.layer.as_str())).or_default() += 1;
            }
        }
        counts
    }
    let new = counts(after);
    counts(before).into_iter().find_map(|(key, count)| {
        new.get(&key).is_none_or(|&n| n > count).then(|| (key.0.to_owned(), key.1.to_owned()))
    })
}

fn staged(rules_path: &Path) -> Result<(Scratch, PathBuf), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "ocean-fill-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&path)?;
    let scratch = Scratch(path);
    let copy = scratch.0.join("candidate.kicad_pcb");
    for ext in ["kicad_pro", "kicad_dru"] {
        let source = rules_path.with_extension(ext);
        if source.try_exists()? {
            std::fs::copy(source, copy.with_extension(ext))?;
        }
    }
    Ok((scratch, copy))
}

/// Reopen an export, so that every track has an original record to remove.
/// Net IDs must survive, because routing rules refer to them.
pub(super) fn reload(board: &Board, rules_path: &Path) -> Result<Board, Box<dyn std::error::Error>> {
    let (_scratch, copy) = staged(rules_path)?;
    board.save(&copy)?;
    let fresh = Board::load(&copy)?;
    if fresh.net_name_by_id != board.net_name_by_id {
        return Err("net numbering changed on export; save the board in KiCad first".into());
    }
    Ok(fresh)
}

// A local edit must not trigger new repairs elsewhere on the board.
pub(super) fn verify_local(
    board: &Board,
    rules_path: &Path,
) -> Result<CheckedPlanes, Box<dyn std::error::Error>> {
    let (_scratch, copy) = staged(rules_path)?;
    let checked = save_and_refill(&copy, board)?;
    Ok(CheckedPlanes {
        checked,
        fills: Board::load(&copy)?.saved_fills(),
    })
}

// KiCad reports the outline vertex, not a point inside the surviving fill.
// Sample a small neighborhood and require the endpoint to land in real copper.
pub(super) fn reconnect_islands(
    board: &Board,
    state: &CheckedPlanes,
    before: Option<&Checked>,
    clearance: f64,
    limit: usize,
) -> Vec<TrackSegment> {
    let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
    if layers.is_empty() || layers.len() > 31 {
        return vec![];
    }
    let mut guard = Circuit::new(board, &layers, &[]);
    guard.lock(&board.segments, &board.vias);
    guard.set_clearance(clearance);
    let mut bridges = Vec::new();
    let targets: Vec<_> = state
        .checked
        .islands_above(before)
        .take(limit)
        .cloned()
        .collect();
    for island in &targets {
        let (x, y) = island.anchor;
        let Some(net) = board
            .nets
            .iter()
            .find(|n| n.id != 0 && n.name == island.net)
        else {
            continue;
        };
        let mut best = None;
        let mut distance = 1.5;
        let pours: Vec<_> = state
            .fills
            .iter()
            .filter(|(name, _)| name == &island.net)
            .map(|(_, p)| p.clone())
            .collect();
        let (anchored, _) = guard.anchored(board, net.id, &pours);
        for (fill, connected) in pours.iter().zip(anchored) {
            if connected || fill.layer != island.layer {
                continue;
            }
            let mut pixels = vec![false; 101 * 101];
            fill.rasterize((x - 1., y - 1.), 0.02, 101, &mut pixels);
            if !pixels.iter().any(|&v| v) {
                continue;
            }
            for s in &board.segments {
                if s.net_id != net.id || s.layer != island.layer {
                    continue;
                }
                let (dx, dy) = (s.x1 - s.x0, s.y1 - s.y0);
                let len = dx.hypot(dy);
                if len == 0. || super::pt_seg_dist((x, y), (s.x0, s.y0), (s.x1, s.y1)) > 1.5 {
                    continue;
                }
                // Limit sampling even for a long track crossing the search disk.
                let steps = (dx.abs().max(dy.abs()) / 0.04).ceil();
                let center = ((x - s.x0) * dx + (y - s.y0) * dy) / (len * len);
                let first = ((center - 1.5 / len) * steps).floor() as usize;
                let last = ((center + 1.5 / len) * steps).ceil().min(steps) as usize;
                for i in first..=last {
                    let t = i as f64 / steps;
                    let (u, v) = (s.x0 + t * dx, s.y0 + t * dy);
                    if (u - x).hypot(v - y) > 1.5 {
                        continue;
                    }
                    for (a, b) in [
                        (0., 1.),
                        (0., -1.),
                        (1., 0.),
                        (-1., 0.),
                        (1., 1.),
                        (-1., 1.),
                        (1., -1.),
                        (-1., -1.),
                    ] {
                        for j in 1..=35 {
                            let d = j as f64 * 0.04;
                            let (p, q) = (u + d * a, v + d * b);
                            let len = (p - u).hypot(q - v);
                            if len >= distance {
                                break;
                            }
                            if len <= s.width / 2. {
                                continue;
                            }
                            let col = ((p - x + 1.) / 0.02).round();
                            let row = ((q - y + 1.) / 0.02).round();
                            if !(0.0..=100.0).contains(&col)
                                || !(0.0..=100.0).contains(&row)
                                || !pixels[row as usize * 101 + col as usize]
                                || !fill.contains_disk(p, q, 0.02)
                            {
                                continue;
                            }
                            let wire = TrackSegment {
                                x0: u,
                                y0: v,
                                x1: p,
                                y1: q,
                                ..s.clone()
                            };
                            if clear_keepouts(board, &wire) && !guard.clashes(&wire, &[]) {
                                best = Some(wire);
                                distance = len;
                            }
                            break;
                        }
                    }
                }
            }
        }
        if let Some(wire) = best {
            guard.lock(std::slice::from_ref(&wire), &[]);
            bridges.push(wire);
        }
    }
    bridges
}

pub(super) fn repair_checked(
    board: &mut Board,
    rules_path: &Path,
    knobs: &Knobs,
) -> Result<CheckedPlanes, Box<dyn std::error::Error>> {
    let (_scratch, copy) = staged(rules_path)?;
    let mut before = save_and_refill(&copy, board)?;
    // Keep reports and filled polygons from the same accepted candidate.
    // A rejected trial may have overwritten the on-disk scratch document.
    let mut fills = Board::load(&copy)?.saved_fills();
    let mut planar_only = false;
    for _ in 0..6 {
        if before.report.unconnected_count == 0 {
            break;
        }
        let mut bridges = Vec::new();
        if !planar_only
            && board.pours.keys().any(|n| {
                board
                    .net_name_by_id
                    .get(n)
                    .is_some_and(|name| before.open_items.contains_key(name))
            })
        {
            let rules = Rules::for_repair(board, knobs, rules_path)?;
            bridges = stitch(board, &rules, &fills, &before.open_items);
        }
        if bridges.is_empty() {
            planar_only = true;
            bridges = planar_bridges(board, knobs, &fills, &before);
        }
        // Retry rejected batches without publishing any unverified copper.
        let mut pending = vec![bridges.as_slice()];
        let mut accepted = false;
        for _ in 0..12 {
            let Some(batch) = pending.pop() else {
                break;
            };
            if batch.is_empty() {
                break;
            }
            let mut candidate = board.clone();
            for bridge in batch {
                candidate.append_routes(bridge.tracks.clone(), bridge.vias.clone());
            }
            let after = save_and_refill(&copy, &candidate)?;
            if after.improves(&before)
                && after.report.unconnected_count < before.report.unconnected_count
            {
                eprintln!(
                    "[repair] opens {} -> {}, added {} vias",
                    before.report.unconnected_count,
                    after.report.unconnected_count,
                    candidate.vias.len() - board.vias.len()
                );
                *board = candidate;
                before = after;
                fills = Board::load(&copy)?.saved_fills();
                accepted = true;
                break;
            }
            if batch.len() > 1 {
                let (a, b) = batch.split_at(batch.len() / 2);
                pending.extend([b, a]);
            }
        }
        if !accepted {
            if planar_only {
                break;
            }
            planar_only = true;
        }
    }
    let mut state = restore_spokes(board, knobs, &copy, before, fills)?;
    if state.checked.thermals.iter().any(|t| t.isolated) {
        let rules = Rules::for_repair(board, knobs, rules_path)?;
        stitch_isolated_thermal(board, &rules, &copy, &mut state)?;
    }
    Ok(state)
}

impl crate::drc::Thermal {
    // Overlapping zones on the same net can have different pad connections.
    // Only the zone KiCad reported can supply the missing thermal spoke.
    fn matches_fill(&self, fill: &pcbmaxxin_core::board::Pour) -> bool {
        fill.layer == self.layer && (self.zone_id.is_none() || fill.zone_id == self.zone_id)
    }
}

/// Adding a spoke on an isolated island doesn't connect the island.
/// Try a short trace on the opposite face of a plated pad and return
/// through a via in the actual fill. KiCad decides whether it helped.
fn stitch_isolated_thermal(
    board: &mut Board,
    rules: &Rules,
    copy: &Path,
    state: &mut CheckedPlanes,
) -> Result<(), Box<dyn std::error::Error>> {
    let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
    if !(2..=31).contains(&layers.len()) {
        return Ok(());
    }
    let mut circuit = Circuit::new(board, &layers, &[]);
    circuit.lock(&board.segments, &board.vias);
    circuit.set_clearance(rules.clearance);
    let mut attempts = 0;
    for t in state.checked.thermals.iter().filter(|t| t.isolated) {
        let other = match t.layer.as_str() {
            "F.Cu" => "B.Cu",
            "B.Cu" => "F.Cu",
            _ => continue,
        };
        let (x, y) = t.center;
        let Some(pad) = board.footprints.iter().find_map(|fp| {
            fp.pads.iter().find(|p| {
                let (u, v) = fp.pad_world_pos(p);
                p.thru_hole
                    && (u - x).hypot(v - y) < 1e-5
                    && board
                        .net_name_by_id
                        .get(&p.net_id)
                        .is_some_and(|n| t.item.contains(&format!("[{n}]")))
            })
        }) else {
            continue;
        };
        let name = &board.net_name_by_id[&pad.net_id];
        let profile = rules.net_profile(pad.net_id);
        let radius = profile.diameter / 2.;
        let reach = pad.size_x.max(pad.size_y) / 2. + radius + profile.gap;
        let d = std::f64::consts::FRAC_1_SQRT_2;
        for (dx, dy) in [
            (0., -1.),
            (1., 0.),
            (0., 1.),
            (-1., 0.),
            (d, d),
            (-d, d),
            (d, -d),
            (-d, -d),
        ] {
            for k in 0..=8 {
                let dist = reach + k as f64 * 0.2;
                let (u, v) = (x + dx * dist, y + dy * dist);
                let track = TrackSegment {
                    x0: x,
                    y0: y,
                    x1: u,
                    y1: v,
                    width: profile.width,
                    layer: other.to_owned(),
                    net_id: pad.net_id,
                };
                if !clear_keepouts(board, &track) || circuit.clashes(&track, &[]) {
                    break;
                }
                let via = super::Via {
                    x: u,
                    y: v,
                    net_id: pad.net_id,
                    size: profile.diameter,
                    drill: profile.drill,
                };
                if circuit.blocks_stitch(&via)
                    || !state.fills.iter().any(|(n, p)| {
                        n == name && t.matches_fill(p) && p.contains_disk(u, v, radius)
                    })
                {
                    continue;
                }
                let mut trial = board.clone();
                trial.append_routes(vec![track], vec![via]);
                let checked = save_and_refill(copy, &trial)?;
                if checked.improves(&state.checked)
                    && !checked
                        .thermals
                        .iter()
                        .any(|remaining| remaining.center == t.center && remaining.layer == t.layer)
                {
                    *state = CheckedPlanes {
                        checked,
                        fills: Board::load(copy)?.saved_fills(),
                    };
                    *board = trial;
                    return Ok(());
                }
                attempts += 1;
                if attempts >= 4 {
                    return Ok(());
                }
                break;
            }
        }
    }
    Ok(())
}

fn planar_bridges(
    board: &Board,
    knobs: &Knobs,
    fills: &[(String, pcbmaxxin_core::board::Pour)],
    before: &crate::drc::Checked,
) -> Vec<Bridge> {
    let stack: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
    if stack.is_empty() || stack.len() > 31 {
        return vec![];
    }
    let circuit = Circuit::new(board, &stack, &[]);
    let pairs = circuit.plane_pairs(board, fills, &before.open_items);
    if pairs.is_empty() {
        return vec![];
    }
    let layers = stack;
    let all = (1 << layers.len()) - 1;
    let mut obstacles = Vec::new();
    for fp in &board.footprints {
        for pad in &fp.pads {
            let (x, y) = fp.pad_world_pos(pad);
            let (w, h) = pad.world_size();
            obstacles.push(PadShape {
                x: x as f32,
                y: y as f32,
                hw: (w / 2.) as f32,
                hh: (h / 2.) as f32,
                radius: pad.corner_radius as f32,
                net_id: pad.net_id,
                layer_mask: if pad.thru_hole {
                    all
                } else if pad.copper_side.unwrap_or(fp.side) == Side::Front {
                    1
                } else {
                    1 << (layers.len() - 1)
                },
            });
        }
    }
    let mut tracks: Vec<_> = board
        .segments
        .iter()
        .filter(|s| layers.contains(&s.layer))
        .filter_map(|s| {
            OctiChain::from_polyline(
                s.net_id,
                s.layer.clone(),
                s.width,
                &[(s.x0, s.y0), (s.x1, s.y1)],
            )
        })
        .collect();
    let mut bridges = Vec::new();
    let mut guard = Circuit::new(board, &layers, &[]);
    guard.lock(&board.segments, &board.vias);
    guard.set_clearance(knobs.route.clearance_mm);
    for options in pairs.into_iter().take(32) {
        for task in options {
            let idx = task.src_layers.trailing_zeros() as usize;
            let layer = &layers[idx];
            // Do not carve a signal channel through another net's plane.
            if layer.starts_with("In")
                && board
                    .pours
                    .iter()
                    .any(|(&n, zones)| n != task.net_id && zones.iter().any(|z| z.layer == *layer))
            {
                continue;
            }
            let local: Vec<_> = obstacles
                .iter()
                .filter(|o| o.layer_mask & task.src_layers != 0)
                .copied()
                .collect();
            let around = Obstacles { pads: &local, tracks: &tracks, vias: &board.vias };
            let ends = [task.src_xy, task.dst_xy];
            let Some(path) = bridge::route(board, &knobs.route, task.net_id, layer, ends, &around)
            else {
                continue;
            };
            let segments = path.to_track_segments();
            if segments.is_empty() || segments.iter().any(|s| guard.clashes(s, &[])) {
                continue;
            }
            guard.lock(&segments, &[]);
            tracks.push(path);
            bridges.push(Bridge {
                tracks: segments,
                vias: Vec::new(),
            });
            break;
        }
    }
    bridges
}

/// Where a refill left only one thermal spoke, try an additional radial
/// connection to *filled* copper. A track ending in an empty zone outline
/// is not a spoke. Reject any proposal that leaves a new DRC finding.
fn restore_spokes(
    board: &mut Board,
    knobs: &Knobs,
    copy: &Path,
    mut before: crate::drc::Checked,
    mut fills: Vec<(String, pcbmaxxin_core::board::Pour)>,
) -> Result<CheckedPlanes, Box<dyn std::error::Error>> {
    // The nearest fill may belong to a narrow projection that disappears
    // when the new arm is refilled. Retry farther into the pour, then try
    // the other clear directions. Each pass starts from the last commit.
    let mut retained: Vec<TrackSegment> = Vec::new();
    for (skip, first) in [(0, 0), (0, 6), (1, 0), (2, 0)] {
        if before.thermals.is_empty() {
            break;
        }
        let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        if layers.len() > 31 {
            break;
        }
        let mut circuit = Circuit::new(board, &layers, &[]);
        circuit.lock(&board.segments, &board.vias);
        circuit.set_clearance(knobs.route.clearance_mm);
        let mut proposals = Vec::new();
        circuit.lock(&retained, &[]);
        let d = std::f64::consts::FRAC_1_SQRT_2;
        let dirs = [
            (-d, d),
            (d, -d),
            (d, d),
            (-d, -d),
            (1., 0.),
            (0., 1.),
            (-1., 0.),
            (0., -1.),
        ];
        for thermal in &before.thermals {
            if retained
                .iter()
                .any(|s| (s.x0, s.y0) == thermal.center && s.layer == thermal.layer)
            {
                continue;
            }
            let (x, y) = thermal.center;
            let Some(pad) = board.footprints.iter().find_map(|fp| {
                fp.pads.iter().find(|p| {
                    let (u, v) = fp.pad_world_pos(p);
                    (x - u).hypot(y - v) < 0.00001
                        && board
                            .net_name_by_id
                            .get(&p.net_id)
                            .is_some_and(|n| thermal.item.contains(&format!("[{n}]")))
                })
            }) else {
                continue;
            };
            let name = &board.net_name_by_id[&pad.net_id];
            let islands: Vec<_> = fills
                .iter()
                .filter(|(n, p)| n == name && thermal.matches_fill(p))
                .collect();
            if islands.is_empty() {
                continue;
            }
            let width = knobs
                .route
                .trace_width_mm
                .max(0.20)
                .min(pad.size_x.min(pad.size_y));
            let mut candidates = Vec::new();
            for (dx, dy) in dirs {
                let r = 0.5 * pad.size_x.max(pad.size_y);
                for i in first..=10 {
                    let len = r + 0.6 + 0.1 * i as f64;
                    let (u, v) = (x + dx * len, y + dy * len);
                    let arm = TrackSegment {
                        x0: x,
                        y0: y,
                        x1: u,
                        y1: v,
                        width,
                        net_id: pad.net_id,
                        layer: thermal.layer.clone(),
                    };
                    if !clear_keepouts(board, &arm) || circuit.clashes(&arm, &[]) {
                        break;
                    }
                    if islands.iter().any(|(_, p)| p.contains_disk(u, v, 0.)) {
                        candidates.push(arm);
                        break;
                    }
                }
            }
            if let Some(arm) = candidates.into_iter().nth(skip) {
                circuit.lock(std::slice::from_ref(&arm), &[]);
                proposals.push(arm);
            }
        }
        if proposals.is_empty() && retained.is_empty() {
            continue;
        }
        retained.append(&mut proposals);
        let mut pending = vec![std::mem::take(&mut retained)];
        // Each attempt is a full KiCad refill. Bound the work to one
        // batch plus a filtered retry and at most one split per direction.
        for _ in 0..4 {
            let Some(mut batch) = pending.pop() else {
                break;
            };
            batch.retain(|s| {
                before
                    .thermals
                    .iter()
                    .any(|t| t.center == (s.x0, s.y0) && t.layer == s.layer)
            });
            if batch.is_empty() {
                continue;
            }
            let mut trial = board.clone();
            trial.append_routes(batch.clone(), vec![]);
            let after = save_and_refill(copy, &trial)?;
            // Remove ineffective arms even when the batch as a whole was
            // rejected. Recheck the smaller batch before publishing it.
            let attempted = batch.len();
            batch.retain(|s| {
                !after
                    .thermals
                    .iter()
                    .any(|t| t.center == (s.x0, s.y0) && t.layer == s.layer)
            });
            if batch.is_empty() {
                continue;
            }
            if batch.len() != attempted {
                // A filtered batch needs another refill. On the first two
                // passes, combine it with the next set of proposals instead.
                // Neither the board nor the accepted fills change until
                // KiCad verifies the combined batch against the same baseline.
                if skip == 0 && pending.is_empty() && after.improves(&before) {
                    retained = batch;
                    break;
                }
                pending.push(batch);
            } else if after.improves(&before) {
                *board = trial;
                before = after;
                fills = Board::load(copy)?.saved_fills();
            } else if batch.len() > 1 {
                let right = batch.split_off(batch.len() / 2);
                pending.extend([right, batch]);
            }
        }
    }
    Ok(CheckedPlanes {
        checked: before,
        fills,
    })
}
