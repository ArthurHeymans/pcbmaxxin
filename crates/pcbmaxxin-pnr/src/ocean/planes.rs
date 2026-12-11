//! Connect pieces of a split inner pour using existing through vias and planar
//! tracks. Only KiCad may certify a proposed bridge after the next refill.
use super::{Board, Circuit, Knobs, OctiChain, StaticObs, TrackSegment, local_micro_astar};
use crate::drc::refill_copy;
use pcbmaxxin_core::Side;
use std::path::{Path, PathBuf};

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
    let mut added = 0;
    for _ in 0..3 {
        board.save(&copy)?;
        let before = refill_copy(&copy)?;
        if before.report.unconnected_count == 0 {
            break;
        }
        let fills = Board::load(&copy)?.saved_fills();
        let stack: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        // local_micro_astar supports at most eight routing layers.
        if stack.is_empty() || stack.len() > 8 {
            break;
        }
        let circuit = Circuit::new(board, &stack, &[], &Default::default(), &[], &[]);
        let pairs = circuit.plane_pairs(board, &fills, &before.open_items);
        if pairs.is_empty() {
            break;
        }
        let layers = stack;
        let all = (1 << layers.len()) - 1;
        let mut obstacles = Vec::new();
        for fp in &board.footprints {
            for pad in &fp.pads {
                let (x, y) = fp.pad_world_pos(pad);
                let (w, h) = pad.world_size();
                obstacles.push(StaticObs {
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
        let tracks: Vec<_> = board
            .segments
            .iter()
            .filter(|s| layers.contains(&s.layer))
            .filter_map(|s| {
                OctiChain::from_polyline(
                    s.net_id,
                    s.layer.clone(),
                    s.width,
                    &[(s.x0, s.y0), (s.x1, s.y1)],
                    0.,
                )
            })
            .collect();
        let w = knobs.route.trace_width_mm;
        let c = knobs.route.clearance_mm + 0.002;
        let mut candidate = board.clone();
        let mut guard = Circuit::new(board, &layers, &[], &Default::default(), &[], &[]);
        guard.lock(&board.segments, &board.vias);
        guard.set_clearance(knobs.route.clearance_mm);
        for options in pairs.into_iter().take(32) {
            for task in options {
                let Some((path, _)) = local_micro_astar(
                    task.net_id,
                    task.src_xy,
                    task.src_layers,
                    task.dst_xy,
                    task.dst_layers,
                    &tracks,
                    None,
                    &board.vias,
                    &obstacles,
                    board,
                    knobs,
                    &layers,
                    all,
                    &[],
                    w / 2. + c,
                    w + c,
                    false,
                    3.,
                    0.0625,
                ) else {
                    continue;
                };
                let segments: Vec<TrackSegment> =
                    path.iter().flat_map(OctiChain::to_track_segments).collect();
                if segments.is_empty() || segments.iter().any(|s| guard.clashes(s, &[])) {
                    continue;
                }
                guard.lock(&segments, &[]);
                candidate.append_routes(segments, vec![]);
                break;
            }
        }
        if candidate.segments.len() == board.segments.len() {
            break;
        }
        candidate.save(&copy)?;
        let after = refill_copy(&copy)?;
        if !after.improves(&before)
            || after.report.unconnected_count >= before.report.unconnected_count
        {
            break;
        }
        eprintln!(
            "[repair] opens {} -> {}",
            before.report.unconnected_count, after.report.unconnected_count
        );
        added += candidate.segments.len() - board.segments.len();
        *board = candidate;
    }
    added += restore_spokes(board, knobs, &copy)?;
    Ok(added)
}

/// Where a refill left only one thermal spoke, try an additional radial
/// connection to *filled* copper. A track ending in an empty zone outline
/// is not a spoke. Reject any proposal that leaves a new DRC finding.
fn restore_spokes(
    board: &mut Board,
    knobs: &Knobs,
    copy: &Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    board.save(copy)?;
    let mut before = refill_copy(copy)?;
    let mut added = 0;
    let mut fills = Board::load(copy)?.saved_fills();
    // The nearest fill may belong to a narrow projection that disappears
    // when the new arm is refilled. Retry farther into the pour, then try
    // the other clear directions. Each pass starts from the last commit.
    for (skip, first) in [(0, 0), (0, 6), (1, 0), (2, 0)] {
        if before.thermals.is_empty() {
            break;
        }
        let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        if layers.len() > 31 {
            break;
        }
        let mut circuit = Circuit::new(board, &layers, &[], &Default::default(), &[], &[]);
        circuit.lock(&board.segments, &board.vias);
        circuit.set_clearance(knobs.route.clearance_mm);
        let mut proposals = Vec::new();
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
                .filter(|(n, p)| n == name && p.layer == thermal.layer)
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
                    if circuit.clashes(&arm, &[]) {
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
        if proposals.is_empty() {
            continue;
        }
        let mut trial = board.clone();
        trial.append_routes(proposals.clone(), vec![]);
        trial.save(copy)?;
        let after = refill_copy(copy)?;
        if after.improves(&before) {
            let attempted = proposals.len();
            // Do not add a redundant spoke when a different pad in the
            // same batch was responsible for the improvement.
            proposals.retain(|s| {
                !after
                    .thermals
                    .iter()
                    .any(|t| t.center == (s.x0, s.y0) && t.layer == s.layer)
            });
            if proposals.is_empty() {
                continue;
            }
            let (accepted, verified) = if attempted == proposals.len() {
                (trial, after)
            } else {
                let mut filtered = board.clone();
                filtered.append_routes(proposals, vec![]);
                filtered.save(copy)?;
                (filtered, refill_copy(copy)?)
            };
            if verified.improves(&before) {
                added += accepted.segments.len() - board.segments.len();
                *board = accepted;
                before = verified;
                fills = Board::load(copy)?.saved_fills();
            }
        }
    }
    Ok(added)
}
