//! Connect pieces of a split inner pour using existing through vias and outer
//! tracks. Only KiCad may certify a proposed bridge after the next refill.
use super::{Board, Circuit, Knobs, OctiChain, StaticObs, TrackSegment, local_micro_astar};
use crate::drc::refill_copy;
use pcbmaxxin_core::Side;
use std::collections::BTreeMap;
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
        let mut groups = BTreeMap::<(u32, String), Vec<Vec<usize>>>::new();
        for (name, fill) in fills {
            // An island may already be linked through another layer. Do
            // not spend the bridge budget on nets with no reported opens.
            let tag = format!("[{name}]");
            if !fill.layer.starts_with("In") || !before.open_items.iter().any(|d| d.contains(&tag))
            {
                continue;
            }
            let Some(net) = board.nets.iter().find(|n| n.name == name && n.id != 0) else {
                continue;
            };
            let hits: Vec<_> = board
                .vias
                .iter()
                .enumerate()
                .filter(|(_, v)| v.net_id == net.id && fill.contains_disk(v.x, v.y, 0.))
                .map(|(i, _)| i)
                .collect();
            if !hits.is_empty() {
                groups.entry((net.id, fill.layer)).or_default().push(hits);
            }
        }
        let mut pairs = Vec::new();
        for islands in groups.values() {
            for (i, a) in islands.iter().enumerate() {
                for b in &islands[..i] {
                    let mut edges = Vec::new();
                    for &u in a {
                        for &v in b {
                            let (s, t) = (&board.vias[u], &board.vias[v]);
                            edges.push(((s.x - t.x).hypot(s.y - t.y), u, v));
                        }
                    }
                    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
                    pairs.extend(edges.into_iter().take(3));
                }
            }
        }
        if pairs.is_empty() {
            break;
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let layers = ["F.Cu".to_owned(), "B.Cu".to_owned()];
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
                        3
                    } else if fp.side == Side::Front {
                        1
                    } else {
                        2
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
        let mut accepted = None;
        for (_, u, v) in pairs.into_iter().take(12) {
            let (s, t) = (&board.vias[u], &board.vias[v]);
            let Some((path, _)) = local_micro_astar(
                s.net_id,
                (s.x, s.y),
                3,
                (t.x, t.y),
                3,
                &tracks,
                None,
                &board.vias,
                &obstacles,
                board,
                knobs,
                &layers,
                3,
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
            if segments.is_empty() {
                continue;
            }
            let mut candidate = board.clone();
            candidate.append_routes(segments, vec![]);
            candidate.save(&copy)?;
            let after = refill_copy(&copy)?;
            if after.improves(&before) {
                accepted = Some(candidate);
                break;
            }
        }
        let Some(next) = accepted else {
            break;
        };
        added += next.segments.len() - board.segments.len();
        *board = next;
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
    for pass in 0..3 {
        if before.thermals.is_empty() {
            break;
        }
        let fills = Board::load(copy)?.saved_fills();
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
                for i in 0..=10 {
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
                    if islands
                        .iter()
                        .any(|(_, p)| p.contains_disk(u, v, 0.5 * width))
                    {
                        candidates.push(arm);
                        break;
                    }
                }
            }
            if let Some(arm) = candidates.into_iter().nth(pass) {
                circuit.lock(std::slice::from_ref(&arm), &[]);
                proposals.push(arm);
            }
        }
        if proposals.is_empty() {
            break;
        }
        let mut trial = board.clone();
        trial.append_routes(proposals.clone(), vec![]);
        trial.save(copy)?;
        let after = refill_copy(copy)?;
        if after.improves(&before) {
            // Do not add a redundant spoke when a different pad in the
            // same batch was responsible for the improvement.
            proposals.retain(|s| {
                !after
                    .thermals
                    .iter()
                    .any(|t| t.center == (s.x0, s.y0) && t.layer == s.layer)
            });
            let mut accepted = board.clone();
            accepted.append_routes(proposals, vec![]);
            accepted.save(copy)?;
            let verified = refill_copy(copy)?;
            if verified.improves(&before) {
                added += accepted.segments.len() - board.segments.len();
                *board = accepted;
                before = verified;
                continue;
            }
        }
        board.save(copy)?;
        before = refill_copy(copy)?;
    }
    Ok(added)
}
