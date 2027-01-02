use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::Command;

use kiutils_sexpr::{Node, parse_one};
use pcbmaxxin_core::sexpr::{atom_str, find_child, list_head};
use pcbmaxxin_core::{Board, Knobs, PadCopper, Side, TrackSegment, Via};

use crate::PnrError;

/// Export a KiCad `Board` to Specctra `.dsn` format for Freerouting / `viahop`.
/// Uses `um` (micrometers) integer resolution and Y-up Specctra coordinates (negating KiCad Y).
/// Any `protected_segs` / `protected_vias` (e.g. frozen Stage-1 power stitching) are emitted
/// inside `(wiring ... (type protect))` so the router routes cleanly around them.
pub fn export_specctra_dsn(
    board: &Board,
    knobs: &Knobs,
    protected_segs: &[TrackSegment],
    protected_vias: &[Via],
    path: &Path,
) -> Result<(), PnrError> {
    let mut out = String::with_capacity(64 * 1024);
    let to_um = |mm: f64| -> i64 { (mm * 1000.0).round() as i64 };
    let y_um = |mm: f64| -> i64 { -(mm * 1000.0).round() as i64 };

    out.push_str("(pcb \"pcbmaxxin.dsn\"\n");
    out.push_str("  (parser\n    (string_quote \")\n    (space_in_quoted_tokens on)\n    (host_cad \"pcbmaxxin\")\n    (host_version \"0.1\")\n  )\n");
    out.push_str("  (resolution um 1)\n  (unit um)\n");

    // Structure: layers, boundary, via, default rule.
    out.push_str("  (structure\n");
    let signal_layers: Vec<&str> = board
        .copper_layers
        .iter()
        .filter(|l| l.kind != "power")
        .map(|l| l.name.as_str())
        .collect();
    let layers = if signal_layers.is_empty() {
        vec!["F.Cu", "B.Cu"]
    } else {
        signal_layers
    };
    for (idx, lname) in layers.iter().enumerate() {
        let dir = if idx % 2 == 0 {
            "horizontal"
        } else {
            "vertical"
        };
        out.push_str(&format!(
            "    (layer \"{lname}\"\n      (type signal)\n      (property (index {idx}))\n      (direction {dir})\n    )\n"
        ));
    }

    let bx0 = to_um(board.outline.x0);
    let bx1 = to_um(board.outline.x1);
    let by0 = y_um(board.outline.y0);
    let by1 = y_um(board.outline.y1);
    out.push_str(&format!(
        "    (boundary\n      (path pcb 0 {bx0} {by0} {bx1} {by0} {bx1} {by1} {bx0} {by1} {bx0} {by0})\n    )\n"
    ));

    // Keepout zones.
    for ko in &board.keepouts {
        if !ko.no_tracks {
            continue;
        }
        let kx0 = to_um(ko.rect.x0);
        let kx1 = to_um(ko.rect.x1);
        let ky0 = y_um(ko.rect.y0);
        let ky1 = y_um(ko.rect.y1);
        for lname in &layers {
            if ko.layers.is_empty() || ko.layers.iter().any(|l| l == lname || l == "*.Cu") {
                out.push_str(&format!(
                    "    (keepout \"\" (polygon \"{lname}\" 0 {kx0} {ky0} {kx1} {ky0} {kx1} {ky1} {kx0} {ky1}))\n"
                ));
            }
        }
    }

    // A project minimum such as 8 mil (203.2 um) must not round down.
    let rule_um = |mm: f64| (mm * 1000.).ceil() as i64;
    let via_d = rule_um(knobs.route.via_diameter_mm);
    let tw = rule_um(knobs.route.trace_width_mm);
    let clr = rule_um(knobs.route.clearance_mm);
    out.push_str(&format!("    (via \"Via_{via_d}\")\n"));
    out.push_str(&format!(
        "    (rule\n      (width {tw})\n      (clearance {clr})\n    )\n  )\n"
    ));

    // Pin positions and layer names are already in world space. Placing
    // these images on the back would mirror their X coordinates again.
    // Use simple local IDs: the separator in FP0-P0 must be unquoted.
    out.push_str("  (placement\n");
    for fp in &board.footprints {
        let id = fp.index;
        out.push_str(&format!(
            "    (component \"IMG_{id}\"\n      (place FP{id} 0 0 front 0)\n    )\n"
        ));
    }
    out.push_str("  )\n");

    // Library: padstacks + images.
    out.push_str("  (library\n");
    let mut padstacks: BTreeMap<String, String> = BTreeMap::new();
    for fp in &board.footprints {
        let img = format!("IMG_{}", fp.index);
        out.push_str(&format!("    (image \"{img}\"\n"));
        for (p_idx, pad) in fp.pads.iter().enumerate() {
            let (wx, wy) = fp.pad_world_pos(pad);
            let (w, h) = pad.world_size();
            let hw = to_um(0.5 * w).max(50);
            let hh = to_um(0.5 * h).max(50);
            let (ps_name, smd_layer) = match pad.copper {
                PadCopper::Through => (format!("TH_{hw}_{hh}"), None),
                PadCopper::Smd(side) => {
                    let lname = match side {
                        Side::Front => layers[0],
                        Side::Back => layers[layers.len() - 1],
                    };
                    (format!("SMD_{lname}_{hw}_{hh}"), Some(lname))
                }
            };
            padstacks.entry(ps_name.clone()).or_insert_with(|| {
                let mut s = format!("    (padstack \"{ps_name}\"\n");
                if let Some(fp_layer) = smd_layer {
                    s.push_str(&format!(
                        "      (shape (rect \"{fp_layer}\" {} {} {} {}))\n",
                        -hw, -hh, hw, hh
                    ));
                } else {
                    for lname in &layers {
                        s.push_str(&format!(
                            "      (shape (rect \"{lname}\" {} {} {} {}))\n",
                            -hw, -hh, hw, hh
                        ));
                    }
                }
                s.push_str("      (attach off)\n    )\n");
                s
            });
            out.push_str(&format!(
                "      (pin \"{ps_name}\" P{p_idx} {} {})\n",
                to_um(wx),
                y_um(wy)
            ));
        }
        out.push_str("    )\n");
    }

    // Via padstack.
    out.push_str(&format!("    (padstack \"Via_{via_d}\"\n"));
    for lname in &layers {
        out.push_str(&format!("      (shape (circle \"{lname}\" {via_d}))\n"));
    }
    out.push_str("      (attach off)\n    )\n");
    for ps in padstacks.values() {
        out.push_str(ps);
    }
    out.push_str("  )\n");

    // Network: signal nets (skip internal-plane poured nets).
    let mut plane_nets: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for (&net_id, zl) in &board.zone_layers_by_net {
        if zl.iter().any(|l| l.starts_with("In")) || zl.len() >= 2 {
            plane_nets.insert(net_id);
        }
    }
    let mut net_pins: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for fp in &board.footprints {
        for (p_idx, pad) in fp.pads.iter().enumerate() {
            if pad.net_id == 0 || plane_nets.contains(&pad.net_id) {
                continue;
            }
            net_pins
                .entry(pad.net_id)
                .or_default()
                .push(format!("FP{}-P{p_idx}", fp.index));
        }
    }

    out.push_str("  (network\n");
    let mut class_nets = Vec::new();
    for (net_id, pins) in &net_pins {
        if pins.len() < 2 {
            continue;
        }
        let nname = board
            .net_name_by_id
            .get(net_id)
            .cloned()
            .unwrap_or_else(|| format!("NET_{net_id}"));
        let qn = format!("\"{}\"", escape_dsn(&nname));
        out.push_str(&format!(
            "    (net {qn}\n      (pins {})\n    )\n",
            pins.join(" ")
        ));
        class_nets.push(qn);
    }
    out.push_str(&format!(
        "    (class kicad_default {}\n      (circuit (use_via \"Via_{via_d}\"))\n      (rule (width {tw}) (clearance {clr}))\n    )\n  )\n",
        class_nets.join(" ")
    ));

    // Protected pre-routed wiring (e.g. frozen Stage-1 power/GND stitching stubs & vias).
    out.push_str("  (wiring\n");
    for seg in protected_segs {
        let nname = board
            .net_name_by_id
            .get(&seg.net_id)
            .cloned()
            .unwrap_or_else(|| format!("NET_{}", seg.net_id));
        out.push_str(&format!(
            "    (wire (path \"{}\" {} {} {} {} {}) (net \"{}\") (type protect))\n",
            seg.layer,
            to_um(seg.width),
            to_um(seg.x0),
            y_um(seg.y0),
            to_um(seg.x1),
            y_um(seg.y1),
            escape_dsn(&nname),
        ));
    }
    for via in protected_vias {
        let nname = board
            .net_name_by_id
            .get(&via.net_id)
            .cloned()
            .unwrap_or_else(|| format!("NET_{}", via.net_id));
        out.push_str(&format!(
            "    (via \"Via_{via_d}\" {} {} (net \"{}\") (type protect))\n",
            to_um(via.x),
            y_um(via.y),
            escape_dsn(&nname),
        ));
    }
    out.push_str("  )\n)\n");

    std::fs::write(path, out).map_err(|e| PnrError::Drc(format!("failed writing DSN: {e}")))?;
    Ok(())
}

/// Import routed segments & vias from a Specctra `.ses` session file into `board`.
pub fn import_specctra_ses(
    board: &mut Board,
    knobs: &Knobs,
    ses_path: &Path,
) -> Result<(usize, usize), PnrError> {
    let text = std::fs::read_to_string(ses_path)
        .map_err(|e| PnrError::Drc(format!("failed reading SES: {e}")))?;
    let cst = parse_one(&text).map_err(|e| PnrError::Drc(format!("SES parse error: {e}")))?;
    let Some(root) = cst.nodes.first() else {
        return Err(PnrError::Drc("empty SES file".into()));
    };

    let net_id_by_name: HashMap<&str, u32> =
        board.nets.iter().map(|n| (n.name.as_str(), n.id)).collect();
    // `escape_dsn` strips quotes on export, so also map unique quote-stripped
    // names back to their KiCad net ID.
    let mut escaped_net_id: HashMap<String, Option<u32>> = HashMap::new();
    for n in &board.nets {
        let esc = escape_dsn(&n.name);
        if esc != n.name {
            escaped_net_id
                .entry(esc)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(n.id));
        }
    }

    // Find `(routes (resolution um <mul>) (network_out (net ...)))`.
    let mut res_scale = 1.0 / 1000.0; // default um -> mm
    let mut segments = Vec::new();
    let mut vias = Vec::new();

    if let Some(routes) = find_child(root, "routes") {
        if let Some(res_node) = find_child(routes, "resolution")
            && let Node::List { items, .. } = res_node
        {
            let unit = items
                .get(1)
                .and_then(atom_str)
                .ok_or_else(|| PnrError::Drc("SES resolution missing unit".into()))?;
            let mul = items
                .get(2)
                .and_then(atom_str)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|&v| v.is_finite() && v > 0.0)
                .ok_or_else(|| {
                    PnrError::Drc("SES resolution missing positive multiplier".into())
                })?;
            res_scale = match unit {
                "um" => 1.0 / (1000.0 * mul),
                "mm" => 1.0 / mul,
                "mil" => 0.0254 / mul,
                other => {
                    return Err(PnrError::Drc(format!(
                        "unsupported SES resolution unit: {other}"
                    )));
                }
            };
        }
        if let Some(net_out) = find_child(routes, "network_out")
            && let Node::List {
                items: net_nodes, ..
            } = net_out
        {
            for net_node in net_nodes {
                if list_head(net_node) != Some("net") {
                    continue;
                }
                let Node::List { items: n_items, .. } = net_node else {
                    continue;
                };
                let Some(nname) = n_items.get(1).and_then(atom_str) else {
                    continue;
                };
                let net_id = net_id_by_name
                    .get(nname)
                    .copied()
                    .or_else(|| escaped_net_id.get(nname).copied().flatten())
                    .ok_or_else(|| PnrError::Drc(format!("SES references unknown net: {nname}")))?;
                if net_id == 0 {
                    continue;
                }
                for child in n_items.iter().skip(2) {
                    match list_head(child) {
                        Some("wire") => {
                            if let Some(path_node) = find_child(child, "path")
                                && let Node::List { items: p_items, .. } = path_node
                                && let Some(layer) = p_items.get(1).and_then(atom_str)
                                && let Some(w_raw) = p_items
                                    .get(2)
                                    .and_then(atom_str)
                                    .and_then(|s| s.parse::<f64>().ok())
                            {
                                let width = w_raw * res_scale;
                                if !width.is_finite() || width <= 0.0 {
                                    return Err(PnrError::Drc(format!(
                                        "SES wire on net {nname} has invalid width: {w_raw}"
                                    )));
                                }
                                let coords: Vec<f64> = p_items
                                    .iter()
                                    .skip(3)
                                    .map(|node| {
                                        atom_str(node)
                                            .and_then(|s| s.parse::<f64>().ok())
                                            .filter(|v| v.is_finite())
                                            .ok_or_else(|| {
                                                PnrError::Drc(format!(
                                                    "SES wire on net {nname} has invalid coordinate"
                                                ))
                                            })
                                    })
                                    .collect::<Result<_, _>>()?;
                                let (pairs, rem) = coords.as_chunks::<2>();
                                if !rem.is_empty() {
                                    return Err(PnrError::Drc(format!(
                                        "SES wire on net {nname} has odd coordinate count"
                                    )));
                                }
                                for pair in pairs.windows(2) {
                                    let x0 = pair[0][0] * res_scale;
                                    let y0 = -pair[0][1] * res_scale;
                                    let x1 = pair[1][0] * res_scale;
                                    let y1 = -pair[1][1] * res_scale;
                                    if (x1 - x0).hypot(y1 - y0) > 1e-4 {
                                        segments.push(TrackSegment {
                                            x0,
                                            y0,
                                            x1,
                                            y1,
                                            width,
                                            layer: layer.to_owned(),
                                            net_id,
                                        });
                                    }
                                }
                            }
                        }
                        Some("via") => {
                            if let Node::List { items: v_items, .. } = child
                                && let (Some(x), Some(y)) = (
                                    v_items
                                        .get(2)
                                        .and_then(atom_str)
                                        .and_then(|s| s.parse::<f64>().ok()),
                                    v_items
                                        .get(3)
                                        .and_then(atom_str)
                                        .and_then(|s| s.parse::<f64>().ok()),
                                )
                            {
                                vias.push(Via {
                                    x: x * res_scale,
                                    y: -y * res_scale,
                                    size: knobs.route.via_diameter_mm,
                                    drill: knobs.route.via_drill_mm,
                                    net_id,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let n_segs = segments.len();
    let n_vias = vias.len();
    board.append_routes(segments, vias);
    Ok((n_segs, n_vias))
}

/// Run `viahop` pure-Rust Specctra DSN/SES octilinear router in-process.
pub fn run_viahop_inprocess(
    dsn_path: &Path,
    ses_path: &Path,
    max_passes: usize,
) -> Result<(), PnrError> {
    let dsn_text = std::fs::read_to_string(dsn_path)
        .map_err(|e| PnrError::Drc(format!("failed reading DSN for viahop: {e}")))?;
    let design = viahop::DsnDesign::parse(&dsn_text)
        .map_err(|e| PnrError::Drc(format!("viahop DSN parse error: {e}")))?;
    let empty_ignored = std::collections::HashSet::new();
    let board = viahop::Board::from_dsn_with_options(
        &design,
        &empty_ignored,
        Some(false),
        viahop::BoardOptions::default(),
    )
    .map_err(|e| PnrError::Drc(format!("viahop board build error: {e}")))?;
    let config = viahop::RouterConfig {
        max_passes,
        optimize: true,
        edge_clearance_um: Some(500.0),
        hole_to_hole_um: Some(250.0),
        ..viahop::RouterConfig::default()
    };
    let res = viahop::route_board(&board, &config);
    let ses_text = viahop::ses::write_ses(&design, &board, &res.routes);
    std::fs::write(ses_path, ses_text)
        .map_err(|e| PnrError::Drc(format!("failed writing viahop SES: {e}")))?;
    Ok(())
}

/// Run Freerouting headless via `freerouting` (or `nix-shell -p freerouting`) on a DSN file.
pub fn run_freerouting_cli(
    dsn_path: &Path,
    ses_path: &Path,
    max_passes: usize,
) -> Result<(), PnrError> {
    let mp = max_passes.to_string();
    let direct = Command::new("freerouting")
        .args(["-de"])
        .arg(dsn_path)
        .args(["-do"])
        .arg(ses_path)
        .args(["-mp", &mp, "--gui.enabled=false"])
        .output();

    let output = match direct {
        Ok(o) if o.status.success() && ses_path.exists() => o,
        _ => Command::new("nix-shell")
            .args([
                "-p",
                "freerouting",
                "--run",
                "exec freerouting -de \"$DSN\" -do \"$SES\" -mp \"$MP\" --gui.enabled=false",
            ])
            .env("DSN", dsn_path)
            .env("SES", ses_path)
            .env("MP", &mp)
            .output()
            .map_err(|e| PnrError::Drc(format!("failed running freerouting: {e}")))?,
    };

    if !ses_path.exists() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(PnrError::Drc(format!(
            "freerouting produced no SES: {stderr}"
        )));
    }
    Ok(())
}

fn escape_dsn(s: &str) -> String {
    s.replace('"', "")
}
