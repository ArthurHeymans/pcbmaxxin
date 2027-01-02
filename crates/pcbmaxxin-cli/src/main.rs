use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use pcbmaxxin_core::{Board, Knobs, LayoutMetrics, evaluate_board, render_board_png};
use pcbmaxxin_gpu::gpu_available;
use pcbmaxxin_pnr::{
    OceanSummary, PlaceSummary, export_specctra_dsn, import_specctra_ses, run_freerouting_cli,
    run_kicad_drc, run_placement, run_template_fanout, run_viahop_inprocess,
};
use serde::Serialize;

#[derive(Parser)]
#[command(
    name = "pcbmaxxin",
    about = "GPU-accelerated, knob-steerable PCB place-and-route for KiCad"
)]
struct Cli {
    /// Emit machine-readable JSON (for AI/script loops)
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Inspect a KiCad board and optionally emit a starter knobs file
    Inspect {
        board: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long)]
        init_knobs: Option<PathBuf>,
        /// Sample saved adjacent pour coverage under named pairs (JSON).
        #[arg(long)]
        reference_net: Option<String>,
        /// Optional root .kicad_sch for hierarchical cluster inference (defaults to sibling .kicad_sch)
        #[arg(long)]
        sch: Option<PathBuf>,
        #[arg(long)]
        render: Option<PathBuf>,
    },
    /// Run multi-seed knob-steered analytical placement + legalization
    Place {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long, default_value_t = 64)]
        seeds: usize,
        #[arg(long)]
        gpu: bool,
        #[arg(long)]
        strip_routes: bool,
        #[arg(long)]
        render: Option<PathBuf>,
    },
    /// Render a KiCad board (with optional congestion heatmap) to PNG
    Render {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long, default_value_t = 1600)]
        width: u32,
        #[arg(long)]
        no_congestion: bool,
    },
    /// Run deterministic Stage-1 template fanout (axial QFP/header escapes + power stitching)
    Fanout {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long)]
        strip: bool,
        #[arg(long)]
        drc: bool,
        #[arg(long)]
        render: Option<PathBuf>,
    },
    /// Run octilinear Specctra router (pure-Rust `viahop` or `freerouting`) + frozen power fanout + KiCad DRC
    Freeroute {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long, default_value_t = 12)]
        passes: usize,
        /// Use pure-Rust `viahop` in-process instead of Java `freerouting`
        #[arg(long)]
        viahop: bool,
        #[arg(long)]
        drc: bool,
        #[arg(long)]
        render: Option<PathBuf>,
    },
    /// Bridge disconnected inner pours on an Ocean output using KiCad zone refill
    RepairPlanes {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        /// Also stitch floating fill on this exact net after opens close. Repeat for more nets.
        #[arg(long = "stitch-net")]
        stitch_nets: Vec<String>,
    },
    /// Widen routed tracks up to a target width wherever clearances allow
    Widen {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Exact net name and target width in mm. Repeat for more nets.
        #[arg(long = "net", value_name = "NET=MM", required = true, value_parser = net_width)]
        nets: Vec<(String, f64)>,
    },
    /// Reroute the pairs of a net class jointly at the class's pair width and gap
    Couple {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Net class whose differential pairs to reroute. Repeat for more classes.
        #[arg(long = "class", required = true)]
        classes: Vec<String>,
        /// Maximum negotiation rounds per attempt.
        #[arg(long, default_value_t = 160)]
        rounds: usize,
    },
    /// Route a whole board by negotiating trace and drill clearance
    Ocean {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long, default_value_t = 0.40)]
        pitch: f64,
        /// Optional GPU multi-seed placement before routing (0 = keep current placement)
        #[arg(long, default_value_t = 0)]
        place_seeds: usize,
        /// Compare verified via-saving routes on unrouted boards, refilling any pours with KiCad.
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "auto_feedback", "checkpoint", "resume", "escape_shift_mm", "pair_gap"])]
        quality: bool,
        /// Reject extra vias on this net versus a clean baseline. Repeat for more nets.
        #[arg(long, requires = "quality")]
        protect_net: Vec<String>,
        /// Maximum demand negotiation rounds. Stops early on convergence.
        #[arg(long, default_value_t = 160)]
        rounds: usize,
        /// Revisit plane opens from a refilled KiCad JSON report for this
        /// placement. Repeat for more reports. Adds up to 220 negotiation rounds.
        #[arg(long)]
        plane_feedback: Vec<PathBuf>,
        /// Use KiCad refills to replan split supplies in memory, then repair thermals.
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "escape_shift_mm"])]
        auto_feedback: bool,
        /// Save freshly checked Ocean copper to a new .pmx file. Implies --auto-feedback.
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "escape_shift_mm", "pair_gap"])]
        checkpoint: Option<PathBuf>,
        /// Recheck a local .pmx checkpoint, routing from scratch on a miss.
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "escape_shift_mm", "pair_gap"])]
        resume: Option<PathBuf>,
        /// Try to bring complementary traces together at this edge gap in mm.
        #[arg(long)]
        pair_gap: Option<f64>,
        /// Route this net class at the Default width, then widen it up to the
        /// class width where clearances allow. Repeat for more classes.
        #[arg(long, value_name = "CLASS", conflicts_with_all = ["quality", "checkpoint", "resume", "knobs"])]
        taper_class: Vec<String>,
        /// Route this net class's differential pairs first, jointly at the
        /// class's pair width and gap. Repeat for more classes.
        #[arg(long, value_name = "CLASS", conflicts_with_all = ["quality", "checkpoint", "resume", "knobs", "pair_gap", "auto_feedback", "plane_feedback"])]
        pair_class: Vec<String>,
        /// Keep every pair --pair-class lays first, even if that leaves more
        /// connections open, and skip the passes that would trade pairs away.
        #[arg(long, requires = "pair_class")]
        keep_pairs: bool,
        /// Saved KiCad refill for locating zone-to-zone opens in the report.
        #[arg(long, requires = "plane_feedback")]
        plane_snapshot: Option<PathBuf>,
        /// Permit small unlocked resistors and capacitors to move out of
        /// blocked IC escape channels by this many mm (0 < d <= 1).
        #[arg(long)]
        escape_shift_mm: Option<f64>,
        #[arg(long)]
        drc: bool,
        #[arg(long)]
        render: Option<PathBuf>,
    },
    /// Estimate a uniform outer microstrip, or a differential pair when a gap is supplied.
    CrossSection {
        board: PathBuf,
        #[arg(long)]
        layer: String,
        #[arg(long)]
        width_mm: f64,
        #[arg(long)]
        gap_mm: Option<f64>,
    },
    /// Measure routed segments and vias per net, optionally with a KiCad refill.
    Score {
        board: PathBuf,
        #[arg(long)]
        drc: bool,
    },
    /// Compare copper by net and geometry, independent of UUIDs.
    Diff {
        before: PathBuf,
        after: PathBuf,
        #[arg(long)]
        drc: bool,
    },
    /// Probe a net and report retained copper crossed by relaxed routes.
    Explain {
        board: PathBuf,
        #[arg(long)]
        net: String,
        #[arg(long, value_delimiter = ',')]
        layers: Vec<String>,
    },
    /// Estimate a plan locally or run a transactional JSONL preview stream.
    Preview {
        board: PathBuf,
        #[arg(long, required_unless_present = "stream")]
        spec: Option<PathBuf>,
        /// Read one JSON plan per line from stdin against one board snapshot.
        #[arg(long, conflicts_with = "spec")]
        stream: bool,
        /// Permit a verified stream commit only to this new board path.
        #[arg(long, requires = "stream")]
        commit_output: Option<PathBuf>,
        #[arg(long, default_value_t = 160)]
        rounds: usize,
    },
    /// Route named groups and publish only a verified candidate to a new board.
    Plan {
        board: PathBuf,
        #[arg(long)]
        spec: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 160)]
        rounds: usize,
    },
    /// Run kicad-cli DRC and report structured violation counts
    Drc { board: PathBuf },
}

#[derive(Serialize)]
struct InspectOutput {
    reference: Option<pcbmaxxin_core::metrics::ReferenceCoverage>,
    outline_mm: [f64; 4],
    copper_layers: Vec<String>,
    gpu_available: bool,
    metrics: LayoutMetrics,
}

#[derive(Serialize)]
struct PlaceOutput {
    before: LayoutMetrics,
    after: LayoutMetrics,
    summary: PlaceSummary,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn load_knobs(path: Option<&PathBuf>) -> Result<Knobs, Box<dyn std::error::Error>> {
    match path {
        Some(p) => Ok(Knobs::load(p)?),
        None => Ok(Knobs::default()),
    }
}

// The grid, fanout and Specctra backends have one geometry for all nets.
// Keep the default class's nominal dimensions but reserve the largest gap.
fn single_class_knobs(
    path: &std::path::Path,
    explicit: Option<&PathBuf>,
) -> Result<Knobs, Box<dyn std::error::Error>> {
    let mut knobs = load_knobs(explicit)?;
    let Some(project) = pcbmaxxin_core::project::ProjectFile::load_for_board(path)? else {
        return Ok(knobs);
    };
    let rules = &project.board.design_settings.rules;
    let route = &mut knobs.route;
    if explicit.is_none()
        && let Some(class) = project.default_class()
    {
        let preferred = |v: Option<f64>, fallback| v.filter(|&x| x > 0.0).unwrap_or(fallback);
        route.trace_width_mm = preferred(class.track_width, route.trace_width_mm);
        route.via_drill_mm = preferred(class.via_drill, route.via_drill_mm);
        route.via_diameter_mm = preferred(class.via_diameter, route.via_diameter_mm);
        route.clearance_mm = preferred(class.clearance, route.clearance_mm);
    }
    let width = rules
        .min_track_width
        .unwrap_or_default()
        .max(rules.min_connection.unwrap_or_default());
    let gap = project
        .net_settings
        .classes
        .iter()
        .filter_map(|c| c.clearance)
        .fold(rules.min_clearance.unwrap_or_default(), f64::max);
    let drill = route
        .via_drill_mm
        .max(rules.min_through_hole_diameter.unwrap_or_default());
    let diameter = rules
        .min_via_diameter
        .unwrap_or_default()
        .max(drill + 2.0 * rules.min_via_annular_width.unwrap_or_default());
    if explicit.is_some()
        && (route.trace_width_mm < width
            || route.clearance_mm < gap
            || route.via_drill_mm < drill
            || route.via_diameter_mm + 1e-8 < diameter)
    {
        return Err(
            "explicit routing dimensions violate project limits or net class clearance".into(),
        );
    }
    route.trace_width_mm = route.trace_width_mm.max(width);
    route.clearance_mm = route.clearance_mm.max(gap);
    route.via_drill_mm = drill;
    route.via_diameter_mm = route.via_diameter_mm.max(diameter);
    if route.via_diameter_mm <= drill {
        return Err("through via requires a positive annular ring".into());
    }
    Ok(knobs)
}

fn missing_rules(
    input: &std::path::Path,
    output: &std::path::Path,
) -> std::io::Result<Vec<(PathBuf, PathBuf)>> {
    // KiCad resolves rules by board stem. Validate both files before copying
    // either: an extra destination rule is a conflict even for standalone inputs.
    let mut missing = Vec::new();
    for ext in ["kicad_pro", "kicad_dru"] {
        let src = input.with_extension(ext);
        let dst = output.with_extension(ext);
        if output == dst {
            return Err(std::io::Error::other(
                "board output would overwrite project rules",
            ));
        }
        if src == dst {
            continue;
        }
        if dst.try_exists()? {
            if !src.try_exists()? || std::fs::read(&src)? != std::fs::read(&dst)? {
                return Err(std::io::Error::other(format!(
                    "conflicting project rules: {}",
                    dst.display()
                )));
            }
        } else if src.try_exists()? {
            missing.push((src, dst));
        }
    }
    Ok(missing)
}

// Net names can contain '=', widths cannot.
fn net_width(arg: &str) -> Result<(String, f64), String> {
    let (net, width) = arg.rsplit_once('=').ok_or("expected NET=MM")?;
    let width = width.parse().map_err(|_| format!("bad width {width:?}"))?;
    Ok((net.to_owned(), width))
}

fn print_coupled(json: bool, report: &[pcbmaxxin_pnr::ocean::negotiated::plan::Coupled]) {
    if json {
        println!("{}", serde_json::json!({ "coupled": report }));
        return;
    }
    for c in report {
        let was = c.before.map_or(String::new(), |b| {
            format!(" (was {:.0}%, skew {:.2} mm)", b.coupled_percent, b.skew_mm)
        });
        println!(
            "{} / {}: {:.0}% at {} mm gap, {:.0}% at {} mm width, skew {:.2} mm, vias {:?}{was}",
            c.nets[0],
            c.nets[1],
            c.after.coupled_percent,
            c.gap_mm,
            c.after.at_width_percent,
            c.width_mm,
            c.after.skew_mm,
            c.after.vias
        );
    }
}

fn print_widened(json: bool, report: &[pcbmaxxin_pnr::ocean::negotiated::Widened]) {
    if json {
        println!("{}", serde_json::json!({ "widened": report }));
        return;
    }
    for w in report {
        println!(
            "{}: {:.0} -> {:.0} track squares, {:.0}% of length at {} mm, narrowest {:.3} mm",
            w.net,
            w.track_squares[0],
            w.track_squares[1],
            w.at_target_percent,
            w.target_mm,
            w.narrowest_mm
        );
    }
}

fn stage_rules(input: &std::path::Path, output: &std::path::Path) -> std::io::Result<()> {
    for (src, dst) in missing_rules(input, output)? {
        let mut file = std::fs::File::create_new(dst)?;
        std::io::copy(&mut std::fs::File::open(src)?, &mut file)?;
    }
    Ok(())
}

fn staged_file(path: &std::path::Path) -> std::io::Result<tempfile::NamedTempFile> {
    tempfile::NamedTempFile::new_in(path.parent().unwrap_or(std::path::Path::new(".")))
}

#[derive(serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Apply {
        plan: serde_json::Value,
    },
    Repair(pcbmaxxin_pnr::ocean::negotiated::plan::Repair),
    Explore(pcbmaxxin_pnr::ocean::negotiated::plan::Explore),
    RefineZones {
        revision: u64,
        budget_ms: u64,
    },
    Score,
    Diff,
    Explain {
        net: String,
        #[serde(default)]
        layers: Vec<String>,
    },
    Rollback,
    Verify {
        revision: u64,
    },
    Commit {
        revision: u64,
    },
}

fn request(
    session: &mut pcbmaxxin_pnr::ocean::negotiated::plan::PreviewSession,
    input: &std::path::Path,
    output: Option<&std::path::Path>,
    line: &str,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    use serde_json::json;
    if serde_json::from_str::<serde_json::Value>(line)?
        .get("op")
        .is_none()
    {
        return session.preview(line);
    }
    let mut report = match serde_json::from_str(line)? {
        Request::Apply { plan } => session.preview(&plan.to_string())?,
        Request::Repair(request) => session.repair(request)?,
        Request::Explore(request) => session.explore(request)?,
        Request::RefineZones {
            revision,
            budget_ms,
        } => session.refine_zones(revision, budget_ms)?,
        Request::Score => session.score()?,
        Request::Diff => session.diff()?,
        Request::Explain { net, layers } => session.explain(&net, &layers)?,
        Request::Rollback => {
            session.rollback()?;
            json!({"verified":false,"rolled_back":true})
        }
        Request::Verify { revision } => session.verify(revision)?.report,
        Request::Commit { revision } => {
            let dest = output.ok_or("start the stream with --commit-output to enable commit")?;
            if dest.extension().is_none_or(|s| s != "kicad_pcb") || dest.try_exists()? {
                return Err("commit requires a new .kicad_pcb output".into());
            }
            missing_rules(input, dest)?;
            let mut report = session.verify(revision)?.publish(dest)?;
            report["committed"] = json!(dest);
            report
        }
    };
    report["revision"] = session.revision().into();
    Ok(report)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.cmd {
        Cmd::Inspect {
            board: board_path,
            knobs: knobs_path,
            init_knobs,
            reference_net,
            sch,
            render,
        } => {
            let board = Board::load(&board_path)?;
            let knobs = load_knobs(knobs_path.as_ref())?;
            let (metrics, cong) = evaluate_board(&board, &knobs);

            if let Some(out_k) = init_knobs {
                let mut starter = Knobs::starter_from_board(&board);
                starter.route = single_class_knobs(&board_path, None)?.route;
                let sch_path = sch.or_else(|| {
                    let sibling = board_path.with_extension("kicad_sch");
                    sibling.exists().then_some(sibling)
                });
                let sheet_clusters = if let Some(sp) = sch_path.as_deref() {
                    starter.enrich_from_schematic(&board, sp)?
                } else {
                    0
                };
                starter.save(&out_k)?;
                if !cli.json {
                    println!(
                        "Wrote starter knobs ({} anchors, {} clusters [{} from schematic], {} pin bindings) to {}",
                        starter.anchors.len(),
                        starter.clusters.len(),
                        sheet_clusters,
                        starter.pin_bindings.len(),
                        out_k.display()
                    );
                }
            }

            if let Some(png_path) = render {
                render_board_png(&board, &knobs, Some(&cong), &png_path, 1600)?;
            }

            if reference_net.is_some() && !cli.json {
                return Err("--reference-net requires --json".into());
            }

            let out = InspectOutput {
                reference: reference_net
                    .as_deref()
                    .and_then(|name| pcbmaxxin_core::metrics::reference_coverage(&board, name)),
                outline_mm: [
                    board.outline.x0,
                    board.outline.y0,
                    board.outline.x1,
                    board.outline.y1,
                ],
                copper_layers: board.copper_layers.iter().map(|l| l.name.clone()).collect(),
                gpu_available: gpu_available(),
                metrics,
            };

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "Board: {:.2} x {:.2} mm | layers: {} | gpu: {}",
                    board.outline.width(),
                    board.outline.height(),
                    out.copper_layers.join(", "),
                    out.gpu_available
                );
                println!(
                    "Footprints: {} | Pads: {} | Signal nets: {} | HPWL: {:.1} mm",
                    out.metrics.footprint_count,
                    out.metrics.pad_count,
                    out.metrics.signal_net_count,
                    out.metrics.hpwl_mm
                );
                println!(
                    "Overlaps: {} pairs ({:.2} mm^2) | OOB: {} | Segments: {} ({:.1} mm) | Vias: {} ({} sig / {} pwr, {:.2}/net)",
                    out.metrics.overlapping_pairs,
                    out.metrics.overlap_area_mm2,
                    out.metrics.out_of_bounds_count,
                    out.metrics.routed_segment_count,
                    out.metrics.routed_length_mm,
                    out.metrics.via_count,
                    out.metrics.signal_via_count,
                    out.metrics.power_via_count,
                    out.metrics.vias_per_signal_net
                );
                println!(
                    "Humanness: octilinear {:.1}% | off-axis IC pad exits: {}",
                    out.metrics.octilinear_length_pct, out.metrics.off_axis_pad_exits
                );
            }
        }

        Cmd::Place {
            board: board_path,
            output,
            knobs: knobs_path,
            seeds,
            gpu,
            strip_routes,
            render,
        } => {
            let mut board = Board::load(&board_path)?;
            let knobs = match knobs_path.as_ref() {
                Some(p) => Knobs::load(p)?,
                None => Knobs::starter_from_board(&board),
            };
            if strip_routes {
                board.strip_routes();
            }
            let (before, _) = evaluate_board(&board, &knobs);
            let summary = run_placement(&mut board, &knobs, seeds, gpu)?;
            let (after, cong) = evaluate_board(&board, &knobs);
            stage_rules(&board_path, &output)?;
            board.save(&output)?;

            if let Some(png_path) = render {
                render_board_png(&board, &knobs, Some(&cong), &png_path, 1600)?;
            }

            let out = PlaceOutput {
                before,
                after,
                summary,
            };
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "Placement [{}] {} seeds (best #{}, loss {:.1}) in {:.1} ms (+ {:.1} ms legalize)",
                    out.summary.backend,
                    out.summary.seeds,
                    out.summary.best_seed,
                    out.summary.best_loss,
                    out.summary.solver_ms,
                    out.summary.legalize_ms
                );
                println!(
                    "HPWL: {:.1} -> {:.1} mm | Overlaps: {} ({:.2} mm^2) -> {} ({:.2} mm^2) | OOB: {} -> {}",
                    out.before.hpwl_mm,
                    out.after.hpwl_mm,
                    out.before.overlapping_pairs,
                    out.before.overlap_area_mm2,
                    out.after.overlapping_pairs,
                    out.after.overlap_area_mm2,
                    out.before.out_of_bounds_count,
                    out.after.out_of_bounds_count
                );
            }
        }

        Cmd::Render {
            board: board_path,
            output,
            knobs: knobs_path,
            width,
            no_congestion,
        } => {
            let board = Board::load(&board_path)?;
            let knobs = load_knobs(knobs_path.as_ref())?;
            let (_, cong) = evaluate_board(&board, &knobs);
            let cg = (!no_congestion).then_some(&cong);
            render_board_png(&board, &knobs, cg, &output, width)?;
            if !cli.json {
                println!("Rendered {}", output.display());
            }
        }

        Cmd::Fanout {
            board: board_path,
            output,
            knobs: knobs_path,
            strip,
            drc,
            render,
        } => {
            let mut board = Board::load(&board_path)?;
            let knobs = single_class_knobs(&board_path, knobs_path.as_ref())?;
            if strip {
                board.strip_routes();
            }
            let mut res = run_template_fanout(&board, &knobs);
            res.vias.extend(res.signal_vias);
            board.append_routes(res.segments, res.vias);
            stage_rules(&board_path, &output)?;
            board.save(&output)?;
            let (metrics, _) = evaluate_board(&board, &knobs);
            if let Some(png_path) = render {
                render_board_png(&board, &knobs, None, &png_path, 1600)?;
            }
            println!(
                "Fanout: {} power stubs ({} vias), {} axial signal escapes | octilinear {:.1}%, off-axis exits: {}",
                res.summary.power_stubs,
                res.summary.power_vias,
                res.summary.signal_escapes,
                metrics.octilinear_length_pct,
                metrics.off_axis_pad_exits
            );
            if drc {
                let r = run_kicad_drc(&output)?;
                println!(
                    "KiCad DRC: {} violations, {} unconnected",
                    r.violation_count, r.unconnected_count
                );
                for (k, v) in &r.by_type {
                    println!("  {k}: {v}");
                }
            }
        }

        Cmd::Freeroute {
            board: board_path,
            output,
            knobs: knobs_path,
            passes,
            viahop: use_viahop,
            drc,
            render,
        } => {
            let t0 = std::time::Instant::now();
            let mut board = Board::load(&board_path)?;
            let mut knobs = single_class_knobs(&board_path, knobs_path.as_ref())?;
            if knobs_path.is_none() && !board_path.with_extension("kicad_pro").try_exists()? {
                knobs.infer_from_board(&board, &board_path);
            }
            board.strip_routes();

            let tmp = tempfile::Builder::new()
                .prefix("pcbmaxxin-freeroute-")
                .tempdir()?;
            let dsn_path = tmp.path().join("board.dsn");
            let ses_path = tmp.path().join("board.ses");

            // Generate frozen Stage-1 power/GND stitching stubs & vias and lock them inside DSN (wiring).
            let fan = run_template_fanout(&board, &knobs);
            let pwr_segs: Vec<_> = fan
                .segments
                .into_iter()
                .take(fan.summary.power_stubs)
                .collect();
            let pwr_vias = fan.vias;

            export_specctra_dsn(&board, &knobs, &pwr_segs, &pwr_vias, &dsn_path)?;
            let engine = if use_viahop {
                run_viahop_inprocess(&dsn_path, &ses_path, passes)?;
                "viahop-rust"
            } else {
                run_freerouting_cli(&dsn_path, &ses_path, passes)?;
                "freerouting"
            };
            let (fr_segs, fr_vias) = import_specctra_ses(&mut board, &knobs, &ses_path)?;
            if fr_segs == 0 && fr_vias == 0 {
                return Err("Specctra session contained no imported routing".into());
            }
            board.append_routes(pwr_segs, pwr_vias);
            stage_rules(&board_path, &output)?;
            board.save(&output)?;

            let (metrics, _) = evaluate_board(&board, &knobs);
            if let Some(png_path) = render {
                render_board_png(&board, &knobs, None, &png_path, 1600)?;
            }
            println!(
                "{engine} ({passes} passes) in {:.1} s: {} segs, {} sig vias (+ {} pwr vias) | octilinear {:.1}%, off-axis exits: {}",
                t0.elapsed().as_secs_f64(),
                fr_segs,
                fr_vias,
                metrics.power_via_count,
                metrics.octilinear_length_pct,
                metrics.off_axis_pad_exits
            );
            if drc {
                let r = run_kicad_drc(&output)?;
                println!(
                    "KiCad DRC: {} violations, {} unconnected",
                    r.violation_count, r.unconnected_count
                );
                for (k, v) in &r.by_type {
                    println!("  {k}: {v}");
                }
            }
        }

        Cmd::RepairPlanes {
            board: path,
            output,
            knobs: knobs_path,
            stitch_nets,
        } => {
            let mut board = Board::load(&path)?;
            let mut knobs = load_knobs(knobs_path.as_ref())?;
            if knobs_path.is_none() {
                knobs.infer_from_board(&board, &path);
            }
            let pcbmaxxin_pnr::ocean::RepairAdded {
                segments: added,
                vias: added_vias,
            } = pcbmaxxin_pnr::ocean::repair_planes_with_stitches(
                &mut board,
                &path,
                &knobs,
                &stitch_nets,
            )?;
            stage_rules(&path, &output)?;
            board.save(&output)?;
            let report = run_kicad_drc(&output)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({"added_segments":added,"added_vias":added_vias,"drc":report})
                );
            } else {
                println!(
                    "Added {added} plane bridge segments and {added_vias} vias. KiCad: {} violations, {} unconnected",
                    report.violation_count, report.unconnected_count
                );
            }
        }
        Cmd::Couple {
            board: path,
            output,
            classes,
            rounds,
        } => {
            use pcbmaxxin_pnr::ocean::negotiated::plan::couple;
            let (board, report) = couple(&Board::load(&path)?, &path, &classes, rounds)?;
            stage_rules(&path, &output)?;
            board.save(&output)?;
            print_coupled(cli.json, &report);
        }
        Cmd::Widen {
            board: path,
            output,
            nets,
        } => {
            use pcbmaxxin_pnr::ocean::negotiated::{Targets, widen};
            let count = nets.len();
            let targets: Targets = nets.into_iter().collect();
            if targets.len() != count {
                return Err("name each net once".into());
            }
            let (board, report) = widen(&Board::load(&path)?, &path, &targets)?;
            stage_rules(&path, &output)?;
            board.save(&output)?;
            print_widened(cli.json, &report);
        }
        Cmd::Ocean {
            board: board_path,
            output,
            knobs: knobs_path,
            pitch,
            place_seeds,
            quality,
            protect_net,
            rounds,
            plane_feedback,
            auto_feedback,
            checkpoint,
            resume,
            pair_gap,
            taper_class,
            pair_class,
            keep_pairs,
            plane_snapshot,
            escape_shift_mm,
            drc,
            render,
        } => {
            let mut board = Board::load(&board_path)?;
            let mut knobs = load_knobs(knobs_path.as_ref())?;
            if knobs_path.is_none() {
                knobs.infer_from_board(&board, &board_path);
            }
            let mut quality_report = None;
            let mut comparison = None;
            if quality {
                if place_seeds != 0 {
                    return Err("--quality needs fixed placement".into());
                }
                if output.try_exists()? || output.extension().is_none_or(|s| s != "kicad_pcb") {
                    return Err("--quality needs a new .kicad_pcb output".into());
                }
                if let Some(path) = &render
                    && (path.try_exists()? || path.extension().is_none_or(|s| s != "png"))
                {
                    return Err("--quality needs a new .png render path".into());
                }
                missing_rules(&board_path, &output)?;
            }
            let caching = checkpoint.is_some() || resume.is_some();
            if caching {
                if place_seeds != 0
                    || output.extension().is_none_or(|s| s != "kicad_pcb")
                    || output.try_exists()?
                {
                    return Err(
                        "checkpoint routing needs fixed placement and a new .kicad_pcb output"
                            .into(),
                    );
                }
                missing_rules(&board_path, &output)?;
                if checkpoint
                    .iter()
                    .chain(&resume)
                    .any(|p| p.extension().is_none_or(|s| s != "pmx"))
                {
                    return Err("checkpoint paths must end in .pmx".into());
                }
                if let Some(path) = &checkpoint
                    && path.try_exists()?
                {
                    return Err(
                        "--checkpoint needs a new file; the old checkpoint is never overwritten"
                            .into(),
                    );
                }
                if let Some(path) = &render
                    && (path.try_exists()? || path.extension().is_none_or(|s| s != "png"))
                {
                    return Err("checkpoint routing needs a new .png render path".into());
                }
            }
            let auto_feedback = auto_feedback || caching;
            let mut cached = None;
            if !plane_feedback.is_empty() && (place_seeds > 0 || escape_shift_mm.is_some()) {
                return Err(
                    "--plane-feedback needs the same placement as the reported board".into(),
                );
            }
            if place_seeds > 0 {
                let ps = run_placement(&mut board, &knobs, place_seeds, gpu_available())?;
                eprintln!(
                    "GPU Place ({} seeds, backend {}): {:.1} ms (HPWL {:.1} mm)",
                    place_seeds,
                    ps.backend,
                    ps.solver_ms + ps.legalize_ms,
                    evaluate_board(&board, &knobs).0.hpwl_mm
                );
            }
            use pcbmaxxin_pnr::ocean::negotiated::{
                PlaneFeedback, Rules, Targets,
                plan::{Resolved, route_pairs},
                route_project, widen,
            };
            let (mut rules, targets) = if taper_class.is_empty() {
                (
                    Rules::for_project(&board, &knobs, &board_path, pitch, knobs_path.is_some())?,
                    Targets::new(),
                )
            } else {
                Rules::for_tapered(&board, &knobs, &board_path, pitch, &taper_class)?
            };
            const NO_ROUTE: &str = "no legal route: unsupported layer stack, grid too large, or conflicts left after the final pass";
            let started = std::time::Instant::now();
            let mut coupled = Vec::new();
            let mut feedback = PlaneFeedback::default();
            for report in &plane_feedback {
                feedback.add_report(&std::fs::read_to_string(report)?)?;
            }
            if let Some(gap) = pair_gap {
                rules.refine_pairs(gap)?;
            }
            if let Some(snapshot) = plane_snapshot {
                feedback.locate_islands(&Board::load(&snapshot)?, &rules);
            }
            eprintln!("[ocean] {rules:?}");
            if let Some(distance) = escape_shift_mm {
                pcbmaxxin_pnr::ocean::negotiated::shift_passives(
                    &mut board, &rules, &knobs, distance,
                )?;
            }
            let mut summary: OceanSummary = if quality {
                let (summary, checked, compared) =
                    pcbmaxxin_pnr::ocean::negotiated::quality::route(
                        &mut board,
                        &rules,
                        &board_path,
                        rounds,
                        &protect_net,
                    )?;
                quality_report = Some(checked);
                comparison = Some(compared);
                summary
            } else if caching {
                use pcbmaxxin_pnr::ocean::negotiated::checkpoint::{Options, route};
                let options = Options {
                    rounds,
                    pitch,
                    explicit_knobs: knobs_path.is_some(),
                    resume: resume.as_deref(),
                };
                let run = route(&mut board, &rules, &board_path, &knobs, options)?;
                eprintln!("[checkpoint] {}", serde_json::to_string(&run.mode)?);
                let summary = run.summary().clone();
                cached = Some(run);
                summary
            } else if !pair_class.is_empty() {
                let ordinary = || {
                    let mut board = board.clone();
                    let summary =
                        route_project(&mut board, &rules, rounds, &feedback, &board_path)?
                            .ok_or(NO_ROUTE)?;
                    Ok((board, summary))
                };
                let resolved = Resolved {
                    knobs: knobs.clone(),
                    rules: rules.clone(),
                    targets: targets.clone(),
                };
                let run = route_pairs(
                    &board,
                    &board_path,
                    resolved,
                    &pair_class,
                    rounds,
                    keep_pairs,
                    ordinary,
                )?;
                board = run.board;
                coupled = run.pairs;
                run.summary
            } else if auto_feedback {
                pcbmaxxin_pnr::ocean::negotiated::route_automatic(
                    &mut board,
                    &rules,
                    rounds,
                    &board_path,
                    &knobs,
                )?
            } else {
                route_project(&mut board, &rules, rounds, &feedback, &board_path)?
                    .ok_or(NO_ROUTE)?
            };
            let mut widened = Vec::new();
            if !targets.is_empty() {
                (board, widened) = widen(&board, &board_path, &targets)?;
            }
            if (auto_feedback || drc) && !quality && cached.is_none() {
                let auto_targets: Targets = rules
                    .fitted_power_targets()
                    .iter()
                    .filter(|(net, _)| {
                        !targets.contains_key(*net)
                            && !coupled.iter().any(|p| p.nets.iter().any(|n| n == *net))
                    })
                    .map(|(net, &width)| (net.clone(), width))
                    .collect();
                if !auto_targets.is_empty() {
                    match widen(&board, &board_path, &auto_targets) {
                        Ok((widened_board, report)) => {
                            board = widened_board;
                            widened.extend(report);
                        }
                        Err(error) => {
                            eprintln!("[widen] post-fit power widening skipped: {error}");
                        }
                    }
                }
            }
            let (metrics, _) = evaluate_board(&board, &knobs);
            if !coupled.is_empty() || !widened.is_empty() {
                summary.total_segments = board.segments.len();
                summary.signal_vias = metrics.signal_via_count;
                summary.power_vias = metrics.power_via_count;
                summary.total_ms = started.elapsed().as_secs_f64() * 1000.;
            }
            let report = if quality || cached.is_some() {
                let export = staged_file(&output)?;
                board.save(export.path())?;
                let image = render.as_deref().map(staged_file).transpose()?;
                if let Some(file) = &image {
                    render_board_png(&board, &knobs, None, file.path(), 1600)?;
                }
                stage_rules(&board_path, &output)?;
                export.persist_noclobber(&output)?;
                let checked = if let Some(run) = &cached {
                    Some(if drc {
                        run_kicad_drc(&output)?
                    } else {
                        run.report.clone()
                    })
                } else {
                    quality_report
                };
                if let (Some(file), Some(path)) = (image, render) {
                    file.persist_noclobber(path)?;
                }
                if let (Some(run), Some(path)) = (&cached, checkpoint) {
                    run.save(&path)?;
                }
                checked
            } else {
                stage_rules(&board_path, &output)?;
                board.save(&output)?;
                if let Some(path) = render {
                    render_board_png(&board, &knobs, None, &path, 1600)?;
                }
                drc.then(|| run_kicad_drc(&output)).transpose()?
            };
            if cli.json {
                let mut data =
                    serde_json::json!({"summary": summary, "metrics": metrics, "drc": report});
                if let Some(run) = cached {
                    data["checkpoint"] = serde_json::to_value(run.mode)?;
                }
                if !coupled.is_empty() {
                    data["coupled"] = serde_json::to_value(&coupled)?;
                }
                if !widened.is_empty() {
                    data["widened"] = serde_json::to_value(&widened)?;
                }
                if let Some(q) = comparison {
                    data["quality"] = serde_json::to_value(q)?;
                }
                println!("{data}");
                return Ok(());
            }
            println!(
                "Ocean (pitch {:.3} mm): {}/{} explicit copper goals connected | {} sig vias (+ {} pwr vias) | {} segs | octilinear {:.1}% | s2 {:.0} ms, total {:.0} ms",
                summary.coarse_pitch_mm,
                summary.routed_connections,
                summary.routed_connections + summary.failed_connections,
                summary.signal_vias,
                summary.power_vias,
                summary.total_segments,
                metrics.octilinear_length_pct,
                summary.stage2_ms,
                summary.total_ms,
            );
            if !coupled.is_empty() {
                print_coupled(false, &coupled);
            }
            if !widened.is_empty() {
                print_widened(false, &widened);
            }
            if let Some(r) = report {
                println!(
                    "KiCad DRC: {} violations, {} unconnected",
                    r.violation_count, r.unconnected_count
                );
                for (k, v) in &r.by_type {
                    println!("  {k}: {v}");
                }
            }
        }

        Cmd::CrossSection {
            board,
            layer,
            width_mm,
            gap_mm,
        } => {
            let board = Board::load(&board)?;
            let stack=board.microstrip(&layer).ok_or("need outer copper, one dielectric with thickness and epsilon_r, and adjacent copper")?;
            let estimate = stack.estimate(width_mm, gap_mm)?;
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &serde_json::json!({"stack":stack,"estimate":estimate,"width_mm":width_mm,"gap_mm":gap_mm,"assumption":"uniform bare microstrip over an ideal plane"})
                )?
            );
        }
        Cmd::Score { board, drc } => {
            let mut report = pcbmaxxin_pnr::ocean::negotiated::plan::score(&Board::load(&board)?);
            report["drc_checked"] = drc.into();
            if drc {
                report["drc"] = pcbmaxxin_pnr::drc::score_report(&board)?;
            }
            println!("{report}");
        }
        Cmd::Diff { before, after, drc } => {
            let mut report = pcbmaxxin_pnr::ocean::negotiated::plan::diff(
                &Board::load(&before)?,
                &Board::load(&after)?,
            );
            report["drc_checked"] = drc.into();
            if drc {
                report["drc"] = pcbmaxxin_pnr::drc::compare(&before, &after)?;
            }
            println!("{report}");
        }
        Cmd::Explain { board, net, layers } => {
            println!(
                "{}",
                pcbmaxxin_pnr::ocean::negotiated::plan::explain(&board, &net, &layers)?
            );
        }
        Cmd::Preview {
            board,
            spec,
            rounds,
            commit_output,
            ..
        } => {
            use pcbmaxxin_pnr::ocean::negotiated::plan::{PreviewSession, preview};
            if let Some(spec) = spec {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&preview(&board, &spec, rounds)?)?
                );
            } else {
                use std::io::Write;
                let mut session = PreviewSession::new(&board, rounds)?;
                let mut out = std::io::stdout().lock();
                for line in std::io::stdin().lines() {
                    let mut report = request(&mut session, &board, commit_output.as_deref(), &line?).unwrap_or_else(|e| {
                        let error = e.to_string();
                        let mut report = serde_json::json!({"verified": false, "error": error, "revision":session.revision()});
                        if let Some(failure) = e.downcast_ref::<pcbmaxxin_pnr::ocean::negotiated::plan::RepairFailure>() {
                            report["repair"] = serde_json::json!(failure);
                        }
                        if let Some(blocked) = e.downcast_ref::<pcbmaxxin_pnr::ocean::negotiated::plan::Blocked>() {
                            report["blocked"] = serde_json::json!(blocked);
                            report["suggested_request"] = serde_json::json!({"op":"explain","net":blocked.net,"layers":blocked.layers});
                            report["suggested_scope"] = "current_board_inferred_rules".into();
                        }
                        report
                    });
                    report["ok"] = report.get("error").is_none().into();
                    writeln!(out, "{report}")?;
                    out.flush()?;
                }
            }
        }
        Cmd::Plan {
            board,
            spec,
            output,
            rounds,
        } => {
            use std::fs;
            if output.extension().and_then(|s| s.to_str()) != Some("kicad_pcb")
                || output.try_exists()?
            {
                return Err("plan requires a new .kicad_pcb output".into());
            }
            let tmp = tempfile::Builder::new()
                .prefix("pcbmaxxin-plan-")
                .tempdir()?;
            let scratch = tmp.path().join("candidate.kicad_pcb");
            let result = (|| -> Result<_, Box<dyn std::error::Error>> {
                stage_rules(&board, &scratch)?;
                let (candidate, report) =
                    pcbmaxxin_pnr::ocean::negotiated::plan::run(&board, &spec, &scratch, rounds)?;
                // Publish the original CST edits, not KiCad's normalized scratch copy.
                candidate.save(&scratch)?;
                stage_rules(&board, &output)?;
                let mut src = fs::File::open(&scratch)?;
                let mut dst = fs::File::create_new(&output)?;
                if let Err(e) = std::io::copy(&mut src, &mut dst) {
                    let _ = fs::remove_file(&output);
                    return Err(e.into());
                }
                Ok(report)
            })();
            println!("{}", serde_json::to_string_pretty(&result?)?);
        }
        Cmd::Drc { board } => {
            let report = run_kicad_drc(&board)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "KiCad DRC: {} violations, {} unconnected, {} schematic parity",
                    report.violation_count, report.unconnected_count, report.schematic_parity_count
                );
                for (kind, count) in &report.by_type {
                    println!("  {kind}: {count}");
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_pairs_needs_a_pair_class() {
        let ocean = [
            "pcbmaxxin",
            "ocean",
            "in.kicad_pcb",
            "-o",
            "out.kicad_pcb",
            "--keep-pairs",
        ];
        assert!(Cli::try_parse_from(ocean).is_err());
        assert!(Cli::try_parse_from(ocean.into_iter().chain(["--pair-class", "USB"])).is_ok());
    }
}
