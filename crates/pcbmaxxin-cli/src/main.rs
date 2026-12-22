use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use pcbmaxxin_core::{Board, Knobs, LayoutMetrics, evaluate_board, render_board_png};
use pcbmaxxin_gpu::gpu_available;
use pcbmaxxin_pnr::{
    DrcReport, OceanSummary, PlaceSummary, RelaxSummary, RouteSummary, export_specctra_dsn,
    import_specctra_ses, run_delaunay_routing, run_freerouting_cli, run_kicad_drc,
    run_ocean_routing, run_placement, run_routing, run_template_fanout, run_trace_relaxation,
    run_viahop_inprocess,
};
use serde::Serialize;

#[derive(Parser)]
#[command(name = "pcbmaxxin", about = "GPU-accelerated, knob-steerable PCB place-and-route for KiCad")]
struct Cli {
    /// Emit machine-readable JSON (for AI/script loops)
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
enum Solver {
    /// Negotiated routing, or classic where the negotiated grid cannot be built.
    Auto,
    /// Negotiate trace and drill clearance across the entire board.
    Negotiated,
    /// Coarse parallel search with optional CUDA shove and local rescue.
    Classic,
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
    /// Run 3D grid PathFinder routing (CPU A* or CUDA wavefront + PathFinder)
    Route {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long)]
        strip: bool,
        #[arg(long)]
        gpu: bool,
        /// Use pad-aligned Delaunay Triangulation gate router instead of uniform 3D grid
        #[arg(long)]
        delaunay: bool,
        #[arg(long)]
        pitch: Option<f64>,
        /// Run GPU continuous SDF + PBD trace relaxation for N iterations after routing
        #[arg(long, default_value_t = 0)]
        relax_iters: u32,
        #[arg(long)]
        drc: bool,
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
    /// Route octilinear copper with the negotiated or classic Ocean engine
    Ocean {
        board: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        universes: usize,
        #[arg(long, default_value_t = 0.40)]
        pitch: f64,
        #[arg(long, default_value_t = 180)]
        shove_iters: u32,
        /// Optional GPU multi-seed placement before routing (0 = keep current placement)
        #[arg(long, default_value_t = 0)]
        place_seeds: usize,
        /// Use CUDA 8-direction batched octilinear wavefront for Stage 2 on RTX 3090
        #[arg(long)]
        gpu_wave: bool,
        #[arg(long, value_enum, default_value_t = Solver::Auto)]
        solver: Solver,
        /// Compare verified via-saving routes on unrouted boards, refilling any pours with KiCad.
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "auto_feedback", "checkpoint", "resume", "gpu_wave", "escape_shift_mm", "pair_gap"])]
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
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "gpu_wave", "escape_shift_mm"])]
        auto_feedback: bool,
        /// Save freshly checked Ocean copper to a new .pmx file. Implies --auto-feedback.
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "gpu_wave", "escape_shift_mm", "pair_gap"])]
        checkpoint: Option<PathBuf>,
        /// Recheck a local .pmx checkpoint, routing from scratch on a miss.
        #[arg(long, conflicts_with_all = ["plane_feedback", "plane_snapshot", "gpu_wave", "escape_shift_mm", "pair_gap"])]
        resume: Option<PathBuf>,
        /// Try to bring complementary traces together at this edge gap in mm.
        #[arg(long, conflicts_with = "gpu_wave")]
        pair_gap: Option<f64>,
        /// Route this net class at the Default width, then widen it up to the
        /// class width where clearances allow. Repeat for more classes.
        #[arg(long, value_name = "CLASS", conflicts_with_all = ["quality", "checkpoint", "resume", "gpu_wave", "knobs"])]
        taper_class: Vec<String>,
        /// Route this net class's differential pairs first, jointly at the
        /// class's pair width and gap. Repeat for more classes.
        #[arg(long, value_name = "CLASS", conflicts_with_all = ["quality", "checkpoint", "resume", "gpu_wave", "knobs", "pair_gap", "auto_feedback", "plane_feedback"])]
        pair_class: Vec<String>,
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
    Score { board: PathBuf, #[arg(long)] drc: bool },
    /// Compare copper by net and geometry, independent of UUIDs.
    Diff { before: PathBuf, after: PathBuf, #[arg(long)] drc: bool },
    /// Probe a net and report retained copper crossed by relaxed routes.
    Explain {
        board: PathBuf,
        #[arg(long)] net: String,
        #[arg(long, value_delimiter = ',')] layers: Vec<String>,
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
    /// Benchmark CPU vs GPU placement and routing across one or more KiCad boards
    Bench {
        #[arg(required = true)]
        boards: Vec<PathBuf>,
        #[arg(long, default_value_t = 128)]
        seeds: usize,
        #[arg(long)]
        delaunay: bool,
        #[arg(long)]
        pitch: Option<f64>,
        /// Run GPU continuous SDF + PBD trace relaxation for N iterations after routing
        #[arg(long, default_value_t = 0)]
        relax_iters: u32,
        #[arg(long)]
        drc: bool,
    },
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

#[derive(Serialize)]
struct RouteOutput {
    metrics: LayoutMetrics,
    summary: RouteSummary,
    relax: Option<RelaxSummary>,
    drc: Option<DrcReport>,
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
    let project = path.with_extension("kicad_pro");
    if !project.try_exists()? {
        return Ok(knobs);
    }
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(project)?)?;
    let classes = json["net_settings"]["classes"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let rules = &json["board"]["design_settings"]["rules"];
    let min = |key: &str| rules[key].as_f64().unwrap_or_default();
    let route = &mut knobs.route;
    if explicit.is_none()
        && let Some(class) = classes.iter().find(|c| c["name"] == "Default")
    {
        let preferred =
            |key: &str, fallback| class[key].as_f64().filter(|v| *v > 0.).unwrap_or(fallback);
        route.trace_width_mm = preferred("track_width", route.trace_width_mm);
        route.via_drill_mm = preferred("via_drill", route.via_drill_mm);
        route.via_diameter_mm = preferred("via_diameter", route.via_diameter_mm);
        route.clearance_mm = preferred("clearance", route.clearance_mm);
    }
    let width = min("min_track_width").max(min("min_connection"));
    let gap = classes
        .iter()
        .filter_map(|c| c["clearance"].as_f64())
        .fold(min("min_clearance"), f64::max);
    let drill = route.via_drill_mm.max(min("min_through_hole_diameter"));
    let diameter = min("min_via_diameter").max(drill + 2. * min("min_via_annular_width"));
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

fn missing_rules(input: &std::path::Path, output: &std::path::Path) -> std::io::Result<Vec<(PathBuf, PathBuf)>> {
    // KiCad resolves rules by board stem. Validate both files before copying
    // either: an extra destination rule is a conflict even for standalone inputs.
    let mut missing = Vec::new();
    for ext in ["kicad_pro", "kicad_dru"] {
        let src = input.with_extension(ext);
        let dst = output.with_extension(ext);
        if output == dst {
            return Err(std::io::Error::other("board output would overwrite project rules"));
        }
        if src == dst {
            continue;
        }
        if dst.try_exists()? {
            if !src.try_exists()? || std::fs::read(&src)? != std::fs::read(&dst)? {
                return Err(std::io::Error::other(format!("conflicting project rules: {}", dst.display())));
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
            c.nets[0], c.nets[1], c.after.coupled_percent, c.gap_mm,
            c.after.at_width_percent, c.width_mm, c.after.skew_mm, c.after.vias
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
            w.net, w.track_squares[0], w.track_squares[1], w.at_target_percent, w.target_mm, w.narrowest_mm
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
    Apply { plan: serde_json::Value },
    Repair(pcbmaxxin_pnr::ocean::negotiated::plan::Repair),
    Explore(pcbmaxxin_pnr::ocean::negotiated::plan::Explore),
    RefineZones { revision: u64, budget_ms: u64 },
    Score,
    Diff,
    Explain { net: String, #[serde(default)] layers: Vec<String> },
    Rollback,
    Verify { revision: u64 },
    Commit { revision: u64 },
}

fn request(
    session: &mut pcbmaxxin_pnr::ocean::negotiated::plan::PreviewSession,
    input: &std::path::Path,
    output: Option<&std::path::Path>,
    line: &str,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    use serde_json::json;
    if serde_json::from_str::<serde_json::Value>(line)?.get("op").is_none() {
        return session.preview(line);
    }
    let mut report = match serde_json::from_str(line)? {
        Request::Apply { plan } => session.preview(&plan.to_string())?,
        Request::Repair(request) => session.repair(request)?,
        Request::Explore(request) => session.explore(request)?,
        Request::RefineZones { revision, budget_ms } => session.refine_zones(revision, budget_ms)?,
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

            let out = InspectOutput {
                reference: reference_net.as_deref().and_then(|name| pcbmaxxin_core::metrics::reference_coverage(&board, name)),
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

        Cmd::Route {
            board: board_path,
            output,
            knobs: knobs_path,
            strip,
            gpu,
            delaunay,
            pitch,
            relax_iters,
            drc,
            render,
        } => {
            let mut board = Board::load(&board_path)?;
            let mut knobs = single_class_knobs(&board_path, knobs_path.as_ref())?;
            if let Some(p) = pitch {
                knobs.route.grid_pitch_mm = p;
            }
            if strip {
                board.strip_routes();
            }
            let summary = if delaunay {
                run_delaunay_routing(&mut board, &knobs)?
            } else {
                run_routing(&mut board, &knobs, gpu)?
            };
            let relax = if relax_iters > 0 {
                Some(run_trace_relaxation(&mut board, &knobs, relax_iters)?)
            } else {
                None
            };
            stage_rules(&board_path, &output)?;
            board.save(&output)?;
            let (metrics, cong) = evaluate_board(&board, &knobs);

            if let Some(png_path) = render {
                render_board_png(&board, &knobs, Some(&cong), &png_path, 1600)?;
            }
            let drc_report = if drc {
                Some(run_kicad_drc(&output)?)
            } else {
                None
            };

            let out = RouteOutput {
                metrics,
                summary,
                relax,
                drc: drc_report,
            };
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "Routing [{}] grid {:?}: {}/{} conns in {} iters ({} overuse), {} segs, {} vias in {:.1} ms",
                    out.summary.backend,
                    out.summary.grid_dims,
                    out.summary.routed_connections,
                    out.summary.total_connections,
                    out.summary.iterations,
                    out.summary.remaining_overuse,
                    out.summary.segments_added,
                    out.summary.vias_added,
                    out.summary.route_ms
                );
                if let Some(ref r) = out.relax {
                    println!(
                        "GPU Relax [SDF+PBD]: {} verts, {} -> {} segs, {} vias, {} iters in {:.1} ms (crossings: {} -> {}, {} bridges)",
                        r.vertices,
                        r.segments_in,
                        r.segments_out,
                        r.vias,
                        r.iterations,
                        r.kernel_ms,
                        r.crossings_before_bridge,
                        r.crossings_after,
                        r.bridges_inserted
                    );
                }
                if let Some(ref d) = out.drc {
                    println!(
                        "KiCad DRC: {} violations, {} unconnected",
                        d.violation_count, d.unconnected_count
                    );
                    for (kind, count) in &d.by_type {
                        if matches!(
                            kind.as_str(),
                            "clearance"
                                | "hole_clearance"
                                | "hole_to_hole"
                                | "holes_co_located"
                                | "shorting_items"
                                | "tracks_crossing"
                                | "track_width"
                                | "drill_out_of_range"
                        ) {
                            println!("  {kind}: {count}");
                        }
                    }
                }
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
            let res = run_template_fanout(&board, &knobs);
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

            let tmp = std::env::temp_dir().join("pcbmaxxin-freeroute");
            let _ = std::fs::create_dir_all(&tmp);
            let dsn_path = tmp.join("board.dsn");
            let ses_path = tmp.join("board.ses");
            let _ = std::fs::remove_file(&ses_path);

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

        Cmd::RepairPlanes { board: path, output, knobs: knobs_path, stitch_nets } => {
            let mut board = Board::load(&path)?;
            let mut knobs = load_knobs(knobs_path.as_ref())?;
            if knobs_path.is_none() {
                knobs.infer_from_board(&board, &path);
            }
            let pcbmaxxin_pnr::ocean::RepairAdded { segments: added, vias: added_vias } =
                pcbmaxxin_pnr::ocean::repair_planes_with_stitches(&mut board, &path, &knobs, &stitch_nets)?;
            stage_rules(&path, &output)?;
            board.save(&output)?;
            let report = run_kicad_drc(&output)?;
            if cli.json {
                println!("{}", serde_json::json!({"added_segments":added,"added_vias":added_vias,"drc":report}));
            } else {
                println!("Added {added} plane bridge segments and {added_vias} vias. KiCad: {} violations, {} unconnected", report.violation_count, report.unconnected_count);
            }
        }
        Cmd::Couple { board: path, output, classes, rounds } => {
            use pcbmaxxin_pnr::ocean::negotiated::plan::couple;
            let (board, report) = couple(&Board::load(&path)?, &path, &classes, rounds)?;
            stage_rules(&path, &output)?;
            board.save(&output)?;
            print_coupled(cli.json, &report);
        }
        Cmd::Widen { board: path, output, nets } => {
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
            universes,
            pitch,
            shove_iters,
            place_seeds,
            gpu_wave,
            solver,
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
                if place_seeds != 0 || solver == Solver::Classic {
                    return Err("--quality needs fixed placement and negotiated routing".into());
                }
                if output.try_exists()? || output.extension().is_none_or(|s| s != "kicad_pcb") {
                    return Err("--quality needs a new .kicad_pcb output".into());
                }
                if let Some(path) = &render && (path.try_exists()? || path.extension().is_none_or(|s| s != "png")) {
                    return Err("--quality needs a new .png render path".into());
                }
                missing_rules(&board_path, &output)?;
            }
            let caching = checkpoint.is_some() || resume.is_some();
            if caching {
                if place_seeds != 0 || output.extension().is_none_or(|s| s != "kicad_pcb") || output.try_exists()? {
                    return Err("checkpoint routing needs fixed placement and a new .kicad_pcb output".into());
                }
                missing_rules(&board_path, &output)?;
                if checkpoint.iter().chain(&resume).any(|p| p.extension().is_none_or(|s| s != "pmx")) {
                    return Err("checkpoint paths must end in .pmx".into());
                }
                if let Some(path) = &checkpoint && path.try_exists()? {
                    return Err("--checkpoint needs a new file; the old checkpoint is never overwritten".into());
                }
                if let Some(path) = &render && (path.try_exists()? || path.extension().is_none_or(|s| s != "png")) {
                    return Err("checkpoint routing needs a new .png render path".into());
                }
            }
            let auto_feedback = auto_feedback || caching;
            let mut cached = None;
            if !plane_feedback.is_empty() && (place_seeds > 0 || escape_shift_mm.is_some()) {
                return Err("--plane-feedback needs the same placement as the reported board".into());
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
            let mut negotiated = match solver {
                Solver::Auto if auto_feedback || pair_gap.is_some() || !taper_class.is_empty() || !pair_class.is_empty() => true,
                Solver::Classic if !taper_class.is_empty() || !pair_class.is_empty() => {
                    return Err("--taper-class and --pair-class require negotiated routing".into());
                }
                Solver::Classic if pair_gap.is_some() => return Err("--pair-gap requires negotiated routing".into()),
                Solver::Classic if auto_feedback => return Err("--auto-feedback requires negotiated routing".into()),
                Solver::Auto => !gpu_wave,
                Solver::Classic => false,
                Solver::Negotiated if gpu_wave => return Err("--gpu-wave requires the classic engine".into()),
                Solver::Negotiated => true,
            };
            use pcbmaxxin_pnr::ocean::negotiated::{PlaneFeedback, Rules, Targets, plan::{Resolved, route_pairs}, route_project, widen};
            // The classic engine ignores net classes, so a project the
            // negotiated engine cannot read is an error, not a fallback.
            let resolved = negotiated
                .then(|| if taper_class.is_empty() {
                    Rules::for_project(&board,&knobs,&board_path,pitch,knobs_path.is_some())
                        .map(|rules| (rules, Targets::new()))
                } else {
                    Rules::for_tapered(&board,&knobs,&board_path,pitch,&taper_class)
                })
                .transpose()?;
            let started = std::time::Instant::now();
            let mut coupled = Vec::new();
            let mut targets = Targets::new();
            let mut summary: OceanSummary = if let Some((mut rules, wide)) = resolved {
                targets = wide;
                let mut feedback = PlaneFeedback::default();
                for report in &plane_feedback {
                    feedback.add_report(&std::fs::read_to_string(report)?)?;
                }
                if let Some(gap) = pair_gap {rules.refine_pairs(gap)?;}
                if let Some(snapshot) = plane_snapshot {
                    feedback.locate_islands(&Board::load(&snapshot)?, &rules);
                }
                eprintln!("[ocean] negotiated {rules:?}");
                if let Some(distance) = escape_shift_mm {
                    pcbmaxxin_pnr::ocean::negotiated::shift_passives(&mut board, &rules, &knobs, distance)?;
                }
                if quality {
                    let (summary, checked, compared) = pcbmaxxin_pnr::ocean::negotiated::quality::route(
                        &mut board, &rules, &board_path, rounds, &protect_net,
                    )?;
                    quality_report = Some(checked);
                    comparison = Some(compared);
                    summary
                } else if caching {
                    use pcbmaxxin_pnr::ocean::negotiated::checkpoint::{Options, route};
                    let options = Options {
                        rounds, pitch, explicit_knobs: knobs_path.is_some(), resume: resume.as_deref(),
                    };
                    let run = route(&mut board, &rules, &board_path, &knobs, options)?;
                    eprintln!("[checkpoint] {}", serde_json::to_string(&run.mode)?);
                    let summary = run.summary().clone();
                    cached = Some(run);
                    summary
                } else if !pair_class.is_empty() {
                    let ordinary = || {
                        let mut board = board.clone();
                        let summary = route_project(&mut board, &rules, rounds, &feedback, &board_path)?
                            .ok_or("unsupported layer stack or grid too large")?;
                        Ok((board, summary))
                    };
                    let resolved = Resolved { knobs: knobs.clone(), rules: rules.clone(), targets: targets.clone() };
                    let run = route_pairs(&board, &board_path, resolved, &pair_class, rounds, ordinary)?;
                    board = run.board;
                    coupled = run.pairs;
                    run.summary
                } else if auto_feedback {
                    pcbmaxxin_pnr::ocean::negotiated::route_automatic(
                        &mut board, &rules, rounds, &board_path, &knobs,
                    )?
                } else {
                    match route_project(&mut board, &rules, rounds, &feedback, &board_path)? {
                        Some(summary) => summary,
                        None if solver == Solver::Auto && taper_class.is_empty() && pair_class.is_empty() && escape_shift_mm.is_none() && plane_feedback.is_empty() && pair_gap.is_none() => {
                            eprintln!("[ocean] no negotiated solution available, using classic");
                            negotiated = false;
                            run_ocean_routing(&mut board, &knobs, universes, pitch, shove_iters, gpu_wave)
                        }
                        None => return Err("unsupported layer stack or grid too large".into()),
                    }
                }
            } else {
                if !plane_feedback.is_empty() {return Err("--plane-feedback requires negotiated routing".into());}
                if escape_shift_mm.is_some() {return Err("--escape-shift-mm requires negotiated routing".into());}
                run_ocean_routing(&mut board, &knobs, universes, pitch, shove_iters, gpu_wave)
            };
            let mut widened = Vec::new();
            if !targets.is_empty() {
                (board, widened) = widen(&board, &board_path, &targets)?;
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
                    Some(if drc { run_kicad_drc(&output)? } else { run.report.clone() })
                } else {
                    quality_report
                };
                if let (Some(file), Some(path)) = (image, render) { file.persist_noclobber(path)?; }
                if let (Some(run), Some(path)) = (&cached, checkpoint) { run.save(&path)?; }
                checked
            } else {
                stage_rules(&board_path, &output)?;
                board.save(&output)?;
                if let Some(path) = render { render_board_png(&board, &knobs, None, &path, 1600)?; }
                drc.then(|| run_kicad_drc(&output)).transpose()?
            };
            if cli.json {
                let mut data = serde_json::json!({"summary": summary, "metrics": metrics, "drc": report});
                if let Some(run) = cached { data["checkpoint"] = serde_json::to_value(run.mode)?; }
                if !coupled.is_empty() { data["coupled"] = serde_json::to_value(&coupled)?; }
                if !widened.is_empty() { data["widened"] = serde_json::to_value(&widened)?; }
                if let Some(q) = comparison { data["quality"] = serde_json::to_value(q)?; }
                println!("{data}");
                return Ok(());
            }
            println!(
                "Ocean {} ({} universes, best #{}, pitch {:.3} mm): {}/{} explicit copper goals connected | {} sig vias (+ {} pwr vias) | {} segs ({} bumps) | octilinear {:.1}% | s2 {:.0} ms, GPU shove {:.1} ms, total {:.0} ms",
                if negotiated { "negotiated" } else { "classic" },
                summary.universes,
                summary.best_universe,
                summary.coarse_pitch_mm,
                summary.routed_connections,
                summary.routed_connections + summary.failed_connections,
                summary.signal_vias,
                summary.power_vias,
                summary.total_segments,
                summary.bumps_inserted,
                metrics.octilinear_length_pct,
                summary.stage2_ms,
                summary.gpu_shove_ms,
                summary.total_ms,
            );
            if !coupled.is_empty() { print_coupled(false, &coupled); }
            if !widened.is_empty() { print_widened(false, &widened); }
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

        Cmd::CrossSection { board, layer, width_mm, gap_mm } => {
            let board=Board::load(&board)?;
            let stack=board.microstrip(&layer).ok_or("need outer copper, one dielectric with thickness and epsilon_r, and adjacent copper")?;
            let estimate=stack.estimate(width_mm,gap_mm)?;
            println!("{}",serde_json::to_string_pretty(&serde_json::json!({"stack":stack,"estimate":estimate,"width_mm":width_mm,"gap_mm":gap_mm,"assumption":"uniform bare microstrip over an ideal plane"}))?);
        }
        Cmd::Score { board, drc } => {
            let mut report = pcbmaxxin_pnr::ocean::negotiated::plan::score(&Board::load(&board)?);
            report["drc_checked"] = drc.into();
            if drc { report["drc"] = pcbmaxxin_pnr::drc::score_report(&board)?; }
            println!("{report}");
        }
        Cmd::Diff { before, after, drc } => {
            let mut report = pcbmaxxin_pnr::ocean::negotiated::plan::diff(&Board::load(&before)?, &Board::load(&after)?);
            report["drc_checked"] = drc.into();
            if drc { report["drc"] = pcbmaxxin_pnr::drc::compare(&before,&after)?; }
            println!("{report}");
        }
        Cmd::Explain { board, net, layers } => {
            println!("{}", pcbmaxxin_pnr::ocean::negotiated::plan::explain(&board, &net, &layers)?);
        }
        Cmd::Preview { board, spec, rounds, commit_output, .. } => {
            use pcbmaxxin_pnr::ocean::negotiated::plan::{PreviewSession, preview};
            if let Some(spec) = spec {
                println!("{}", serde_json::to_string_pretty(&preview(&board, &spec, rounds)?)?);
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
        Cmd::Plan { board, spec, output, rounds } => {
            use std::fs;
            if output.extension().and_then(|s| s.to_str()) != Some("kicad_pcb") || output.try_exists()? {
                return Err("plan requires a new .kicad_pcb output".into());
            }
            let tmp = std::env::temp_dir().join(format!("pcbmaxxin-plan-{}", std::process::id()));
            fs::create_dir(&tmp)?;
            let scratch = tmp.join("candidate.kicad_pcb");
            let result = (|| -> Result<_, Box<dyn std::error::Error>> {
                stage_rules(&board, &scratch)?;
                let (candidate, report) = pcbmaxxin_pnr::ocean::negotiated::plan::run(
                    &board, &spec, &scratch, rounds,
                )?;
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
            let _ = fs::remove_dir_all(&tmp);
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

        Cmd::Bench {
            boards,
            seeds,
            delaunay,
            pitch,
            relax_iters,
            drc,
        } => {
            let has_gpu = gpu_available();
            println!(
                "| Board | FPs / Pads / Nets | Orig HPWL | CPU Place ({seeds}s) | GPU Place ({seeds}s) | GPU HPWL | Route (conns / time) | DRC (viol / unconn) |"
            );
            println!("|---|---:|---:|---:|---:|---:|---:|---:|");

            let tmp_dir = std::env::temp_dir().join("pcbmaxxin-bench");
            let _ = std::fs::create_dir_all(&tmp_dir);

            for board_path in &boards {
                let name = board_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("board");
                let orig = Board::load(board_path)?;
                let mut knobs = Knobs::starter_from_board(&orig);
                knobs.route = single_class_knobs(board_path, None)?.route;
                if let Some(p) = pitch {
                    knobs.route.grid_pitch_mm = p;
                }
                let (m0, _) = evaluate_board(&orig, &knobs);

                let mut b_cpu = orig.clone();
                let s_cpu = run_placement(&mut b_cpu, &knobs, seeds, false)?;

                let (gpu_ms_str, gpu_hpwl_str) = if has_gpu {
                    let mut b_gpu = orig.clone();
                    let s_gpu = run_placement(&mut b_gpu, &knobs, seeds, true)?;
                    let (mg, _) = evaluate_board(&b_gpu, &knobs);
                    (
                        format!("{:.1} ms ({:.1}x)", s_gpu.solver_ms, s_cpu.solver_ms / s_gpu.solver_ms.max(0.01)),
                        format!("{:.1} mm", mg.hpwl_mm),
                    )
                } else {
                    ("n/a".into(), "n/a".into())
                };

                let mut b_route = orig.clone();
                b_route.strip_routes();
                let s_route = if delaunay {
                    run_delaunay_routing(&mut b_route, &knobs)?
                } else {
                    run_routing(&mut b_route, &knobs, has_gpu)?
                };
                if has_gpu && relax_iters > 0 {
                    let _ = run_trace_relaxation(&mut b_route, &knobs, relax_iters)?;
                }
                let drc_str = if drc {
                    let out_p = tmp_dir.join(format!("routed-{name}"));
                    stage_rules(board_path, &out_p)?;
                    b_route.save(&out_p)?;
                    match run_kicad_drc(&out_p) {
                        Ok(r) => format!("{} / {}", r.violation_count, r.unconnected_count),
                        Err(_) => "err".into(),
                    }
                } else {
                    "-".into()
                };

                println!(
                    "| `{name}` | {} / {} / {} | {:.1} mm | {:.1} ms | {} | {} | {}/{} ({:.0} ms) | {} |",
                    m0.footprint_count,
                    m0.pad_count,
                    m0.signal_net_count,
                    m0.hpwl_mm,
                    s_cpu.solver_ms,
                    gpu_ms_str,
                    gpu_hpwl_str,
                    s_route.routed_connections,
                    s_route.total_connections,
                    s_route.route_ms,
                    drc_str
                );
            }
        }
    }

    Ok(())
}
