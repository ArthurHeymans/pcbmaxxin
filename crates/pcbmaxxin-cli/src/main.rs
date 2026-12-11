use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use pcbmaxxin_core::{Board, Knobs, LayoutMetrics, evaluate_board, render_board_png};
use pcbmaxxin_gpu::gpu_available;
use pcbmaxxin_pnr::{
    DrcReport, PlaceSummary, RelaxSummary, RouteSummary, run_delaunay_routing, run_kicad_drc,
    run_placement, run_routing, run_trace_relaxation,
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

#[derive(Subcommand)]
enum Cmd {
    /// Inspect a KiCad board and optionally emit a starter knobs file
    Inspect {
        board: PathBuf,
        #[arg(long)]
        knobs: Option<PathBuf>,
        #[arg(long)]
        init_knobs: Option<PathBuf>,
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

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.cmd {
        Cmd::Inspect {
            board: board_path,
            knobs: knobs_path,
            init_knobs,
            render,
        } => {
            let board = Board::load(&board_path)?;
            let knobs = load_knobs(knobs_path.as_ref())?;
            let (metrics, cong) = evaluate_board(&board, &knobs);

            if let Some(out_k) = init_knobs {
                let starter = Knobs::starter_from_board(&board);
                starter.save(&out_k)?;
                if !cli.json {
                    println!(
                        "Wrote starter knobs ({} anchors) to {}",
                        starter.anchors.len(),
                        out_k.display()
                    );
                }
            }

            if let Some(png_path) = render {
                render_board_png(&board, &knobs, Some(&cong), &png_path, 1600)?;
            }

            let out = InspectOutput {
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
                    "Overlaps: {} pairs ({:.2} mm^2) | OOB: {} | Segments: {} ({:.1} mm) | Vias: {}",
                    out.metrics.overlapping_pairs,
                    out.metrics.overlap_area_mm2,
                    out.metrics.out_of_bounds_count,
                    out.metrics.routed_segment_count,
                    out.metrics.routed_length_mm,
                    out.metrics.via_count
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
            let mut knobs = load_knobs(knobs_path.as_ref())?;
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
