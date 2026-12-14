# pcbmaxxin

Experimental PCB placement and routing for KiCad (`.kicad_pcb`). The negotiated router runs on the CPU. CUDA accelerates placement and parts of the classic router. Always refill zones and review KiCad DRC before using a routed board.

## TODO

- Close `/A15` and resolve the four remaining thermal findings on the Neo6502 benchmark.
- Extend incremental routing beyond a single translated resistor or capacitor.
- Add a time budget for routing and report the best verified result available at the deadline.
- Benchmark GPU acceleration of detailed search against the CPU router at equal routing quality.

## Architecture

- **`pcbmaxxin-core`**: Lossless KiCad 8/9/10 S-expression parser & writer, `Board` IR, declarative `Knobs` (`pcbmaxxin.toml`), layout metrics, and PNG layer/ratsnest/congestion renderer.
- **`pcbmaxxin-gpu`**: Optional CUDA backend (`--features gpu`, via `cudarc` dynamic loading) for batched multi-seed analytical placement and 3D grid PathFinder wavefront routing.
- **`pcbmaxxin-pnr`**: CPU/GPU placement engine + deterministic overlap legalizer, RUDY congestion estimator, 3D grid PathFinder router, and `kicad-cli pcb drc` integration.
- **`pcbmaxxin-cli`**: Command-line interface including `inspect`, `place`, `route`, `preview`, `plan`, `ocean`, `repair-planes`, `render` and `drc`.

## Verified routing plans

Use `plan` to reroute named nets without discarding the rest of the board. This opt-in solver needs `kicad-cli` and a **new output filename**. It compares refilled input and output in a scratch project. It refuses to publish a candidate with any opens, new errors, new dangling tracks or vias, or an unmet plan constraint. An existing board error can remain. Review the JSON report and the board before manufacturing.

For example, save this as `usb.json` for the KiCad 10.0.8 StickHub demo:

```json
{
  "remaining": "keep",
  "tasks": [{
    "route": {
      "kind": "pair", "nets": ["/U6D+", "/U6D-"],
      "gap_mm": 0.15, "max_skew_mm": 0.20, "min_parallel_percent": 55
    },
    "max_vias": 1,
    "reference": {"net": "GND", "min_percent": 70}
  }]
}
```

```sh
cargo build --release
./target/release/pcbmaxxin plan "$DEMOS/stickhub/StickHub.kicad_pcb" \
  --spec usb.json -o usb-routed.kicad_pcb
```

`remaining` is required. `keep` preserves unselected track, arc and via records. `route` strips the original routing and negotiates unlisted nets after the named tasks. Tasks run in order, and each accepted group is fixed copper for the next. Use exact net names, once per plan. Selected locked copper and boards with teardrop zones are rejected. Keep the original project for editing: this exports the board and rule files, not a complete schematic project. Refill zones after opening the result.

Each task has one `route` object:

| Kind | Required fields besides `kind` | Behavior |
|---|---|---|
| `signal` | `net` | Route the pin tree for one signal. |
| `power` | `net` | Route a tree or connect terminals to an inner pour. No current or temperature model. |
| `bus` | `nets`, `max_skew_mm` | Negotiate at least two two-terminal nets; try adding length to short members. |
| `pair` | `nets`, `gap_mm`, `max_skew_mm` | Search two tips together on the common trunk with simultaneous layer changes. Route branches separately. `gap_mm` is a target, **not** a constant-spacing guarantee. |

Optional task fields are `width_mm`, `via` as `[diameter_mm, drill_mm]`, `layers` as a list of permitted track layers, `max_vias` per member and `reference` as above. Through vias span the stack. The pair's optional `min_parallel_percent` uses the inspector's fixed 0.30 mm edge-gap threshold, not `gap_mm`. Skew compares total planar track lengths, including branches. Reference coverage samples adjacent refilled polygons per member. These checks do not establish impedance, propagation delay, crosstalk or continuous return paths.

With `remaining: "route"`, set `shift_mm` to a positive distance up to 1 mm to allow one placement retry after a failed fixed-placement attempt. Only the existing escape planner's eligible small R/C parts can move. Check the `moved` list. Automatic plane repair is restricted to whole-board plans with an empty task list. No component moves in `keep` mode.

The optional top-level `guide` is `direct` by default. `cpu` and `cuda` try 12-cell coarse corridors for individual point-to-point jobs before detailed negotiation. If guidance leaves a group incomplete, the solver retries without those seeds. `guided_routes` counts seeds used in accepted attempts, not the number of final paths that stayed inside a corridor. CUDA requires a GPU build and runtime. It can cost more than CPU routing. `--rounds` bounds each negotiation, not total time. `verified_seconds` includes both KiCad checks and retries; `routing_seconds` excludes verification and the failed fixed-placement attempt.

See [the plan regression checks](benchmarks/README.md#verified-plans) for pinned examples and independent output checks.

### Local previews

```sh
./target/release/pcbmaxxin preview board.kicad_pcb --spec usb.json
# One complete JSON plan per line. Each response is one line of JSON.
./target/release/pcbmaxxin preview board.kicad_pcb --stream < plans.jsonl
```

`preview` never exports a board. It reports `verified: false` even when the local checks pass. It checks explicit named groups against a geometric copper model, not the complete KiCad rule set. It does not refill pours, verify reference coverage, repair planes or move parts. The unlisted remainder uses the normal grid checks. Preview can accept a layout that fails KiCad or differs from a later verified retry. Use `plan` for the final board.

A stream keeps the initial board snapshot. Restart after changing input files. Changed project or custom rule files invalidate the session. A rejected request leaves the previous successful preview intact. `reused_groups` counts unchanged leading tasks with the same initial obstacles and guide. Changing which nets are retained invalidates the whole prefix in `keep` mode. In `route` mode the unlisted remainder is always solved again. No cached preview is used by `plan`.

`stages_seconds` totals grid construction, retained copper stamping (`freeze`), search, emission including optional ribbon fitting, local checks, KiCad checks including scratch I/O, and plane repair including its own checks. The fields exclude some overhead such as parsing and cloning, and may include work on failed attempts. Use `verified_seconds` for the complete plan, or `preview_seconds` for a local request.

### Gap and delay constraints

For an explicit pair, `equal_vias: true` requires equal total via counts. The optional `ribbon` object fits symmetric offsets on straight parallel spans and matched 45° bends after joint routing. It intersects the offset lines at a bend and checks the resulting skew before accepting an edit. It does not guarantee a constant gap around every corner, via or breakout. For example, inside a pair's `route` object:

```json
{
  "kind": "pair", "nets": ["/CM5/ETH_PI.TRD3_P", "/CM5/ETH_PI.TRD3_N"],
  "gap_mm": 0.20, "max_skew_mm": 0.2, "equal_vias": true,
  "ribbon": {"tolerance_mm": 0.001, "min_percent": 50, "max_uncoupled_mm": 21}
}
```

`coupled_percent` counts same-layer projected parallel overlap within `gap_mm ± tolerance_mm`, weighted by total length. `max_uncoupled_mm` caps the total copper outside that band on each leg. This is separate from the inspector's broader `parallel_percent`. A failed constraint rejects the candidate.

A two-terminal pair or bus may supply `timing` on the **task**, alongside `route`. Example using illustrative rates, not a measured stackup:

```json
{
  "route": {"kind": "bus", "nets": ["Net-(P4-P1)", "Net-(U1B-K)"], "max_skew_mm": 2},
  "width_mm": 0.25, "via": [0.7, 0.3],
  "timing": {"ps_per_mm": {"F.Cu": 6.2, "B.Cu": 6.7}, "via_ps": 8,
             "package_ps": {"Net-(P4-P1)": 8}, "max_skew_ps": 0.3}
}
```

Delay is the sum of track length times the rate on each used layer, a fixed delay per via and an optional package delay per member. Missing layer rates and branched timed members are errors. The tuner tries to match this delay on an existing layer. Both `max_skew_mm` and `max_skew_ps` still apply on exported copper. The model does not extract impedance, simulate reflections or infer stackup properties.

### Outer microstrip and return checks

```sh
./target/release/pcbmaxxin cross-section "$DEMOS/cm5_minima/CM5_MINIMA_3.kicad_pcb" \
    --layer F.Cu --width-mm 0.13 --gap-mm 0.20
```

Omit `--gap-mm` for single-ended impedance. The solver reads copper thickness, height to the next copper layer and relative permittivity from the KiCad stackup. It solves the two-dimensional electrostatic problem in air and in the substrate. For a pair it uses odd-mode symmetry and reports twice the odd-mode impedance. Mesh refinement above 3% is a failure, not a bound on physical accuracy. Only a bare, rectangular outer microstrip above an ideal plane with one homogeneous dielectric is modeled. Solder mask, nearby copper, etch profile, dispersion, discontinuities and losses are not included.

This example runs on the CM5 demo. The numbers are test constraints, not interface specifications:

```json
{
  "remaining": "keep",
  "tasks": [{
    "route": {"kind": "pair", "nets": ["/CM5/ETH_PI.TRD0_P", "/CM5/ETH_PI.TRD0_N"],
      "gap_mm": 0.20, "max_skew_mm": 0.2,
      "ribbon": {"tolerance_mm": 0.001, "min_percent": 48}},
    "microstrip": {"target_ohm": 100, "tolerance_percent": 5, "min_layer_reference_percent": 70},
    "reference": {"net": "GND", "min_percent": 95, "anchored": true,
      "max_unbacked_segment_mm": 0.5, "max_return_via_mm": 1}
  }]
}
```

`microstrip` checks a nominal cross section on each used layer, using the routed width and the specified pair gap. It requires a uniform width on each layer, positive anchored reference coverage on every used layer of each member (`min_layer_reference_percent`), and for pairs a positive ribbon coverage constraint. Net-wide `min_percent` is a separate check. It does not apply the nominal impedance to uncoupled sections or replace the supplied timing model. `anchored` counts only refilled islands that reach a reference pad in the copper graph. Arc-only and edge-only connections can be missed. `max_unbacked_segment_mm` applies to the longest sampled interruption on one straight segment. `max_unbacked_region_mm` joins adjacent interruptions across bends at coincident same-layer endpoints, including all arms at a branch. It does not join across vias. `max_return_via_mm` implies anchored coverage. At each signal via it requires a nearby reference through via contacting all reference islands seen at the launches. A transition that stays on the same reference island reports zero distance. The same distance bounds the walk out of the antipad. Ambiguous branches or missing contacts fail the check. These checks are conservative geometry tests, not a field solution for the actual return current.

## Ocean checkpoints

Use a new `.pmx` file for each saved result. Both options imply negotiated `--auto-feedback`. Use the same binary, round limit, pitch, knobs and project rules when resuming.

```sh
pcbmaxxin ocean board.kicad_pcb --rounds 400 --checkpoint first.pmx -o first.kicad_pcb
# Edit the original input, not the routed export.
pcbmaxxin ocean board.kicad_pcb --rounds 400 --resume first.pmx \
  --checkpoint second.pmx -o second.kicad_pcb
```

A checkpoint stores the router's tracks, through vias, footprint origins, summary and compatibility fingerprints, not an editable project or a paused search. Treat it as a private local cache. The checksum detects corruption, not forgery. Keep the original `.kicad_pcb`, `.kicad_pro` and `.kicad_dru` files. KiCad must be available even on a cache hit.

- **Exact reuse:** Ocean installs the copper on the current input and checks a fresh refill against the saved findings. This can reproduce a partial route, including its opens. It does not improve the route. Inspect `drc` before using the output.
- **Translation:** On a fully connected route, Ocean can move the two free track ends of one unlocked, unanchored two-pad SMD resistor or capacitor. Move at most 1 mm along an axis or diagonal, without rotating. Each pad needs a single unambiguous attachment on its own layer. Ocean rechecks both the prior and edited boards and requires zero opens and no new findings. Existing library and reference text warnings may move with the part.
- **Cold fallback:** An incompatible or corrupt cache, changed rules or netlist, unsupported edit or failed reuse check triggers ordinary routing. This includes unrelated formatting or UUID changes on a KiCad resave. Cold routing may itself leave opens or errors. `--json` reports `checkpoint` as `"cold"`, `"exact"`, `{"translated":"R2"}` or `{"fallback":"reason"}` and includes the fresh DRC counts.

Checkpoint runs require a new `.kicad_pcb` output. Do not combine them with automatic placement, escape shifting, pair refinement, classic routing or external plane feedback. A new build invalidates the cache.

## Ocean routing

```bash
cargo build --release --features pcbmaxxin-cli/gpu
./target/release/pcbmaxxin ocean input.kicad_pcb -o routed.kicad_pcb \
  --pitch 0.25 --universes 16 --shove-iters 360 --drc --json
```

Ocean strips existing tracks and vias. Use a separate output path. The default `--solver auto` selects one of two engines:

- `negotiated` for boards with internal signal or power layers. CPU search reserves wires on their own layers and through drills across the stack. Nets compete for space during search. Each round charges more for cells with repeated conflicts. The final pass only accepts uncontested paths. `--rounds` sets the search limit, default 160. `--pitch` is an upper bound on the fine grid, not a promise of that exact spacing.
- `classic` otherwise, or with `--gpu-wave`. In auto mode, Ocean also falls back to classic when the negotiated grid cannot produce a solution and no placement shift was requested. An incomplete route is still a solution, not a reason to switch engines. Rayon evaluates coarse routes, and CUDA handles shove when available. `--universes` and `--shove-iters` apply here. This engine can remove a route to eliminate a short.

The negotiated engine selects a single width and through-via geometry for the board. It can reuse the smallest dimensions seen on input, bounded by project fabrication limits. It does not copy input routes. When inferring dimensions it can distinguish net clearances, use local SMD pad overrides and enter covered jumper lands through overlapping plated contacts. Unsupported class selectors fall back to the largest clearance. See [the class limits](benchmarks/README.md#cross-board-checks-and-pair-geometry). Supply `--knobs` to choose dimensions explicitly. Review net classes, current capacity, via construction, return paths, timing and differential pairs separately. A passing DRC is not a fabrication or signal integrity review.

For interleaved differential pads against a board edge, negotiated routing tries staggered vias to leave the intervening pad a way out. Ordinary maze search remains the fallback. `ocean --pair-gap 0.15` opts into a separate geometry refinement pass. It tries rerouting one leg alongside the other at the requested edge gap in millimeters, subject to project clearance. It also tries reversing the order of a straight run and a diagonal between fixed endpoints. It accepts a change only when the longer leg, length mismatch, via count, via imbalance and parallel overlap do not regress. This is a geometric preference, not impedance control. `--json inspect` includes per-pair measurements. `inspect --reference-net GND` also samples adjacent saved fills when JSON output is enabled. Refill the zones first.

`repair-planes` can add tracks and through vias to join copper islands after a KiCad refill. For a congested board, `ocean --rounds 400 --auto-feedback` reuses the initial negotiation while KiCad finds disconnected plane islands. After up to two plane-feedback passes, Ocean tries to reconnect missing pin branches by rerouting nearby track sections. It tries rectangular windows first. For remaining opens it follows a provisional route and widens the editable area where tracks or vias compete for space. It keeps a local edit only if KiCad reports fewer opens, no increase on any net and no new violations. This requires `kicad-cli` and includes plane repair. Without `--auto-feedback`, the same round budget runs the router alone. Supply `--plane-feedback report.json` to add explicit connections from a previous KiCad DRC report for that same placement. Repeat the flag to combine reports. This pass can use up to 220 more rounds. See [the benchmark instructions](benchmarks/README.md) for a reproducible check.

Placement stays fixed unless requested. With `--solver negotiated --escape-shift-mm 0.30`, Ocean can move small unlocked two-pad R/C parts near an IC if it finds no path to a legal via before routing. It checks the resulting escape access, board bounds and overlaps, and reports the references and new coordinates on stderr. Review placement and silkscreen changes before accepting the result.

`summary.routed_connections` counts explicit routing goals met by emitted copper. It is not a KiCad ratsnest count. This graph models through vias, pads and straight tracks, not filled zone islands or all KiCad rules. Always check `drc.unconnected_count` and `drc.by_type` after zone refill. Neither percentage routed nor zero clearance errors alone establishes a complete board.

See [the routing checks](benchmarks/README.md) for pinned inputs and the pass criteria.

## Project rules and output safety

Use a new board name in a writable directory. `place`, `route`, `fanout`, `freeroute`, `ocean` and `repair-planes` copy the input's `.kicad_pro` and `.kicad_dru` alongside the output. An existing rule file must match the input byte for byte. An extra rule file is also a conflict. The board itself can still be overwritten. These files do not constitute a complete copy of the schematic project.

`route`, `fanout` and `freeroute` use a single geometry. They take preferred dimensions from the Default class and reserve the largest class clearance. They reject explicit dimensions below supported project minima. This does not implement custom rules or guarantee legal routing. `--drc` prints findings; it does not turn them into a failing process status. Use the independent benchmark for pass/fail checks.

## Quick Start

```bash
# Inspect a KiCad board and generate a starter knobs file
cargo run --release -- inspect board.kicad_pcb --init-knobs pcbmaxxin.toml

# Run multi-seed placement (CPU or RTX GPU with --features gpu)
cargo run --release --features gpu -- place board.kicad_pcb -o placed.kicad_pcb --knobs pcbmaxxin.toml --seeds 128 --gpu --render placed.png

# Route at fixed placement, then refill and verify with kicad-cli DRC
cargo run --release -- ocean placed.kicad_pcb -o routed.kicad_pcb \
  --solver negotiated --auto-feedback --drc --render routed.png
```
