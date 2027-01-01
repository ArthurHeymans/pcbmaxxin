# pcbmaxxin

Experimental PCB placement and routing for KiCad (`.kicad_pcb`). The router runs on the CPU, on several threads. CUDA accelerates placement and optional coarse guidance. Always refill zones and review KiCad DRC before using a routed board.

## TODO

- Extend incremental routing beyond a single translated resistor or capacitor.
- Add a time budget for routing and report the best verified result available at the deadline.
- Benchmark GPU acceleration of detailed search against the CPU router at equal routing quality.

## Architecture

- **`pcbmaxxin-core`**: Lossless KiCad 8/9/10 S-expression parser & writer, `Board` IR, declarative `Knobs` (`pcbmaxxin.toml`), layout metrics, and PNG layer/ratsnest/congestion renderer.
- **`pcbmaxxin-gpu`**: Optional CUDA backend (`--features gpu`, via `cudarc` dynamic loading) for batched multi-seed analytical placement and coarse CUDA wavefront guidance.
- **`pcbmaxxin-pnr`**: CPU/GPU placement engine + deterministic overlap legalizer, RUDY congestion estimator, negotiated 3D grid PathFinder router, and `kicad-cli pcb drc` integration.
- **`pcbmaxxin-cli`**: Command-line interface including `inspect`, `place`, `preview`, `plan`, `ocean`, `repair-planes`, `render` and `drc`.

## Agent routing loop

Start with a routed board. `score`, `diff` and `explain` write JSON without needing `--json`.

```sh
pcbmaxxin score board.kicad_pcb --drc
pcbmaxxin explain board.kicad_pcb --net /A15 --layers F.Cu,B.Cu
pcbmaxxin preview board.kicad_pcb --stream --commit-output candidate.kicad_pcb
pcbmaxxin diff board.kicad_pcb candidate.kicad_pcb --drc
```

`score` reports straight track length, segment count, via count and bends per net. A bend is a non-collinear joint between exactly two track endpoints on one layer. `diff` reports changes from the first board to the second. It compares records by net name, layer, dimensions and nanometre coordinates, including via kind and layer span. Reversing a segment does not count as a change. Splitting it does. Neither command measures arcs or pours. `--drc` adds fresh KiCad checks in scratch projects, including per-net opens and added, removed and new blocking findings in `diff`. `drc_checked` records whether KiCad ran. `verified: true` is reserved for an accepted routing plan, not an inventory.

`explain` reports whether each pin branch was already connected by explicit copper (`connected_by_tracks`, excluding pours and arcs, `null` for nets with unsupported via spans). It then removes the target net in memory and probes its terminal branches independently using inferred dimensions. `clear` means a path was found with retained copper fixed. `crosses_copper` means the search only succeeded when allowed to cross retained copper at a penalty. `blockers` ranks the nets encountered on that relaxed path by distinct conflicting grid cells plus conflicting steps (`conflicting_cells`, `conflicting_steps`), with example coordinates (cell centers and step midpoints), branch indices and layer. `through_drill` denotes a proposed drill site, not a physical layer. `no_probe_path` can mean a static obstacle, layer restriction or exhausted search. These are diagnostic hints, not proof a net must move or that all branches route together. The probe does not replay a failed plan's custom constraints.

### Stream operations

Pass one JSON object per line. Each apply is a **complete plan against the original board**, not a patch to the last plan. Plain plans still work. For example, on KiCad's ECC83 demo:

```jsonl
{"op":"score"}
{"op":"apply","plan":{"remaining":"keep","tasks":[{"route":{"kind":"signal","net":"Net-(P4-P1)"},"prefer_layers":["B.Cu"],"via_cost":400,"width_mm":0.3}]}}
{"op":"diff"}
{"op":"verify","revision":1}
{"op":"commit","revision":1}
```

Every stream response has `ok`, `verified` and `revision`. A failed request includes `error` and leaves the revision unchanged. Incomplete negotiation also returns `blocked` with the net, missing branch indices, conflict count and dimensions. `blocked.probe` diagnoses up to four missing branches using the failed task's dimensions, access points and provisional neighboring paths. It is `null` when all paths exist but conflict. Probes search branches independently: they do not enforce pair coupling, guide seeds or post-route constraints such as `max_vias`.

`suggested_request` is a different comparison: it inspects the last accepted state with inferred rules, not the rejected copper. `score` and `explain` inspect the current candidate. `diff` compares it with the original.

`{"op":"rollback"}` restores the preceding successful preview, or the original if there is no earlier preview in memory. Only one previous preview is retained. Rollback advances the revision. `verify` and `commit` require the current revision and recheck the exact preview against KiCad and plan constraints, without rerouting or moving parts. A failed verification leaves the candidate available for inspection or rollback. Only `commit` can write a board, and only to a new path authorized with `--commit-output` at startup. No output file path is accepted from the stream. Restart the stream after editing the board or project files. A commit holds an exclusive `.pmx-commit.lock` file beside its destination; if a process crashes, remove that file only after confirming no writer is active.

### Explore repairs without changing the board

For an open signal, start with `score --drc`, then send `explore` to `preview --stream`. The router chooses sets of neighboring nets to try. For example:

```jsonl
{"op":"explore","net":"/DATA","max_movable_nets":12,"candidates":1,"budget_ms":30000}
```

Start without coordinates. By default the box covers the target pad centers plus 2.5 mm on each side, rounded out to 2 mm boundaries. Set `region_mm: [left, top, right, bottom]` to supply a different box. A small change to a boundary can leave a track fixed or make it movable. Use `allowed_nets` to limit the neighbors to an explicit list. An empty list keeps all existing copper fixed. Automatic selection skips recognized differential pairs and common rail names. This is a heuristic, not electrical classification. Inspect the proposed edits before applying them.

`explore` never selects a preview, advances the revision or writes a board. `ok: true` means the search ran. If `candidates` is empty, inspect `attempts` and `timed_out`. Otherwise compare each candidate's `diff` against the current revision. **Send the chosen candidate's `request` object unchanged as the next line** to rerun that repair. Check that the replay reports the same `geometry_id`, a hash of the normalized straight tracks and vias, then use the resulting revision for `verify` or `commit`. The request includes a `revision` guard. If verification fails, inspect the findings and roll back. Rollback advances the revision, so run `explore` again or explicitly update the guard after confirming that the source copper is unchanged.

`max_movable_nets` is a per-trial cap of 0 to 32. `candidates` is a limit of 1 to 16 distinct local results, not a promise of that many solutions. Search stops after a batch reaches the requested count, runs out of trials or reaches the deadline. It ranks the results found so far by fewer missing target connections, fewer original records removed, fewer vias and shorter tracks. Request more than one candidate to compare alternatives. All trials share one cooperative `budget_ms` of 1 to 60000 ms. Completed candidates survive a timeout. Replay and KiCad checks take separate time. A preview with zero missing connections can still fail after zone refill.

### Repair one signal inside a rectangle

Unlike `apply`, `repair` starts from the **current revision**. Use `explain` to choose a region containing a contact on each side of an explicit gap. First omit `movable_nets` to keep all existing copper. If blocked, try a short list of neighbors:

```jsonl
{"op":"repair","net":"/A15","region_mm":[120,90,160,112],"movable_nets":["/A14","/A13","/SWCLK"],"preserve_outside":true,"budget_ms":2000}
```

This is a search request, not a known solution to `/A15`. `region_mm` is `[left, top, right, bottom]` in board coordinates. `preserve_outside` must be true. The cooperative budget is 1 to 60000 ms and includes preview construction, not a later KiCad check. A non-interruptible step such as parsing can delay the response. A late candidate is discarded.

Ocean tries a bridge with fixed copper, then releases only the copper crossed by a provisional guide, then tries all eligible copper. Set `strategy` to `fixed`, `blockers` or `window` to run only that step. Optional `via_cost` sets the layer change cost for the entire repair group, from 1 to 10000. It stops at the first locally accepted repair. It can remove only unlocked, straight segments and through vias on the named neighbors that fit entirely inside the rectangle, match the inferred routing width or via dimensions, and lie on a routing layer. Even the trace and via edges must fit. A track crossing the boundary stays fixed in its entirety. Existing target tracks, target vias, arcs, pads and zone definitions are fixed. New tracks and through vias must fit inside the rectangle. Participating nets with routed arcs are unsupported. Commit copies KiCad's checked zone fill polygons by zone identity, so derived fills can change outside the rectangle. Ambiguous zone identities prevent publication.

The preview checks explicit connectivity, not pour connectivity. Use signal nets with through vias only, not plane connections. The target needs contacts on two disconnected pad-bearing components inside the window, such as pad centers or track endpoints. `missing_before` and `missing_after` count how many joins the target still needs across the board, not the number of KiCad findings. Up to 32 neighboring nets are allowed. The solver uses inferred dimensions and the stream's round limit. Existing task constraints still apply. Boards with generated teardrop zones are unsupported.

On success, compare `diff` in the reply with the **previous** revision. The separate `diff` operation still compares against the original input. `attempts` lists the strategies tried, branch counts and any blocked nets. A rejected request leaves the revision unchanged. Roll back or restart before `apply` to avoid discarding a repair. Further `repair` operations can work on the new revision. `verify` and `commit` require zero opens on the **whole board**, no new KiCad findings versus the input, and all inherited plan constraints. A local preview is never a manufacturing sign-off.

### Refine newly isolated copper

If `verify` reports new `isolated_copper` findings after a regional repair, keep that preview selected. For a repair at revision 1:

```jsonl
{"op":"refine_zones","revision":1,"budget_ms":60000}
{"op":"verify","revision":2}
```

Send `verify` only if refinement succeeded, using the returned revision. `refine_zones` runs KiCad on the original, the repair and a proposed edit in a scratch project. It can restore a displaced via or track span, adjust a bend or change layers along a short span. It edits only the last repair's generated tracks and vias, inside the same rectangle. Zone outlines, settings and retained copper stay fixed. It targets small single-layer zones with a single fill polygon, not arbitrary plane splits or thermal reliefs.

The proposed edit must preserve connectivity and inherited plan constraints, close all opens and introduce no KiCad findings versus the input. Success selects a new preview with `verified: false`, a geometry ID and a `diff` against the previous revision. The `attempts` list records each matched zone's net, layer, anchor and proposed edit. `shared_edit` means an earlier edit also covered that location. `rollback` restores the unrefined repair. Failure, a stale revision or an expired budget leaves the session unchanged. `budget_ms` is 1 to 60000 ms and cooperative: an in-progress KiCad run can delay the reply. Only `commit` writes a board, after rechecking the selected revision.

## Verified routing plans

Use `plan` to reroute named nets without discarding the rest of the board. This opt-in solver needs `kicad-cli` and a **new output filename**. It compares refilled input and output in a scratch project. It refuses to publish a candidate with any opens, new errors, new isolated copper, new dangling tracks or vias, or an unmet plan constraint. When `remaining` reroutes the unlisted nets, a rejected candidate gets one more attempt with those nets in reverse order. An existing board error can remain. If the input has no tracks, arcs or vias, any `isolated_copper` finding blocks publication. On a partly routed input, existing islands are allowed only on nets that had no opens in the input refill. If KiCad cannot identify an open net, the check allows no islands. Review the JSON report and the board before manufacturing.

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

`remaining` is required. `keep` preserves unselected track, arc and via records. `route` strips the original routing and negotiates unlisted nets after the named tasks. Tasks run in order, and each accepted group is fixed copper for the next. If a refill shows that a new track cut a pour apart, a plan with `keep` or `route_except` reserves a strip from the stranded copper to the nearest via or plated pad of that net and routes again. For a starved thermal it reserves room around the pad. It tries up to eight times. Crossing a reserve costs more but is not forbidden, so the plan can still fail. KiCad has the last word as before. Use exact net names, once per plan. Selected locked copper and boards with teardrop zones are rejected. Keep the original project for editing: this exports the board and rule files, not a complete schematic project. Refill zones after opening the result.

Use `"remaining": {"route_except": ["M2_3V3", "+5V"]}` to leave named nets in place while rerouting the rest. The [CM5 example](benchmarks/cm5-preserve.json) keeps the tracks, arcs and vias of 49 nets, including the supplies and all 18 routed pairs. It retains U702's M.2 buck output, switch node, feedback and enable, plus U701's USB switch current-limit trace.

```sh
pcbmaxxin plan "$DEMOS/cm5_minima/CM5_MINIMA_3.kicad_pcb" \
  --spec benchmarks/cm5-preserve.json -o cm5-rerouted.kicad_pcb
```

Each exception needs existing track, arc or via copper. The router retains all those records on each named net, not just its widest traces. It routes named tasks first, then all other unlisted nets. Exceptions cannot be tasks, stitching targets or movable neighbors. Placement shifts are disabled. `preserved_nets` lists the exceptions. `route_except` rejects increases in KiCad findings after refill, including warnings, by type, item description and location. KiCad reports isolated copper at the zone corner, so one island can replace another in the same zone undetected. Neither the pour shapes nor the return paths are frozen.

Optional `stitch_nets` lets `plan` try through vias on the listed remainder nets after all opens close. The report counts accepted additions in `stitch_vias`. This uses the same [floating-fill repair](#ocean-routing) as `repair-planes`, without running general plane or thermal repair on preserved copper. Omit `stitch_nets` for previews, which cannot refill. Stitching requires through vias. The plan reserves retained arcs as obstacles.

**Do not use the CM5 example as a recommended layout.** It reroutes GND and retains none of the 279 original GND via positions. On KiCad 10.0.8, 26 of 40 pair vias originally had a GND via within 1 mm, compared with only 5 after routing. Adding GND to `route_except` and removing `stitch_nets` left four GND opens after 160 rounds. The narrower [sideband case](benchmarks/README.md#verified-plans) keeps the original ground vias and changes only five control nets. Check return paths at each transition. Unlisted power feeds can also reroute at signal width. A verified plan does not establish current capacity or signal integrity.

To let neighboring nets move together, use a task such as `{"route":{"kind":"group","nets":["/A15","/A14","/A13"]}}`. This releases each entire named net, not just its obstructing span. Use the exact net names reported by `score`. With older exports containing unescaped backslashes in net names, re-save a copy in KiCad first.

Optional **task preferences** steer search without relaxing any hard limits. Higher integer `priority` goes first (default 0, stable ties); task results and cache prefixes use that order. `prefer_layers` adds five cost units per planar step on other layers. `via_cost` sets the search price of a layer change (1 to 10000; a straight step costs 10). `corridor_mm: [left, top, right, bottom]` seeds a five-unit congestion penalty outside the rectangle for direct, non-pair negotiation. Preferences are not guarantees. Use `layers` and `max_vias` for hard constraints. In `keep` mode, include all nets allowed to change in the plan; all other copper remains fixed.

Each task has one `route` object:

| Kind | Required fields besides `kind` | Behavior |
|---|---|---|
| `signal` | `net` | Route the pin tree for one signal. |
| `power` | `net` | Route a tree or connect terminals to an inner pour. Optional `max_track_squares` for a two-pad feed without pours. No current or temperature model. |
| `group` | `nets` | Negotiate two or more signals together, including multi-terminal trees. No length matching. |
| `bus` | `nets`, `max_skew_mm` | Negotiate at least two two-terminal nets; try adding length to short members. |
| `pair` | `nets`, `gap_mm`, `max_skew_mm` | Search two tips together on the common trunk with simultaneous layer changes. Route branches separately. `gap_mm` is a target, **not** a constant-spacing guarantee. |

For a single power feed, set a trace budget alongside the width. For example, this task keeps StickHub's host supply off the signal-width default:

```json
{"route":{"kind":"power","net":"Net-(J1-Pin_1)","max_track_squares":25},"width_mm":0.6,"max_vias":1}
```

The limit checks `track_squares`, the sum of each routed segment's length divided by its width. Multiply by the sheet resistance for a first-order trace resistance estimate if the layers have the same copper thickness. It excludes via barrels, pads, junctions and the return path. Use separate via limits. The example allows 15 mm at 0.6 mm width. This is a geometric regression budget, not a current rating. A missing trace, a pour or a net with other than two pads cannot pass this check.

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

A plain preview or `apply` never exports a board. It reports `verified: false` even when the local checks pass. It checks explicit named groups against a geometric copper model, not the complete KiCad rule set. It does not refill pours, verify reference coverage, repair planes or move parts. The unlisted remainder uses the normal grid checks. Preview can accept a layout that fails KiCad or differs from a later verified retry. Use `plan` for the final board.

A stream keeps the initial board snapshot. Restart after changing input files. Changed project or custom rule files invalidate the session. A rejected request leaves the previous successful preview intact. `reused_groups` counts unchanged leading tasks with the same initial obstacles and guide. Changing which nets are retained invalidates the whole prefix in `keep` and `route_except` modes. In `route` mode the unlisted remainder is always solved again. No cached preview is used by `plan`.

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

Checkpoint runs require a new `.kicad_pcb` output. Do not combine them with automatic placement, escape shifting, pair refinement or external plane feedback. A new build invalidates the cache.

## Ocean routing

```bash
cargo build --release
./target/release/pcbmaxxin ocean input.kicad_pcb -o routed.kicad_pcb \
  --pitch 0.25 --drc --json
```

Ocean strips existing tracks and vias. Use a separate output path. It negotiates the whole board: the search reserves wires on their own layers and through drills across the stack, and nets compete for space. Each round charges more for cells with repeated conflicts. The final pass only accepts uncontested paths. Rounds with many nets search up to 16 of them at once on up to eight threads. The result does not depend on the number of threads. `--rounds` sets the search limit, default 160. When 30 rounds in a row change neither the conflict count nor the total of competing nets and missing branches, the search skips ahead to the restart at round 160, or stops if that is past or beyond the limit. Feedback passes have no restart, so they stop. `--pitch` is an upper bound on the fine grid, not a promise of that exact spacing. Large boards search longer: above 8 million grid cells, the expansion limit of one search and the state limit of one joint pair search grow with the grid, up to about 2.7 million and 6 million at 16 million cells.

An incomplete route is still a result. Check `failed_connections`. Ocean fails without writing a board if the layer stack is unsupported, the grid would be too large or conflicts remain after the final pass.

When inferring dimensions, Ocean accepts class track widths narrower than Default, subject to board minima. It keeps conservative clearance and via dimensions. Only an explicit `pair` task or a class named with `--pair-class` uses `diff_pair_width`, and only when both legs resolve to the same single non-default class and the task omits `width_mm`. Ordinary signals and groups use `track_width` even if their names suggest a pair. Specify the target gap in the pair task. [KiCad 10.0.8 allows a smaller gap between coupled legs](https://gitlab.com/kicad/code/kicad/-/blob/10.0.8/pcbnew/drc/drc_engine.cpp#L347-360) when their class declares one. A task may ask for a gap down to that `diff_pair_gap`, such as 0.154 mm in CM5's `90ohm` class with 0.20 mm clearance. The search still keeps ordinary clearance, and only the `ribbon` fit closes the rest, so set `ribbon` to reach it. Neither a class name nor a width check verifies impedance. The Default profile can reuse the smallest via dimensions seen on input, bounded by project fabrication limits. A new route keeps the declared Default track width; local edits and boards without a project file match the narrowest input track. It does not copy input routes. It can use local SMD pad overrides and enter covered jumper lands through overlapping plated contacts. Unsupported class selectors route every net with the largest class dimensions. See [the class limits](benchmarks/README.md#cross-board-checks-and-pair-geometry). Supply `--knobs` to choose dimensions explicitly. Review net classes, current capacity, via construction, return paths, timing and differential pairs separately. A passing DRC is not a fabrication or signal integrity review.

For interleaved differential pads against a board edge, negotiated routing tries staggered vias to leave the intervening pad a way out. Ordinary maze search remains the fallback. `ocean --pair-gap 0.15` opts into a separate geometry refinement pass. It tries rerouting one leg alongside the other at the requested edge gap in millimeters, subject to project clearance. It also tries reversing the order of a straight run and a diagonal between fixed endpoints. It accepts a change only when the longer leg, length mismatch, via count, via imbalance and parallel overlap do not regress. This is a geometric preference, not impedance control. `--json inspect` includes per-pair measurements. `inspect --reference-net GND` also samples adjacent saved fills when JSON output is enabled. Refill the zones first.

### Supply widths and declared pairs

Both options read KiCad net classes that you name. An unknown class is an error.

```sh
pcbmaxxin ocean board.kicad_pcb -o routed.kicad_pcb --taper-class POWER --pair-class USB --drc
```

`--taper-class` routes a wide class at the Default width, then widens its tracks up to the class width wherever clearances allow. Without it, a wide class must fit at full width everywhere, including between fine-pitch pins. The result reports `track_squares` before and after, the share of length at full width and the narrowest track. `track_squares` sums length over width across every branch. It is not the resistance between two points, and it leaves out pours. Read the narrowest track: a neck, a via or a pad can still limit the current. This is not a current or temperature rating, and via counts do not change.

`--pair-class` lays the class's differential pairs first at `diff_pair_width` and `diff_pair_gap`, then routes everything else around them. Net name suffixes decide which nets in the class form a pair. If a connection stays open, the nearest pair gives way and is routed as two signals at the class's `track_width`. An ordinary route runs only if this leaves opens or new errors, and it wins if it is cleaner. A last pass retries pairs that miss their gap or width. It keeps an edit only if KiCad reports no new finding, but it can change the shape of a pour.

Check three values for each pair in `coupled`. `coupled_percent` is the share of both legs' length running parallel within 0.01 mm of the declared gap. `at_width_percent` is the share at the declared pair width. A pair routed as two signals takes the class's `track_width` instead, which can be the same number. `vias` counts each leg. A pair can end at 0% coupled. None of this computes an impedance, and stale pair defaults in an old project are taken at face value. A pairs-first route with no opens and no new errors is taken even if it has more `isolated_copper` warnings than an ordinary route would, so compare that count yourself.

On a dense board, a few opens can cost nearly every pair: pairs give way, and the ordinary route wins because it connects more. `--keep-pairs` keeps every pair laid first instead. It takes the first pairs-first route with whatever opens and errors it has, and runs neither the ordinary route nor the last retry pass. Only if no pair can be laid first does the run continue as without the option. If routing around the pairs fails, so does the run, and no board is written. Check `failed_connections` and `drc`, then finish the open connections by hand or with `preview --stream`.

```sh
pcbmaxxin ocean board.kicad_pcb -o routed.kicad_pcb --pair-class USB --keep-pairs --drc
```

`widen --net +5V=0.6` and `couple --class USB` work on a board that is already routed. `couple` can move neighbouring signals and add vias to reconnect pour fragments it cut off.

`repair-planes` can add tracks and through vias to join copper islands or restore missing thermal spokes after a KiCad refill. When KiCad identifies a zone, the thermal repair targets that zone's filled copper, even if another zone on the same net overlaps it.

To add vias solely for isolated copper, use `repair-planes routed.kicad_pcb -o repaired.kicad_pcb --stitch-net GND`. Repeat `--stitch-net` for other exact net names. The default allows none. This list applies only to the extra floating-fill pass, not to ordinary open or thermal repairs. Once opens close, the extra pass tries through vias between floating fill and pad-connected fill on another layer of the same net. It does not move tracks or change zone settings. A batch must remove at least one reported island per added via on that net and introduce no new findings. `added_vias` and `added_segments` report all additions. A stitching via can narrow a supply pour on another layer without splitting it. Inspect the antipads and return paths. This is a partial repair, not a verification command. Refill and compare with `diff --drc`. Ordinary `ocean` and `--quality` do not run this extra pass; `--auto-feedback` and whole-board `plan` (`remaining: route` with no groups) clean excess floating fill islands once opens close.

For a congested board, `ocean --rounds 400 --auto-feedback` reuses the initial negotiation while KiCad finds disconnected plane islands. After up to two plane-feedback passes, Ocean tries to reconnect missing pin branches by rerouting nearby track sections. It tries rectangular windows first. For remaining opens it follows a provisional route and widens the editable area where tracks or vias compete for space. It keeps a local edit only if KiCad reports fewer opens, no increase on any net and no new violations. This requires `kicad-cli` and includes plane repair. Without `--auto-feedback`, the same round budget runs the router alone. Supply `--plane-feedback report.json` to add explicit connections from a previous KiCad DRC report for that same placement. Repeat the flag to combine reports. This pass can use up to 220 more rounds. See [the benchmark instructions](benchmarks/README.md) for a reproducible check.

Placement stays fixed unless requested. With `--escape-shift-mm 0.30`, Ocean can move small unlocked two-pad R/C parts near an IC if it finds no path to a legal via before routing. It checks the resulting escape access, board bounds and overlaps, and reports the references and new coordinates on stderr. Review placement and silkscreen changes before accepting the result.

`summary.routed_connections` counts explicit routing goals met by emitted copper. It is not a KiCad ratsnest count. This graph models through vias, pads and straight tracks, not filled zone islands or all KiCad rules. Always check `drc.unconnected_count` and `drc.by_type` after zone refill. Neither percentage routed nor zero clearance errors alone establishes a complete board.

See [the routing checks](benchmarks/README.md) for pinned inputs and the pass criteria.

### Fewer vias on an unrouted board

```sh
./target/release/pcbmaxxin ocean bare.kicad_pcb -o candidate.kicad_pcb \
  --quality --protect-net /RCLK --json
```

`--quality` requires KiCad 10 on `PATH`, fixed placement, a new output file and an unrouted board without a custom `.kicad_dru`. KiCad refills board-level copper zones on the input and each candidate it checks. The export keeps the winning fill polygons, not the input's cached copper. Each zone must have a unique ID that survives the refill. Quality mode does not repair split planes.

Use it separately from checkpoints, plane feedback and `--pair-gap`. It runs the negotiated solver first. On boards with inner pours, if a pin search hits the expansion limit, the solver retries that net with a stronger bias toward the destination. It keeps the bias only for that net, and only if the retry connects more branches. Two-layer boards and final clearance checks use the ordinary search. A second solve charges roughly 4 mm of planar travel per new drill instead of 2 mm. Cleanup retries whole nets against fixed copper, can attach a pin to an existing branch and can move up to three blocking nets together. `--rounds` applies to each negotiation, not the total run.

When the initial route passes, a replacement must have fewer vias, at most 5% more trace length and no new KiCad findings. It must also preserve every previously filled zone layer without increasing its polygon count after refill. This can reject a new island even if another layer connects it. Equal counts can hide a split and a merge. The first route has no routed reference for polygon counts. The first route and every retry must have zero `isolated_copper` findings. Islands in a bare refill can be missing their future vias, so they do not count as an allowance. KiCad can report several islands at the same zone corner. Each counts separately. This check cannot prove continuity under a trace or detect a split that stays connected through another layer. If a replacement fails those checks, Ocean tries cleaning up the initial route and otherwise keeps it. `--protect-net` takes an exact net name and can be repeated. It prevents extra vias on that net relative to a clean ordinary route, not a change of path. Ocean also watches recognized pairs and common interface and clock names. Other nets can gain vias. This is not a timing, current or return-path constraint.

If the initial route fails, Ocean can retry with the grid aligned to a dense pad row or with short full-width leads near pad ends. These recovery routes have no clean baseline for via or length limits. Every published route must pass KiCad refill with no opens, net conflicts or isolated copper and no new errors or dangling copper relative to the unrouted board. `quality.selected` identifies the winner. `quality.baseline` is null for a recovery. `quality.result` reports via count and planar length. If nothing passes, the command fails without exporting a board.

## Project rules and output safety

Use a new board name in a writable directory. `place`, `fanout`, `freeroute`, `ocean` and `repair-planes` copy the input's `.kicad_pro` and `.kicad_dru` alongside the output. An existing rule file must match the input byte for byte. An extra rule file is also a conflict. The board itself can still be overwritten. These files do not constitute a complete copy of the schematic project.

`fanout` and `freeroute` use a single geometry. They take preferred dimensions from the Default class and reserve the largest class clearance. They reject explicit dimensions below supported project minima. This does not implement custom rules or guarantee legal routing. `--drc` prints findings; it does not turn them into a failing process status. Use the independent benchmark for pass/fail checks.

## Quick Start

```bash
# Inspect a KiCad board and generate a starter knobs file
cargo run --release -- inspect board.kicad_pcb --init-knobs pcbmaxxin.toml

# Run multi-seed placement (CPU or RTX GPU with --features gpu)
cargo run --release --features gpu -- place board.kicad_pcb -o placed.kicad_pcb --knobs pcbmaxxin.toml --seeds 128 --gpu --render placed.png

# Route at fixed placement, then refill and verify with kicad-cli DRC
cargo run --release -- ocean placed.kicad_pcb -o routed.kicad_pcb \
  --auto-feedback --drc --render routed.png
```

## Formal verification

Critical integer, state-machine, and boundary invariants are checked directly against the production implementations (no separate shadow models). Tested with `Kani 0.68.0` (`CBMC 6.11.0`) and `Verus 0.2026.12.13` on Rust `1.100.1`:

```sh
cargo kani -p pcbmaxxin-core
cargo kani -p pcbmaxxin-pnr
verus --edition=2024 --crate-type=lib --no-cheating crates/pcbmaxxin-pnr/verus.rs
```

### Scope

- **Kani (`pcbmaxxin-core`)**: `board::parse_net_code` accepts `0..=MAX_NET_ID` and rejects negative codes; `next_net_id` reserves `0` and `u32::MAX` (`grid::WALL`); `Pour` raster clipping (`clip_span`, `clip_rows`) keeps indices in `lo <= hi <= limit` and saturates `+inf` to `limit` across all `f64` cut inputs.
- **Kani (`pcbmaxxin-pnr`)**: `grid::block_owner` monotonic join laws, `grid_dims` overflow/bounds freedom across all `f64` dimensions, `stencil_radius` bounds/overflow freedom across all `f64` inputs, `step_from_indices` symmetry/adjacency/direction (5x4x3 grid), `offset_xy_index` exact `i128` index identity and bank safety (9x7x3 grid, unbounded `dx`/`dy`), `search::pack_frontier_key` round-trip/order, `promising` pruning soundness under saturating costs, `Mode::price`/`step_price` ownership and hard exclusions (omitting `Guided`), `score::canonical_track` direction independence, and `score_geom::delta` exactness over all `i64`.
- **Verus (`crates/pcbmaxxin-pnr/verus.rs`)**: `History<T>` atomic checked revision transitions and two-step rollback-to-source semantics, `Components` union-find forest acyclicity/termination/path-halving/exact `join` class merging (zero runtime overhead), and `score_geom::is_bend` exact mathematical collinearity over all `(i64, i64)` triples.

### Intentionally out of scope

- `State::preserves` keeps its linear `HashMap` (`entry().or_insert()`) implementation: our loop-invariant proof attempt using `HashMap::insert` failed to recover `old_map.contains_key` / value postconditions under Verus 0.2026.12's `vstd::std_specs::hash`, so it remains test-covered instead.
- `search::Search` reserves `u32::MAX` as its unseen-cell sentinel, so saturated intermediate path costs are intentionally dropped as unreachable.
- Full `f64` geometry distance proofs, R-tree candidate completeness, `electrical.rs` CG convergence, CUDA kernels in `pcbmaxxin-gpu`, and `kicad-cli`/CST I/O are covered by unit tests, differential oracles, and KiCad DRC benchmarks instead.
