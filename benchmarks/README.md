# Ocean routing checks

Use the KiCad 10.0.8 CLI and a release build. Set up CUDA and NVRTC for the GPU build. Keep the same backend across runs. Local board files are not redistributed. `inputs.sha256` pins the exact inputs, including project files. Use `--boards` to point at a directory with those names. The BL616CL project may also live in a sibling `bl616cl` checkout.

```sh
cargo build --release --features pcbmaxxin-cli/gpu
python3 benchmarks/check.py --repair-planes bl616cl-devboard icepico usb_gbe ulx3s stm32h7

# Separate experiment, never a substitute for the fixed-placement check
python3 benchmarks/check.py --repair-planes --escape-shift-mm 0.30 usb_gbe
```

The script prints the run directory and saves each original, output, log and refilled KiCad JSON report there. Pass a new `--output` directory to keep the reports. The exit status is nonzero for any open connection or any new error, dangling track, dangling via or isolated copper island. `new_errors.isolated_copper` counts additional KiCad findings even at warning severity. Compare by type, item description and location with multiplicity rather than by total count or UUID. Multiple islands can share a zone corner. A new island on GND cannot cancel out a removed island on a supply. A moved island within the same zone can go undetected. The input BL616CL project reuses some pad UUIDs across connectors. Inspect other warnings in the reports too.

For timing comparisons, alternate release binaries with `--binary` and use a fresh `--output` directory for each run. Each engine's `seconds` is wall time up to board export, before the independent KiCad check. `cpu_seconds` sums process CPU time across threads and child processes on Unix, so it can exceed wall time. It does not measure GPU time. The `repaired.seconds` field is cumulative, including routing, both KiCad checks and plane repair. Compare `sha256` for byte-identical output. KiCad can return different mask findings on repeated refills of the same board, so inspect the reports separately.

The default `--solver auto` uses negotiated routing on all five primary boards. BL616CL has two dedicated power layers. The solver uses their pours for power connections, not as signal routing space. Check `ocean.log` for the actual grid, trace and drill dimensions. Pass `--solver classic` for a control with the same coarse arguments: 0.25 mm pitch, 16 universes and 360 shove iterations for BL616CL, 8 and 300 elsewhere. `--engines original` measures only the inputs. `--engines freeroute` invokes the external Specctra comparison with 12 passes. A rejected DSN or an empty imported session is a failed comparison, not a routing score.

To compare classic CPU routing, CUDA shove and CUDA wavefront routing, build the CPU and GPU binaries separately. Use the same input and a fresh output directory for each run:

```sh
python3 benchmarks/check.py --binary "$CPU" --solver classic icepico
python3 benchmarks/check.py --binary "$GPU" --solver classic icepico
python3 benchmarks/check.py --binary "$GPU" --gpu-wave icepico
```

`--gpu-wave` selects classic routing. It runs at most three wavefront universes, even if the CPU control uses more. The harness requires a successful batch in each reported universe and rejects failed batches or binaries without wave timing logs. `wave_kernel_seconds` sums the batch timers, not grid preparation or CPU cleanup. `gpu_shove_seconds` is separate. Neither should be added to `verified_seconds`, which already includes both. Compare KiCad opens and new errors, not explicit goal counts: the engines decompose the board differently.

For smoke testing the additional standalone boards, use the following command. The 8-round run is not comparable to the 160-round primary check. `--upgrade-copy` asks KiCad to normalize the isolated copy before measuring either side. KiCad 5 `module` records are not modern `footprint` records and cannot be routed directly. These files lack project rules, so the results use KiCad standalone defaults.

```sh
python3 benchmarks/check.py --upgrade-copy --rounds 8 --solver negotiated hackrf_one glasgow_revC2 a64_olinuxino
```

`ulx3s.kicad_pro` reproduces the previous standalone 5 mil evaluation profile. It is not the upstream project file. The original boards are not equally clean: the reference STM32H7 already has two opens, and USB GbE and ULX3S have pre-existing electrical errors. The test still requires zero opens on the output.

## Verified via reduction

`check_quality.py` expects unrouted board and project pairs with matching stems. Use the same KiCad 10 build for routing and the independent refill. Pass a new directory. Without a list of stems it runs every `.kicad_pcb` in the input directory. To keep missing boards in the denominator, pass the full expected list.

```sh
python3 -B benchmarks/check_quality.py --boards "$D3" --output "$OUT" \
  --binary target/release/pcbmaxxin 0396 0502 0541 0558 0592
```

This invokes `ocean --quality`, not the geometry-only `check.py --quality`. Each board gets one timeout covering ordinary routing and retries. The script reopens the export, checks physical via count and trace length, and refills with `--all-track-errors`. Every reported island fails the quality check, including an island present before routing. A bare refill is not a routed reference. Run `cargo test -p pcbmaxxin-pnr bare_input_cannot_grandfather_isolated_copper -- --ignored` with `DEMOS` pointing at the KiCad 10.0.8 demos to check that distinction. `progress.json` separates recovered boards, matched clean boards and failures. Only matched clean boards contribute to via and wire totals. The exit code is nonzero for any missing, failed or timed-out board. Retain `run.json`, the summaries, logs and reports. The ordinary baseline comes from the same process, not a second run with a separate time budget. This is a local KiCad check, not a score from the PCBWorld evaluator.

## External projects

`olimex.sha256` pins ten board/project pairs by source revision and content digest. Download them into a fresh directory, not into the repository. The files retain the licenses of their upstream projects. No board data is distributed here.

```sh
export EXTERNAL=$(mktemp -d)
while read -r hash url; do
  name=${url##*/}
  curl -fsSL "$url" -o "$EXTERNAL/$name" || exit 1
  (cd "$EXTERNAL" && printf '%s  %s\n' "$hash" "$name" | sha256sum -c -) || exit 1
done < benchmarks/olimex.sha256
python3 benchmarks/check.py --boards "$EXTERNAL" --solver negotiated --timeout 15 --quality \
  RVPC_Rev_B ESP32-EVB_Rev_L
python3 benchmarks/check.py --boards "$EXTERNAL" --solver negotiated --timeout 15 --quality \
  --upgrade-copy Neo6502_Rev_B ESP32-S3-DevKit-LiPo_Rev_B
```

Keep these four development cases separate from the other six reserved projects. The second command normalizes legacy modules on staged copies. Compare the same normalization on both sides. A timeout counts as a failure. The ESP32-S3 case tests drill clearance near pads with local copper clearance overrides. Check `ocean.new_errors.hole_clearance` independently of opens and thermal issues. Use a longer timeout to diagnose geometry, not to replace a missed deadline.

### Eight-layer Jetson Orin baseboard

[Antmicro's baseboard](https://github.com/antmicro/jetson-orin-baseboard/tree/34f0e7f5fbca441191e20ed55d93cf8614e12bed) is an [Apache-2.0](https://github.com/antmicro/jetson-orin-baseboard/blob/34f0e7f5fbca441191e20ed55d93cf8614e12bed/LICENSE) design with 681 footprints, 1,345 original vias and 98 detected differential pairs. It includes USB, HDMI, PCIe and CSI interfaces. Keep the `.kicad_dru` file: it sets custom spacing rules that the negotiated router does not fully model.

```sh
export ORIN=$(mktemp -d)
while read -r hash url; do
  name=${url##*/}
  curl -fsSL "$url" -o "$ORIN/$name" || exit 1
  (cd "$ORIN" && printf '%s  %s\n' "$hash" "$name" | sha256sum -c -) || exit 1
done < benchmarks/antmicro.sha256
python3 -B benchmarks/check.py --boards "$ORIN" --solver negotiated --quality \
  --rounds 1 --timeout 600 jetson-orin-baseboard
```

This is a stress test, not a passing regression. With KiCad 10.0.8 the pinned original had zero opens and 25 existing errors. The one-round run at `8dbb0aa6` left 200 KiCad opens and 132 new clearance errors. The command should exit nonzero while these remain. Compare reports by rule as well as by net. The solver's explicit connection count does not include connectivity through refilled pours. One round still includes legalization and rescue. Record longer runs separately.

To check rule interpretation without running the full search, use the same staged input:

```sh
ORIN="$ORIN" cargo test -p pcbmaxxin-pnr orin_ -- --ignored
```

Negotiated `ocean` reads the project's `.kicad_dru` for a final spacing pass. It handles positive `clearance` minima in mm between two named classes and the board's uncoupled track-to-track class rules, including `layer inner` and `layer outer`. Names and simple leading or trailing `*` patterns select class members. Pair exclusions use the inspector's name matching plus trailing `+` and `-`, not KiCad's electrical model. Unsupported netclass patterns or legacy class member lists disable this pass. It tries both search directions on affected branches, preserves shared drills, and skips recognized pair members when `--pair-gap` was requested. It keeps existing routes when a replacement would drop a branch. It does not interpret arbitrary expressions, area selectors, rule precedence, optimum widths or impedance constraints. Inspect `[clearance]` in `ocean.log` and the independent KiCad report. The pass is not used by the classic router, `plan`, `preview` or a board that `--pair-class` routed pairs first. There, KiCad's check of the custom rules decides whether the ordinary route, which does use the pass, runs instead.

At `166ad456` the custom pass left 200 opens. The default KiCad report listed eight new clearance errors. KiCad can choose different representatives when tracks have multiple errors. Compare two `check.py --output` directories with a fresh refill and `--all-track-errors` on both exports:

```sh
python3 -B benchmarks/compare_orin.py "$BEFORE" "$AFTER"
```

This comparison requires fewer opens, no net with more opens, and no new finding by severity, type, item description and location. It measures progress, not a clean layout. Use `check.py` for the pass/fail result against the original design.

For large conflicts, Ocean compares legalization orders before it tries to rescue missing connections. Workers share the table of fixed obstacles between grid points. Set `RAYON_NUM_THREADS=1` to run the same comparison serially with less memory.

A standalone solve retries missing branches after the spacing pass. On boards with one clearance grid, a free inner layer and a split supply layer, Ocean tries up to four more passes. It avoids crossing split planes, gives failed exits a temporary penalty and can move up to eight blocking nets. It can retry spacing on the edited nets before accepting the exchange. If a displaced branch cannot be restored or an edited net still violates a modeled class rule, the exchange rolls back. Automatic refill trials skip branch rescue.

The rescue budget covers 300 million search expansions, including replacement branches. The extra passes share a separate limit of 512 spacing checks. The spatial index keeps the fixed pads and accepted routes. A trial replaces only the edited nets and restores their prior entries on rejection. The `orin_spacing_rollback_matches_full_scan` test compares each intermediate conflict set with a full scan. These are work limits, not wall-clock deadlines. Inspect `[negotiate]` and `[clearance]` in `ocean.log`.

When detours add connections, Ocean uses up to 16 million remaining expansions to retry complete, unfitted pairs with a trace length difference of at least 10 mm. It releases both legs, tries both orders and keeps unrelated nets fixed. A candidate may use one split layer if its sampled points stay in one pour region. This is a geometric heuristic. Only KiCad refill can establish the final connectivity of the pours. Explicit `--pair-gap` fits skip this cleanup.

To compare pair cleanup against an earlier one-round run, use the same release binary to inspect both exports:

```sh
python3 -B benchmarks/compare_orin.py --balance-with "$BINARY" "$BEFORE" "$AFTER"
```

This mode permits equal open counts. It still rejects new findings or extra opens on any net. It also requires fewer vias, no increase in total trace length, lower worst mismatch below 10.5 mm and no loss or worse mismatch on any previously measured pair. Trace length excludes delay through vias. The threshold is a benchmark target, not an electrical tolerance. Check coupling, impedance and return paths separately.

## Agent routing loop

```sh
python3 -B benchmarks/check_agent.py --demo-root "$DEMOS"
```

The ECC83 task asks for fewer bends on `Net-(P4-P1)` without adding vias or changing any other net. The test tries an invalid preference, rolls back a priority change, checks stale revisions and overwrite protection, and independently refills the committed board. It also checks a joint signal group. On a copy of that routed demo, the regional test cuts a trace, moves a neighbor into the gap and requires an explicit unlock to recover. It compares retained records byte for byte, measures the added copper against the boundary, checks timeout, lock and rollback behavior, then independently refills the result.

Add `--neo path/to/routed.kicad_pcb` with the 340/341 Neo6502 checkpoint and matching project. The test probes `/A15`, checks a rejected single-net attempt, then runs `explore` without supplying a rectangle or neighbors. It replays the returned request in a fresh session and checks for identical normalized tracks and vias, matching metrics and local connectivity near pads with local clearance overrides. KiCad's refill finds new isolated copper. Both `verify` and `commit` must reject the preview without publishing a board or project files. A second session applies `refine_zones`, checks stale and timed-out edits and undo, then independently compares the exported board against the original. It requires zero opens and no new KiCad findings. A separate `repair-planes` pass on that export must also clear the starved thermals at U2 without adding findings or opens. See `neo.jsonl`, `neo-refined.jsonl` and `neo-planes.kicad_pcb` in the output directory.

## Checkpoint regression

```sh
python3 -B benchmarks/check_checkpoint.py --demo-root "$DEMOS" --boards "$EXTERNAL"
```

The pinned ECC83 demo checks byte-identical replay, corrupt data, changed pitch, rounds, project rules, a through-hole move and overwrite protection. Omit `--boards` to run just those cases. The optional Olimex ESP32-S3 case moves R2 by 0.6 mm, requires an incremental result with only one old copper record displaced, runs an independent KiCad refill, and reopens the updated checkpoint. Use the same binary for every step. Report checkpoint reuse separately from cold route times.

## Cross-section comparison

Use `python3 -B benchmarks/check_section.py --demo-root "$DEMOS" --atlc /path/to/atlc` with a release binary. This optional reference check runs the independent atlc executable on four bitmaps generated from the pinned CM5 board's stackup. The pair uses a grounded symmetry wall halfway between the traces. The test compares twice that half-domain impedance with the differential estimate. The bitmap uses 400 pixels/mm and grounded boundaries eight substrate heights away. The in-process solver uses a boundary-conforming mesh with distant insulating boundaries. The test fails at 3% difference or above for any case. Agreement is not manufacturing validation.

## Verified plans

Run with KiCad 10.0.8, a release binary and the installed demo projects. The script prints the run directory and keeps the exact plan, logs, project, result and an independent refilled KiCad check for each exported board. Use a fresh `--output` directory each time.

```sh
export DEMOS=/path/to/kicad/demos
python3 -B benchmarks/check_plan.py --demo-root "$DEMOS"
# Optional: add the GPU and placement-retry cases.
cargo build --release --features pcbmaxxin-cli/gpu
python3 -B benchmarks/check_plan.py --demo-root "$DEMOS" --cuda --boards benchmarks/boards
```

The default run starts with two fixed-placement CM5 preservation cases. Add `--preserve-only` to stop after them. The sideband case reroutes five PCIe control lines and compares the remaining raw tracks, vias and arcs byte for byte. The [protected case](cm5-preserve.json) retains the tracks, arcs and vias of 49 nets including the M2_3V3 trunk, its +5V supply, the separate USB power switch controls and all 18 routed pairs. Only GND can receive extra stitches. Both cases compare retained records byte for byte and require a fresh refill with no opens or increases in KiCad findings. The island check compares multiplicity at each zone anchor, not individual polygon identities. The protected case replaces 279 GND vias with 141 at different locations. On the pinned 160-round run, the nearest GND via was 0.65 to 0.72 mm from each DPHY0 signal via before routing and 2.86 to 5.29 mm afterwards, measured center to center. Distance alone does not establish a return path. The sideband case preserves all 279 original ground via positions. `check_agent.py` checks that changing the retained set invalidates cached tasks and that regional repairs cannot move retained nets.

Add `--electrical-only` to skip preservation and run just the power and class checks. The StickHub host test allows 25 trace squares and one via and rejects the signal-width replacement. The series approximation must also reject the poured +5V rail and the two-pad switch node on One-Air-Max, whose 5 mm local pour is smaller than the router's plane threshold. The CM5 group checks single-ended widths even for names ending in `_P` and `_N`. Separate explicit PCIe and Ethernet pair tasks check exported widths, matched via counts and planar skew. The PCIe test also requires at least 70% parallel overlap within 0.01 mm of a 0.20 mm test gap. A second one requires 50% at the class's own 0.154 mm gap, below its 0.20 mm clearance. The mixed group puts Default and `90ohm` nets in one task, which must not hold Default nets to the wider clearance. The StickHub supply case adds power and USB classes to the project, then requires zero opens, no new errors, less than half the original track squares on +5V, and exported widths that agree with the report. A misspelled class must fail. A short CM5 route checks that Default nets keep their declared 0.15 mm width although the input has 0.13 mm necks. These are regression limits, not electrical specifications.

The PIC programmer test uses an illustrative three-net timing group. The fixed members leave only 0.0204 ps of upper slack, so rounding the short leg independently to the longest delay fails. The CM5 corner case checks the measured gap around matched bends, nominal microstrip estimates, pad-connected plane coverage and nearby return vias. It separately rejects a mismatched impedance and a return via that is too far away. The ECC83 cases exercise independent widths, a track layer restriction, tuning of two example nets and coarse guidance. These are geometry tests, not electrical requirements for the amplifier. With `--cuda` the CPU and CUDA guided boards must match byte for byte. StickHub checks that rerouting one USB pair leaves the rest of the original project copper untouched, then exercises the whole-board approach separately. The CM5 Ethernet pair checks skew and adjacent GND coverage after refill. A longer tuning section can split a ground island; the incremental solver can retry with several shallower excursions. Duplicate requests and a deliberately impossible via limit must fail without publishing a board. USB GbE is a separate placement experiment, not part of the fixed-placement score.

## Cross-board checks and pair geometry

`demos.sha256` pins sixteen board/project pairs from the [KiCad 10.0.8 demos](https://gitlab.com/kicad/code/kicad/-/tree/10.0.8/demos). Use the installed `demos` directory or an unpacked release with the same hashes. The runner reads the projects in place and stages private copies. It rejects mismatched hashes and unpinned project rules. Board designs remain under their respective licenses and are not checked in here.

```sh
export DEMOS=/path/to/kicad/demos
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --rounds 160 \
  --repair-planes --pair-gap 0.15 --reference-net GND --output /tmp/paired \
  ecc83-pp complex_hierarchy pic_programmer StickHub multichannel_mixer \
  CM5_MINIMA_3 RoyalBlue54L-Feather kit-dev-coldfire-xilinx_5213 One-Air-Max tinytapeout-demo

# Same ten boards at a higher effort level. Report separately.
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --rounds 400 \
  --auto-feedback --pair-gap 0.15 --reference-net GND --output /tmp/feedback400 \
  ecc83-pp complex_hierarchy pic_programmer StickHub multichannel_mixer \
  CM5_MINIMA_3 RoyalBlue54L-Feather kit-dev-coldfire-xilinx_5213 One-Air-Max tinytapeout-demo

# Same solver and checks, without pair refinement
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --rounds 160 \
  --repair-planes --quality --reference-net GND --output /tmp/plain \
  StickHub CM5_MINIMA_3 RoyalBlue54L-Feather One-Air-Max
python3 benchmarks/compare_pairs.py /tmp/plain /tmp/paired \
  StickHub CM5_MINIMA_3 RoyalBlue54L-Feather One-Air-Max
```

A failing board still produces a report. A successful pair comparison only means the measured geometry didn't regress. It does not override the independent board check. The original development set was the amplifier, hierarchy, USB hub, CM5 carrier, ColdFire kit and One-Air-Max. The programmer, mixer and Feather were withheld until the first evaluation, then used for fixes. Tiny Tapeout was a later independent check. None of these is an unseen holdout for future tuning.

Three additional projects are separate from that ten-board set. `interf_u` exercises KiCad display names for copper layers in thermal reports. The project name `sonde xilinx` includes a space. `video` is a larger stress test. Record a timeout as a failure, not a partial score.

```sh
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --pair-gap 0.15 \
  --repair-planes interf_u 'sonde xilinx'
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --pair-gap 0.15 \
  --repair-planes --timeout 3600 video
```

`--quality` adds a geometry summary to `results.json` and one `*.quality.json` per output stage. `--pair-gap` enables a same-layer rerouting preference for complementary suffixes and implies `--quality`. The requested pair gap is a preference, clamped to at least the largest project clearance. Compare `ocean.log` with the project settings. The inspector uses a fixed 0.30 mm overlap threshold. Use an explicit pair task with `ribbon` to require overlap near a particular target gap.

For inferred dimensions, Ocean routes each net with its own track width, via and clearance. Two routed objects keep the sum of their half widths plus the larger clearance. A stricter pad can reserve the project maximum. A positive local SMD clearance overrides the class where supported, subject to the board minimum. The pad setting takes precedence over its footprint setting. Explicit knobs and plane repair retain conservative spacing.

The `classes` log entry lists the Default profile and the exceptions by net ID: track width, via diameter and drill, and clearance in millimeters. A single non-default class can override the default track width in either direction, subject to board minima. Only an explicit pair task or a class named with `--pair-class` uses `diff_pair_width`, and only when both legs are in the same single non-default class. Task width overrides take precedence. Ocean does not automatically enable pair refinement from project defaults. Overlapping classes use the largest track width including Default. Via and clearance dimensions always take the conservative maximum. A class field left unset comes from the inferred default. A pattern assigns its class when it matches the net name as an anchored regular expression or as a `*`/`?` wildcard, as KiCad's net class matcher does. A pattern with a leading quantifier, such as `+5V`, matches as a wildcard only, because KiCad's regex engine rejects it. Legacy class membership lists are read as patterns below net settings schema 3, as KiCad migrates them, and ignored from schema 3 on, as KiCad ignores them. A class that is not defined counts as Default. Digit escapes such as `uio\d+` match numbered nets. The wildcard matcher treats the backslash literally. Bus vectors and groups, backslash escapes other than `\d`, unsupported braces, bracket expressions, lookaround, schema 0 `~X` overbar names, bus-shaped board net names, or a regular expression this router cannot compile route every net with the largest class dimensions, because KiCad could assign a wider class than the router would see. Each distinct profile gets its own grid, and the grids share a budget of 16 million routing cells. When profiles exceed the grid budget, Ocean warns about merged widths or a fallback to the widest profile. A named plan task rejects a grid that changes its requested width. Inspect the exported widths for the unlisted remainder. These rules do not implement arbitrary KiCad custom rules.

### Timed comparisons

Run one board at a time on an idle host. Put Freerouting on `PATH` first so its timer does not include provisioning. Use a fresh output directory for each budget, record the Freerouting version and alternate the engine order on repeats. For example, with Freerouting 2.6.0:

```sh
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --engines ocean,freeroute \
  --timeout 15 --quality --output /tmp/compare15 ecc83-pp complex_hierarchy pic_programmer StickHub
```

`seconds` includes process startup, export and any internal feedback. `verified_seconds` also includes independent KiCad verification. Neither includes the original board check or optional quality measurements. The timeout applies per router command, not to the total workflow. A timed-out or unsuccessful engine gets a `failure` entry, no quality score, and a failing exit status for the suite. The other engine still runs. Compare times to valid output only. The Freerouting results measure this project's DSN export, frozen power fanout and session import together with the external router. Check the exported rules before attributing errors to Freerouting.

`ocean.summary.json` contains the CLI metrics and timers. `search_seconds` is the stage 2 timer, not total time to verified copper. The `microwave` demo has zero explicit routing goals. Use it as a negative control: the benchmark must fail even when KiCad finds no opens. Do not count it as a solved board.

Keep `vme-wren` and `jetson-agx-thor-baseboard` separate from the ten-board suite. Both have pinned `.kicad_dru` files as well as `.kicad_pro` files. Start with `--engines original` to measure the independent verification cost. Large-board refills can take minutes. KiCad evaluates custom rules even when the solver does not model them.

### Focused checks

```sh
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --pair-gap 0.15 \
  --reference-net GND --repair-planes RoyalBlue54L-Feather One-Air-Max
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --pair-gap 0.15 \
  --reference-net GND --rounds 160 --auto-feedback tinytapeout-demo
python3 benchmarks/check.py --demo-root "$DEMOS" --solver negotiated --pair-gap 0.15 \
  --reference-net GND --rounds 400 --auto-feedback kit-dev-coldfire-xilinx_5213
```

To check pad access separately, run `DEMOS="$DEMOS" cargo test --release --locked -p pcbmaxxin-pnr --lib tiny_tapeout_full_width_pad_access -- --ignored`. This strips the demo's routes in memory, checks the signal and supply widths and requires a path for every branch in the first round. Paths may still cross each other. Use the independent KiCad check for the final board.

Keep these runs separate. Tiny Tapeout and ColdFire use additional KiCad feedback. ColdFire also uses a larger round budget. Feather exercises explicit USB assignments. Tiny Tapeout has three clearance levels, an RP2040 footprint override, solder jumpers and a net tie. One-Air-Max uses small custom anchors with off-center polygon lands. Even if every explicit copper goal is met, inspect the refilled plane and solder-mask findings.

### Reading pair measurements

- The matcher looks for a common name prefix and complementary `_P`/`_N`, `_DP`/`_DM`, `_DP`/`_DN`, `TXP`/`TXN`, `RXP`/`RXN`, `D+`/`D-`, `d+`/`d-` or `USB+`/`USB-` suffixes. These are candidates, not verified electrical assignments. Nets with pours are excluded.
- Mismatch is the absolute difference in total planar track length, including branches. Parallel percentage counts same-layer parallel overlap with an edge gap up to 0.30 mm, weighted by length across both sides. A split or overlapping neighbor is counted only once per segment. Pairs missing a routed leg or named in KiCad opens are excluded from these aggregates. No tuning meanders are inserted. The shorter leg can grow, but not beyond the previous longer leg.
- `--reference-net GND` refills another scratch project and samples the pair centerlines against immediately adjacent filled GND polygons on a 0.10 mm grid. This diagnostic covers all candidate copper, including partial routes. The longest unbacked run is per straight segment. A null result means no applicable samples, no matching fill, or a grid above the memory limit. A pour can be isolated. These numbers do not establish return continuity, delay, impedance or signal integrity. Extra quality checks run outside the routing timer.

## Plane repair

To check a routed board independently:

```sh
./target/release/pcbmaxxin repair-planes routed.kicad_pcb -o repaired.kicad_pcb --json
```

This step is for Ocean output with through vias. It refills a scratch copy, labels connected islands and searches from their boundaries on a 0.05 mm grid. The flood includes dedicated inner power layers for connectivity but cannot place tracks on them. For zone-to-zone opens each front can search up to 80 mm of equivalent path cost instead of 30 mm. It can add through vias and tracks. It does not move parts or change the project's rules. When the fine grid is unavailable or cannot improve the board, it tries same-layer tracks between existing contacts. That fallback avoids inner layers with another net's pours.

KiCad checks each batch after a refill. Failed batches are split and retried. A bridge must reduce opens without increasing the count on another net or adding a tracked finding. The thermal pass can instead reduce starved spokes with the same connectivity. The benchmark independently checks the exported board.

`--repair-planes --stitch-net GND` also triggers on new isolated copper. Repeat `--stitch-net` to name more nets. No nets are eligible by default. After opens close, the standalone repair pass floods copper from pads, including thermal spokes and tracks, on up to 16 explicitly named nets with island findings. A via alone is not an anchor. It samples up to 4,096 legal drill positions across each overlap with pad-connected copper on another layer, for up to 128 floating components. It proposes up to 32 vias with up to eight batch refills. This pass skips routed arcs, non-through vias and boards without a distinct filled identity for each non-keepout zone. It requires the annulus to fit inside actual same-net fill on two layers before and after refill. It rejects a batch that loses a filled zone layer, increases a layer's polygon count for a zone or adds any KiCad finding. The final benchmark still fails if there are new islands relative to the original routed design. This differs from `ocean --quality`, which starts from a bare board and accepts no islands. Counts cannot detect a split offset by a merge or establish a low-inductance return path.

For the CM5 stitching regression, set `CM5_ROUTED` to the connected `CM5_MINIMA_3/ocean.kicad_pcb` produced by the 160-round negotiated benchmark, with its project file alongside. Run `cargo test --release -p pcbmaxxin-pnr --test negotiation stitch_floating_cm5 -- --ignored`. It requires a reduction in isolated copper without new findings or opens. This tests improvement relative to the generated input, not a pass against the original design.

## Feedback from an earlier placement-identical run

For congested boards, try `--rounds 400`. After round 160 the router revisits its best topology with stronger congestion penalties. To start from the pinned input and reuse the initial negotiation across KiCad checks:

```sh
python3 benchmarks/check.py --rounds 400 --auto-feedback ulx3s
```

When the budget exceeds 160 rounds, automatic feedback can check a nearly complete topology before restarting. If every task has a path and just two nets still compete, it tries legalization and a KiCad refill with plane repair. Zero opens ends the search. Otherwise the router resumes the original negotiation without importing the trial's copper. The extra check costs time but avoids losing a complete board to a lower internal conflict score.

This mode keeps the selected topology and its congestion history in memory. It runs up to two additional negotiations based on KiCad's remaining plane opens. Each candidate gets a separate refill and repair. If a candidate does not improve the prior verified result, Ocean keeps the earlier board. If a pin branch is still missing on a net that KiCad reports open, Ocean can reroute sections of nearby tracks. On a split pour, the last accepted refill identifies separate components. Bridge endpoints come from pads, tracks or vias, not the fill boundary. Copper outside the rectangle stays fixed. Each accepted edit must reduce opens without increasing the count on another net or adding a violation. For a zone-to-zone open the window starts without the old paths and tries margins of 1.5, 3 and 5 mm. Other opens start with the existing paths, so the first round moves only the missing branch. Those windows expand in 0.5 mm steps between 1.5 and 4 mm, then try 5 mm. The rectangular pass skips spans over 18 mm on either axis. It allows up to 64 windows and six additional KiCad checks across the board.

If opens remain, a second pass tries a narrow corridor between contacts up to 40 mm apart on each axis. A provisional route pays for crossing existing tracks. The router opens a one-cell margin along that route and widens it to 1.5, 3 or 4 mm around contested track and drill locations. The provisional route is never exported. The corridor pass has a combined budget of 24 guide searches and local negotiations, plus three KiCad checks.

If opens remain and a rectangular repair reused a fixed via, Ocean keeps the verified board and tries one alternative from the original local checkpoint. The alternate uses the same rectangular and narrow corridor budgets, but the rectangular pass cannot use an existing via to change layers on the missing branch. That can leave a different escape available for a later connection. If the alternate leaves more opens than the first result, Ocean continues with the first result instead.

The last pass rebuilds spans without seeds using a six-cell margin along the guide and 5 mm around conflicts. Once the bridge fits, up to three sweeps try to move neighboring nets back onto their previous tracks. A sweep only replaces a complete path set with one that uses fewer cells outside the old route. This can prevent a detour from exposing an isolated zone fragment. This pass allows 12 guide searches and local negotiations combined and three more KiCad checks.

If a rebuilt window closes more connections but adds isolated copper, Ocean tries short straight links from tracks to nearby refilled copper on the same net and layer. It considers at most four new zone locations and charges the refill to the window's check budget. It can also use one final refill to reconnect islands found only when comparing the alternate with the first result. The alternate must beat the first verified board without adding any findings, even when it removes more findings than it adds.

All passes skip multi-class clearance grids and windows with more than 48 participating nets. Each negotiation uses at most 160 rounds or the requested round count if lower. Inspect pair metrics separately because local repair does not enforce pair geometry.

To exercise the split-pour case on the pinned Olimex input, use a fresh output directory and require a successful independent check:

```sh
python3 benchmarks/check.py --boards "$EXTERNAL" --upgrade-copy --rounds 400 \
  --auto-feedback --output /tmp/s3-local ESP32-S3-DevKit-LiPo_Rev_B
```

`ocean.seconds` includes these internal checks and repairs, but not the final independent benchmark DRC. In `ocean.summary.json`, `summary.stage2_ms` counts time spent routing across all attempts. Do not combine `--auto-feedback` with `--repair-planes` or external reports.

To keep a separate project and DRC report for each attempt, run the slower process-per-pass version instead:

```sh
python3 benchmarks/check.py --rounds 400 --feedback-cycle ulx3s
```

This selects negotiated routing and plane repair. `cold/` starts without hints. If opens remain, `survey/` requests explicit links between distinct nearby supply pins. `refine/` uses both earlier reports and follows track positions back to routed branches when nearest-pad matching was ambiguous. If KiCad reports a zone on both ends, the harness saves a refilled scratch copy, `contacts.kicad_pcb`. The router looks for the closest vias on distinct filled components of that net. The scratch copy never supplies the score. To replay this case, pass `--plane-snapshot contacts.kicad_pcb` alongside both `--plane-feedback` reports. Different KiCad refills may identify different contacts for the same split plane. Archive the reports and their order when reproducing a run. Each attempt starts from the original placement. The cycle stops when connectivity closes or after three attempts. See `<board>/cycle.json` for total time and the per-attempt counts. The last attempt determines the exit status, including all new findings. No errors are waived or selectively rerun.

To replay manually, give the next run the previous KiCad **DRC JSON**, not `results.json`. A zone corner is not an electrical endpoint, so only pairs of contact locations produce hints.

```sh
python3 benchmarks/check.py --rounds 400 --repair-planes --output /tmp/first ulx3s
python3 benchmarks/check.py --rounds 400 --repair-planes --output /tmp/second \
  --plane-feedback /tmp/first/ulx3s/repaired.json ulx3s
```

`--plane-feedback` can be repeated for reports from different runs of the same board. The router matches the reported contacts to plane fanouts, requests explicit tracks between those pins and negotiates again for up to 100 additional rounds with one report, or 220 with multiple reports. Feedback is opt-in. The timing for this run excludes producing the earlier reports. Keep cold and feedback-assisted results separate. The check still fails on any unmatched error, even if it involves only existing pads and solder mask artwork.
