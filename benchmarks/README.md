# Ocean routing checks

Use the KiCad 10.0.8 CLI and a release build. Set up CUDA and NVRTC for the GPU build. Keep the same backend across runs. Local board files are not redistributed. `inputs.sha256` pins the exact inputs, including project files. Use `--boards` to point at a directory with those names. The BL616CL project may also live in a sibling `bl616cl` checkout.

```sh
cargo build --release --features pcbmaxxin-cli/gpu
python3 benchmarks/check.py --repair-planes bl616cl-devboard icepico usb_gbe ulx3s stm32h7

# Separate experiment, never a substitute for the fixed-placement check
python3 benchmarks/check.py --repair-planes --escape-shift-mm 0.30 usb_gbe
```

The script prints the run directory and saves each original, output, log and refilled KiCad JSON report there. Pass a new `--output` directory to keep the reports. The exit status is nonzero for any open connection, new error, dangling track or dangling via. Errors are compared by type, item description and location rather than by total count or UUID. The input BL616CL project reuses some pad UUIDs across connectors. Inspect other warnings in the reports too.

For timing comparisons, alternate release binaries with `--binary` and use a fresh `--output` directory for each run. Each engine's `seconds` is wall time up to board export, before the independent KiCad check. `cpu_seconds` sums process CPU time across threads and child processes on Unix, so it can exceed wall time. It does not measure GPU time. The `repaired.seconds` field is cumulative, including routing, both KiCad checks and plane repair. Compare `sha256` for byte-identical output. KiCad can return different mask findings on repeated refills of the same board, so inspect the reports separately.

The default `--solver auto` prefers negotiated routing on all five primary boards. BL616CL has two dedicated power layers. The solver uses their pours for power connections, not as signal routing space. Check `ocean.log` for the actual grid, trace and drill dimensions. Pass `--solver classic` for a control with the same coarse arguments: 0.25 mm pitch, 16 universes and 360 shove iterations for BL616CL, 8 and 300 elsewhere. `--engines original` measures only the inputs. `--engines freeroute` invokes the external Specctra comparison with 12 passes. A rejected DSN or an empty imported session is a failed comparison, not a routing score.

For smoke testing the additional standalone boards, use the following command. The 8-round run is not comparable to the 160-round primary check. `--upgrade-copy` asks KiCad to normalize the isolated copy before measuring either side. KiCad 5 `module` records are not modern `footprint` records and cannot be routed directly. These files lack project rules, so the results use KiCad standalone defaults.

```sh
python3 benchmarks/check.py --upgrade-copy --rounds 8 --solver negotiated hackrf_one glasgow_revC2 a64_olinuxino
```

`ulx3s.kicad_pro` reproduces the previous standalone 5 mil evaluation profile. It is not the upstream project file. The original boards are not equally clean: the reference STM32H7 already has two opens, and USB GbE and ULX3S have pre-existing electrical errors. The test still requires zero opens on the output.

## Plane repair

To check a routed board independently:

```sh
./target/release/pcbmaxxin repair-planes routed.kicad_pcb -o repaired.kicad_pcb --json
```

This step is for Ocean output with through vias. It refills a scratch copy, labels connected islands and searches from their boundaries on a 0.05 mm grid. It can add through vias and tracks. It does not move parts or change the project's rules. When the fine grid is unavailable or cannot improve the board, it tries same-layer tracks between existing contacts. That fallback avoids inner layers with another net's pours.

KiCad checks each batch after a refill. Failed batches are split and retried. A bridge must reduce opens without increasing the count on another net or adding a tracked finding. The thermal pass can instead reduce starved spokes with the same connectivity. The benchmark independently checks the exported board.

## Feedback from an earlier placement-identical run

For congested boards, try `--rounds 400`. After round 160 the router revisits its best topology with stronger congestion penalties. To start from the pinned input and reuse the initial negotiation across KiCad checks:

```sh
python3 benchmarks/check.py --rounds 400 --auto-feedback ulx3s
```

This mode keeps one topology and its congestion history in memory. It runs up to two additional negotiations based on KiCad's remaining plane opens. Each candidate gets a separate refill and repair. If a candidate does not improve the prior verified result, Ocean keeps the earlier board. `ocean.seconds` includes these internal checks and repairs, but not the final independent benchmark DRC. In `ocean.log`, `s2` counts time spent routing across all attempts. Do not combine `--auto-feedback` with `--repair-planes` or external reports.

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
