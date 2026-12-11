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

This step is for Ocean output with through vias. It refills a scratch copy and groups contacts by filled island, net and layer. It uses KiCad's open endpoints to find disconnected components and tries short tracks on shared layers. Inner layers with another net's pours are excluded. Candidates are refilled in batches. A rejected batch is split and retried, and the number of opens on any individual net must not increase. If KiCad reports a starved thermal, it also tries radial spokes to filled copper. Each proposal must reduce opens, or reduce thermal failures at the same open count, without new tracked findings. The command does not move components, change rules or drill additional holes. The benchmark checks the exported board again independently.
