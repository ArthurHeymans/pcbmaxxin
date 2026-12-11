# Ocean routing checks

Use the KiCad 10.0.8 CLI and a release build. Set up CUDA and NVRTC for the GPU build. Keep the same backend across runs. Local board files are not redistributed. `inputs.sha256` pins the exact inputs, including project files. Use `--boards` to point at a directory with those names. The BL616CL project may also live in a sibling `bl616cl` checkout.

```sh
cargo build --release --features pcbmaxxin-cli/gpu
python3 benchmarks/check.py --boards benchmarks/boards --repair-planes bl616cl-devboard icepico
python3 benchmarks/check.py --boards benchmarks/boards usb_gbe ulx3s stm32h7
```

The script prints the run directory and saves each original, output, log and refilled KiCad JSON report there. Pass a new `--output` directory to keep the reports. The exit status is nonzero for any open connection, new error, dangling track or dangling via. Errors are compared by type, item description and location rather than by total count or UUID. The input BL616CL project reuses some pad UUIDs across connectors. Inspect other warnings in the reports too.

`bl616cl-devboard` uses 16 universes and 360 shove iterations. Other boards use 8 and 300. All use 0.25 mm coarse pitch. `--engines original` measures only the inputs. `--engines freeroute` invokes the external Specctra comparison with 12 passes. A rejected DSN or an empty imported session is a failed comparison, not a routing score. Keep `hackrf_one` and `glasgow_revC2` out of tuning runs as holdouts.

`ulx3s.kicad_pro` reproduces the previous standalone 5 mil evaluation profile. It is not the upstream project file. The original boards are not equally clean: the reference STM32H7 already has two opens, and USB GbE and ULX3S have pre-existing electrical errors. The test still requires zero opens on the output.

## Plane repair

To check a routed board independently:

```sh
./target/release/pcbmaxxin repair-planes routed.kicad_pcb -o repaired.kicad_pcb --json
```

This step is for Ocean output with through vias. It refills a scratch copy, finds separate inner copper islands on a net reported open, then tries to link existing vias on an outer layer. It accepts a bridge only if another KiCad check reports fewer opens and no increase in the tracked violations. The command does not move components, change clearances or insert new vias. It does not repair arbitrary planes without accessible vias.
