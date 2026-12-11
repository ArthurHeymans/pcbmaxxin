# pcbmaxxin

GPU-accelerated, knob-steerable PCB place-and-route engine for KiCad (`.kicad_pcb`), built for tight AI/human iteration loops.

## Architecture

- **`pcbmaxxin-core`**: Lossless KiCad 8/9/10 S-expression parser & writer, `Board` IR, declarative `Knobs` (`pcbmaxxin.toml`), layout metrics, and PNG layer/ratsnest/congestion renderer.
- **`pcbmaxxin-gpu`**: Optional CUDA backend (`--features gpu`, via `cudarc` dynamic loading) for batched multi-seed analytical placement and 3D grid PathFinder wavefront routing.
- **`pcbmaxxin-pnr`**: CPU/GPU placement engine + deterministic overlap legalizer, RUDY congestion estimator, 3D grid PathFinder router, and `kicad-cli pcb drc` integration.
- **`pcbmaxxin-cli`**: Command-line interface (`inspect`, `place`, `route`, `render`, `drc`).

## Ocean routing

```bash
cargo build --release --features pcbmaxxin-cli/gpu
./target/release/pcbmaxxin ocean input.kicad_pcb -o routed.kicad_pcb \
  --pitch 0.25 --universes 16 --shove-iters 360 --drc --json
```

Ocean strips existing tracks and vias. Use a separate output path. By default Rayon searches coarse routes and CUDA handles shove when available. `--gpu-wave` selects the optional GPU coarse search. The CPU checks candidate edits against layer-specific copper contacts before accepting them. Hard-short removal can still disconnect a net.

`summary.routed_connections` counts explicit routing goals met by emitted copper. It is not a KiCad ratsnest count. This graph models through vias, pads and straight tracks, not filled zone islands or all KiCad rules. Always check `drc.unconnected_count` and `drc.by_type` after zone refill. Neither percentage routed nor zero clearance errors alone establishes a complete board.

See [the routing checks](benchmarks/README.md) for pinned inputs and the pass criteria.

## Quick Start

```bash
# Inspect a KiCad board and generate a starter knobs file
cargo run --release -- inspect board.kicad_pcb --init-knobs pcbmaxxin.toml

# Run multi-seed placement (CPU or RTX GPU with --features gpu)
cargo run --release --features gpu -- place board.kicad_pcb -o placed.kicad_pcb --knobs pcbmaxxin.toml --seeds 128 --gpu --render placed.png

# Strip and route a board, then verify with kicad-cli DRC
cargo run --release --features gpu -- route placed.kicad_pcb -o routed.kicad_pcb --strip --gpu --drc --render routed.png
```
