//! A coarse path is a preference, never proof that a trace fits. The
//! detailed search owns all copper and can leave the corridor anywhere.
use super::super::{Goal, Mode, Net, Solver};
use super::Result;
use pcbmaxxin_gpu::{GpuWaveProblem, gpu_available, run_gpu_wavefront};
use serde::Deserialize;
use std::{cmp::Reverse, collections::BinaryHeap};

#[derive(Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Guide {
    #[default]
    Direct,
    Cpu,
    Cuda,
}

const TILE: usize = 12;

pub(in crate::ocean::negotiated) struct Corridor {
    nx: usize,
    ny: usize,
    penalty: Vec<u8>,
}

impl Corridor {
    pub(in crate::ocean::negotiated) fn cost(&self, x: usize, y: usize, layer: usize) -> u32 {
        self.penalty[(layer * self.ny + y / TILE) * self.nx + x / TILE] as u32
    }
}

fn cpu_path(p: &GpuWaveProblem, src: u32, dst: u32) -> Vec<u32> {
    let mut cost = vec![u32::MAX; p.cell_cost.len()];
    let mut parent = vec![u32::MAX; cost.len()];
    let mut heap = BinaryHeap::from([Reverse((0, src))]);
    let area = p.nx * p.ny;
    cost[src as usize] = 0;
    while let Some(Reverse((d, u))) = heap.pop() {
        if u == dst {
            break;
        }
        if d > cost[u as usize] {
            continue;
        }
        let mut relax = |v: u32, step| {
            let i = v as usize;
            let candidate = d + step + if v == dst { 0 } else { p.cell_cost[i] };
            if candidate < cost[i] {
                cost[i] = candidate;
                parent[i] = u;
                heap.push(Reverse((candidate, v)));
            } else if candidate == cost[i] {
                parent[i] = parent[i].min(u);
            }
        };
        let x = u % p.nx;
        let y = u % area / p.nx;
        if x > 0 {
            relax(u - 1, 10);
        }
        if x + 1 < p.nx {
            relax(u + 1, 10);
        }
        if y > 0 {
            relax(u - p.nx, 10);
        }
        if y + 1 < p.ny {
            relax(u + p.nx, 10);
        }
        if u >= area {
            relax(u - area, p.via_cost);
        }
        if u + area < area * p.nlayers {
            relax(u + area, p.via_cost);
        }
    }
    let mut path = vec![dst];
    let mut u = dst;
    while u != src {
        u = parent[u as usize];
        if u == u32::MAX {
            return vec![];
        }
        path.push(u);
    }
    path
}

// Seed long point-to-point jobs before negotiation. Coarse cost is the
// occupied fraction of the tile; even a full tile may contain a legal pad.
pub(super) fn seed(solver: &mut Solver<'_>, nets: &mut [Net], backend: Guide) -> Result<usize> {
    if backend == Guide::Direct {
        return Ok(0);
    }
    let g = &solver.grid;
    let nx = g.nx.div_ceil(TILE);
    let ny = g.ny.div_ceil(TILE);
    let volume = nx * ny * g.layers.len();
    let cell = |xy: usize, l: usize| ((l * ny + xy / g.nx / TILE) * nx + xy % g.nx / TILE) as u32;
    let jobs = nets
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            let [job] = n.tasks.as_slice() else {
                return None;
            };
            let Goal::Pin(other) = job.goal else {
                return None;
            };
            if n.routable.is_empty() || job.start.mask == 0 || other.mask == 0 {
                return None;
            }
            let layer = |mask: u32| mask.trailing_zeros() as usize;
            let src = cell(job.start.cell, layer(job.start.mask));
            let dst = cell(other.cell, layer(other.mask));
            (src != dst).then_some((i, src, dst))
        })
        .collect::<Vec<_>>();
    if jobs.is_empty() {
        return Ok(0);
    }
    if backend == Guide::Cuda && !gpu_available() {
        return Err("CUDA guide requested but GPU unavailable".into());
    }
    let mut cost = vec![0u32; volume];
    for (i, c) in g.cells[..g.holes].iter().enumerate() {
        if c.owner != 0 || g.solid[i % g.area] {
            cost[cell(i % g.area, i / g.area) as usize] += 1;
        }
    }
    for c in &mut cost {
        *c = 40 * *c / (TILE * TILE) as u32;
    }
    let mut problem = GpuWaveProblem {
        nx: nx as u32,
        ny: ny as u32,
        nlayers: g.layers.len() as u32,
        via_cost: solver.rules.via_steps().div_ceil(TILE as u32).max(10),
        cell_cost: cost,
        src_cells: vec![],
        dst_cells: vec![],
    };
    let mut corridor = Corridor {
        nx,
        ny,
        penalty: vec![0; volume],
    };
    let mut count = 0;
    // Bound device distance, parent and frontier buffers per launch.
    for batch in jobs.chunks((4_000_000 / volume).clamp(1, 128)) {
        let paths = match backend {
            Guide::Cuda => {
                problem.src_cells = batch.iter().map(|j| j.1).collect();
                problem.dst_cells = batch.iter().map(|j| j.2).collect();
                let result = run_gpu_wavefront(&problem)?;
                eprintln!(
                    "[guide] CUDA {} corridors, {:.3} ms kernel",
                    batch.len(),
                    result.kernel_ms
                );
                result.paths
            }
            Guide::Cpu => batch
                .iter()
                .map(|&(_, a, b)| cpu_path(&problem, a, b))
                .collect(),
            Guide::Direct => unreachable!(),
        };
        for (&(index, _, _), path) in batch.iter().zip(paths) {
            if path.is_empty() {
                continue;
            }
            corridor.penalty.fill(5);
            for i in path {
                corridor.penalty[i as usize] = 0;
            }
            let net = &mut nets[index];
            let candidate = solver.propose(net, Mode::Guided(&corridor), false);
            if candidate.paths.len() == 1 {
                net.route = candidate;
                net.route.occupy(&mut solver.grid, true);
                net.contested = Some(0);
                count += 1;
            }
        }
    }
    Ok(count)
}
