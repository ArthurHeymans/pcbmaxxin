//! Reconnect missing branches without releasing whole nets. Only the span
//! between two fixed boundary cells participates in the new negotiation.
use super::*;
use crate::ocean::planes::{CheckedPlanes, verify_local};

pub(super) struct Candidate {
    pub board: Board,
    pub summary: OceanSummary,
    pub state: CheckedPlanes,
    pub nets: Vec<Net>,
}

// A path can run in either direction. Keep the original indices until all
// replacements are legal so a failed attempt never modifies the incumbent.
struct Cut {
    path: usize,
    first: usize,
    last: usize,
}

#[derive(Clone, Copy)]
enum Start {
    // A plane split may need a different ordering of every lane in the cut.
    Rebuild,
    // On a missing signal, displace only the paths competing with the bridge.
    Retain,
}

struct Gap {
    task: usize,
    net: u32,
    start: Pin,
    end: Pin,
}

fn pin(grid: &Grid, id: usize) -> Pin {
    let mask = 1 << (id / grid.area);
    Pin {
        center: grid.xy(id),
        cell: id % grid.area,
        mask,
        terminal_mask: mask,
    }
}

impl Candidate {
    pub(super) fn repair(
        &mut self,
        rules: &Rules,
        project: &std::path::Path,
        rounds: usize,
        routing_ms: &mut f64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Fixed copper below uses a single clearance bank. A multi-class
        // solve needs separate reservations for every observer.
        if rules.classes.is_some() || self.state.checked.report.unconnected_count == 0 {
            return Ok(());
        }
        // Limit search and expensive refills separately across all open nets.
        let mut budget = 64;
        let mut checks = 6;
        let mut start = Instant::now();
        let mut seen = HashSet::new();
        while budget > 0 && checks > 0 && seen.len() < 32 {
            let Some((net, task, job, end)) = self.nets.iter().find_map(|n| {
                if !self
                    .state
                    .checked
                    .open_items
                    .contains_key(&self.board.net_name_by_id[&n.id])
                {
                    return None;
                }
                n.tasks.iter().enumerate().find_map(|(i, &job)| {
                    let Goal::Pin(end) = job.goal else {
                        return None;
                    };
                    (!n.route.paths.iter().any(|p| p.task == i) && !seen.contains(&(n.id, i)))
                        .then_some((n.id, i, job, end))
                })
            }) else {
                break;
            };
            seen.insert((net, task));
            let mut options = vec![(job.start, end)];
            if let Some(grid) = Grid::new(&self.board, rules) {
                for [a, b] in
                    islands::crossings(&grid, &self.board, net, &self.state.fills, job.start, end)
                {
                    options.push((pin(&grid, a), pin(&grid, b)));
                }
            }
            let opens = &self.state.checked.open_items[&self.board.net_name_by_id[&net]];
            let split = opens.iter().any(|pair| {
                matches!(
                    pair,
                    [crate::drc::Endpoint::Zone, crate::drc::Endpoint::Zone]
                )
            });
            let (mode, margins): (Start, &[f64]) = if split {
                (Start::Rebuild, &[1.5, 3., 5.])
            } else {
                (Start::Retain, &[1.5, 2., 2.5, 3., 3.5, 4., 5.])
            };
            'expand: for &margin in margins {
                for &(a, b) in &options {
                    if budget == 0 || checks == 0 {
                        break 'expand;
                    }
                    if (a.center.0 - b.center.0)
                        .abs()
                        .max((a.center.1 - b.center.1).abs())
                        > 18.
                    {
                        continue;
                    }
                    let gap = Gap {
                        task,
                        net,
                        start: a,
                        end: b,
                    };
                    budget -= 1;
                    let Some((board, summary, nets)) =
                        self.window(rules, &gap, margin, rounds.min(160), mode)
                    else {
                        continue;
                    };
                    *routing_ms += start.elapsed().as_secs_f64() * 1000.;
                    checks -= 1;
                    let state = verify_local(&board, project)?;
                    start = Instant::now();
                    let before = self.state.checked.report.unconnected_count;
                    let after = state.checked.report.unconnected_count;
                    if after < before && state.checked.improves(&self.state.checked) {
                        eprintln!(
                            "[local] {} margin {margin} mm: {before} -> {after} opens",
                            self.board.net_name_by_id[&net]
                        );
                        *self = Self {
                            board,
                            summary,
                            nets,
                            state,
                        };
                        break 'expand;
                    }
                }
            }
        }
        *routing_ms += start.elapsed().as_secs_f64() * 1000.;
        Ok(())
    }

    fn window(
        &self,
        rules: &Rules,
        gap: &Gap,
        margin: f64,
        rounds: usize,
        mode: Start,
    ) -> Option<(Board, OceanSummary, Vec<Net>)> {
        let start = Instant::now();
        let (a, b) = gap.start.center;
        let (c, d) = gap.end.center;
        let mut solver = Solver::new(&self.board, rules)?;
        let grid = &mut solver.grid;
        for id in 0..grid.area {
            let (x, y) = grid.xy(id);
            grid.solid[id] |= x < a.min(c) - margin
                || x > a.max(c) + margin
                || y < b.min(d) - margin
                || y > b.max(d) + margin;
        }
        let mut work = Vec::new();
        let mut mapping = Vec::new();
        for (idx, n) in self.nets.iter().enumerate() {
            let mut tasks = Vec::new();
            let mut cuts = Vec::new();
            if n.id == gap.net {
                tasks.push(Job {
                    net: gap.net,
                    start: gap.start,
                    goal: Goal::Pin(gap.end),
                    crossover: None,
                });
            }
            for (path, p) in n.route.paths.iter().enumerate() {
                let nodes = &p.nodes;
                let inside = |&id: &usize| !grid.solid[id % grid.area];
                let span = nodes
                    .iter()
                    .position(inside)
                    .zip(nodes.iter().rposition(inside));
                // Leave re-entering paths, plane drops and the two anchor
                // components intact. A cut never changes layers at its ends.
                let Some((first, last)) = span.filter(|&(lo, hi)| {
                    hi > lo + 1
                        && n.id != gap.net
                        && matches!(n.tasks[p.task].goal, Goal::Pin(_))
                        && nodes[lo..=hi].iter().all(inside)
                }) else {
                    islands::reserve(grid, n.id, p.used());
                    continue;
                };
                let fixed = nodes[..=first].iter().chain(&nodes[last..]).copied();
                let area = grid.area;
                let holes = p
                    .drills
                    .iter()
                    .copied()
                    .filter(|v| !moves_via(nodes, first, last, *v, area));
                islands::reserve(grid, n.id, fixed.chain(holes));
                tasks.push(Job {
                    net: n.id,
                    start: pin(grid, nodes[first]),
                    goal: Goal::Pin(pin(grid, nodes[last])),
                    crossover: None,
                });
                cuts.push(Cut { path, first, last });
            }
            if !tasks.is_empty() {
                mapping.push((idx, cuts));
                work.push(Net {
                    id: n.id,
                    routable: (0..tasks.len()).collect(),
                    tasks,
                    route: NetRoute::default(),
                    contested: 0,
                });
            }
        }
        if work.len() > 48 {
            return None;
        }
        // Each old span reserves its own clearance. With these seeds only
        // the new bridge starts without a path on the first round.
        if matches!(mode, Start::Retain) {
            for (n, (idx, cuts)) in work.iter_mut().zip(&mapping) {
                if cuts.is_empty() {
                    continue;
                }
                let paths = cuts
                    .iter()
                    .enumerate()
                    .map(|(task, cut)| {
                        let p = &self.nets[*idx].route.paths[cut.path];
                        let nodes = p.nodes[cut.first..=cut.last].to_vec();
                        let drills = p
                            .drills
                            .iter()
                            .copied()
                            .filter(|v| {
                                moves_via(&p.nodes, cut.first, cut.last, *v, solver.grid.area)
                            })
                            .collect();
                        Path {
                            task,
                            nodes,
                            drills,
                        }
                    })
                    .collect();
                n.route = solver.stamp_paths(n.id, paths);
                n.route.occupy(&mut solver.grid, true);
            }
        }
        let saved = solver.compete(&mut work, rounds, Phase::Initial);
        solver.legalize_best(&mut work, &saved);
        if work.iter().any(|n| {
            n.route.paths.len() != n.tasks.len() || n.conflicts(&solver.grid).next().is_some()
        }) {
            return None;
        }
        let mut nets = self.nets.clone();
        for (n, (idx, cuts)) in work.into_iter().zip(mapping) {
            let paths = &mut nets[idx].route.paths;
            for mut replacement in n.route.paths {
                if n.id == gap.net {
                    replacement.task = gap.task;
                    paths.push(replacement);
                    continue;
                }
                let Cut { path, first, last } = cuts[replacement.task];
                let p = &mut paths[path];
                if replacement.nodes.first() != Some(&p.nodes[first]) {
                    replacement.nodes.reverse();
                }
                if replacement.nodes.first() != Some(&p.nodes[first])
                    || replacement.nodes.last() != Some(&p.nodes[last])
                {
                    return None;
                }
                p.drills
                    .retain(|&v| !moves_via(&p.nodes, first, last, v, solver.grid.area));
                p.drills.extend(replacement.drills);
                p.nodes.splice(first..=last, replacement.nodes);
            }
        }
        let mut trial = self.board.clone();
        let stats = emit_routes(&mut trial, &solver.grid, rules, &nets, start);
        // Plane repair only appends copper. Keep those already-verified
        // spokes and bridges, including ones outside the search rectangle.
        trial.append_routes(
            self.board.segments[self.summary.total_segments..].to_vec(),
            self.board.vias[self.summary.signal_vias + self.summary.power_vias..].to_vec(),
        );
        Some((trial, stats, nets))
    }
}

fn moves_via(nodes: &[usize], first: usize, last: usize, via: usize, area: usize) -> bool {
    nodes[first..=last]
        .windows(2)
        .any(|p| p[0] / area != p[1] / area && p[0] % area == via % area)
}
