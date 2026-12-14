//! Reconnect missing branches without releasing whole nets. Only the span
//! between two fixed boundary cells participates in the new negotiation.
use super::*;
use crate::ocean::planes::{CheckedPlanes, verify_local};

pub(super) struct Candidate {
    pub board: Board,
    pub summary: OceanSummary,
    pub state: CheckedPlanes,
    pub nets: Vec<Net>,
    pub repairs: islands::Bridge,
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
            let Some((n, task, job, end)) = self.nets.iter().find_map(|n| {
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
                        .then_some((n, i, job, end))
                })
            }) else {
                break;
            };
            let net = n.id;
            seen.insert((net, task));
            let mut options = vec![(job.start, end)];
            if let Some(grid) = Grid::refill(&self.board, rules) {
                for [a, b] in
                    islands::crossings(&grid, &self.board, n, &self.state.fills, job.start, end)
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
                        self.board = board;
                        self.summary = summary;
                        self.nets = nets;
                        self.state = state;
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
        let mut solver = Solver::new(&self.board, rules)?;
        let grid = &mut solver.grid;
        let (a, b) = grid.xy(gap.start.cell);
        let (c, d) = grid.xy(gap.end.cell);
        grid.freeze_repairs(rules, &self.repairs);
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
            // Off-grid repairs can touch the middle of a step. Keep the
            // host span fixed, not every unrelated branch of a large pour.
            let tracks: Vec<_> = self
                .repairs
                .tracks
                .iter()
                .filter(|s| s.net_id == n.id)
                .collect();
            let vias: Vec<_> = self
                .repairs
                .vias
                .iter()
                .filter(|v| v.net_id == n.id)
                .collect();
            let attached = |grid: &Grid, &id: &usize| {
                if tracks.is_empty() && vias.is_empty() {
                    return false;
                }
                let point = grid.xy(id);
                let radius = rules.width.max(rules.diameter) / 2.
                    + grid.pitch * std::f64::consts::FRAC_1_SQRT_2;
                tracks.iter().any(|s| {
                    crate::ocean::pt_seg_dist(point, (s.x0, s.y0), (s.x1, s.y1))
                        <= radius + s.width / 2.
                }) || vias
                    .iter()
                    .any(|v| (v.x - point.0).hypot(v.y - point.1) <= radius + v.size / 2.)
            };
            let mut endpoints = HashSet::new();
            let mut shared = HashSet::new();
            let mut transitions = HashSet::new();
            for path in &n.route.paths {
                endpoints.extend(
                    path.nodes
                        .first()
                        .into_iter()
                        .chain(path.nodes.last())
                        .copied(),
                );
                for pair in path.nodes.windows(2) {
                    if pair[0] / grid.area != pair[1] / grid.area
                        && !transitions.insert(pair[0] % grid.area)
                    {
                        shared.insert(pair[0] % grid.area);
                    }
                }
            }
            // A plane drop may finish on an earlier branch's barrel without
            // owning its drill or containing a layer transition of its own.
            shared.extend(
                endpoints
                    .iter()
                    .map(|id| id % grid.area)
                    .filter(|xy| transitions.contains(xy)),
            );
            for (path, p) in n.route.paths.iter().enumerate() {
                let nodes = &p.nodes;
                // A fixed junction separates two possible edits. Choose one
                // contiguous span per path so splice indices remain stable.
                let mut span = None;
                let mut from = 0;
                if n.id != gap.net && matches!(n.tasks[p.task].goal, Goal::Pin(_)) {
                    for (i, &id) in nodes.iter().enumerate() {
                        if grid.solid[id % grid.area]
                            || shared.contains(&(id % grid.area))
                            || attached(grid, &id)
                        {
                            from = i + 1;
                            continue;
                        }
                        if i > from + 1 && span.is_none_or(|(lo, hi)| i - from > hi - lo) {
                            span = Some((from, i));
                        }
                        if endpoints.contains(&id) {
                            from = i;
                        }
                    }
                }
                let Some((first, last)) = span else {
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
        trial.append_routes(self.repairs.tracks.clone(), self.repairs.vias.clone());
        Some((trial, stats, nets))
    }
}

fn moves_via(nodes: &[usize], first: usize, last: usize, via: usize, area: usize) -> bool {
    nodes[first..=last]
        .windows(2)
        .any(|p| p[0] / area != p[1] / area && p[0] % area == via % area)
}
