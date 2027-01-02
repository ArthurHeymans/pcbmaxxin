//! Reconnect missing branches without releasing whole nets. Only the span
//! between two fixed boundary cells participates in the new negotiation.
use super::*;
use crate::ocean::planes::{CheckedPlanes, verify_local};

#[derive(Clone)]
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

#[derive(Clone, Copy, Debug)]
enum Pass {
    Rectangle,
    Independent,
    Corridor,
    // Release the old spans, then pull legal routes back toward the original copper.
    RebuildCorridor,
}

struct Gap {
    task: usize,
    net: u32,
    start: Pin,
    end: Pin,
    region: Region,
}

enum Region {
    Rectangle,
    Corridor {
        route: Vec<usize>,
        conflicts: Vec<usize>,
        shoulder: usize,
    },
}

impl Region {
    fn restrict(&self, grid: &mut Grid, gap: &Gap, margin: f64) {
        match self {
            Self::Rectangle => {
                let (a, b) = grid.xy(gap.start.cell);
                let (c, d) = grid.xy(gap.end.cell);
                for id in 0..grid.area {
                    let (x, y) = grid.xy(id);
                    grid.solid[id] |= x < a.min(c) - margin
                        || x > a.max(c) + margin
                        || y < b.min(d) - margin
                        || y > b.max(d) + margin;
                }
            }
            Self::Corridor {
                route,
                conflicts,
                shoulder,
            } => {
                // The shoulder links the wider areas where the
                // provisional route actually encounters occupied copper.
                let mut allowed = vec![false; grid.area];
                let radius = (margin / grid.pitch).ceil() as usize;
                for (points, r) in [(route, *shoulder), (conflicts, radius)] {
                    for &xy in points {
                        let (x, y) = (xy % grid.nx, xy / grid.nx);
                        for row in y.saturating_sub(r)..=(y + r).min(grid.ny - 1) {
                            allowed[row * grid.nx + x.saturating_sub(r)
                                ..=row * grid.nx + (x + r).min(grid.nx - 1)]
                                .fill(true);
                        }
                    }
                }
                for (solid, inside) in grid.solid.iter_mut().zip(allowed) {
                    *solid |= !inside;
                }
            }
        }
    }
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
        scope: &RoutingScope,
        project: &std::path::Path,
        rounds: usize,
        routing_ms: &mut f64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Fixed copper below uses a single clearance bank. A multi-class
        // solve needs separate reservations for every observer.
        if scope.rules().classes.is_some() || self.state.checked.report.unconnected_count == 0 {
            return Ok(());
        }
        let mut alternate = self.clone();
        let reused = self.pass(scope, project, rounds, routing_ms, Pass::Rectangle)?;
        if self.state.checked.report.unconnected_count > 0 {
            self.pass(scope, project, rounds, routing_ms, Pass::Corridor)?;
        }
        let opens = self.state.checked.report.unconnected_count;
        if opens == 0 {
            return Ok(());
        }
        // A cheap attachment to a fixed barrel can block a later branch.
        // Try independent escapes, but keep the incumbent as the DRC baseline.
        if reused {
            alternate.pass(scope, project, rounds, routing_ms, Pass::Independent)?;
            if alternate.state.checked.report.unconnected_count > 0 {
                alternate.pass(scope, project, rounds, routing_ms, Pass::Corridor)?;
            }
        }
        if !reused || alternate.state.checked.report.unconnected_count > opens {
            self.pass(scope, project, rounds, routing_ms, Pass::RebuildCorridor)?;
            return Ok(());
        }
        if alternate.state.checked.report.unconnected_count > 0 {
            alternate.pass(scope, project, rounds, routing_ms, Pass::RebuildCorridor)?;
        }
        if alternate.state.checked.report.unconnected_count >= opens {
            return Ok(());
        }
        if !alternate.state.checked.improves(&self.state.checked) {
            let start = Instant::now();
            let tracks = crate::ocean::planes::reconnect_islands(
                &alternate.board,
                &alternate.state,
                Some(&self.state.checked),
                scope.rules().clearance,
                4,
            );
            *routing_ms += start.elapsed().as_secs_f64() * 1000.;
            if tracks.is_empty() {
                return Ok(());
            }
            alternate.board.append_routes(tracks.clone(), vec![]);
            alternate.repairs.tracks.extend(tracks);
            alternate.state = verify_local(&alternate.board, project)?;
        }
        if alternate.state.checked.report.unconnected_count < opens
            && alternate.state.checked.improves(&self.state.checked)
        {
            eprintln!(
                "[local] verified alternate: {opens} -> {} opens",
                alternate.state.checked.report.unconnected_count
            );
            *self = alternate;
        }
        Ok(())
    }

    fn pass(
        &mut self,
        scope: &RoutingScope,
        project: &std::path::Path,
        rounds: usize,
        routing_ms: &mut f64,
        pass: Pass,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let rules = scope.rules();
        let mut reused = false;
        // Limit search and expensive refills separately across all open nets.
        let (mut budget, mut checks, max_span) = match pass {
            Pass::Rectangle | Pass::Independent => (64, 6, 18.),
            Pass::Corridor => (24, 3, 40.),
            Pass::RebuildCorridor => (12, 3, 40.),
        };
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
            let (mode, margins): (Start, &[f64]) = match pass {
                Pass::Corridor => (Start::Retain, &[1.5, 3., 4.]),
                Pass::RebuildCorridor => (Start::Rebuild, &[5.]),
                Pass::Rectangle | Pass::Independent if split => (Start::Rebuild, &[1.5, 3., 5.]),
                Pass::Rectangle | Pass::Independent => {
                    (Start::Retain, &[1.5, 2., 2.5, 3., 3.5, 4., 5.])
                }
            };
            let mut gaps = Vec::new();
            // Every guide for this missing branch sees the same fixed
            // copper and demand. Reuse that grid until verification.
            let mut guide = None;
            for (a, b) in options {
                if (a.center.0 - b.center.0)
                    .abs()
                    .max((a.center.1 - b.center.1).abs())
                    > max_span
                {
                    continue;
                }
                let region = match pass {
                    Pass::Rectangle | Pass::Independent => Region::Rectangle,
                    Pass::Corridor | Pass::RebuildCorridor => {
                        // Each guide consumes one search. Reserve a window
                        // for every viable guide before trying another one.
                        if budget < gaps.len() + 2 {
                            break;
                        }
                        budget -= 1;
                        if guide.is_none() {
                            guide = self.guide_solver(scope, net);
                        }
                        let Some(solver) = guide.as_mut() else { break };
                        let shoulder = if matches!(pass, Pass::RebuildCorridor) {
                            6
                        } else {
                            1
                        };
                        let Some(region) = Self::corridor(solver, net, a, b, shoulder) else {
                            continue;
                        };
                        region
                    }
                };
                gaps.push(Gap {
                    task,
                    net,
                    start: a,
                    end: b,
                    region,
                });
            }
            drop(guide);
            'expand: for &margin in margins {
                for gap in &gaps {
                    if budget == 0 || checks == 0 {
                        break 'expand;
                    }
                    budget -= 1;
                    let Some((mut board, summary, nets, shared_barrel)) =
                        self.window(scope, gap, margin, rounds.min(160), mode, pass)
                    else {
                        continue;
                    };
                    *routing_ms += start.elapsed().as_secs_f64() * 1000.;
                    checks -= 1;
                    let mut state = verify_local(&board, project)?;
                    start = Instant::now();
                    let before = self.state.checked.report.unconnected_count;
                    let mut links = Vec::new();
                    if matches!(pass, Pass::RebuildCorridor)
                        && checks > 0
                        && state.checked.report.unconnected_count < before
                        && !state.checked.improves(&self.state.checked)
                    {
                        links = crate::ocean::planes::reconnect_islands(
                            &board,
                            &state,
                            Some(&self.state.checked),
                            rules.clearance,
                            4,
                        );
                        if !links.is_empty() {
                            board.append_routes(links.clone(), vec![]);
                            *routing_ms += start.elapsed().as_secs_f64() * 1000.;
                            checks -= 1;
                            state = verify_local(&board, project)?;
                            start = Instant::now();
                        }
                    }
                    let after = state.checked.report.unconnected_count;
                    if after < before && state.checked.improves(&self.state.checked) {
                        self.repairs.tracks.extend(links);
                        eprintln!(
                            "[local] {pass:?} {} margin {margin} mm: {before} -> {after} opens",
                            self.board.net_name_by_id[&net]
                        );
                        reused |= shared_barrel;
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
        Ok(reused)
    }

    fn freeze_net_leads(&self, grid: &mut Grid, rules: &Rules, target: u32) {
        for n in &self.nets {
            if n.id == target {
                for lead in &n.leads {
                    grid.freeze_leads(rules, &lead.segments);
                }
            } else {
                for lead in n.used_leads() {
                    grid.freeze_leads(rules, &lead.segments);
                }
            }
        }
    }

    // A guide can cross existing tracks at a price. It only selects the
    // editable cells; the real solve starts over against fixed obstacles.
    fn guide_solver<'a>(&'a self, scope: &'a RoutingScope, net: u32) -> Option<Solver<'a>> {
        let mut solver = Solver::new_in(&self.board, scope, None)?;
        let grid = &mut solver.grid;
        grid.freeze_repairs(scope.rules(), &self.repairs);
        self.freeze_net_leads(grid, scope.rules(), net);
        for n in &self.nets {
            if n.id == net {
                islands::reserve(grid, n.id, n.route.used());
                solver.search.set_fixed_centers(grid, n);
            } else {
                for id in solver.search.stamp(grid, 0, &n.route.paths) {
                    grid.cells[id as usize].demand += 1;
                }
            }
        }
        Some(solver)
    }

    fn corridor(
        solver: &mut Solver<'_>,
        net: u32,
        start: Pin,
        end: Pin,
        shoulder: usize,
    ) -> Option<Region> {
        let grid = &solver.grid;
        let job = Job {
            net,
            start,
            goal: Goal::Pin(end),
            crossover: None,
        };
        let path = solver.search.route(
            grid,
            solver.board,
            solver.rules,
            &job,
            Mode::Rescue(100),
            false,
        )?;
        let conflicts = path
            .used()
            .filter(|&id| grid.cells[id].demand != 0)
            .map(|id| id % grid.area)
            .collect();
        let route = path.nodes.into_iter().map(|id| id % grid.area).collect();
        Some(Region::Corridor {
            route,
            conflicts,
            shoulder,
        })
    }

    fn window(
        &self,
        scope: &RoutingScope,
        gap: &Gap,
        margin: f64,
        rounds: usize,
        mode: Start,
        pass: Pass,
    ) -> Option<(Board, OceanSummary, Vec<Net>, bool)> {
        let start = Instant::now();
        let rules = scope.rules();
        let mut solver = Solver::new_in(&self.board, scope, None)?;
        let grid = &mut solver.grid;
        grid.freeze_repairs(rules, &self.repairs);
        self.freeze_net_leads(grid, rules, gap.net);
        gap.region.restrict(grid, gap, margin);
        let mut work = Vec::new();
        let mut mapping = Vec::new();
        for (idx, n) in self.nets.iter().enumerate() {
            let mut tasks = Vec::new();
            let mut cuts = Vec::new();
            if n.id == gap.net {
                if !matches!(pass, Pass::Independent) {
                    solver.search.set_fixed_centers(grid, n);
                }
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
                    leads: Vec::new(),
                    route: NetRoute::default(),
                    contested: Some(0),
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
        if matches!(pass, Pass::RebuildCorridor) {
            // A legal detour can expose an isolated sliver of a formerly
            // covered zone. Prefer the old centerlines only after solving
            // congestion, so this bias cannot prevent the bridge itself.
            let mut field = vec![10; solver.grid.cells.len()];
            for _ in 0..3 {
                let mut changed = false;
                for (n, (idx, cuts)) in work.iter_mut().zip(&mapping) {
                    if cuts.is_empty() {
                        continue;
                    }
                    let old = &self.nets[*idx].route;
                    for id in old.used() {
                        field[id] = 0;
                    }
                    let displaced = |r: &NetRoute| r.used().filter(|&id| field[id] != 0).count();
                    n.route.occupy(&mut solver.grid, false);
                    for reverse in [false, true] {
                        let route = solver.propose(
                            n,
                            Mode::Follow {
                                field: &field,
                                weight: 60,
                            },
                            reverse,
                        );
                        if route.paths.len() == n.tasks.len()
                            && displaced(&route) < displaced(&n.route)
                        {
                            n.route = route;
                            changed = true;
                        }
                    }
                    n.route.occupy(&mut solver.grid, true);
                    for id in old.used() {
                        field[id] = 10;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        let mut shared_barrel = false;
        let mut nets = self.nets.clone();
        for (n, (idx, cuts)) in work.into_iter().zip(mapping) {
            let paths = &mut nets[idx].route.paths;
            for mut replacement in n.route.paths {
                if n.id == gap.net {
                    // New drill records cover only fresh layer transitions.
                    let area = solver.grid.area;
                    shared_barrel = replacement.nodes.windows(2).any(|p| {
                        p[0] / area != p[1] / area
                            && !replacement
                                .drills
                                .contains(&(solver.grid.holes + p[0] % area))
                    });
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
        if nets.iter().any(|n| {
            let grid = solver.grid.for_net(n.id);
            n.route.paths.iter().any(|p| grid.path_clips(&p.nodes))
        }) {
            return None;
        }
        let mut trial = self.board.clone();
        let stats = emit_routes(&mut trial, &solver.grid, rules, &nets, start);
        // Plane repair only appends copper. Keep those already-verified
        // spokes and bridges, including ones outside the search rectangle.
        trial.append_routes(self.repairs.tracks.clone(), self.repairs.vias.clone());
        Some((trial, stats, nets, shared_barrel))
    }
}

#[test]
fn a_local_branch_can_cross_a_fixed_barrel_without_redrilling() {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ulx3s-plane.kicad_pcb");
    let mut board = Board::load(&file).unwrap();
    // Route the fixture's opposite-face pads directly rather than dropping
    // both to the plane. Then freeze the first path and revisit the span.
    board.pours.clear();
    let rules = Rules::for_project(&board, &Knobs::default(), &file, 0.1, false).unwrap();
    let scope = RoutingScope::full(&board, rules.clone());
    let mut solver = Solver::new_in(&board, &scope, None).unwrap();
    let mut net = requests(&solver.grid, &board, &rules).pop().unwrap();
    net.route = solver.propose(&net, Mode::Legal, false);
    assert_eq!(net.route.paths[0].drills.len(), 1);
    islands::reserve(&mut solver.grid, net.id, net.route.used());
    let without_reuse = solver.propose(&net, Mode::Legal, true);
    assert_eq!(without_reuse.paths[0].drills.len(), 1);
    solver.search.set_fixed_centers(&solver.grid, &net);
    let span = solver.propose(&net, Mode::Legal, true);
    assert!(span.paths[0].drills.is_empty());
    let area = solver.grid.area;
    assert!(moves_via(
        &span.paths[0].nodes,
        0,
        span.paths[0].nodes.len() - 1,
        net.route.paths[0].drills[0],
        area
    ));

    // Registering the real barrel under a different owner must not allow `net`
    // to reuse it; registering both owners must keep `net` reusing its own
    // barrel, and removing `net`'s entry must force a new drill again.
    let barrel_xy = net.route.paths[0].drills[0] - solver.grid.holes;
    let other_net = net.id + 1;
    solver.search.fixed_centers_mut().clear();
    solver
        .search
        .fixed_centers_mut()
        .set(other_net, vec![barrel_xy]);
    let foreign_only = solver.propose(&net, Mode::Legal, true);
    assert_eq!(foreign_only.paths[0].drills.len(), 1);

    solver
        .search
        .fixed_centers_mut()
        .set(net.id, vec![barrel_xy]);
    let both_owners = solver.propose(&net, Mode::Legal, true);
    assert!(both_owners.paths[0].drills.is_empty());

    solver.search.fixed_centers_mut().set(net.id, vec![]);
    let after_removal = solver.propose(&net, Mode::Legal, true);
    assert_eq!(after_removal.paths[0].drills.len(), 1);
}

fn moves_via(nodes: &[usize], first: usize, last: usize, via: usize, area: usize) -> bool {
    nodes[first..=last]
        .windows(2)
        .any(|p| p[0] / area != p[1] / area && p[0] % area == via % area)
}
