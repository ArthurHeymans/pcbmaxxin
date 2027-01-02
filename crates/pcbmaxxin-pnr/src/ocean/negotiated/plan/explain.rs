//! Diagnose a single net against retained copper. Neither the independent
//! branch probes nor the relaxed path are candidates for publication.
use super::super::{Circuit, CopperRef, Mode, Pin2Pin, ProbeCosts, ProbePolicy, Resource, Step};
use super::{
    Board, Goal, Knobs, Path, Result, Rules, Solver, Value, json, resolve, selected_requests,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::num::NonZeroU32;

pub fn explain(input: &Path, net: &str, layers: &[String]) -> Result<Value> {
    probe(input, Board::load(input)?, net, layers)
}

pub(super) fn probe(input: &Path, mut board: Board, net: &str, layers: &[String]) -> Result<Value> {
    let id = resolve(&board, net)?;
    let mut knobs = Knobs::default();
    knobs.infer_from_board(&board, input);
    let rules = Rules::for_routed(&board, &knobs, input)?;
    let tracks: Vec<_> = board
        .segments
        .iter()
        .filter(|s| s.net_id == id)
        .cloned()
        .collect();
    // The routing model reserves a barrel on every layer. It cannot prove
    // electrical connectivity through a blind, buried or micro via.
    let through_only = board.vias.iter().zip(board.doc.ast().vias.iter().filter(|v|v.at.is_some()))
        .filter(|(via,_)|via.net_id==id)
        .all(|(_,meta)|matches!(meta.via_type.as_deref(),None|Some("through"))
            && matches!(meta.layers.as_slice(),[a,b] if (a=="F.Cu" && b=="B.Cu") || (a=="B.Cu" && b=="F.Cu")));
    let vias: Vec<_> = board
        .vias
        .iter()
        .filter(|v| v.net_id == id)
        .cloned()
        .collect();
    board.strip_nets(&HashSet::from([id]))?;
    let scope = super::super::RoutingScope::for_task(&board, &rules, HashSet::from([id]), None)
        .ok_or("unsupported layer stack or grid too large")?;
    let mut solver = Solver::new_in(&board, &scope, None)
        .ok_or("unsupported layer stack or grid too large")?;
    solver.grid.seal_forbidden();
    for layer in layers {
        if !solver.grid.layers.contains(layer) {
            return Err(format!("unavailable signal layer {layer}").into());
        }
    }
    solver.grid.restrict_layers(layers);
    let target = selected_requests(&solver.grid, &board, scope.rules(), |n| n == id)
        .pop()
        .ok_or("no routable terminal pair")?;
    let grid = solver.grid.for_net(id);
    let goals: Vec<_> = target
        .tasks
        .iter()
        .filter_map(|job| {
            let Goal::Pin(other) = job.goal else {
                return None;
            };
            Some(Pin2Pin {
                net_id: id,
                src_xy: job.start.center,
                src_layers: job.start.terminal_mask,
                dst_xy: other.center,
                dst_layers: other.terminal_mask,
                hpwl: 0.,
            })
        })
        .collect();
    let circuit = Circuit::new(&board, &grid.layers, &goals);
    let existing = through_only.then(|| circuit.explicit_connections(&tracks, &vias));
    Ok(diagnose(
        &mut solver,
        &target,
        layers,
        Scope::Independent(existing),
    ))
}

// The failed group still owns its original job indices and access points.
// Probe missing branches against retained copper and the other members'
// provisional paths. This diagnoses the last topology, not a proof of failure.
pub(super) fn failure(
    board: &Board,
    scope: &super::super::RoutingScope,
    task: Option<&super::Task>,
    target: &super::Net,
) -> Option<Value> {
    let mut solver = Solver::new_in(board, scope, None)?;
    solver.grid.seal_forbidden();
    let layers = task.map_or(&[][..], |t| &t.layers[..]);
    solver.grid.restrict_layers(layers);
    if let Some(t) = task {
        solver.grid.prefer(&t.prefer_layers, t.corridor_mm);
    }
    Some(diagnose(&mut solver, target, layers, Scope::FailedGroup))
}

enum Scope {
    Independent(Option<Vec<bool>>),
    FailedGroup,
}

fn diagnose(
    solver: &mut Solver<'_>,
    target: &super::Net,
    layers: &[String],
    scope: Scope,
) -> Value {
    let id = target.id;
    let board = solver.board;
    let rules = solver.rules;
    let net = &board.net_name_by_id[&id];
    let grid = solver.grid.for_net(id);
    let failed = matches!(scope, Scope::FailedGroup);
    let mut existing = match scope {
        Scope::Independent(Some(connected)) => connected.into_iter(),
        _ => Vec::new().into_iter(),
    };
    let mut probe = ProbeCosts::new(grid);
    grid.visit_copper(rules, &board.segments, &board.vias, |res, _| {
        probe.mark(res);
    });
    let mut branches = Vec::new();
    let mut contacts = BTreeMap::<Resource, BTreeSet<usize>>::new();
    for (index, job) in target.tasks.iter().enumerate() {
        if failed && (branches.len() >= 4 || target.route.paths.iter().any(|p| p.task == index)) {
            continue;
        }
        let goal = match job.goal {
            Goal::Pin(p) => json!(p.center),
            Goal::Plane => json!("plane"),
        };
        let mut branch = json!({"index":index,"start_mm":job.start.center,"goal_mm":goal});
        if !failed && matches!(job.goal, Goal::Pin(_)) {
            branch["connected_by_tracks"] = json!(existing.next());
        }
        let mut attempt = |policy| {
            let mode = Mode::Probe {
                costs: &probe,
                policy,
            };
            let mut j = *job;
            solver
                .search
                .route(grid, board, rules, &j, mode, false)
                .or_else(|| {
                    j.crossover.take()?;
                    solver.search.route(grid, board, rules, &j, mode, false)
                })
        };
        if let Some(path) = attempt(ProbePolicy::Avoid) {
            branch["status"] = json!("clear");
            branch["vias"] = json!(path.drills.len());
        } else if let Some((price, path)) = [100, 10, 1].into_iter().find_map(|price| {
            let policy = ProbePolicy::CrossAt(NonZeroU32::new(price).unwrap());
            attempt(policy).map(|path| (price, path))
        }) {
            // High penalties can exhaust the expansion budget before the
            // far terminal. Show when a cheaper, less selective probe won.
            branch["crossing_cost"] = json!(price);
            let hits: BTreeSet<_> = path
                .resources(grid)
                .filter(|&res| probe.contains(res))
                .collect();
            let cell_hits = hits
                .iter()
                .filter(|r| !matches!(r, Resource::Step(_)))
                .count();
            let step_hits = hits.len() - cell_hits;
            branch["status"] = json!(if hits.is_empty() {
                "inconclusive"
            } else {
                "crosses_copper"
            });
            branch["conflicting_cells"] = json!(cell_hits);
            branch["conflicting_steps"] = json!(step_hits);
            for res in hits {
                contacts.entry(res).or_default().insert(index);
            }
        } else {
            branch["status"] = json!("no_probe_path");
        }
        branches.push(branch);
    }
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum BlockerLayer {
        Copper(usize),
        ThroughDrill,
    }
    let mut owners = BTreeMap::<(u32, BlockerLayer), (BTreeSet<usize>, BTreeSet<Step>)>::new();
    if !contacts.is_empty() {
        grid.visit_copper(rules, &board.segments, &board.vias, |res, copper| {
            if !contacts.contains_key(&res) {
                return;
            }
            let owner = match copper {
                CopperRef::Segment(i) => board.segments[i].net_id,
                CopperRef::Via(i) => board.vias[i].net_id,
            };
            match res {
                Resource::Wire(c) => {
                    owners
                        .entry((owner, BlockerLayer::Copper(c / grid.area)))
                        .or_default()
                        .0
                        .insert(c);
                }
                Resource::Drill(c) => {
                    owners
                        .entry((owner, BlockerLayer::ThroughDrill))
                        .or_default()
                        .0
                        .insert(c);
                }
                Resource::Step(s) => {
                    owners
                        .entry((owner, BlockerLayer::Copper(s.from / grid.area)))
                        .or_default()
                        .1
                        .insert(s);
                }
            }
        });
    }
    let mut blockers = Vec::new();
    for ((owner, l), (cells, steps)) in owners {
        let layer = match l {
            BlockerLayer::Copper(i) => grid.layers[i].as_str(),
            BlockerLayer::ThroughDrill => "through_drill",
        };
        let jobs: BTreeSet<_> = cells
            .iter()
            .flat_map(|&c| {
                let res = match l {
                    BlockerLayer::Copper(_) => Resource::Wire(c),
                    BlockerLayer::ThroughDrill => Resource::Drill(c),
                };
                contacts.get(&res).into_iter().flatten()
            })
            .chain(
                steps
                    .iter()
                    .flat_map(|&s| contacts.get(&Resource::Step(s)).into_iter().flatten()),
            )
            .copied()
            .collect();
        let examples: Vec<_> = cells
            .iter()
            .map(|&c| grid.xy(c))
            .chain(steps.iter().map(|&s| s.midpoint(grid)))
            .take(3)
            .collect();
        blockers.push(json!({
            "net": board.net_name_by_id.get(&owner),
            "layer": layer,
            "branches": jobs,
            "conflicting_cells": cells.len(),
            "conflicting_steps": steps.len(),
            "examples_mm": examples,
        }));
    }
    blockers.sort_by_key(|v| {
        let cells = v["conflicting_cells"].as_u64().unwrap_or(0);
        let steps = v["conflicting_steps"].as_u64().unwrap_or(0);
        std::cmp::Reverse((cells + steps, cells))
    });
    let scope = if failed {
        "failed_group_topology"
    } else {
        "independent_branch_probes"
    };
    json!({"verified":false,"net":net,"scope":scope,"pitch_mm":grid.pitch,
        "search_width_mm":grid.profile.width,"search_clearance_mm":grid.profile.gap,"layers":layers,"branches":branches,"blockers":blockers})
}
