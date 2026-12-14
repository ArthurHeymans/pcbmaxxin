//! Diagnose a single net against retained copper. Neither the independent
//! branch probes nor the relaxed path are candidates for publication.
use super::super::{Circuit, Mode, Pin2Pin};
use super::{
    Board, Goal, Knobs, Path, Result, Rules, Solver, Value, json, resolve, selected_requests,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};

pub fn explain(input: &Path, net: &str, layers: &[String]) -> Result<Value> {
    probe(input, Board::load(input)?, net, layers)
}

pub(super) fn probe(input: &Path, mut board: Board, net: &str, layers: &[String]) -> Result<Value> {
    let id = resolve(&board, net)?;
    let mut knobs = Knobs::default();
    knobs.infer_from_board(&board, input);
    let rules = Rules::for_project(&board, &knobs, input, 0.25, false)?;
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
    let mut solver =
        Solver::new(&board, &rules).ok_or("unsupported layer stack or grid too large")?;
    for layer in layers {
        if !solver.grid.layers.contains(layer) {
            return Err(format!("unavailable signal layer {layer}").into());
        }
    }
    solver.grid.probe_copper(&board, &rules, layers);
    let target = selected_requests(&solver.grid, &board, &rules, |n| n == id)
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
                net_name: String::new(),
                src_xy: job.start.center,
                src_layers: job.start.terminal_mask,
                dst_xy: other.center,
                dst_layers: other.terminal_mask,
                hpwl: 0.,
            })
        })
        .collect();
    let circuit = Circuit::new(&board, &grid.layers, &goals, &Default::default(), &[], &[]);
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
    rules: &Rules,
    task: Option<&super::Task>,
    target: &super::Net,
) -> Option<Value> {
    let mut solver = Solver::new(board, rules)?;
    let layers = task.map_or(&[][..], |t| &t.layers[..]);
    solver.grid.probe_copper(board, rules, layers);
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
    let mut branches = Vec::new();
    let mut contacts = BTreeMap::<usize, BTreeSet<usize>>::new();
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
        let mut attempt = |mode| {
            let mut j = *job;
            solver
                .search
                .route(grid, board, rules, &j, mode, false)
                .or_else(|| {
                    j.crossover.take()?;
                    solver.search.route(grid, board, rules, &j, mode, false)
                })
        };
        if let Some(path) = attempt(Mode::Legal) {
            branch["status"] = json!("clear");
            branch["vias"] = json!(path.drills.len());
        } else if let Some((price, path)) = [100, 10, 1]
            .into_iter()
            .find_map(|price| attempt(Mode::Rescue(price)).map(|path| (price, path)))
        {
            // High penalties can exhaust the expansion budget before the
            // far terminal. Show when a cheaper, less selective probe won.
            branch["crossing_cost"] = json!(price);
            let hits: BTreeSet<_> = path.used().filter(|&i| grid.cells[i].demand != 0).collect();
            branch["status"] = json!(if hits.is_empty() {
                "inconclusive"
            } else {
                "crosses_copper"
            });
            branch["conflicting_cells"] = json!(hits.len());
            for i in hits {
                contacts.entry(i).or_default().insert(index);
            }
        } else {
            branch["status"] = json!("no_probe_path");
        }
        branches.push(branch);
    }
    let mut owners = BTreeMap::<(u32, usize), BTreeSet<usize>>::new();
    if !contacts.is_empty() {
        grid.copper_cells(rules, &board.segments, &board.vias, |cell, owner| {
            if contacts.contains_key(&cell) {
                owners
                    .entry((owner, cell / grid.area))
                    .or_default()
                    .insert(cell);
            }
        });
    }
    let mut blockers = Vec::new();
    for ((owner, l), cells) in owners {
        let layer = grid.layers.get(l).map_or("through_drill", String::as_str);
        let jobs: BTreeSet<_> = cells.iter().flat_map(|i| &contacts[i]).collect();
        let examples: Vec<_> = cells.iter().take(3).map(|&i| grid.xy(i)).collect();
        blockers.push(
            json!({"net":board.net_name_by_id.get(&owner),"layer":layer,"branches":jobs,
            "conflicting_cells":cells.len(),"examples_mm":examples}),
        );
    }
    blockers.sort_by_key(|v| std::cmp::Reverse(v["conflicting_cells"].as_u64()));
    let scope = if failed {
        "failed_group_topology"
    } else {
        "independent_branch_probes"
    };
    json!({"verified":false,"net":net,"scope":scope,"pitch_mm":grid.pitch,
        "width_mm":rules.width,"clearance_mm":rules.clearance,"layers":layers,"branches":branches,"blockers":blockers})
}
