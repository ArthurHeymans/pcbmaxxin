//! One negotiation round. Nets search in small batches that share a
//! read-only grid, then commit one at a time in priority order. A net whose
//! path got more crowded since its search goes first in the next batch, so
//! the copper never depends on the number of threads.
use super::search::Search;
use super::*;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Nets of one batch cannot avoid each other's new paths, only repeat a
/// search. Keep a batch to a quarter of the round, so that small plans still
/// route one net at a time. Both limits decide the routes.
const BATCH: usize = 16;
const SHARE: usize = 4;
/// Every thread owns search buffers for the whole grid, and a batch waits
/// for its longest search. More threads cost memory without saving time.
const THREADS: usize = 8;
/// Cells all search buffers may cover together, at about 17 bytes each
/// (including the per-worker pair-toll scratch table).
const SEARCH_CELLS: usize = 64_000_000;

pub(super) struct Pass<'a> {
    pub mode: Mode<'a>,
    pub reverse: bool,
    pub rules: &'a Rules,
    /// Retry a pin search that hit its expansion cap with these costs.
    pub directed: Option<&'a Rules>,
    pub tolls: &'a super::toll::Tolls,
}

struct Trial {
    route: NetRoute,
    /// Other nets' demand along `route.used()` when it was searched.
    seen: Vec<u16>,
    /// Only the directed retry connected this many branches.
    directed: bool,
}

impl Pass<'_> {
    fn search(
        &self,
        search: &mut Search,
        grid: &Grid,
        board: &Board,
        nets: &[Net],
        idx: usize,
        biased: bool,
    ) -> Trial {
        let net = &nets[idx];
        let view = grid.view_of(net.id);
        // Rival tolls use each rival's halo snapshot at batch start; batch
        // commit still checks aggregate demand and final legalization is exact.
        let rivals = self
            .tolls
            .of(idx)
            .filter_map(|(j, t)| Some((nets[j].route.halos.get(view)?.as_slice(), t)));
        let halo = net.route.halos.get(view).map_or(&[][..], Vec::as_slice);
        let (paths, failures, seen, directed) = search.with_tolls(rivals, |search| {
            search.hide(halo, true);
            let mut route = |rules| {
                search.route_tasks(
                    grid,
                    board,
                    rules,
                    net,
                    &net.routable,
                    self.mode,
                    self.reverse,
                )
            };
            let (rules, fallback) = match self.directed {
                Some(rules) if biased => (rules, None),
                other => (self.rules, other),
            };
            let (mut paths, mut failures) = route(rules);
            let mut directed = false;
            if let Some(rules) = fallback
                && failures.iter().any(|&(i, cause)| {
                    cause == RouteFailure::ExpansionCap && matches!(net.tasks[i].goal, Goal::Pin(_))
                })
            {
                let retry = route(rules);
                if retry.0.len() > paths.len() && retry.0.len() >= net.route.paths.len() {
                    directed = true;
                    (paths, failures) = retry;
                }
            }
            let own = grid.for_net(net.id);
            let seen = paths
                .iter()
                .flat_map(Path::used)
                .map(|id| search.cell(own, id).demand)
                .collect();
            search.hide(halo, false);
            (paths, failures, seen, directed)
        });
        let mut route = search.stamp_paths(grid, net.id, paths);
        route.failures = failures;
        Trial {
            route,
            seen,
            directed,
        }
    }
}

impl Solver<'_> {
    /// Reroute every contested or incomplete net once. `biased` collects the
    /// nets that needed the directed costs. `helpers` keeps search buffers
    /// between rounds.
    pub(super) fn round(
        &mut self,
        nets: &mut [Net],
        order: &[usize],
        pass: &Pass<'_>,
        biased: &mut HashSet<usize>,
        helpers: &mut Vec<Search>,
    ) {
        let mut queue: VecDeque<usize> = order
            .iter()
            .copied()
            .filter(|&i| {
                nets[i].is_contested() || nets[i].route.paths.len() != nets[i].routable.len()
            })
            .collect();
        let size = (queue.len() / SHARE).clamp(1, BATCH);
        while !queue.is_empty() {
            let batch: Vec<usize> = queue.drain(..size.min(queue.len())).collect();
            let trials = self.search_batch(nets, &batch, pass, biased, helpers);
            let mut again = Vec::new();
            for (idx, trial) in batch.into_iter().zip(trials) {
                let net = &mut nets[idx];
                net.route.occupy(&mut self.grid, false);
                let cells = &self.grid.for_net(net.id).cells;
                // Nothing precedes the first net of a batch, so it always
                // commits and the queue shrinks.
                let crowded = trial
                    .route
                    .used()
                    .zip(&trial.seen)
                    .any(|(id, &d)| cells[id].demand > d);
                if crowded {
                    again.push(idx);
                } else if trial.route.paths.len() >= net.route.paths.len() {
                    if trial.directed {
                        biased.insert(idx);
                        eprintln!(
                            "[negotiate] directed retry improved {}",
                            self.board.net_name_by_id[&net.id]
                        );
                    }
                    net.route = trial.route;
                }
                net.route.occupy(&mut self.grid, true);
            }
            for idx in again.into_iter().rev() {
                queue.push_front(idx);
            }
        }
    }

    fn search_batch(
        &mut self,
        nets: &[Net],
        batch: &[usize],
        pass: &Pass<'_>,
        biased: &HashSet<usize>,
        helpers: &mut Vec<Search>,
    ) -> Vec<Trial> {
        let (grid, board) = (&self.grid, self.board);
        // Callers that already compare whole candidates in parallel keep
        // their threads, and one set of buffers each.
        let threads = match rayon::current_thread_index() {
            Some(_) => 1,
            None => rayon::current_num_threads()
                .min(THREADS)
                .min(batch.len())
                .min(SEARCH_CELLS / grid.holes)
                .max(1),
        };
        while helpers.len() + 1 < threads {
            helpers.push(self.search.fork(grid));
        }
        let next = AtomicUsize::new(0);
        let work = |search: &mut Search| {
            std::iter::from_fn(|| {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let &idx = batch.get(at)?;
                Some((
                    at,
                    pass.search(search, grid, board, nets, idx, biased.contains(&idx)),
                ))
            })
            .collect::<Vec<_>>()
        };
        let mut trials: Vec<_> = if threads == 1 {
            work(&mut self.search)
        } else {
            let mut searches: Vec<_> = std::iter::once(&mut self.search)
                .chain(helpers)
                .take(threads)
                .collect();
            searches.par_iter_mut().flat_map_iter(|s| work(s)).collect()
        };
        trials.sort_unstable_by_key(|(at, _)| *at);
        trials.into_iter().map(|(_, t)| t).collect()
    }
}
