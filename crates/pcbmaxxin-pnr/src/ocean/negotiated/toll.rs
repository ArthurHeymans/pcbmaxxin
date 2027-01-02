//! Per-pair crossing tolls for negotiated congestion.
//!
//! PathFinder-style cell history alone lets two crossing nets shift their
//! conflict one track over without resolving it. Tracking a history toll per
//! conflicting net pair and charging it on each rival's current halo forces
//! one net to change layer or detour around the other.
//!
//! Tolls apply only during `Mode::Negotiate` (other passes never call
//! `with_tolls`) and are cleared on topology `RESTART` to match `Phase::Resume`.
use super::*;

/// Extra history added per round to each pair of nets still in conflict.
const PAIR_TOLL_STEP: u16 = 6;

pub(super) struct Tolls(Vec<BTreeMap<usize, u16>>);

impl Tolls {
    pub(super) fn new(nets: usize) -> Self {
        Self(vec![BTreeMap::new(); nets])
    }

    pub(super) fn clear(&mut self) {
        for row in &mut self.0 {
            row.clear();
        }
    }

    pub(super) fn of(&self, net: usize) -> impl Iterator<Item = (usize, u16)> + '_ {
        self.0[net].iter().map(|(&rival, &toll)| (rival, toll))
    }

    /// Raise the toll of every pair of nets still in conflict after a round.
    pub(super) fn update(&mut self, nets: &[Net], grid: &Grid) {
        let views: Vec<_> = grid.views().map(|g| g.cells.as_slice()).collect();
        let mut hot: Vec<HashMap<usize, Vec<usize>>> = vec![HashMap::new(); views.len()];
        let mut any_hot = false;
        for (i, net) in nets.iter().enumerate().filter(|(_, n)| n.is_contested()) {
            let view = grid.view_of(net.id);
            let cells = views[view];
            for id in net.route.used().filter(|&id| cells[id].demand > 1) {
                hot[view].entry(id).or_default().push(i);
                any_hot = true;
            }
        }
        if !any_hot {
            return;
        }
        let mut pairs = HashSet::new();
        for (j, net) in nets.iter().enumerate() {
            for (view, halo) in net.route.halos.iter().enumerate() {
                let by_cell = &hot[view];
                if by_cell.is_empty() {
                    continue;
                }
                let cells = views[view];
                for &id in halo {
                    let cell = id as usize;
                    if cells[cell].demand <= 1 {
                        continue;
                    }
                    for &i in by_cell.get(&cell).into_iter().flatten() {
                        if i != j {
                            pairs.insert((i.min(j), i.max(j)));
                        }
                    }
                }
            }
        }
        for (a, b) in pairs {
            for (from, to) in [(a, b), (b, a)] {
                let entry = self.0[from].entry(to).or_default();
                *entry = entry.saturating_add(PAIR_TOLL_STEP).min(grid::MAX_HISTORY);
            }
        }
    }
}
