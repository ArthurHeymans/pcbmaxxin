//! First-order flight time for a single point-to-point connection. The
//! caller supplies the stackup rates; we do not infer them from net names.
use super::{Board, Net, Result, Solver, resolve};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Timing {
    ps_per_mm: BTreeMap<String, f64>,
    via_ps: f64,
    #[serde(default)]
    package_ps: BTreeMap<String, f64>,
    pub max_skew_ps: f64,
}

impl Timing {
    pub fn validate(&self, board: &Board, names: &[String]) -> Result<()> {
        if self.ps_per_mm.is_empty()
            || self
                .ps_per_mm
                .iter()
                .any(|(l, r)| !board.copper_layers.iter().any(|layer| layer.name == *l) || *r <= 0.)
            || self
                .package_ps
                .iter()
                .any(|(n, p)| !names.contains(n) || *p < 0.)
            || self.max_skew_ps < 0.
            || self.via_ps < 0.
        {
            return Err("invalid timing: supply positive rates for named copper layers and non-negative package, via and skew values".into());
        }
        Ok(())
    }

    fn fixed(&self, name: &str, count: usize) -> f64 {
        self.package_ps.get(name).copied().unwrap_or_default() + count as f64 * self.via_ps
    }

    pub fn rate(&self, layer: &str) -> Result<f64> {
        self.ps_per_mm
            .get(layer)
            .copied()
            .ok_or_else(|| format!("missing ps_per_mm for {layer}").into())
    }

    pub fn routed(&self, solver: &Solver<'_>, n: &Net) -> Result<f64> {
        let [path] = n.route.paths.as_slice() else {
            return Err("timing requires one complete two-terminal path per net".into());
        };
        let mut ps = self.fixed(&solver.board.net_name_by_id[&n.id], path.drills.len());
        let g = &solver.grid;
        for w in path.nodes.windows(2) {
            let layer = w[0] / g.area;
            if layer != w[1] / g.area {
                continue;
            }
            let a = g.xy(w[0]);
            let b = g.xy(w[1]);
            ps += (a.0 - b.0).hypot(a.1 - b.1) * self.rate(&g.layers[layer])?;
        }
        Ok(ps)
    }

    pub fn measure(&self, board: &Board, names: &[String]) -> Result<(Vec<f64>, f64)> {
        let mut times = Vec::new();
        for name in names {
            let id = resolve(board, name)?;
            let mut ps = self.fixed(name, board.vias.iter().filter(|v| v.net_id == id).count());
            for s in board.segments.iter().filter(|s| s.net_id == id) {
                ps += (s.x0 - s.x1).hypot(s.y0 - s.y1) * self.rate(&s.layer)?;
            }
            if !ps.is_finite() {
                return Err("non-finite propagation delay".into());
            }
            times.push(ps);
        }
        let skew = times.iter().copied().fold(0., f64::max)
            - times.iter().copied().fold(f64::INFINITY, f64::min);
        if skew > self.max_skew_ps + 1e-6 {
            return Err(format!(
                "{names:?}: delay skew {skew:.4} ps exceeds {} ps",
                self.max_skew_ps
            )
            .into());
        }
        Ok((times, skew))
    }
}
