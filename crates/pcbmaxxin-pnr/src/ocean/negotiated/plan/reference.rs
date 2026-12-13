//! Post-refill return-path checks. Do not infer connectivity from a zone
//! name or use a nearby barrel that misses one of the reference islands.
use super::super::Circuit;
use super::{Board, Reference, Result, resolve};
use pcbmaxxin_core::{board::Pour, metrics::coverage_from_fills};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet};

type Point = (f64, f64);
fn other_end(s: &pcbmaxxin_core::TrackSegment, p: Point) -> Option<Point> {
    if (s.x0, s.y0) == p {
        Some((s.x1, s.y1))
    } else if (s.x1, s.y1) == p {
        Some((s.x0, s.y0))
    } else {
        None
    }
}

// Follow short chamfers out of the antipad, but never guess a continuation
// across a branch, a second transition or an ambiguous endpoint.
fn launch(
    board: &Board,
    first: &pcbmaxxin_core::TrackSegment,
    start: Point,
    first_end: Point,
    mut limit: f64,
    adjacent: &[(usize, &Pour)],
) -> Vec<usize> {
    let mut at = start;
    let mut s = first;
    let mut hits = Vec::new();
    for step in 0..board.segments.len() {
        let end = if step == 0 {
            first_end
        } else if let Some(p) = other_end(s, at) {
            p
        } else {
            break;
        };
        let dx = end.0 - at.0;
        let dy = end.1 - at.1;
        let len = dx.hypot(dy);
        if len <= 0. {
            break;
        }
        for k in 1..=(len.min(limit) / 0.1).ceil() as usize {
            let t = (k as f64 * 0.1).min(limit).min(len) / len;
            hits.extend(adjacent.iter().filter_map(|&(i, p)| {
                p.contains_disk(at.0 + t * dx, at.1 + t * dy, 0.)
                    .then_some(i)
            }));
            if !hits.is_empty() {
                return hits;
            }
        }
        limit -= len;
        if limit <= 0.
            || board
                .vias
                .iter()
                .any(|v| v.net_id == s.net_id && (v.x, v.y) == end)
        {
            break;
        }
        let mut next = board.segments.iter().filter(|n| {
            n.net_id == s.net_id
                && n.layer == s.layer
                && !std::ptr::eq(*n, s)
                && other_end(n, end).is_some()
        });
        let Some(one) = next.next() else {
            break;
        };
        if next.next().is_some() {
            break;
        }
        s = one;
        at = end;
    }
    hits
}

// Project the via center onto the finite segment. Include both directions
// of an interior connection. Ignore the part covered by the via land.
fn incident(s: &pcbmaxxin_core::TrackSegment, v: &pcbmaxxin_core::Via) -> Vec<(Point, Point)> {
    let (dx, dy) = (s.x1 - s.x0, s.y1 - s.y0);
    let d = dx * dx + dy * dy;
    if d == 0. {
        return Vec::new();
    }
    let t = (((v.x - s.x0) * dx + (v.y - s.y0) * dy) / d).clamp(0., 1.);
    let p = (s.x0 + t * dx, s.y0 + t * dy);
    if (p.0 - v.x).hypot(p.1 - v.y) > (s.width + v.size) * 0.5 + 0.0000005 {
        return Vec::new();
    }
    [(s.x0, s.y0), (s.x1, s.y1)]
        .into_iter()
        .filter(|q| {
            (p.0 - q.0).hypot(p.1 - q.1) > 0.0000005
                && (v.x - q.0).hypot(v.y - q.1) > v.size * 0.5 + 0.0000005
        })
        .map(|q| (p, q))
        .collect()
}

impl Reference {
    pub fn check(
        &self,
        board: &Board,
        names: &[String],
        layer_min: Option<f64>,
        out: &mut Value,
    ) -> Result<()> {
        let net = resolve(board, &self.net)?;
        let fills: Vec<Pour> = board
            .saved_fills()
            .into_iter()
            .filter_map(|(name, p)| (name == self.net).then_some(p))
            .collect();
        let layers: Vec<_> = board.copper_layers.iter().map(|l| l.name.clone()).collect();
        let strict = self.anchored || self.max_return_via_mm.is_some();
        let (connected, links) = if strict {
            if layers.len()>31 || board.doc.ast().vias.len()!=board.vias.len() || board.doc.ast().vias.iter().any(|v| {
                !matches!(v.layers.as_slice(),[a,b] if (a=="F.Cu" && b=="B.Cu") || (a=="B.Cu" && b=="F.Cu"))
            }) {return Err("anchored reference checks require through vias and at most 31 copper layers".into());}
            let circuit = Circuit::new(board, &layers, &[], &Default::default(), &[], &[]);
            circuit.anchored(board, net, &fills)
        } else {
            (vec![true; fills.len()], Vec::new())
        };
        let mut by_layer = Vec::new();
        let mut coverage = Vec::new();
        let mut unbacked = Vec::new();
        let mut regions = Vec::new();
        let mut returns = Vec::new();
        for name in names {
            let id = resolve(board, name)?;
            let c = coverage_from_fills(
                board,
                &self.net,
                &HashSet::from([id]),
                fills
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| connected[i].then_some(p)),
            )
            .ok_or_else(|| format!("{name}: no measurable adjacent {} fill", self.net))?;
            let mut layer_percent = std::collections::BTreeMap::new();
            for (layer, (sampled, backed)) in &c.by_layer {
                let percent = 100. * backed / sampled;
                if let Some(min) = layer_min {
                    let stack = board
                        .microstrip(layer)
                        .ok_or("unsupported layer in microstrip task")?;
                    let index = layers
                        .iter()
                        .position(|l| l == layer)
                        .ok_or("unknown copper layer")?;
                    let adjacent = match index {
                        0 => 1,
                        i if i + 1 == layers.len() => i - 1,
                        _ => return Err(format!("{layer} is not outer copper").into()),
                    };
                    if layers.get(adjacent) != Some(&stack.adjacent) {
                        return Err(
                            format!("{layer}: stackup and copper layer order disagree").into()
                        );
                    }
                    if percent < min {
                        return Err(format!(
                            "{name} on {layer}: {percent:.2}% anchored coverage on {}, need {min}%",
                            stack.adjacent
                        )
                        .into());
                    }
                }
                layer_percent.insert(layer.clone(), percent);
            }
            by_layer.push(layer_percent);
            let pct = 100. * c.backed_mm / c.sampled_mm;
            if pct < self.min_percent {
                return Err(format!(
                    "{name}: {pct:.2}% adjacent {} coverage, need {}%",
                    self.net, self.min_percent
                )
                .into());
            }
            if let Some(max) = self.max_unbacked_segment_mm
                && c.longest_unbacked_run_mm > max + 1e-6
            {
                return Err(format!(
                    "{name}: unbacked segment {:.3} exceeds {max} mm",
                    c.longest_unbacked_run_mm
                )
                .into());
            }
            if let Some(max) = self.max_unbacked_region_mm
                && c.largest_unbacked_region_mm > max + 1e-6
            {
                return Err(format!(
                    "{name}: unbacked region {:.3} exceeds {max} mm",
                    c.largest_unbacked_region_mm
                )
                .into());
            }
            regions.push(c.largest_unbacked_region_mm);
            coverage.push(pct);
            unbacked.push(c.longest_unbacked_run_mm);
            if let Some(limit) = self.max_return_via_mm {
                let mut distances = Vec::new();
                for v in board.vias.iter().filter(|v| v.net_id == id) {
                    // A signal via sits in an antipad. Find the first backed
                    // point along each incident run within the search budget.
                    let mut islands = BTreeSet::new();
                    let mut used = BTreeSet::new();
                    for s in board.segments.iter().filter(|s| s.net_id == id) {
                        let runs = incident(s, v);
                        if runs.is_empty() {
                            continue;
                        }
                        let l = layers
                            .iter()
                            .position(|layer| *layer == s.layer)
                            .ok_or("unknown launch layer")?;
                        used.insert(l);
                        let adjacent = fills
                            .iter()
                            .enumerate()
                            .filter(|(i, p)| {
                                connected[*i]
                                    && [l.wrapping_sub(1), l + 1]
                                        .iter()
                                        .any(|&a| layers.get(a) == Some(&p.layer))
                            })
                            .collect::<Vec<_>>();
                        for (start, end) in runs {
                            let remaining = limit - (start.0 - v.x).hypot(start.1 - v.y);
                            let hits = launch(board, s, start, end, remaining.max(0.), &adjacent);
                            if hits.is_empty() {
                                return Err(format!(
                                    "{name}: no anchored reference at {} via launch",
                                    s.layer
                                )
                                .into());
                            }
                            islands.extend(hits);
                        }
                    }
                    if used.len() < 2 {
                        return Err(format!("{name}: cannot establish both via launches").into());
                    }
                    // A shared reference island needs no layer transition.
                    if islands.len() == 1 {
                        distances.push(0.);
                        continue;
                    }
                    let distance = board
                        .vias
                        .iter()
                        .filter(|b| b.net_id == net)
                        .zip(&links)
                        .filter(|(_, contacts)| islands.iter().all(|i| contacts.contains(i)))
                        .map(|(b, _)| (b.x - v.x).hypot(b.y - v.y))
                        .fold(f64::INFINITY, f64::min);
                    if distance > limit {
                        return Err(format!(
                            "{name}: no {} via within {limit} mm connecting the launch references",
                            self.net
                        )
                        .into());
                    }
                    distances.push(distance);
                }
                returns.push(distances);
            }
        }
        out["reference_percent"] = json!(coverage);
        out["layer_reference_percent"] = json!(by_layer);
        out["longest_unbacked_segment_mm"] = json!(unbacked);
        out["largest_unbacked_region_mm"] = json!(regions);
        if strict {
            out["anchored_islands"] = json!(connected.iter().filter(|&&c| c).count());
            out["reference_islands"] = json!(fills.len());
        }
        if self.max_return_via_mm.is_some() {
            out["return_via_mm"] = json!(returns);
        }
        Ok(())
    }
}
