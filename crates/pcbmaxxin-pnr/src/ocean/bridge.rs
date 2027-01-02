//! Short same-layer connections between filled islands. The search works in a
//! fine local window; the caller still checks the exact copper.
use super::pt_seg_dist;
use crate::octilinear::OctiChain;
use pcbmaxxin_core::{Board, RouteKnobs, Via};
use std::{cmp::Reverse, collections::BinaryHeap};

const PITCH: f64 = 0.0625;
const MARGIN_MM: f64 = 3.;
const EDGE_MM: f64 = 0.55;

#[derive(Clone, Copy)]
pub(super) struct PadShape {
    pub x: f32,
    pub y: f32,
    pub hw: f32,
    pub hh: f32,
    pub radius: f32,
    pub layer_mask: u32,
    pub net_id: u32,
}

impl PadShape {
    fn distance(self, x: f64, y: f64) -> f64 {
        pcbmaxxin_core::geometry::rounded_box_sdf(
            x - f64::from(self.x),
            y - f64::from(self.y),
            f64::from(self.hw),
            f64::from(self.hh),
            f64::from(self.radius),
        )
    }
}

/// Copper a bridge on one layer must clear.
pub(super) struct Obstacles<'a> {
    pub pads: &'a [PadShape],
    pub tracks: &'a [OctiChain],
    pub vias: &'a [Via],
}

struct Window {
    origin: (f64, f64),
    nx: usize,
    ny: usize,
    blocked: Vec<bool>,
}

impl Window {
    fn around(board: &Board, a: (f64, f64), b: (f64, f64)) -> Option<Self> {
        let o = &board.outline;
        let x0 = (a.0.min(b.0) - MARGIN_MM).max(o.x0 + EDGE_MM);
        let y0 = (a.1.min(b.1) - MARGIN_MM).max(o.y0 + EDGE_MM);
        let x1 = (a.0.max(b.0) + MARGIN_MM).min(o.x1 - EDGE_MM);
        let y1 = (a.1.max(b.1) + MARGIN_MM).min(o.y1 - EDGE_MM);
        let nx = ((x1 - x0) / PITCH).ceil() as usize + 1;
        let ny = ((y1 - y0) / PITCH).ceil() as usize + 1;
        if nx < 4 || ny < 4 || nx.saturating_mul(ny) > 2_000_000 {
            return None;
        }
        Some(Self {
            origin: (x0, y0),
            nx,
            ny,
            blocked: vec![false; nx * ny],
        })
    }

    fn cell(&self, p: (f64, f64)) -> usize {
        let index = |v: f64, n: usize| (v.round() as isize).clamp(0, n as isize - 1) as usize;
        let x = index((p.0 - self.origin.0) / PITCH, self.nx);
        index((p.1 - self.origin.1) / PITCH, self.ny) * self.nx + x
    }

    fn point(&self, cell: usize) -> (f64, f64) {
        (
            self.origin.0 + (cell % self.nx) as f64 * PITCH,
            self.origin.1 + (cell / self.nx) as f64 * PITCH,
        )
    }

    /// Block the cells closer than `radius` to copper inside `[x0, y0, x1, y1]`.
    fn block(&mut self, bounds: [f64; 4], radius: f64, distance: impl Fn(f64, f64) -> f64) {
        let range = |lo: f64, hi: f64, origin: f64, n: usize| {
            let first = ((lo - radius - origin) / PITCH).floor().max(0.) as usize;
            let end = ((hi + radius - origin) / PITCH).ceil() + 1.;
            first..(end.max(0.) as usize).min(n)
        };
        let columns = range(bounds[0], bounds[2], self.origin.0, self.nx);
        for y in range(bounds[1], bounds[3], self.origin.1, self.ny) {
            for x in columns.clone() {
                let cell = y * self.nx + x;
                let p = self.point(cell);
                self.blocked[cell] |= distance(p.0, p.1) < radius;
            }
        }
    }

    fn search(&self, start: usize, goal: usize) -> Option<Vec<usize>> {
        const STEPS: [(isize, isize, u32); 8] = [
            (1, 0, 10),
            (-1, 0, 10),
            (0, 1, 10),
            (0, -1, 10),
            (1, 1, 14),
            (1, -1, 14),
            (-1, 1, 14),
            (-1, -1, 14),
        ];
        let estimate = |c: usize| {
            let dx = (c % self.nx).abs_diff(goal % self.nx) as u32;
            let dy = (c / self.nx).abs_diff(goal / self.nx) as u32;
            (10 * dx.max(dy) + 4 * dx.min(dy)) * 8 / 5
        };
        let mut cost = vec![u32::MAX; self.blocked.len()];
        let mut parent = vec![None; cost.len()];
        let mut done = vec![false; cost.len()];
        let mut heap = BinaryHeap::from([Reverse((estimate(start), start))]);
        cost[start] = 0;
        let mut expanded = 0;
        while let Some(Reverse((_, cell))) = heap.pop() {
            if std::mem::replace(&mut done[cell], true) {
                continue;
            }
            if cell == goal {
                let mut path: Vec<_> = std::iter::successors(Some(cell), |&c| parent[c]).collect();
                path.reverse();
                return Some(path);
            }
            expanded += 1;
            if expanded > 250_000.max(cost.len()) {
                return None;
            }
            let (x, y) = (cell % self.nx, cell / self.nx);
            for (dx, dy, step) in STEPS {
                let (Some(x), Some(y)) = (x.checked_add_signed(dx), y.checked_add_signed(dy))
                else {
                    continue;
                };
                if x >= self.nx || y >= self.ny {
                    continue;
                }
                let next = y * self.nx + x;
                if self.blocked[next] && next != goal && next != start {
                    continue;
                }
                let candidate = cost[cell].saturating_add(step);
                if candidate < cost[next] {
                    cost[next] = candidate;
                    parent[next] = Some(cell);
                    heap.push(Reverse((candidate.saturating_add(estimate(next)), next)));
                }
            }
        }
        None
    }
}

/// Connect two contacts of `net` on `layer`, or return `None`.
pub(super) fn route(
    board: &Board,
    knobs: &RouteKnobs,
    net: u32,
    layer: &str,
    [from, to]: [(f64, f64); 2],
    obstacles: &Obstacles,
) -> Option<OctiChain> {
    let mut window = Window::around(board, from, to)?;
    let half = knobs.trace_width_mm / 2.;
    let gap = knobs.clearance_mm + 0.002;
    for p in obstacles.pads.iter().filter(|p| p.net_id != net) {
        let (x, y, hw, hh) = (
            f64::from(p.x),
            f64::from(p.y),
            f64::from(p.hw),
            f64::from(p.hh),
        );
        window.block([x - hw, y - hh, x + hw, y + hh], half + gap, |x, y| {
            p.distance(x, y)
        });
    }
    for t in obstacles
        .tracks
        .iter()
        .filter(|t| t.net_id != net && t.layer == layer)
    {
        for ab in t.vertices().windows(2) {
            let (a, b) = (ab[0], ab[1]);
            let bounds = [a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1)];
            window.block(bounds, 2. * half + gap, |x, y| pt_seg_dist((x, y), a, b));
        }
    }
    let via = 0.5 * knobs.via_diameter_mm + knobs.clearance_mm + 0.001 + half;
    for v in obstacles.vias.iter().filter(|v| v.net_id != net) {
        window.block([v.x, v.y, v.x, v.y], via, |x, y| (x - v.x).hypot(y - v.y));
    }
    let path = window.search(window.cell(from), window.cell(to))?;
    if path.len() < 2 {
        return None;
    }
    let points: Vec<_> = std::iter::once(from)
        .chain(path.into_iter().map(|c| window.point(c)))
        .chain([to])
        .collect();
    OctiChain::from_polyline(net, layer.into(), knobs.trace_width_mm, &points)
}
