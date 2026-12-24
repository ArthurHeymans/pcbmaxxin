//! A polyline of 0°/45°/90° tracks. Each segment is a line with a fixed heading
//! and an offset along its normal, so corners are exact intersections and the
//! chain starts and ends exactly on its contacts.

use pcbmaxxin_core::TrackSegment;

const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// One of the 4 undirected octilinear line orientations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Heading {
    /// 0° horizontal (y = t)
    H = 0,
    /// 45° diagonal `/` (-x/√2 + y/√2 = t)
    D45 = 1,
    /// 90° vertical (x = t)
    V = 2,
    /// 135° diagonal `\` (x/√2 + y/√2 = t)
    D135 = 3,
}

impl Heading {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v & 3 {
            0 => Self::H,
            1 => Self::D45,
            2 => Self::V,
            _ => Self::D135,
        }
    }

    /// Unit normal vector perpendicular to the line (`n · p = t`).
    #[inline]
    pub fn normal(self) -> (f64, f64) {
        match self {
            Self::H => (0.0, 1.0),
            Self::D45 => (-INV_SQRT2, INV_SQRT2),
            Self::V => (1.0, 0.0),
            Self::D135 => (INV_SQRT2, INV_SQRT2),
        }
    }

    /// Perpendicular offset `t = n · p` of point `p` for this heading.
    #[inline]
    pub fn offset_of(self, p: (f64, f64)) -> f64 {
        let (nx, ny) = self.normal();
        nx * p.0 + ny * p.1
    }

    /// Quantize a vector `(dx, dy)` to the nearest octilinear heading.
    #[inline]
    pub fn nearest(dx: f64, dy: f64) -> Self {
        let ang = dy.atan2(dx).rem_euclid(std::f64::consts::PI);
        let oct = (ang / (std::f64::consts::FRAC_PI_4)).round() as i32;
        Self::from_u8((oct & 3) as u8)
    }
}

/// Unique intersection of two non-parallel octilinear lines `(h_a, t_a)` and `(h_b, t_b)`.
#[inline]
pub fn intersect_lines(h_a: Heading, t_a: f64, h_b: Heading, t_b: f64) -> Option<(f64, f64)> {
    if h_a == h_b {
        return None;
    }
    let (nax, nay) = h_a.normal();
    let (nbx, nby) = h_b.normal();
    let det = nax * nby - nay * nbx;
    if det.abs() < 1e-9 {
        return None;
    }
    let x = (t_a * nby - nay * t_b) / det;
    let y = (nax * t_b - t_a * nbx) / det;
    Some((x, y))
}

/// A single segment in an `OctiChain`.
#[derive(Debug, Clone, Copy)]
pub struct OctiSeg {
    pub heading: Heading,
    /// Perpendicular offset `t = n(heading) · p`.
    pub offset: f64,
}

/// A single-layer 100% octilinear trace chain connecting exact `start` to `end`.
#[derive(Debug, Clone)]
pub struct OctiChain {
    pub net_id: u32,
    pub layer: String,
    pub width: f64,
    pub start: (f64, f64),
    pub end: (f64, f64),
    pub segs: Vec<OctiSeg>,
}

impl OctiChain {
    /// Convert an arbitrary polyline `[p0, p1, ..., pm]` into an exact 100% octilinear
    /// `OctiChain` with exact `start`/`end` anchoring.
    pub fn from_polyline(
        net_id: u32,
        layer: String,
        width: f64,
        pts: &[(f64, f64)],
    ) -> Option<Self> {
        if pts.len() < 2 {
            return None;
        }
        let start = pts[0];
        let end = *pts.last()?;
        if (end.0 - start.0).hypot(end.1 - start.1) < 1e-6 {
            return None;
        }

        // Step 1: Decompose each raw span into at most 2 exact octilinear segments
        // (shortest octilinear L-dogleg: 45° diagonal + axial H/V).
        let mut raw_pts: Vec<(f64, f64)> = Vec::with_capacity(pts.len() * 2);
        raw_pts.push(start);
        for w in pts.windows(2) {
            let (ax, ay) = w[0];
            let (bx, by) = w[1];
            let dx = bx - ax;
            let dy = by - ay;
            if dx.hypot(dy) < 1e-6 {
                continue;
            }
            let adx = dx.abs();
            let ady = dy.abs();
            if adx < 1e-6 || ady < 1e-6 || (adx - ady).abs() < 1e-6 {
                raw_pts.push((bx, by));
            } else {
                // Exact octilinear dogleg: axial first, then 45° diagonal (or vice versa).
                let diag = adx.min(ady);
                let mid = if adx > ady {
                    (bx - diag * dx.signum(), ay)
                } else {
                    (ax, by - diag * dy.signum())
                };
                if (mid.0 - ax).hypot(mid.1 - ay) > 1e-6 {
                    raw_pts.push(mid);
                }
                raw_pts.push((bx, by));
            }
        }

        // Step 2: Convert octilinear point sequence into `OctiSeg`s, merging collinear runs.
        let mut segs: Vec<OctiSeg> = Vec::new();
        for w in raw_pts.windows(2) {
            let dx = w[1].0 - w[0].0;
            let dy = w[1].1 - w[0].1;
            if dx.hypot(dy) < 1e-5 {
                continue;
            }
            let h = Heading::nearest(dx, dy);
            let offset = h.offset_of(w[0]);
            // A collinear run continues the segment. A parallel jog or a
            // backtrack has no line of its own to add.
            if segs.last().is_some_and(|last| last.heading == h) {
                continue;
            }
            segs.push(OctiSeg {
                heading: h,
                offset,
            });
        }

        if segs.is_empty() {
            return None;
        }

        // Pin first and last segments to exact pad/via endpoints.
        segs[0].offset = segs[0].heading.offset_of(start);
        if let Some(last) = segs.last_mut() {
            last.offset = last.heading.offset_of(end);
        }

        let mut chain = Self {
            net_id,
            layer,
            width,
            start,
            end,
            segs,
        };
        chain.cleanup();
        Some(chain)
    }

    /// Evaluate exact vertices `[v_0, v_1, ..., v_k]` where `v_0 == start`, `v_k == end`,
    /// and every internal vertex is the closed-form intersection of adjacent lines.
    pub fn vertices(&self) -> Vec<(f64, f64)> {
        let n = self.segs.len();
        if n == 0 {
            return Vec::new();
        }
        let mut verts = Vec::with_capacity(n + 1);
        verts.push(self.start);
        for i in 0..n.saturating_sub(1) {
            let a = self.segs[i];
            let b = self.segs[i + 1];
            let p = intersect_lines(a.heading, a.offset, b.heading, b.offset)
                .unwrap_or_else(|| *verts.last().unwrap());
            verts.push(p);
        }
        verts.push(self.end);
        verts
    }

    /// Remove degenerate near-zero segments and merge adjacent collinear segments.
    pub fn cleanup(&mut self) {
        let mut changed = true;
        while changed && self.segs.len() > 2 {
            changed = false;
            let verts = self.vertices();
            for i in 1..self.segs.len().saturating_sub(1) {
                let len = (verts[i + 1].0 - verts[i].0).hypot(verts[i + 1].1 - verts[i].1);
                if len < 0.01 && self.segs[i - 1].heading != self.segs[i + 1].heading {
                    self.segs.remove(i);
                    changed = true;
                    break;
                }
            }
        }
        // Re-pin endpoints.
        if let Some(first) = self.segs.first_mut() {
            first.offset = first.heading.offset_of(self.start);
        }
        if let Some(last) = self.segs.last_mut() {
            last.offset = last.heading.offset_of(self.end);
        }
    }

    /// Emit exact KiCad `TrackSegment`s (guaranteed 100% octilinear).
    pub fn to_track_segments(&self) -> Vec<TrackSegment> {
        let verts = self.vertices();
        verts
            .windows(2)
            .filter(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) > 1e-4)
            .map(|w| TrackSegment {
                x0: w[0].0,
                y0: w[0].1,
                x1: w[1].0,
                y1: w[1].1,
                width: self.width,
                layer: self.layer.clone(),
                net_id: self.net_id,
            })
            .collect()
    }
}

/// Check that every segment in a slice is strictly 0°/45°/90°/135° within `tol_deg`.
pub fn all_octilinear(segs: &[TrackSegment], tol_deg: f64) -> bool {
    segs.iter().all(|s| {
        let dx = s.x1 - s.x0;
        let dy = s.y1 - s.y0;
        if dx.hypot(dy) < 1e-4 {
            return true;
        }
        let deg = dy.atan2(dx).to_degrees().rem_euclid(45.0);
        deg.min(45.0 - deg) <= tol_deg
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_polyline_becomes_100_pct_octilinear_with_exact_endpoints() {
        let pts = vec![
            (10.123, 20.456),
            (17.89, 23.11),
            (25.4, 38.7),
            (42.01, 35.99),
        ];
        let chain = OctiChain::from_polyline(1, "F.Cu".into(), 0.2, &pts).unwrap();
        let segs = chain.to_track_segments();
        assert!(!segs.is_empty());
        assert!(all_octilinear(&segs, 1e-4));
        assert!((segs[0].x0 - pts[0].0).abs() < 1e-6);
        assert!((segs[0].y0 - pts[0].1).abs() < 1e-6);
        let last = segs.last().unwrap();
        assert!((last.x1 - pts.last().unwrap().0).abs() < 1e-6);
        assert!((last.y1 - pts.last().unwrap().1).abs() < 1e-6);
    }
}
