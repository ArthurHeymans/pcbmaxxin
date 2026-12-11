//! Octilinear offset-chain representation (`OctiChain`) for 100% 0°/45°/90° PCB routing.
//!
//! Every segment `i` has a fixed quantized heading `h_i in {0°, 45°, 90°, 135°}` and a
//! single scalar degree of freedom: its perpendicular offset `t_i = n(h_i) · p`.
//! Adjacent segments with distinct headings intersect at a unique closed-form point,
//! so sliding `t_i` along `n(h_i)` simultaneously translates segment `i` while keeping
//! the entire chain 100.000% octilinear and anchored at exact pad/via endpoints.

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

    /// Unit direction vector along the line.
    #[inline]
    pub fn dir(self) -> (f64, f64) {
        match self {
            Self::H => (1.0, 0.0),
            Self::D45 => (INV_SQRT2, INV_SQRT2),
            Self::V => (0.0, 1.0),
            Self::D135 => (-INV_SQRT2, INV_SQRT2),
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

    /// Signed coordinate `s = d · p` along this heading.
    #[inline]
    pub fn along_of(self, p: (f64, f64)) -> f64 {
        let (dx, dy) = self.dir();
        dx * p.0 + dy * p.1
    }

    /// Quantize a vector `(dx, dy)` to the nearest octilinear heading.
    #[inline]
    pub fn nearest(dx: f64, dy: f64) -> Self {
        let ang = dy.atan2(dx).rem_euclid(std::f64::consts::PI);
        let oct = (ang / (std::f64::consts::FRAC_PI_4)).round() as i32;
        Self::from_u8((oct & 3) as u8)
    }

    /// Pick the 45° diagonal heading that smoothly chamfers a 90° turn between `self` and `next`.
    #[inline]
    pub fn chamfer_between(self, next: Self, sign_a: i8, sign_b: i8) -> Option<Self> {
        let (ax, ay) = self.dir();
        let (bx, by) = next.dir();
        let vx = ax * (sign_a as f64) + bx * (sign_b as f64);
        let vy = ay * (sign_a as f64) + by * (sign_b as f64);
        if vx.hypot(vy) < 1e-6 {
            return None;
        }
        let h = Self::nearest(vx, vy);
        (h != self && h != next).then_some(h)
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
    /// Expected traversal sign (`+1` or `-1`) along `heading.dir()`.
    pub sign: i8,
    /// Pinned segments (endpoints or locked fanout stubs) cannot slide.
    pub pinned: bool,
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
    /// `OctiChain` with 45° chamfers at 90° bends and exact `start`/`end` anchoring.
    pub fn from_polyline(
        net_id: u32,
        layer: String,
        width: f64,
        pts: &[(f64, f64)],
        chamfer_mm: f64,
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
            let (ux, uy) = h.dir();
            let sign = if dx * ux + dy * uy >= 0.0 { 1 } else { -1 };
            let offset = h.offset_of(w[0]);
            if let Some(last) = segs.last_mut()
                && last.heading == h
                && (last.offset - offset).abs() < 1e-4
                && last.sign == sign
            {
                continue;
            }
            // If consecutive segments have the same heading (parallel jog / backtrack),
            // skip degenerate zero-width backtrack.
            if let Some(last) = segs.last()
                && last.heading == h
            {
                continue;
            }
            segs.push(OctiSeg {
                heading: h,
                offset,
                sign,
                pinned: false,
            });
        }

        if segs.is_empty() {
            return None;
        }

        // Pin first and last segments to exact pad/via endpoints.
        segs[0].offset = segs[0].heading.offset_of(start);
        segs[0].pinned = true;
        if let Some(last) = segs.last_mut() {
            last.offset = last.heading.offset_of(end);
            last.pinned = true;
        }

        let mut chain = Self {
            net_id,
            layer,
            width,
            start,
            end,
            segs,
        };
        if chamfer_mm > 0.0 {
            chain.chamfer_90_corners(chamfer_mm);
        }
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

    /// Insert 45° chamfers at any 90° corner (`H <-> V`) where both arms are long enough.
    pub fn chamfer_90_corners(&mut self, chamfer_mm: f64) {
        let verts = self.vertices();
        if self.segs.len() < 2 {
            return;
        }
        let mut new_segs = Vec::with_capacity(self.segs.len() + 4);
        for i in 0..self.segs.len() {
            new_segs.push(self.segs[i]);
            if i + 1 < self.segs.len() {
                let a = self.segs[i];
                let b = self.segs[i + 1];
                let is_90 = matches!(
                    (a.heading, b.heading),
                    (Heading::H, Heading::V) | (Heading::V, Heading::H)
                );
                if !is_90 {
                    continue;
                }
                let len_a = (verts[i + 1].0 - verts[i].0).hypot(verts[i + 1].1 - verts[i].1);
                let len_b = (verts[i + 2].0 - verts[i + 1].0).hypot(verts[i + 2].1 - verts[i + 1].1);
                let cut = chamfer_mm.min(len_a * 0.35).min(len_b * 0.35);
                if cut < 0.05 {
                    continue;
                }
                if let Some(ch) = a.heading.chamfer_between(b.heading, a.sign, b.sign) {
                    let corner = verts[i + 1];
                    let (ax, ay) = a.heading.dir();
                    let p_on_a = (
                        corner.0 - ax * (a.sign as f64) * cut,
                        corner.1 - ay * (a.sign as f64) * cut,
                    );
                    let (bx, by) = b.heading.dir();
                    let p_on_b = (
                        corner.0 + bx * (b.sign as f64) * cut,
                        corner.1 + by * (b.sign as f64) * cut,
                    );
                    let (cx, cy) = ch.dir();
                    let c_sign = if (p_on_b.0 - p_on_a.0) * cx + (p_on_b.1 - p_on_a.1) * cy >= 0.0 {
                        1
                    } else {
                        -1
                    };
                    new_segs.push(OctiSeg {
                        heading: ch,
                        offset: ch.offset_of(p_on_a),
                        sign: c_sign,
                        pinned: false,
                    });
                }
            }
        }
        self.segs = new_segs;
    }

    /// Insert a zero-amplitude 45° bump (`diag_in -> parallel_jog -> diag_out`) inside
    /// segment `seg_idx` centered at parameter `u in (0.1, 0.9)` so the GPU shover can
    /// push the trace around an obstacle while staying 100% octilinear.
    ///
    /// Returns the index of the newly created movable jog segment if inserted.
    pub fn insert_45_bump(
        &mut self,
        seg_idx: usize,
        center: (f64, f64),
        half_span_mm: f64,
        side_sign: f64,
    ) -> Option<usize> {
        let seg = *self.segs.get(seg_idx)?;
        let verts = self.vertices();
        let a = verts[seg_idx];
        let b = verts[seg_idx + 1];
        let len = (b.0 - a.0).hypot(b.1 - a.1);
        if len < half_span_mm * 2.4 || half_span_mm < 0.05 {
            return None;
        }

        let (dx, dy) = seg.heading.dir();
        let s_dir = seg.sign as f64;
        let (ux, uy) = (dx * s_dir, dy * s_dir);
        let (nx, ny) = seg.heading.normal();
        let s_side = if side_sign >= 0.0 { 1.0 } else { -1.0 };

        // Project `center` onto segment `[a, b]` and clamp so the bump fits inside.
        let proj = ((center.0 - a.0) * ux + (center.1 - a.1) * uy)
            .clamp(half_span_mm * 1.15, len - half_span_mm * 1.15);
        let p_in = (a.0 + ux * (proj - half_span_mm), a.1 + uy * (proj - half_span_mm));
        let p_out = (a.0 + ux * (proj + half_span_mm), a.1 + uy * (proj + half_span_mm));

        // 45° ramp-in heading: `u + s_side * n`
        let h_in = Heading::nearest(ux + s_side * nx, uy + s_side * ny);
        // 45° ramp-out heading: `u - s_side * n`
        let h_out = Heading::nearest(ux - s_side * nx, uy - s_side * ny);
        if h_in == seg.heading || h_out == seg.heading || h_in == h_out {
            return None;
        }
        let (in_dx, in_dy) = h_in.dir();
        let sign_in = if (ux + s_side * nx) * in_dx + (uy + s_side * ny) * in_dy >= 0.0 {
            1
        } else {
            -1
        };
        let (out_dx, out_dy) = h_out.dir();
        let sign_out = if (ux - s_side * nx) * out_dx + (uy - s_side * ny) * out_dy >= 0.0 {
            1
        } else {
            -1
        };

        // Initial small kick (`0.05 mm`) so the bump has non-zero initial ramp lengths.
        let kick = 0.05 * s_side;
        let jog_seg = OctiSeg {
            heading: seg.heading,
            offset: seg.offset + kick,
            sign: seg.sign,
            pinned: false,
        };
        let ramp_in = OctiSeg {
            heading: h_in,
            offset: h_in.offset_of(p_in),
            sign: sign_in,
            pinned: false,
        };
        let ramp_out = OctiSeg {
            heading: h_out,
            offset: h_out.offset_of(p_out),
            sign: sign_out,
            pinned: false,
        };
        let tail = OctiSeg {
            heading: seg.heading,
            offset: seg.offset,
            sign: seg.sign,
            pinned: seg_idx + 1 == self.segs.len(),
        };

        // Replace `seg_idx` with `[head, ramp_in, jog_seg, ramp_out, tail]`.
        self.segs[seg_idx].pinned = seg_idx == 0;
        self.segs.splice(
            seg_idx + 1..seg_idx + 1,
            [ramp_in, jog_seg, ramp_out, tail],
        );
        Some(seg_idx + 2)
    }

    /// Slide segment `seg_idx` by `delta_t` along its unit normal, clamped so neither
    /// adjacent segment inverts (keeps signed lengths >= `min_len_mm`).
    pub fn try_slide_offset(&mut self, seg_idx: usize, delta_t: f64, min_len_mm: f64) -> bool {
        if seg_idx == 0 || seg_idx + 1 >= self.segs.len() || self.segs[seg_idx].pinned {
            return false;
        }
        if delta_t.abs() < 1e-7 {
            return false;
        }
        let old_t = self.segs[seg_idx].offset;
        self.segs[seg_idx].offset = old_t + delta_t;
        let verts = self.vertices();
        // Verify segment `seg_idx - 1`, `seg_idx`, and `seg_idx + 1` stay non-inverted.
        let ok = (seg_idx.saturating_sub(1)..=(seg_idx + 1).min(self.segs.len() - 1)).all(|k| {
            let s = self.segs[k];
            let (dx, dy) = s.heading.dir();
            let signed_len =
                (verts[k + 1].0 - verts[k].0) * dx * (s.sign as f64)
                    + (verts[k + 1].1 - verts[k].1) * dy * (s.sign as f64);
            signed_len >= min_len_mm
        });
        if !ok {
            self.segs[seg_idx].offset = old_t;
        }
        ok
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
            first.pinned = true;
        }
        if let Some(last) = self.segs.last_mut() {
            last.offset = last.heading.offset_of(self.end);
            last.pinned = true;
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
        let chain = OctiChain::from_polyline(1, "F.Cu".into(), 0.2, &pts, 0.5).unwrap();
        let segs = chain.to_track_segments();
        assert!(!segs.is_empty());
        assert!(all_octilinear(&segs, 1e-4));
        assert!((segs[0].x0 - pts[0].0).abs() < 1e-6);
        assert!((segs[0].y0 - pts[0].1).abs() < 1e-6);
        let last = segs.last().unwrap();
        assert!((last.x1 - pts.last().unwrap().0).abs() < 1e-6);
        assert!((last.y1 - pts.last().unwrap().1).abs() < 1e-6);
    }

    #[test]
    fn bump_and_offset_slide_stays_100_pct_octilinear() {
        let pts = vec![(0.0, 0.0), (10.0, 0.0)];
        let mut chain = OctiChain::from_polyline(1, "F.Cu".into(), 0.2, &pts, 0.4).unwrap();
        let jog_idx = chain.insert_45_bump(0, (5.0, 0.0), 1.5, 1.0).unwrap();
        assert!(chain.try_slide_offset(jog_idx, 0.8, 0.02));
        let segs = chain.to_track_segments();
        assert_eq!(segs.len(), 5);
        assert!(all_octilinear(&segs, 1e-4));
        // Middle jog segment should now be at y = 0.85 mm.
        assert!((segs[2].y0 - 0.85).abs() < 1e-4);
        assert!((segs[2].y1 - 0.85).abs() < 1e-4);
        // Endpoints remain exact.
        assert!((segs[0].x0 - 0.0).abs() < 1e-6);
        assert!((segs[4].x1 - 10.0).abs() < 1e-6);
    }
}
