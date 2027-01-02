//! Shared 2D Euclidean distance and signed-distance primitives.

/// Distance from `(x, y)` to an axis-aligned rounded box centered at the origin
/// with half-extents `(hx, hy)` and corner `radius`. Positive outside, zero on
/// the boundary, and down to `-radius` inside the rounded rim (0 inside a sharp box).
pub fn rounded_box_sdf(x: f64, y: f64, hx: f64, hy: f64, radius: f64) -> f64 {
    let r = radius.clamp(0.0, hx.min(hy).max(0.0));
    let dx = (x.abs() - hx + r).max(0.0);
    let dy = (y.abs() - hy + r).max(0.0);
    dx.hypot(dy) - r
}

/// Euclidean distance from point `p` to line segment `a..=b`.
pub fn point_segment_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (vx, vy) = (b.0 - a.0, b.1 - a.1);
    let l2 = vx * vx + vy * vy;
    let t = if l2 > 1e-18 {
        (((p.0 - a.0) * vx + (p.1 - a.1) * vy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.0 - (a.0 + t * vx)).hypot(p.1 - (a.1 + t * vy))
}

/// Euclidean distance between line segments `a..=b` and `c..=d`.
pub fn segment_segment_distance(
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    d: (f64, f64),
) -> f64 {
    let (rx, ry) = (b.0 - a.0, b.1 - a.1);
    let (sx, sy) = (d.0 - c.0, d.1 - c.1);
    let denom = rx * sy - ry * sx;
    if denom.abs() > 1e-12 {
        let (qx, qy) = (c.0 - a.0, c.1 - a.1);
        let t = (qx * sy - qy * sx) / denom;
        let u = (qx * ry - qy * rx) / denom;
        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
            return 0.0;
        }
    }
    point_segment_distance(a, c, d)
        .min(point_segment_distance(b, c, d))
        .min(point_segment_distance(c, a, b))
        .min(point_segment_distance(d, a, b))
}

/// Euclidean distance from line segment `a..=b` to axis-aligned box `[x0, x1] x [y0, y1]`.
pub fn segment_box_distance(
    a: (f64, f64),
    b: (f64, f64),
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> f64 {
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let l2 = vx * vx + vy * vy;
    let u = if l2 > 1e-18 {
        (((cx - a.0) * vx + (cy - a.1) * vy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let px = a.0 + u * vx;
    let py = a.1 + u * vy;
    if px >= x0 && px <= x1 && py >= y0 && py <= y1 {
        return 0.0;
    }
    let edges = [
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ];
    let mut best = f64::INFINITY;
    for (e0, e1) in edges {
        best = best.min(segment_segment_distance(a, b, e0, e1));
        if best == 0.0 {
            return 0.0;
        }
    }
    best
}
