//! Exact integer collinearity check over the full `i64 x i64` domain.
//!
//! Each coordinate delta has magnitude at most `2^64 - 1 = u64::MAX`, so each
//! cross-term magnitude fits exactly in `u128` without overflow.

#[cfg(verus_only)]
use vstd::prelude::*;

pub type Point = (i64, i64);

/// Exact signed delta `(sign, magnitude)` across the full `i64` range.
#[cfg_attr(verus_only, verus_verify)]
#[cfg_attr(verus_only, verus_spec(r =>
    ensures
        r.0 == 1 || r.0 == -1,
        (r.0 as int) * (r.1 as int) == (a as int) - (b as int),
))]
pub fn delta(a: i64, b: i64) -> (i8, u64) {
    let d = (a as i128) - (b as i128);
    if d >= 0 {
        (1, d as u64)
    } else {
        (-1, (-d) as u64)
    }
}

/// Returns `true` iff `p -> joint -> q` is non-collinear (exact in mathematical integers).
#[cfg_attr(verus_only, verus_verify)]
#[cfg_attr(verus_only, verus_spec(r =>
    ensures
        r <==> ((p.0 as int - joint.0 as int) * (q.1 as int - joint.1 as int)
            != (p.1 as int - joint.1 as int) * (q.0 as int - joint.0 as int)),
))]
pub fn is_bend(joint: Point, p: Point, q: Point) -> bool {
    let (sax, ax) = delta(p.0, joint.0);
    let (say, ay) = delta(p.1, joint.1);
    let (sbx, bx) = delta(q.0, joint.0);
    let (sby, by) = delta(q.1, joint.1);
    #[cfg(verus_only)]
    proof! {
        assert((ax as u128) * (by as u128) <= u128::MAX) by (nonlinear_arith)
            requires ax <= u64::MAX, by <= u64::MAX;
        assert((ay as u128) * (bx as u128) <= u128::MAX) by (nonlinear_arith)
            requires ay <= u64::MAX, bx <= u64::MAX;
    }
    let lhs_mag = (ax as u128) * (by as u128);
    let rhs_mag = (ay as u128) * (bx as u128);
    let lhs_sign = if lhs_mag == 0 { 0 } else { sax * sby };
    let rhs_sign = if rhs_mag == 0 { 0 } else { say * sbx };
    #[cfg(verus_only)]
    proof! {
        assert((lhs_sign as int) * (lhs_mag as int)
            == ((sax as int) * (ax as int)) * ((sby as int) * (by as int))) by (nonlinear_arith)
            requires
                sax == 1 || sax == -1,
                sby == 1 || sby == -1,
                lhs_mag == (ax as int) * (by as int),
                lhs_sign == if lhs_mag == 0 { 0int } else { sax * sby };
        assert((rhs_sign as int) * (rhs_mag as int)
            == ((say as int) * (ay as int)) * ((sbx as int) * (bx as int))) by (nonlinear_arith)
            requires
                say == 1 || say == -1,
                sbx == 1 || sbx == -1,
                rhs_mag == (ay as int) * (bx as int),
                rhs_sign == if rhs_mag == 0 { 0int } else { say * sbx };
        assert(((lhs_sign, lhs_mag) != (rhs_sign, rhs_mag))
            <==> ((lhs_sign as int) * (lhs_mag as int) != (rhs_sign as int) * (rhs_mag as int)))
            by (nonlinear_arith)
            requires
                lhs_sign == -1 || lhs_sign == 0 || lhs_sign == 1,
                rhs_sign == -1 || rhs_sign == 0 || rhs_sign == 1,
                (lhs_sign == 0) == (lhs_mag == 0),
                (rhs_sign == 0) == (rhs_mag == 0);
    }
    lhs_sign != rhs_sign || lhs_mag != rhs_mag
}
