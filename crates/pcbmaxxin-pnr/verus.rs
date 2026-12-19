//! Verus contract checks for pure `pcbmaxxin-pnr` kernels.
//!
//! Each check treats the module as opaque and verifies only its public
//! contracts, without relying on private representations.

#![feature(proc_macro_hygiene)]
#![verus::untrusted]

#[path = "src/ocean/copper/components.rs"]
mod components;
#[path = "src/ocean/negotiated/plan/score/geom.rs"]
mod score_geom;
#[path = "src/ocean/negotiated/plan/session/history.rs"]
mod history;

use components::Components;
use history::{History, HistoryError};
use score_geom::{Point, is_bend};
use vstd::prelude::*;

verus! {

fn bend_symmetry_and_degeneracy(joint: Point, p: Point, q: Point) {
    let ab = is_bend(joint, p, q);
    let ba = is_bend(joint, q, p);
    assert(ab == ba) by (nonlinear_arith)
        requires
            ab == ((p.0 as int - joint.0 as int) * (q.1 as int - joint.1 as int)
                != (p.1 as int - joint.1 as int) * (q.0 as int - joint.0 as int)),
            ba == ((q.0 as int - joint.0 as int) * (p.1 as int - joint.1 as int)
                != (q.1 as int - joint.1 as int) * (p.0 as int - joint.0 as int));
    let self_arm = is_bend(joint, joint, q);
    assert(!self_arm);
    let repeated = is_bend(joint, p, p);
    assert(!repeated) by (nonlinear_arith)
        requires
            repeated == ((p.0 as int - joint.0 as int) * (p.1 as int - joint.1 as int)
                != (p.1 as int - joint.1 as int) * (p.0 as int - joint.0 as int));
}

fn components_lifecycle() {
    let mut uf = Components::new();
    let a = uf.add();
    let b = uf.add();
    let c = uf.add();
    let d = uf.add();
    assert(a == 0 && b == 1 && c == 2 && d == 3);
    assert(uf.rep_spec(0) == 0 && uf.rep_spec(1) == 1);

    uf.join(a, b);
    assert(uf.rep_spec(0) == uf.rep_spec(1));
    assert(uf.rep_spec(2) != uf.rep_spec(0));

    uf.join(c, d);
    assert(uf.rep_spec(2) == uf.rep_spec(3));
    assert(uf.rep_spec(0) != uf.rep_spec(2));

    uf.join(a, c);
    let r0 = uf.root(a);
    let r3 = uf.root(d);
    assert(r0 == r3);
    assert(uf.is_root_spec(r0 as int));

    // Same-class join is a no-op on equivalence classes.
    uf.join(a, d);
    assert(uf.rep_spec(0) == uf.rep_spec(3));
}

fn history_lifecycle<T: Copy>(a: T, b: T, c: T, expected: u64) {
    let mut h: History<T> = History::new();
    assert(h.rev_spec() == 0);
    assert(h.last_spec().is_none());
    assert(h.previous_spec().is_none());

    // Rolling back an empty history fails atomically.
    let empty = h.rollback();
    assert(empty matches Err(HistoryError::Empty));
    assert(h.rev_spec() == 0);
    assert(h.last_spec().is_none());

    // Accept three candidates: only the latest two are retained.
    let r1 = h.accept(a);
    assert(r1 == Ok::<u64, HistoryError>(1));
    assert(h.last_spec() == Some(a) && h.previous_spec().is_none());

    let r2 = h.accept(b);
    assert(r2 == Ok::<u64, HistoryError>(2));
    assert(h.last_spec() == Some(b) && h.previous_spec() == Some(a));

    let r3 = h.accept(c);
    assert(r3 == Ok::<u64, HistoryError>(3));
    assert(h.last_spec() == Some(c) && h.previous_spec() == Some(b));

    // Only the exact current revision yields the current candidate.
    let checked = h.check_revision(expected);
    assert(checked.is_some() == (expected == 3));
    if let Some(v) = checked {
        assert(*v == c);
    }

    // Two rollbacks walk back to the empty (source) state while advancing rev.
    let r4 = h.rollback();
    assert(r4 == Ok::<u64, HistoryError>(4));
    assert(h.last_spec() == Some(b) && h.previous_spec().is_none());

    let r5 = h.rollback();
    assert(r5 == Ok::<u64, HistoryError>(5));
    assert(h.last_spec().is_none() && h.previous_spec().is_none());

    let r6 = h.rollback();
    assert(r6 matches Err(HistoryError::Empty));
    assert(h.rev_spec() == 5);
}

fn history_exhaustion_is_atomic<T: Copy>(mut h: History<T>, next: T) {
    let ghost old_rev = h.rev_spec();
    let ghost old_last = h.last_spec();
    let ghost old_prev = h.previous_spec();

    match h.accept(next) {
        Ok(rev) => {
            assert(old_rev < u64::MAX);
            assert(rev == old_rev + 1);
            assert(h.rev_spec() == rev);
            assert(h.last_spec() == Some(next));
            assert(h.previous_spec() == old_last);
        }
        Err(HistoryError::RevisionExhausted) => {
            assert(old_rev == u64::MAX);
            assert(h.rev_spec() == old_rev);
            assert(h.last_spec() == old_last);
            assert(h.previous_spec() == old_prev);
        }
        Err(HistoryError::Empty) => assert(false),
    }

    let ghost before_rev = h.rev_spec();
    let ghost before_last = h.last_spec();
    let ghost before_prev = h.previous_spec();
    match h.rollback() {
        Ok(rev) => {
            assert(before_last.is_some() && before_rev < u64::MAX);
            assert(rev == before_rev + 1);
            assert(h.rev_spec() == rev);
            assert(h.last_spec() == before_prev && h.previous_spec().is_none());
        }
        Err(HistoryError::Empty) => {
            assert(before_last.is_none());
            assert(h.rev_spec() == before_rev && h.last_spec() == before_last && h.previous_spec() == before_prev);
        }
        Err(HistoryError::RevisionExhausted) => {
            assert(before_last.is_some() && before_rev == u64::MAX);
            assert(h.rev_spec() == before_rev && h.last_spec() == before_last);
            assert(h.previous_spec() == before_prev);
        }
    }
}

}
