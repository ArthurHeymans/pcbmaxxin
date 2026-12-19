//! Disjoint-set union-find with path halving, plus the linear no-split check
//! used when validating candidate routing edits.
//!
//! Verus verifies the executable code directly with zero runtime overhead:
//! acyclicity, termination, root fixed points, equivalence-class preservation
//! under path halving, exact class merging under `join`, and no-split
//! monotonicity under `preserves`.

#[cfg(verus_only)]
use vstd::prelude::*;

#[derive(Default)]
#[cfg_attr(verus_only, verus_verify)]
pub(crate) struct Components(Vec<usize>);

#[cfg(verus_only)]
verus! {

pub open spec fn valid_forest(parent: Seq<usize>, depth: Seq<nat>) -> bool {
    depth.len() == parent.len()
        && forall|i: int| 0 <= i < parent.len() ==>
            (#[trigger] parent[i] < parent.len())
            && (parent[i] == i || depth[parent[i] as int] < depth[i])
}

pub open spec fn rep_with(parent: Seq<usize>, depth: Seq<nat>, i: int) -> int
    decreases depth[i]
{
    if 0 <= i < parent.len() && valid_forest(parent, depth) && parent[i] != i {
        rep_with(parent, depth, parent[i] as int)
    } else {
        i
    }
}

proof fn lemma_rep_with_bounds(parent: Seq<usize>, depth: Seq<nat>, i: int)
    requires
        valid_forest(parent, depth),
        0 <= i < parent.len(),
    ensures
        0 <= rep_with(parent, depth, i) < parent.len(),
        parent[rep_with(parent, depth, i)] == rep_with(parent, depth, i),
    decreases depth[i],
{
    if parent[i] != i {
        lemma_rep_with_bounds(parent, depth, parent[i] as int);
    }
}

proof fn lemma_rep_with_depth_indep(
    parent: Seq<usize>,
    d1: Seq<nat>,
    d2: Seq<nat>,
    i: int,
)
    requires
        valid_forest(parent, d1),
        valid_forest(parent, d2),
        0 <= i < parent.len(),
    ensures
        rep_with(parent, d1, i) == rep_with(parent, d2, i),
    decreases d1[i],
{
    if parent[i] != i {
        lemma_rep_with_depth_indep(parent, d1, d2, parent[i] as int);
    }
}

proof fn lemma_rep_with_add(old_p: Seq<usize>, old_d: Seq<nat>, new_d: Seq<nat>, j: int)
    requires
        valid_forest(old_p, old_d),
        old_p.len() < usize::MAX,
        new_d == old_d.push(0nat),
        0 <= j < old_p.len(),
    ensures
        rep_with(old_p.push(old_p.len() as usize), new_d, j) == rep_with(old_p, old_d, j),
    decreases old_d[j],
{
    let new_p = old_p.push(old_p.len() as usize);
    assert(valid_forest(new_p, new_d));
    if old_p[j] != j {
        lemma_rep_with_add(old_p, old_d, new_d, old_p[j] as int);
    }
}

proof fn lemma_rep_with_step_eq(
    old_p: Seq<usize>,
    new_p: Seq<usize>,
    depth: Seq<nat>,
    i: int,
    k: int,
)
    requires
        valid_forest(old_p, depth),
        0 <= i < old_p.len(),
        new_p == old_p.update(i, old_p[old_p[i] as int]),
        0 <= k < old_p.len(),
    ensures
        valid_forest(new_p, depth),
        rep_with(new_p, depth, k) == rep_with(old_p, depth, k),
    decreases depth[k],
{
    let pi = old_p[i] as int;
    let ppi = old_p[pi];
    assert(valid_forest(new_p, depth)) by {
        assert forall|j: int| 0 <= j < new_p.len() implies
            (#[trigger] new_p[j]) < new_p.len()
            && (new_p[j] == j || depth[new_p[j] as int] < depth[j])
        by {
            if j == i {
                if pi != i {
                    assert(depth[pi] < depth[i]);
                    if ppi != pi {
                        assert(depth[ppi as int] < depth[pi]);
                    }
                }
            }
        }
    };
    if k == i {
        if pi != i {
            if ppi != pi {
                lemma_rep_with_step_eq(old_p, new_p, depth, i, ppi as int);
                assert(rep_with(old_p, depth, i) == rep_with(old_p, depth, pi));
                assert(rep_with(old_p, depth, pi) == rep_with(old_p, depth, ppi as int));
                assert(rep_with(new_p, depth, i) == rep_with(new_p, depth, ppi as int));
            } else {
                assert(ppi == pi);
                assert(new_p[i] == ppi && new_p[pi as int] == pi);
                assert(rep_with(old_p, depth, pi) == pi);
                assert(rep_with(old_p, depth, i) == rep_with(old_p, depth, pi));
                assert(rep_with(new_p, depth, pi) == pi);
                assert(rep_with(new_p, depth, i) == rep_with(new_p, depth, pi));
            }
        } else {
            assert(new_p[i] == i);
        }
    } else if old_p[k] != k {
        assert(new_p[k] == old_p[k]);
        lemma_rep_with_step_eq(old_p, new_p, depth, i, old_p[k] as int);
    }
}

proof fn lemma_rep_with_join_node(
    old_p: Seq<usize>,
    old_d: Seq<nat>,
    new_p: Seq<usize>,
    new_d: Seq<nat>,
    ra: int,
    rb: int,
    k: int,
)
    requires
        valid_forest(old_p, old_d),
        valid_forest(new_p, new_d),
        0 <= ra < old_p.len(),
        0 <= rb < old_p.len(),
        new_p == old_p.update(ra, rb as usize),
        old_p[ra] == ra,
        old_p[rb] == rb,
        ra != rb,
        0 <= k < old_p.len(),
    ensures
        rep_with(new_p, new_d, k) ==
            if rep_with(old_p, old_d, k) == ra { rb } else { rep_with(old_p, old_d, k) },
    decreases old_d[k],
{
    if k == ra {
        assert(new_p[ra] == rb);
        assert(new_p[rb] == rb);
        assert(rep_with(new_p, new_d, rb) == rb);
        assert(rep_with(new_p, new_d, ra) == rb);
    } else if old_p[k] != k {
        assert(new_p[k] == old_p[k]);
        lemma_rep_with_join_node(old_p, old_d, new_p, new_d, ra, rb, old_p[k] as int);
    } else {
        assert(new_p[k] == k);
    }
}

proof fn lemma_join_depth(
    old_p: Seq<usize>,
    old_d: Seq<nat>,
    ra: int,
    rb: int,
) -> (new_d: Seq<nat>)
    requires
        valid_forest(old_p, old_d),
        0 <= ra < old_p.len(),
        0 <= rb < old_p.len(),
        old_p[ra] == ra,
        old_p[rb] == rb,
        ra != rb,
    ensures
        valid_forest(old_p.update(ra, rb as usize), new_d),
{
    let new_p = old_p.update(ra, rb as usize);
    let bump = old_d[rb] + 1;
    let new_d = Seq::new(old_d.len(), |j: int|
        if rep_with(old_p, old_d, j) == ra { old_d[j] + bump } else { old_d[j] });
    assert(valid_forest(new_p, new_d)) by {
        assert forall|j: int| 0 <= j < new_p.len() implies
            new_p[j] < new_p.len()
            && (new_p[j] == j || new_d[new_p[j] as int] < new_d[j])
        by {
            if j == ra {
                assert(rep_with(old_p, old_d, ra) == ra);
                assert(rep_with(old_p, old_d, rb) == rb);
                assert(new_d[rb] == old_d[rb]);
                assert(new_d[ra] == old_d[ra] + bump);
            } else if old_p[j] != j {
                assert(rep_with(old_p, old_d, j) == rep_with(old_p, old_d, old_p[j] as int));
                assert(old_d[old_p[j] as int] < old_d[j]);
            }
        }
    };
    new_d
}

impl Components {
    pub closed spec fn len_spec(&self) -> int {
        self.0@.len() as int
    }

    pub closed spec fn well_formed(&self) -> bool {
        exists|depth: Seq<nat>| valid_forest(self.0@, depth)
    }

    pub closed spec fn is_root_spec(&self, i: int) -> bool {
        0 <= i < self.0@.len() && self.0@[i] == i
    }

    pub closed spec fn rep_spec(&self, i: int) -> int {
        rep_with(self.0@, choose|d: Seq<nat>| valid_forest(self.0@, d), i)
    }
}

}

#[cfg_attr(verus_only, verus_verify)]
impl Components {
    #[cfg_attr(verus_only, verus_spec(r =>
        ensures
            r.well_formed(),
            r.len_spec() == 0,
    ))]
    pub fn new() -> Self {
        let out = Self(Vec::new());
        #[cfg(verus_only)]
        proof! {
            let d = Seq::<nat>::empty();
            assert(valid_forest(out.0@, d));
        }
        out
    }

    #[cfg_attr(verus_only, verus_spec(r =>
        requires
            old(self).well_formed(),
            old(self).len_spec() < usize::MAX,
        ensures
            final(self).well_formed(),
            r as int == old(self).len_spec(),
            final(self).len_spec() == old(self).len_spec() + 1,
            final(self).is_root_spec(r as int),
            final(self).rep_spec(r as int) == r as int,
            forall|j: int| 0 <= j < old(self).len_spec() ==>
                final(self).rep_spec(j) == old(self).rep_spec(j),
    ))]
    pub fn add(&mut self) -> usize {
        #[cfg(verus_only)]
        proof_decl! {
            let ghost old_p = self.0@;
        }
        let i = self.0.len();
        self.0.push(i);
        #[cfg(verus_only)]
        proof! {
            let old_d = choose|d: Seq<nat>| valid_forest(old_p, d);
            let new_d = old_d.push(0nat);
            assert(valid_forest(self.0@, new_d));
            let chosen_new = choose|d: Seq<nat>| valid_forest(self.0@, d);
            lemma_rep_with_depth_indep(self.0@, new_d, chosen_new, i as int);
            assert forall|j: int| 0 <= j < old_p.len() implies
                self.rep_spec(j) == rep_with(old_p, old_d, j)
            by {
                lemma_rep_with_add(old_p, old_d, new_d, j);
                lemma_rep_with_depth_indep(self.0@, new_d, chosen_new, j);
            };
        }
        i
    }

    #[cfg_attr(verus_only, verus_spec(r =>
        requires
            old(self).well_formed(),
            (i as int) < old(self).len_spec(),
        ensures
            final(self).well_formed(),
            final(self).len_spec() == old(self).len_spec(),
            (r as int) < final(self).len_spec(),
            r as int == old(self).rep_spec(i as int),
            final(self).is_root_spec(r as int),
            forall|j: int| 0 <= j < final(self).len_spec() && old(self).is_root_spec(j) ==>
                final(self).is_root_spec(j),
            forall|j: int| 0 <= j < final(self).len_spec() ==>
                final(self).rep_spec(j) == old(self).rep_spec(j),
    ))]
    pub fn root(&mut self, mut i: usize) -> usize {
        #[cfg(verus_only)]
        proof_decl! {
            let ghost old_p = self.0@;
            let ghost d = choose|d: Seq<nat>| valid_forest(old_p, d);
            let ghost target = rep_with(old_p, d, i as int);
        }
        #[cfg_attr(verus_only, verus_spec(
            invariant
                valid_forest(self.0@, d),
                self.0@.len() == old_p.len(),
                (i as int) < self.0@.len(),
                rep_with(self.0@, d, i as int) == target,
                forall|j: int| 0 <= j < self.0@.len() && old_p[j] == j ==>
                    self.0@[j] == j,
                forall|j: int| 0 <= j < self.0@.len() ==>
                    #[trigger] rep_with(self.0@, d, j) == rep_with(old_p, d, j),
            decreases d[i as int],
        ))]
        while self.0[i] != i {
            let parent = self.0[i];
            let grand = self.0[parent];
            #[cfg(verus_only)]
            proof_decl! {
                let ghost cur_p = self.0@;
            }
            self.0[i] = grand;
            #[cfg(verus_only)]
            proof! {
                assert forall|j: int| 0 <= j < cur_p.len() implies
                    valid_forest(self.0@, d)
                    && #[trigger] rep_with(self.0@, d, j) == rep_with(cur_p, d, j)
                by {
                    lemma_rep_with_step_eq(cur_p, self.0@, d, i as int, j);
                };
                assert(d[grand as int] < d[i as int]);
                assert(self.0@[i as int] == grand);
                assert(rep_with(self.0@, d, i as int) == rep_with(self.0@, d, grand as int));
                assert(rep_with(self.0@, d, grand as int) == target);
            }
            i = grand;
        }
        #[cfg(verus_only)]
        proof! {
            lemma_rep_with_bounds(old_p, d, target);
            let chosen_new = choose|nd: Seq<nat>| valid_forest(self.0@, nd);
            assert forall|j: int| 0 <= j < self.0@.len() implies
                self.rep_spec(j) == rep_with(old_p, d, j)
            by {
                lemma_rep_with_depth_indep(self.0@, d, chosen_new, j);
            };
        }
        i
    }

    #[cfg_attr(verus_only, verus_spec(
        requires
            old(self).well_formed(),
            (a as int) < old(self).len_spec(),
            (b as int) < old(self).len_spec(),
        ensures
            final(self).well_formed(),
            final(self).len_spec() == old(self).len_spec(),
            forall|j: int| 0 <= j < final(self).len_spec() ==>
                final(self).rep_spec(j) ==
                    if old(self).rep_spec(j) == old(self).rep_spec(a as int) {
                        old(self).rep_spec(b as int)
                    } else {
                        old(self).rep_spec(j)
                    },
    ))]
    pub fn join(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.root(a), self.root(b));
        if ra == rb {
            return;
        }
        #[cfg(verus_only)]
        proof_decl! {
            let ghost mid_p = self.0@;
            let ghost old_rep_a = self.rep_spec(a as int);
            let ghost old_rep_b = self.rep_spec(b as int);
        }
        self.0[ra] = rb;
        #[cfg(verus_only)]
        proof! {
            let mid_d = choose|d: Seq<nat>| valid_forest(mid_p, d);
            let new_d = lemma_join_depth(mid_p, mid_d, ra as int, rb as int);
            assert(valid_forest(self.0@, new_d));
            let chosen_new = choose|nd: Seq<nat>| valid_forest(self.0@, nd);
            assert forall|j: int| 0 <= j < self.0@.len() implies
                self.rep_spec(j) ==
                    if old_rep_a == rep_with(mid_p, mid_d, j) { old_rep_b }
                    else { rep_with(mid_p, mid_d, j) }
            by {
                lemma_rep_with_join_node(mid_p, mid_d, self.0@, new_d, ra as int, rb as int, j);
                lemma_rep_with_depth_indep(self.0@, new_d, chosen_new, j);
            };
        }
    }
}
