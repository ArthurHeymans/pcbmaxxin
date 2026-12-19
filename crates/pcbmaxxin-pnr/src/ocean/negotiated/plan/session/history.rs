//! Bounded two-slot candidate history with checked, atomic revision updates.
//!
//! Two consecutive rollbacks return to the empty (source) state. Any rejected
//! transition leaves both candidate slots and the revision untouched.

#[cfg(verus_only)]
use vstd::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(verus_only, verus_verify)]
pub enum HistoryError {
    Empty,
    RevisionExhausted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(verus_only, verus_verify)]
pub struct History<T> {
    last: Option<T>,
    previous: Option<T>,
    revision: u64,
}

#[cfg_attr(verus_only, verus_verify)]
impl<T> History<T> {
    #[cfg_attr(verus_only, verus_spec(r =>
        ensures
            r.last_spec().is_none(),
            r.previous_spec().is_none(),
            r.rev_spec() == 0,
    ))]
    pub const fn new() -> Self {
        Self {
            last: None,
            previous: None,
            revision: 0,
        }
    }

    #[cfg_attr(verus_only, verus_spec(r => ensures r == self.rev_spec()))]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    #[cfg_attr(verus_only, verus_spec(r =>
        ensures
            r.is_some() == self.last_spec().is_some(),
            r matches Some(v) ==> self.last_spec() == Some(*v),
    ))]
    pub const fn last(&self) -> Option<&T> {
        self.last.as_ref()
    }

    /// Return the current candidate only if `expected` matches the current revision.
    #[cfg_attr(verus_only, verus_spec(r =>
        ensures
            r.is_some() == (expected == self.rev_spec() && self.last_spec().is_some()),
            r matches Some(v) ==> self.last_spec() == Some(*v),
    ))]
    pub const fn check_revision(&self, expected: u64) -> Option<&T> {
        if self.revision == expected {
            self.last.as_ref()
        } else {
            None
        }
    }

    /// Advance the revision and record `next`, shifting `last` into `previous`.
    /// On revision exhaustion, leaves both slots and `revision` unchanged.
    #[cfg_attr(verus_only, verus_spec(r =>
        ensures
            r is Ok ==> old(self).rev_spec() < u64::MAX,
            r matches Ok(rev) ==> rev == old(self).rev_spec() + 1
                && final(self).rev_spec() == rev
                && final(self).last_spec() == Some(next)
                && final(self).previous_spec() == old(self).last_spec(),
            r matches Err(HistoryError::RevisionExhausted) ==>
                old(self).rev_spec() == u64::MAX
                && final(self).rev_spec() == old(self).rev_spec()
                && final(self).last_spec() == old(self).last_spec()
                && final(self).previous_spec() == old(self).previous_spec(),
            r matches Err(HistoryError::Empty) ==> false,
    ))]
    pub fn accept(&mut self, next: T) -> Result<u64, HistoryError> {
        let rev = self
            .revision
            .checked_add(1)
            .ok_or(HistoryError::RevisionExhausted)?;
        self.previous = self.last.take();
        self.last = Some(next);
        self.revision = rev;
        Ok(rev)
    }

    /// Drop the current candidate, promote `previous` to `last`, and advance
    /// the revision. Fails atomically if empty or if `revision` is exhausted.
    #[cfg_attr(verus_only, verus_spec(r =>
        ensures
            r matches Ok(rev) ==> old(self).last_spec().is_some()
                && old(self).rev_spec() < u64::MAX
                && rev == old(self).rev_spec() + 1
                && final(self).rev_spec() == rev
                && final(self).last_spec() == old(self).previous_spec()
                && final(self).previous_spec().is_none(),
            r matches Err(HistoryError::Empty) ==>
                old(self).last_spec().is_none()
                && final(self).rev_spec() == old(self).rev_spec()
                && final(self).last_spec() == old(self).last_spec()
                && final(self).previous_spec() == old(self).previous_spec(),
            r matches Err(HistoryError::RevisionExhausted) ==>
                old(self).last_spec().is_some()
                && old(self).rev_spec() == u64::MAX
                && final(self).rev_spec() == old(self).rev_spec()
                && final(self).last_spec() == old(self).last_spec()
                && final(self).previous_spec() == old(self).previous_spec(),
    ))]
    pub fn rollback(&mut self) -> Result<u64, HistoryError> {
        if self.last.is_none() {
            return Err(HistoryError::Empty);
        }
        let rev = self
            .revision
            .checked_add(1)
            .ok_or(HistoryError::RevisionExhausted)?;
        self.last = self.previous.take();
        self.revision = rev;
        Ok(rev)
    }
}

#[cfg(verus_only)]
verus! {

impl<T> History<T> {
    pub closed spec fn last_spec(&self) -> Option<T> {
        self.last
    }

    pub closed spec fn previous_spec(&self) -> Option<T> {
        self.previous
    }

    pub closed spec fn rev_spec(&self) -> u64 {
        self.revision
    }
}

}
