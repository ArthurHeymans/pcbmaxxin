//! Copper inventory, not an electrical pass/fail score. Compare by net name
//! and geometry, independent of UUIDs, segment direction and net numbering.
mod geom;
#[cfg(kani)]
use geom::delta;
use geom::{Point, is_bend};

use pcbmaxxin_core::Board;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

fn nm(v: f64) -> i64 {
    (v * 1e6).round() as i64
}

fn ordered_endpoints(a: Point, b: Point) -> (Point, Point) {
    (a.min(b), a.max(b))
}

#[derive(Ord, PartialOrd, Eq, PartialEq, Serialize)]
enum Record {
    Track(String, Point, Point, i64),
    Via(Point, i64, i64, Option<String>, Vec<String>),
}

fn canonical_track(layer: String, a: Point, b: Point, width: i64) -> Record {
    let (p0, p1) = ordered_endpoints(a, b);
    Record::Track(layer, p0, p1, width)
}

/// Order-independent fingerprint of newly added tracks and vias, reusing the
/// nanometre quantization and direction-agnostic track endpoints of `score`.
pub(super) fn copper_fingerprint(board: &Board, base_segs: usize, base_vias: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut segs: Vec<_> = board.segments[base_segs..]
        .iter()
        .map(|s| {
            let (p0, p1) = ordered_endpoints((nm(s.x0), nm(s.y0)), (nm(s.x1), nm(s.y1)));
            (s.layer.as_str(), s.net_id, nm(s.width), p0, p1)
        })
        .collect();
    segs.sort_unstable();
    let mut vias: Vec<_> = board.vias[base_vias..]
        .iter()
        .map(|v| (v.net_id, nm(v.x), nm(v.y), nm(v.size), nm(v.drill)))
        .collect();
    vias.sort_unstable();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    segs.hash(&mut h);
    vias.hash(&mut h);
    h.finish()
}

#[derive(Default, Serialize)]
struct Copper {
    track_mm: f64,
    segments: usize,
    vias: usize,
    bends: usize,
    #[serde(skip)]
    records: BTreeMap<Record, usize>,
}

type Inventory = BTreeMap<String, Copper>;
fn inventory(board: &Board) -> Inventory {
    let mut nets = Inventory::new();
    let mut joints = BTreeMap::<_, Vec<_>>::new();
    let name = |id| board.net_name_by_id.get(&id).cloned().unwrap_or_default();
    for s in &board.segments {
        let c = nets.entry(name(s.net_id)).or_default();
        c.track_mm += (s.x0 - s.x1).hypot(s.y0 - s.y1);
        c.segments += 1;
        let a = (nm(s.x0), nm(s.y0));
        let b = (nm(s.x1), nm(s.y1));
        for (u, v) in [(a, b), (b, a)] {
            joints.entry((s.net_id, &s.layer, u)).or_default().push(v);
        }
        *c.records
            .entry(canonical_track(s.layer.clone(), a, b, nm(s.width)))
            .or_default() += 1;
    }
    for ((id, _, joint), neighbors) in joints {
        if let &[p, q] = neighbors.as_slice()
            && is_bend(joint, p, q)
        {
            nets.entry(name(id)).or_default().bends += 1;
        }
    }
    // Board imports only vias with positions. Match that filter to retain
    // the original kind and layer span omitted from the routing model.
    let mut originals = board.doc.ast().vias.iter().filter(|v| v.at.is_some());
    for v in &board.vias {
        let meta = originals.next();
        let kind = meta.and_then(|via| via.via_type.clone());
        let layers = meta.map(|via| via.layers.clone()).unwrap_or_default();
        let c = nets.entry(name(v.net_id)).or_default();
        c.vias += 1;
        *c.records
            .entry(Record::Via(
                (nm(v.x), nm(v.y)),
                nm(v.size),
                nm(v.drill),
                kind,
                layers,
            ))
            .or_default() += 1;
    }
    nets
}

fn total(nets: &Inventory) -> Copper {
    let mut all = Copper::default();
    for n in nets.values() {
        all.track_mm += n.track_mm;
        all.segments += n.segments;
        all.vias += n.vias;
        all.bends += n.bends;
    }
    all
}

pub fn score(board: &Board) -> Value {
    let nets = inventory(board);
    let reference = pcbmaxxin_core::metrics::ground_reference_coverage(board).map(|cov| {
        let backed_percent = if cov.sampled_mm > 0.0 {
            (cov.backed_mm / cov.sampled_mm * 1000.0).round() / 10.0
        } else {
            0.0
        };
        json!({
            "reference_net": cov.reference_net,
            "sampled_mm": (cov.sampled_mm * 1000.0).round() / 1000.0,
            "backed_mm": (cov.backed_mm * 1000.0).round() / 1000.0,
            "backed_percent": backed_percent,
            "longest_unbacked_run_mm": (cov.longest_unbacked_run_mm * 1000.0).round() / 1000.0,
            "largest_unbacked_region_mm": (cov.largest_unbacked_region_mm * 1000.0).round() / 1000.0,
            "by_layer": cov.by_layer,
        })
    });
    let bypass_loops = pcbmaxxin_core::metrics::bypass_loops(board);
    let crosstalk = pcbmaxxin_core::metrics::crosstalk_runs(board, 0.5, 2.0, 15);
    json!({
        "verified": false,
        "scope": "segments_and_vias",
        "total": total(&nets),
        "nets": nets,
        "electrical": {
            "advisory": true,
            "reference": reference,
            "bypass_loops": bypass_loops,
            "crosstalk": crosstalk,
        }
    })
}

pub fn diff(before: &Board, after: &Board) -> Value {
    compare(&inventory(before), &inventory(after)).1
}

pub(super) struct Assessment {
    pub geometry: blake3::Hash,
    pub removed: usize,
    pub vias: usize,
    pub length_nm: i64,
    pub diff: Value,
}

pub(super) fn assess(before: &Board, after: &Board) -> Assessment {
    let (a, b) = (inventory(before), inventory(after));
    let totals = total(&b);
    let (removed, diff) = compare(&a, &b);
    // Hash canonical records, not metrics: two detours can have the same
    // length and bend count but put their copper in different places.
    let mut hasher = blake3::Hasher::new();
    for (name, copper) in &b {
        for (record, count) in &copper.records {
            serde_json::to_writer(&mut hasher, &(name, record, count)).expect("copper record");
        }
    }
    Assessment {
        geometry: hasher.finalize(),
        removed,
        vias: totals.vias,
        length_nm: nm(totals.track_mm),
        diff,
    }
}

fn compare(a: &Inventory, b: &Inventory) -> (usize, Value) {
    let (old, new) = (total(a), total(b));
    let mut changed = BTreeMap::new();
    let mut removed = 0;
    let mut added = 0;
    let empty = Copper::default();
    for name in a.keys().chain(b.keys()).collect::<BTreeSet<_>>() {
        let (x, y) = (a.get(name).unwrap_or(&empty), b.get(name).unwrap_or(&empty));
        if x.records == y.records {
            continue;
        }
        let common: usize = x
            .records
            .iter()
            .map(|(r, n)| n.min(y.records.get(r).unwrap_or(&0)))
            .sum();
        let lost = x.segments + x.vias - common;
        let gained = y.segments + y.vias - common;
        removed += lost;
        added += gained;
        changed.insert(
            name,
            json!({"before":x,"after":y,"removed":lost,"added":gained}),
        );
    }
    let report = json!({"verified":false,"scope":"segments_and_vias","before":old,"after":new,
        "delta":{"track_mm":new.track_mm-old.track_mm,"vias":new.vias as i64-old.vias as i64,
        "bends":new.bends as i64-old.bends as i64,"segments":new.segments as i64-old.segments as i64},
        "removed":removed,"added":added,"unchanged":old.segments+old.vias-removed,"changed_nets":changed});
    (removed, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_bend_handles_extreme_i64_coordinates_without_overflow() {
        let lo = i64::MIN;
        let hi = i64::MAX;
        // Collinear diagonal across the entire i64 domain.
        assert!(!is_bend((0, 0), (lo, lo), (hi, hi)));
        assert!(!is_bend((lo, lo), (hi, hi), (0, 0)));
        // Exact non-collinear difference by 1 nm at extreme magnitudes.
        assert!(is_bend((lo, lo), (hi, hi), (hi, hi - 1)));
        assert!(is_bend((hi, lo), (lo, hi), (lo + 1, hi)));
        // Degenerate zero-length arms are never bends.
        assert!(!is_bend((lo, hi), (lo, hi), (hi, lo)));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn canonical_track_is_direction_independent() {
        let a: Point = (kani::any(), kani::any());
        let b: Point = (kani::any(), kani::any());
        let w: i64 = kani::any();
        assert_eq!(
            canonical_track(String::new(), a, b, w),
            canonical_track(String::new(), b, a, w)
        );
    }

    #[kani::proof]
    fn delta_exact_over_full_i64() {
        let a: i64 = kani::any();
        let b: i64 = kani::any();
        let (s, mag) = delta(a, b);
        assert!(s == 1 || s == -1);
        assert_eq!(
            i128::from(s) * i128::from(mag),
            i128::from(a) - i128::from(b)
        );
        let (sr, magr) = delta(b, a);
        assert_eq!(mag, magr);
        if a != b {
            assert_eq!(s, -sr);
        }
    }
}
