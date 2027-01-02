//! Local, versioned cache of Ocean's emitted copper. Never load a board,
//! project path, solver grid or executable command from a checkpoint.
use super::{Board, Knobs, OceanSummary, Point, Rules, Side, TrackSegment, Via, route_automatic};
use crate::drc::Checked;
use crate::ocean::planes::verify_local;
use kiutils_sexpr::{Atom, Node};
use pcbmaxxin_core::sexpr::list;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    path::Path,
    time::Instant,
};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MAGIC: [u8; 12] = *b"PCBMAXXIN-1\n";
const LIMIT: u64 = 64 * 1024 * 1024;

#[derive(FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned)]
#[repr(C)]
struct CheckpointHeader {
    magic: [u8; 12],
    digest: [u8; 32],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    key: String,
    positions: Vec<Point>,
    tracks: Vec<TrackSegment>,
    vias: Vec<Via>,
    summary: OceanSummary,
    findings: String,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Cold,
    Exact,
    Translated(String),
    Fallback(String),
}

pub struct Run {
    pub mode: Mode,
    pub report: crate::DrcReport,
    snapshot: Snapshot,
}

impl Run {
    pub fn summary(&self) -> &OceanSummary {
        &self.snapshot.summary
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = serde_json::to_vec(&self.snapshot)?;
        if bytes.len() as u64 > LIMIT {
            return Err("checkpoint exceeds 64 MiB".into());
        }
        let header = CheckpointHeader {
            magic: MAGIC,
            digest: *blake3::hash(&bytes).as_bytes(),
        };
        let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        file.write_all(header.as_bytes())?;
        file.write_all(&bytes)?;
        file.as_file().sync_all()?;
        file.persist_noclobber(path)?;
        Ok(())
    }
}

fn load(path: &Path) -> Result<Snapshot> {
    if !fs::metadata(path)?.is_file() {
        return Err("not a checkpoint file".into());
    }
    let mut file = fs::File::open(path)?;
    let mut header = CheckpointHeader::new_zeroed();
    file.read_exact(header.as_mut_bytes())?;
    if header.magic != MAGIC {
        return Err("unsupported checkpoint format".into());
    }
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT || header.digest != *blake3::hash(&bytes).as_bytes() {
        return Err("checkpoint checksum mismatch or oversized payload".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

// Only the two origin tokens of an unlocked footprint are variable. In
// particular, do not normalize rotations, nets, zones, pad geometry or UUIDs.
fn structure(board: &Board) -> Result<String> {
    let doc = board.doc.cst();
    let raw = doc.to_lossless_string();
    let mut hash = blake3::Hasher::new();
    let mut from = 0;
    let root = doc
        .nodes
        .first()
        .and_then(|n| list(n, "kicad_pcb"))
        .ok_or("invalid board")?;
    let mut count = 0;
    for items in root.iter().filter_map(|n| list(n, "footprint")) {
        count += 1;
        if items.iter().any(|n| {
            list(n, "locked").is_some_and(|args| !matches!(args.get(1), Some(Node::Atom {atom:Atom::Symbol(s), ..}) if s == "no"))
                || matches!(n,Node::Atom{atom:Atom::Symbol(s),..} if s=="locked")
        }) {
            continue;
        }
        let mut origins = items.iter().filter_map(|n| list(n, "at"));
        let Some(
            [
                _,
                Node::Atom { span: x, .. },
                Node::Atom { span: y, .. },
                ..,
            ],
        ) = origins.next()
        else {
            continue;
        };
        if origins.next().is_some() {
            continue;
        }
        hash.update(&raw.as_bytes()[from..x.start]);
        hash.update(b"\x00");
        from = y.end;
    }
    if count != board.footprints.len() {
        return Err("unmapped footprints".into());
    }
    hash.update(&raw.as_bytes()[from..]);
    Ok(hash.finalize().to_string())
}

fn fingerprint(
    board: &Board,
    project: &Path,
    rules: &Rules,
    knobs: &Knobs,
    options: &Options<'_>,
) -> Result<String> {
    let mut h = blake3::Hasher::new();
    h.update(&MAGIC);
    h.update_reader(fs::File::open(std::env::current_exe()?)?)?;
    let names: BTreeMap<_, _> = board.net_name_by_id.iter().collect();
    h.update(&serde_json::to_vec(&(
        structure(board)?,
        names,
        format!("{rules:?}"),
        knobs,
        options.rounds,
        options.pitch.to_bits(),
        options.explicit_knobs,
    ))?);
    for ext in ["kicad_pro", "kicad_dru"] {
        match fs::read(project.with_extension(ext)) {
            Ok(bytes) => {
                h.update(&[1]);
                h.update(blake3::hash(&bytes).as_bytes());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                h.update(&[0]);
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(h.finalize().to_string())
}

impl Snapshot {
    fn validate(&self, board: &Board, key: &str) -> Result<()> {
        if self.key != key
            || self.positions.len() != board.footprints.len()
            || self
                .positions
                .iter()
                .any(|&(x, y)| !x.is_finite() || !y.is_finite())
        {
            return Err("board, rules, settings or binary changed".into());
        }
        let r = board.outline;
        let valid = |id, x: f64, y: f64| {
            board.net_name_by_id.contains_key(&id)
                && id != 0
                && x >= r.x0
                && x <= r.x1
                && y >= r.y0
                && y <= r.y1
        };
        if self.tracks.iter().any(|s| {
            !valid(s.net_id, s.x0, s.y0)
                || !valid(s.net_id, s.x1, s.y1)
                || !s.width.is_finite()
                || s.width <= 0.
                || !board.copper_layers.iter().any(|l| l.name == s.layer)
        }) || self.vias.iter().any(|v| {
            !valid(v.net_id, v.x, v.y)
                || !v.drill.is_finite()
                || !v.size.is_finite()
                || v.drill <= 0.
                || v.size <= v.drill
        }) || self.summary.total_segments != self.tracks.len()
            || self
                .summary
                .signal_vias
                .checked_add(self.summary.power_vias)
                != Some(self.vias.len())
            || self
                .summary
                .routed_connections
                .checked_add(self.summary.failed_connections)
                .is_none()
        {
            return Err("invalid checkpoint geometry or summary".into());
        }
        Ok(())
    }

    fn install(&self, board: &mut Board) {
        // Same edit policy as emit_routes, including source teardrops. The
        // fingerprint covers the complete ID-to-name map and all source copper.
        board.strip_routes();
        board.append_routes(self.tracks.clone(), self.vias.clone());
    }

    fn restore(
        mut self,
        source: &Board,
        knobs: &Knobs,
        project: &Path,
        key: &str,
    ) -> Result<(Board, Mode, Checked, OceanSummary)> {
        self.validate(source, key)?;
        let mut moved = source
            .footprints
            .iter()
            .zip(&self.positions)
            .enumerate()
            .filter(|(_, (fp, p))| (fp.x, fp.y) != **p);
        let change = moved.next();
        if moved.next().is_some() {
            return Err("multiple footprints moved".into());
        }
        let mut board = source.clone();
        self.install(&mut board);
        if let Some((idx, (_, &(x, y)))) = change {
            board.footprints[idx].x = x;
            board.footprints[idx].y = y;
        }
        let prior = verify_local(&board, project)?.checked;
        if prior.checkpoint_digest() != self.findings {
            return Err("KiCad findings changed".into());
        }
        let Some((idx, (fp, &(x, y)))) = change else {
            return Ok((board, Mode::Exact, prior, self.summary));
        };
        let (dx, dy) = (fp.x - x, fp.y - y);
        if prior.report.unconnected_count != 0
            || self.summary.failed_connections != 0
            || dx.hypot(dy) > 1.
            || !octilinear(dx, dy)
            || !fp.refdes.starts_with(['R', 'C'])
            || !fp.refdes[1..].bytes().all(|c| c.is_ascii_digit())
            || fp.pads.len() != 2
            || fp.pads[0].net_id == fp.pads[1].net_id
            || source
                .doc
                .ast()
                .footprints
                .get(idx)
                .is_none_or(|f| f.locked)
            || knobs.anchors.iter().any(|a| a.refdes == fp.refdes)
            || knobs
                .pin_bindings
                .iter()
                .any(|a| a.part == fp.refdes || a.target_part == fp.refdes)
        {
            return Err("not a supported passive translation".into());
        }
        let old = &board.footprints[idx];
        for pad in &old.pads {
            let Some(side) = pad.smd_side() else {
                return Err("unsupported pad".into());
            };
            if pad.net_id == 0 || pad.polygon_half_size != [0.; 2] {
                return Err("unsupported pad".into());
            }
            let layer = match side {
                Side::Front => "F.Cu",
                Side::Back => "B.Cu",
            };
            self.move_endpoint(pad, layer, old.pad_world_pos(pad), (dx, dy))?;
        }
        board.footprints[idx] = fp.clone();
        self.install(&mut board);
        let checked = verify_local(&board, project)?.checked;
        checked.validate_translation(&prior, &fp.refdes, dx, dy)?;
        self.summary.total_segments = board.segments.len();
        Ok((
            board,
            Mode::Translated(fp.refdes.clone()),
            checked,
            self.summary,
        ))
    }

    fn move_endpoint(
        &mut self,
        pad: &pcbmaxxin_core::Pad,
        layer: &str,
        (x, y): Point,
        (dx, dy): Point,
    ) -> Result<()> {
        let net = pad.net_id;
        let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
        let local = |u: f64, v: f64| (cos * (u - x) - sin * (v - y), sin * (u - x) + cos * (v - y));
        let r = pad.corner_radius;
        let (hx, hy) = (pad.size_x / 2. - r, pad.size_y / 2. - r);
        let gap = |(u, v): Point| (u.abs() - hx).max(0.).hypot((v.abs() - hy).max(0.)) - r;
        #[derive(Clone, Copy)]
        enum TrackEnd {
            Start,
            End,
        }
        let mut found = None;
        for (i, s) in self
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, s)| s.net_id == net && s.layer == layer)
        {
            let start = local(s.x0, s.y0);
            let end = local(s.x1, s.y1);
            if crate::ocean::seg_box_dist(start, end, -hx, -hy, hx, hy) > r {
                continue;
            }
            let attached = match (gap(start) <= 0., gap(end) <= 0.) {
                (true, false) => TrackEnd::Start,
                (false, true) => TrackEnd::End,
                _ => return Err("ambiguous pad attachment".into()),
            };
            if found.replace((i, attached)).is_some() {
                return Err("ambiguous pad attachment".into());
            }
        }
        let (idx, attached) = found.ok_or("no movable endpoint")?;
        let s = &self.tracks[idx];
        let ((u, v), (a, b)) = match attached {
            TrackEnd::Start => ((s.x0, s.y0), (s.x1, s.y1)),
            TrackEnd::End => ((s.x1, s.y1), (s.x0, s.y0)),
        };
        if self
            .vias
            .iter()
            .any(|via| via.net_id == net && gap(local(via.x, via.y)) <= via.size / 2.)
        {
            return Err("via at moved pad".into());
        }
        let (p, q) = (u + dx, v + dy);
        if ((u - a) * dy - (v - b) * dx).abs() <= 1e-8 * (u - a).hypot(v - b) * dx.hypot(dy) {
            if (p - a) * (u - a) + (q - b) * (v - b) <= 0. || (p - a).hypot(q - b) < 1e-4 {
                return Err("move crosses track end".into());
            }
            let segment = &mut self.tracks[idx];
            match attached {
                TrackEnd::Start => (segment.x0, segment.y0) = (p, q),
                TrackEnd::End => (segment.x1, segment.y1) = (p, q),
            }
        } else {
            self.tracks.push(TrackSegment {
                x0: u,
                y0: v,
                x1: p,
                y1: q,
                ..s.clone()
            });
        }
        Ok(())
    }
}

fn octilinear(x: f64, y: f64) -> bool {
    x.abs() < 1e-8 || y.abs() < 1e-8 || (x.abs() - y.abs()).abs() < 1e-8
}

pub struct Options<'a> {
    pub rounds: usize,
    pub pitch: f64,
    pub explicit_knobs: bool,
    pub resume: Option<&'a Path>,
}

pub fn route(
    board: &mut Board,
    rules: &Rules,
    project: &Path,
    knobs: &Knobs,
    options: Options<'_>,
) -> Result<Run> {
    let start = Instant::now();
    let key = fingerprint(board, project, rules, knobs, &options)?;
    let positions = board.footprints.iter().map(|fp| (fp.x, fp.y)).collect();
    let attempt = options
        .resume
        .map(|path| load(path).and_then(|state| state.restore(board, knobs, project, &key)));
    let (mode, checked, mut summary) = match attempt {
        Some(Ok((result, mode, checked, mut summary))) => {
            *board = result;
            summary.all_octilinear = crate::octilinear::all_octilinear(&board.segments, 0.05);
            summary.stage2_ms = 0.;
            (mode, checked, summary)
        }
        miss => {
            let mode = if let Some(Err(e)) = miss {
                eprintln!("[checkpoint] cold fallback: {e}");
                Mode::Fallback(e.to_string())
            } else {
                Mode::Cold
            };
            let summary = route_automatic(board, rules, options.rounds, project, knobs)?;
            let checked = verify_local(board, project)?.checked;
            (mode, checked, summary)
        }
    };
    if fingerprint(board, project, rules, knobs, &options)? != key {
        return Err("project changed during routing".into());
    }
    summary.total_ms = start.elapsed().as_secs_f64() * 1000.;
    let snapshot = Snapshot {
        key,
        positions,
        tracks: board.segments.clone(),
        vias: board.vias.clone(),
        summary,
        findings: checked.checkpoint_digest(),
    };
    Ok(Run {
        mode,
        report: checked.report,
        snapshot,
    })
}
