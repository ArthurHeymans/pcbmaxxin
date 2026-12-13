//! A session is an immutable board snapshot and one accepted preview.
//! No preview is used to export a board or to skip a verification step.
use super::{Board, Plan, Result, local, prepare};
use pcbmaxxin_core::{TrackSegment, Via};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

pub(super) struct Delta {
    pub tracks: Vec<TrackSegment>,
    pub vias: Vec<Via>,
    pub seeded: usize,
}

pub(super) type Prefix = Vec<Arc<Delta>>;

pub struct PreviewSession {
    input: PathBuf,
    source: Board,
    rules: [Option<Vec<u8>>; 2],
    rounds: usize,
    last: Option<(Plan, HashSet<u32>, Prefix)>,
}

fn rules(input: &Path) -> std::io::Result<[Option<Vec<u8>>; 2]> {
    let read = |ext: &str| match fs::read(input.with_extension(ext)) {
        Ok(data) => Ok(Some(data)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    };
    Ok([read("kicad_pro")?, read("kicad_dru")?])
}

impl PreviewSession {
    pub fn new(input: &Path, rounds: usize) -> Result<Self> {
        Ok(Self {
            input: input.to_owned(),
            source: Board::load(input)?,
            rules: rules(input)?,
            rounds,
            last: None,
        })
    }
    pub fn preview(&mut self, spec: &str) -> Result<serde_json::Value> {
        let start = Instant::now();
        let plan: Plan = serde_json::from_str(spec)?;
        if rules(&self.input)? != self.rules {
            return Err("project rules changed; restart the preview session".into());
        }
        let mut prepared = prepare(&self.input, self.source.clone(), &plan, self.rounds)?;
        let mut prefix = Prefix::new();
        // Even a later task can change the initial obstacle set by removing
        // another net. Only reuse a prefix with the identical selection.
        if let Some((old, ids, cache)) = &self.last
            && old.guide == plan.guide
            && old.remaining == plan.remaining
            && ids == &prepared.selected
        {
            let common = old
                .tasks
                .iter()
                .zip(&plan.tasks)
                .take_while(|(a, b)| a == b)
                .count();
            prefix.extend_from_slice(&cache[..common]);
        }
        let report = local(&mut prepared, &plan, self.rounds, Some(&mut prefix), start)?;
        let selected = prepared.selected;
        self.last = Some((plan, selected, prefix));
        Ok(report)
    }
}
