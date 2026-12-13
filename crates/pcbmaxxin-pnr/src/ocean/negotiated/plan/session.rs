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

struct Accepted {
    plan: Plan,
    selected: HashSet<u32>,
    groups: Prefix,
}

pub struct PreviewSession {
    input: PathBuf,
    source: Board,
    rules: [Option<Vec<u8>>; 2],
    rounds: usize,
    last: Option<Accepted>,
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
        if !(1..=1000).contains(&rounds) {
            return Err("need 1..1000 rounds".into());
        }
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
        // In keep mode, even a later task can change the initial obstacle
        // set. Full plans strip everything before routing the first task.
        if let Some(old) = &self.last
            && old.plan.guide == plan.guide
            && old.plan.remaining == plan.remaining
            && (plan.remaining == super::Remaining::Route || old.selected == prepared.selected)
        {
            let common = old
                .plan
                .tasks
                .iter()
                .zip(&plan.tasks)
                .take_while(|(a, b)| a == b)
                .count();
            prefix.extend_from_slice(&old.groups[..common]);
        }
        let report = local(&mut prepared, &plan, self.rounds, Some(&mut prefix), start)?;
        let selected = prepared.selected;
        self.last = Some(Accepted {
            plan,
            selected,
            groups: prefix,
        });
        Ok(report)
    }
}
