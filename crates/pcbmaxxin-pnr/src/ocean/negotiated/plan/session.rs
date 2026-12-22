//! Keep two successful candidates for one-step undo. Only a fresh refill of
//! the exact current candidate can authorize exporting its unnormalized CST.
mod history;
use history::{History, HistoryError};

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
    export: tempfile::NamedTempFile,
    origin: Origin,
}

// A repair inherits constraints, never the pre-edit group's seed copper.
enum Origin {
    Planned {
        plan: Arc<Plan>,
        selected: HashSet<u32>,
        groups: Prefix,
    },
    Repaired {
        plan: Option<Arc<Plan>>,
        patch: Box<super::repair::Patch>,
    },
    Refined(Option<Arc<Plan>>),
}

impl Origin {
    fn plan(&self) -> Option<&Arc<Plan>> {
        match self {
            Self::Planned { plan, .. } => Some(plan),
            Self::Repaired { plan, .. } | Self::Refined(plan) => plan.as_ref(),
        }
    }
}

pub struct PreviewSession {
    input: PathBuf,
    source: Board,
    rules: [Option<Vec<u8>>; 2],
    rounds: usize,
    history: History<Accepted>,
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
            history: History::new(),
        })
    }
    pub fn preview(&mut self, spec: &str) -> Result<serde_json::Value> {
        let start = Instant::now();
        if matches!(
            self.history.last().map(|old| &old.origin),
            Some(Origin::Repaired { .. } | Origin::Refined(_))
        ) {
            return Err("apply starts over from the original board; roll back the repair or start a new session first".into());
        }
        let plan = Plan::parse(spec.as_bytes())?;
        if rules(&self.input)? != self.rules {
            return Err("project rules changed; restart the preview session".into());
        }
        let mut prepared = prepare(&self.input, self.source.clone(), &plan, self.rounds)?;
        let mut prefix = Prefix::new();
        // In keep mode, even a later task can change the initial obstacle
        // set. Full plans strip everything before routing the first task.
        if let Some(old) = self.history.last()
            && let Origin::Planned {
                plan: prior,
                selected,
                groups,
            } = &old.origin
            && prior.guide == plan.guide
            && prior.remaining == plan.remaining
            && (plan.remaining == super::Remaining::Route || *selected == prepared.selected)
        {
            let common = prior
                .tasks
                .iter()
                .zip(&plan.tasks)
                .take_while(|(a, b)| a == b)
                .count();
            prefix.extend_from_slice(&groups[..common]);
        }
        let mut report = local(&mut prepared, &plan, self.rounds, Some(&mut prefix), start)?;
        // Retained arcs have synthetic chord obstacles in the working grid.
        // Inspect and verify the actual export, never those obstacle records.
        let export = tempfile::Builder::new().suffix(".kicad_pcb").tempfile()?;
        prepared.board.save(export.path())?;
        report["preview_seconds"] = start.elapsed().as_secs_f64().into();
        let revision = self
            .history
            .accept(Accepted {
                export,
                origin: Origin::Planned {
                    selected: prepared.selected,
                    groups: prefix,
                    plan: Arc::new(plan),
                },
            })
            .map_err(|_| "preview revision exhausted")?;
        report["revision"] = revision.into();
        Ok(report)
    }

    fn check_source(&self) -> Result<()> {
        if rules(&self.input)? != self.rules
            || fs::read(&self.input)? != self.source.doc.cst().to_lossless_string().as_bytes()
        {
            return Err("board or rules changed; restart the preview session".into());
        }
        Ok(())
    }

    pub fn explore(&self, request: super::Explore) -> Result<serde_json::Value> {
        let start = Instant::now();
        self.check_source()?;
        let plan = self.history.last().and_then(|old| old.origin.plan());
        request.run(
            &self.current()?,
            &self.input,
            self.rounds,
            start,
            self.history.revision(),
            plan.map(Arc::as_ref),
        )
    }

    pub fn repair(&mut self, request: super::Repair) -> Result<serde_json::Value> {
        let start = Instant::now();
        if request.revision.is_some_and(|r| r != self.history.revision()) {
            return Err("stale preview revision".into());
        }
        let deadline = request.deadline(start)?;
        self.check_source()?;
        let current = self.current()?;
        let super::repair::Candidate {
            board: actual,
            export,
            patch,
            mut report,
            ..
        } = request.run(&current, &self.input, self.rounds, deadline)?;
        let plan = self
            .history
            .last()
            .and_then(|old| old.origin.plan())
            .cloned();
        super::repair::check_plan(plan.as_deref(), &actual)?;
        let assessment = super::score::assess(&current, &actual);
        report["diff"] = assessment.diff;
        report["geometry_id"] = assessment.geometry.to_string().into();
        if Instant::now() >= deadline {
            return Err("repair budget exhausted".into());
        }
        self.history
            .accept(Accepted {
                export,
                origin: Origin::Repaired {
                    plan,
                    patch: Box::new(patch),
                },
            })
            .map_err(|_| "preview revision exhausted")?;
        report["preview_seconds"] = start.elapsed().as_secs_f64().into();
        Ok(report)
    }

    fn current(&self) -> Result<Board> {
        match self.history.last() {
            Some(candidate) => Ok(Board::load(candidate.export.path())?),
            None => Ok(self.source.clone()),
        }
    }

    pub fn revision(&self) -> u64 {
        self.history.revision()
    }

    pub fn rollback(&mut self) -> Result<()> {
        self.history.rollback().map(|_| ()).map_err(|e| match e {
            HistoryError::Empty => "no preview to roll back".into(),
            HistoryError::RevisionExhausted => "preview revision exhausted".into(),
        })
    }

    pub fn score(&self) -> Result<serde_json::Value> {
        Ok(super::score(&self.current()?))
    }

    pub fn diff(&self) -> Result<serde_json::Value> {
        Ok(super::diff(&self.source, &self.current()?))
    }

    pub fn explain(&self, net: &str, layers: &[String]) -> Result<serde_json::Value> {
        if rules(&self.input)? != self.rules {
            return Err("project rules changed; restart the preview session".into());
        }
        super::explain::probe(&self.input, self.current()?, net, layers)
    }

    fn baseline(&self, scratch: &Path) -> Result<crate::drc::Checked> {
        self.check_source()?;
        for (ext, bytes) in ["kicad_pro", "kicad_dru"].into_iter().zip(&self.rules) {
            if let Some(data) = bytes {
                fs::write(scratch.with_extension(ext), data)?;
            }
        }
        fs::write(scratch, self.source.doc.cst().to_lossless_string())?;
        Ok(crate::drc::check(scratch)?)
    }

    pub fn refine_zones(&mut self, revision: u64, budget_ms: u64) -> Result<serde_json::Value> {
        let start = Instant::now();
        if revision != self.history.revision() {
            return Err("stale preview revision".into());
        }
        if !(1..=60000).contains(&budget_ms) {
            return Err("budget_ms must be 1..60000".into());
        }
        let deadline = start + std::time::Duration::from_millis(budget_ms);
        let Some(Accepted {
            export,
            origin: Origin::Repaired { plan, patch },
        }) = self.history.last()
        else {
            return Err("refine_zones requires a regional repair".into());
        };
        let time = || -> Result<()> {
            if Instant::now() >= deadline {
                return Err("zone refinement budget exhausted".into());
            }
            Ok(())
        };
        let current = Board::load(export.path())?;
        let dir = tempfile::tempdir()?;
        let scratch = dir.path().join("candidate.kicad_pcb");
        time()?;
        let before = self.baseline(&scratch)?;
        time()?;
        fs::copy(export.path(), &scratch)?;
        let trial = crate::drc::refill_copy(&scratch)?;
        time()?;
        // Isolated copper can be an error in the project's rule severities.
        // Let the edit address it. Validate every blocker on the final refill.
        if trial.report.unconnected_count != 0 {
            return Err("close all open connections before refining zones".into());
        }
        let filled = Board::load(&scratch)?;
        let (export, attempts) = patch.refine(&current, &filled, &before, &trial, deadline)?;
        time()?;
        let actual = Board::load(export.path())?;
        super::repair::check_plan(plan.as_deref(), &actual)?;
        let assessment = super::score::assess(&current, &actual);
        fs::copy(export.path(), &scratch)?;
        time()?;
        let checked = crate::drc::refill_copy(&scratch)?;
        time()?;
        checked.validate_plan(&before, (&self.source).into())?;
        reject_new_findings(&checked, &before)?;
        let refilled = Board::load(&scratch)?;
        for task in plan.iter().flat_map(|plan| &plan.tasks) {
            task.measure(&refilled)?;
        }
        actual.with_checked_fills(&refilled)?;
        self.check_source()?;
        time()?;
        let origin = Origin::Refined(plan.clone());
        self.history
            .accept(Accepted { export, origin })
            .map_err(|_| "preview revision exhausted")?;
        Ok(
            serde_json::json!({"verified":false,"refined_islands":attempts.len(),"attempts":attempts,"drc":checked.report,
            "diff":assessment.diff,"geometry_id":assessment.geometry.to_string(),
            "preview_seconds":start.elapsed().as_secs_f64()}),
        )
    }

    pub fn verify(&self, revision: u64) -> Result<Verified<'_>> {
        let start = Instant::now();
        if self.history.last().is_none() {
            return Err("apply a plan or repair first".into());
        }
        let candidate = self
            .history
            .check_revision(revision)
            .ok_or("stale preview revision")?;
        let dir = tempfile::tempdir()?;
        let scratch = dir.path().join("candidate.kicad_pcb");
        let before = self.baseline(&scratch)?;
        let copper = fs::read(candidate.export.path())?;
        fs::write(&scratch, &copper)?;
        let checked = crate::drc::refill_copy(&scratch)?;
        checked.validate_plan(&before, (&self.source).into())?;
        let refilled = Board::load(&scratch)?;
        let copper = match &candidate.origin {
            Origin::Planned { .. } => copper,
            Origin::Repaired { .. } | Origin::Refined(_) => {
                reject_new_findings(&checked, &before)?;
                Board::load(candidate.export.path())?.with_checked_fills(&refilled)?
            }
        };
        let tasks = candidate
            .origin
            .plan()
            .into_iter()
            .flat_map(|plan| &plan.tasks)
            .map(|t| t.measure(&refilled))
            .collect::<Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(Verified {
            copper,
            rules: &self.rules,
            report: serde_json::json!({"verified":true,"revision":revision,"tasks":tasks,"drc":checked.report,"verified_seconds":start.elapsed().as_secs_f64()}),
        })
    }
}

fn reject_new_findings(checked: &crate::drc::Checked, before: &crate::drc::Checked) -> Result<()> {
    let findings: Vec<_> = checked
        .new_findings(before)
        .take(8)
        .map(|(kind, items)| format!("{kind}: {}", items.join(", ")))
        .collect();
    if findings.is_empty() {
        return Ok(());
    }
    Err(format!(
        "regional repair introduced new KiCad findings: {}",
        findings.join("; ")
    )
    .into())
}

pub struct Verified<'a> {
    copper: Vec<u8>,
    rules: &'a [Option<Vec<u8>>; 2],
    pub report: serde_json::Value,
}

impl Verified<'_> {
    pub fn publish(self, dest: &Path) -> Result<serde_json::Value> {
        use std::io::Write;
        if dest.extension().is_none_or(|s| s != "kicad_pcb") || dest.try_exists()? {
            return Err("commit requires a new .kicad_pcb output".into());
        }
        // Own the destination stem until both sidecars and the board have
        // been installed. Otherwise a losing publisher could remove rules
        // that a concurrent winner just reused. Creation is exclusive.
        let lock = dest.with_extension("pmx-commit.lock");
        let _owner = tempfile::Builder::new()
            .prefix(lock.file_name().ok_or("invalid commit destination")?)
            .rand_bytes(0)
            .tempfile_in(dest.parent().unwrap_or(Path::new(".")))?;
        if dest.try_exists()? {
            return Err("commit destination already exists".into());
        }
        let mut files = Vec::new();
        for (ext, bytes) in ["kicad_pro", "kicad_dru"].into_iter().zip(self.rules) {
            let path = dest.with_extension(ext);
            if path.try_exists()? {
                if bytes.as_deref() != Some(fs::read(&path)?.as_slice()) {
                    return Err(format!("conflicting project rules: {}", path.display()).into());
                }
            } else if let Some(data) = bytes {
                files.push((path, data.as_slice()));
            }
        }
        files.push((dest.to_owned(), self.copper.as_slice()));
        let mut created = Vec::new();
        for (path, data) in files {
            let result = (|| -> Result<()> {
                let mut file =
                    tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
                file.write_all(data)?;
                file.persist_noclobber(&path)?;
                Ok(())
            })();
            if let Err(e) = result {
                for published in created {
                    let _ = fs::remove_file(published);
                }
                return Err(e);
            }
            created.push(path);
        }
        Ok(self.report)
    }
}
