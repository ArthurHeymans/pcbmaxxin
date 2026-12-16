//! Keep two successful candidates for one-step undo. Only a fresh refill of
//! the exact current candidate can authorize exporting its unnormalized CST.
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
    Repaired(Option<Arc<Plan>>),
}

impl Origin {
    fn plan(&self) -> Option<&Arc<Plan>> {
        match self {
            Self::Planned { plan, .. } => Some(plan),
            Self::Repaired(plan) => plan.as_ref(),
        }
    }
}

pub struct PreviewSession {
    input: PathBuf,
    source: Board,
    rules: [Option<Vec<u8>>; 2],
    rounds: usize,
    last: Option<Accepted>,
    previous: Option<Accepted>,
    revision: u64,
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
            previous: None,
            revision: 0,
        })
    }
    pub fn preview(&mut self, spec: &str) -> Result<serde_json::Value> {
        let start = Instant::now();
        if matches!(
            self.last.as_ref().map(|old| &old.origin),
            Some(Origin::Repaired(_))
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
        if let Some(old) = &self.last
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
        self.previous = self.last.replace(Accepted {
            export,
            origin: Origin::Planned {
                selected: prepared.selected,
                groups: prefix,
                plan: Arc::new(plan),
            },
        });
        self.revision += 1;
        report["revision"] = self.revision.into();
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
        let plan = self.last.as_ref().and_then(|old| old.origin.plan());
        request.run(
            &self.current()?,
            &self.input,
            self.rounds,
            start,
            self.revision,
            plan.map(Arc::as_ref),
        )
    }

    pub fn repair(&mut self, request: super::Repair) -> Result<serde_json::Value> {
        let start = Instant::now();
        if request.revision.is_some_and(|r| r != self.revision) {
            return Err("stale preview revision".into());
        }
        let deadline = request.deadline(start)?;
        self.check_source()?;
        let current = self.current()?;
        let super::repair::Candidate {
            board: actual,
            export,
            mut report,
            ..
        } = request.run(&current, &self.input, self.rounds, deadline)?;
        let plan = self
            .last
            .as_ref()
            .and_then(|old| old.origin.plan())
            .cloned();
        super::repair::check_plan(plan.as_deref(), &actual)?;
        let assessment = super::score::assess(&current, &actual);
        report["diff"] = assessment.diff;
        report["geometry_id"] = assessment.geometry.to_string().into();
        if Instant::now() >= deadline {
            return Err("repair budget exhausted".into());
        }
        self.previous = self.last.replace(Accepted {
            export,
            origin: Origin::Repaired(plan),
        });
        self.revision += 1;
        report["preview_seconds"] = start.elapsed().as_secs_f64().into();
        Ok(report)
    }

    fn current(&self) -> Result<Board> {
        match &self.last {
            Some(candidate) => Ok(Board::load(candidate.export.path())?),
            None => Ok(self.source.clone()),
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn rollback(&mut self) -> Result<()> {
        if self.last.is_none() {
            return Err("no preview to roll back".into());
        }
        self.last = self.previous.take();
        self.revision += 1;
        Ok(())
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

    pub fn verify(&self, revision: u64) -> Result<Verified<'_>> {
        let start = Instant::now();
        let candidate = self.last.as_ref().ok_or("apply a plan or repair first")?;
        if revision != self.revision {
            return Err("stale preview revision".into());
        }
        let source = self.source.doc.cst().to_lossless_string();
        let unchanged = || -> Result<()> {
            if rules(&self.input)? != self.rules || fs::read(&self.input)? != source.as_bytes() {
                return Err("board or rules changed; restart the preview session".into());
            }
            Ok(())
        };
        unchanged()?;
        let dir = tempfile::tempdir()?;
        let scratch = dir.path().join("candidate.kicad_pcb");
        for (ext, bytes) in ["kicad_pro", "kicad_dru"].into_iter().zip(&self.rules) {
            if let Some(data) = bytes {
                fs::write(scratch.with_extension(ext), data)?;
            }
        }
        fs::write(&scratch, source.as_bytes())?;
        let before = crate::drc::check(&scratch, false)?;
        let copper = fs::read(candidate.export.path())?;
        fs::write(&scratch, &copper)?;
        let checked = crate::drc::refill_copy(&scratch)?;
        checked.validate_against(&before)?;
        if matches!(candidate.origin, Origin::Repaired(_)) {
            let findings: Vec<_> = checked
                .new_findings(&before)
                .take(8)
                .map(|(kind, items)| format!("{kind}: {}", items.join(", ")))
                .collect();
            if !findings.is_empty() {
                return Err(format!(
                    "regional repair introduced new KiCad findings: {}",
                    findings.join("; ")
                )
                .into());
            }
        }
        let refilled = Board::load(&scratch)?;
        let copper = if matches!(candidate.origin, Origin::Repaired(_)) {
            Board::load(candidate.export.path())?.with_checked_fills(&refilled)?
        } else {
            copper
        };
        let tasks = candidate
            .origin
            .plan()
            .into_iter()
            .flat_map(|plan| &plan.tasks)
            .map(|t| t.measure(&refilled))
            .collect::<Result<Vec<_>>>()?;
        unchanged()?;
        Ok(Verified {
            copper,
            rules: &self.rules,
            report: serde_json::json!({"verified":true,"revision":revision,"tasks":tasks,"drc":checked.report,"verified_seconds":start.elapsed().as_secs_f64()}),
        })
    }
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
