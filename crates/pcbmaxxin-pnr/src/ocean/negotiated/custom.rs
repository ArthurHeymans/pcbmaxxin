//! Extra clearance legalization for a small, explicit subset of KiCad DRU.
//! Never replace the ordinary grid rules. KiCad still checks the full file.
use super::{
    Board, Circuit, Edges, Grid, Mode, Net, ProbeCosts, Resource, Rules, Side, Solver,
    TrackSegment, Via, differential_pairs,
};
use crate::ocean::copper::{Copper, SpacingIndex};
use kiutils_sexpr::{Atom, Node};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

type Nets = BTreeSet<u32>;
const MAX_DETOUR_CHECKS: usize = 512;

// Keep the accepted geometry between exchanges. Only the routes named
// by the solver's undo log can change in one speculative transaction.
#[derive(Default)]
pub(super) struct Checks {
    scans: usize,
    index: Option<SpacingIndex>,
    elapsed: std::time::Duration,
    mask: Option<ProbeCosts>,
}

impl Checks {
    pub(super) fn available(&self) -> bool {
        self.scans < MAX_DETOUR_CHECKS
    }

    pub(super) fn report(&self) {
        if self.scans > 0 {
            eprintln!(
                "[clearance] {} detour checks and repairs in {:.3}s",
                self.scans,
                self.elapsed.as_secs_f64()
            );
        }
    }
}

pub(super) struct Retry {
    pub(super) rules: Rules,
    pub(super) reverse: bool,
}

#[derive(Default)]
pub(super) struct Spacing {
    rules: Vec<(Selector, f64)>,
    pairs: BTreeMap<u32, u32>,
}

impl Spacing {
    pub(super) fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}

enum Selector {
    Between(Nets, Nets),
    UncoupledTracks(Nets, Layers),
}
enum Layers {
    All,
    Inner,
    Outer,
}
impl Layers {
    fn includes(&self, layer: &str) -> bool {
        let outer = matches!(layer, "F.Cu" | "B.Cu");
        match self {
            Self::All => true,
            Self::Inner => !outer,
            Self::Outer => outer,
        }
    }
}

fn atom(n: &Node) -> Option<&str> {
    match n {
        Node::Atom {
            atom: Atom::Symbol(s) | Atom::Quoted(s),
            ..
        } => Some(s),
        _ => None,
    }
}
fn list<'a>(node: &'a Node, head: &str) -> Option<&'a [Node]> {
    let Node::List { items, .. } = node else {
        return None;
    };
    (atom(items.first()?)? == head).then_some(&items[1..])
}
fn field<'a>(nodes: &'a [Node], head: &str) -> Option<&'a str> {
    nodes.iter().find_map(|n| atom(list(n, head)?.first()?))
}

// Netclass assignments in older projects are literal. For patterns only
// handle simple names and leading/trailing '*' wildcards, not regexes.
fn matches_name(pattern: &str, name: &str) -> bool {
    let body = pattern.trim_matches('*');
    match (pattern.starts_with('*'), pattern.ends_with('*')) {
        (true, true) => name.contains(body),
        (true, false) => name.ends_with(body),
        (false, true) => name.starts_with(body),
        (false, false) => name == body,
    }
}

fn classes(board: &Board, settings: &serde_json::Value) -> BTreeMap<String, Nets> {
    let mut groups = BTreeMap::<String, Nets>::new();
    for n in board.nets.iter().filter(|n| n.id != 0) {
        let assigned = &settings["netclass_assignments"][&n.name];
        let mut names: BTreeSet<_> = assigned
            .as_str()
            .into_iter()
            .chain(
                assigned
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|s| s.as_str()),
            )
            .collect();
        for entry in settings["netclass_patterns"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if let (Some(p), Some(c)) = (entry["pattern"].as_str(), entry["netclass"].as_str())
                && matches_name(p, &n.name)
            {
                names.insert(c);
            }
        }
        if names.is_empty() {
            names.insert("Default");
        }
        for name in names {
            groups.entry(name.to_string()).or_default().insert(n.id);
        }
    }
    groups
}

fn named<'a>(condition: &'a str, prefix: &str) -> Option<&'a str> {
    let value = condition
        .trim()
        .strip_prefix(prefix)?
        .trim_start()
        .strip_prefix("==")?
        .trim();
    let name = value.strip_prefix('\'')?.strip_suffix('\'')?;
    (!name.contains('\'')).then_some(name)
}
fn selector(fields: &[Node], groups: &BTreeMap<String, Nets>) -> Option<Selector> {
    let parts: Vec<_> = field(fields, "condition")?
        .split("&&")
        .map(str::trim)
        .collect();
    let class = |s: &str, prefix: &str| groups.get(named(s, prefix)?).cloned();
    match parts.as_slice() {
        [a, b] if field(fields, "layer").is_none() => Some(Selector::Between(
            class(a, "A.NetClass")?,
            class(b, "B.NetClass")?,
        )),
        [a, "!AB.isCoupledDiffPair()", t, u]
            if named(t, "A.Type") == Some("Track") && named(u, "B.Type") == Some("Track") =>
        {
            let layer = match field(fields, "layer") {
                None => Layers::All,
                Some("inner") => Layers::Inner,
                Some("outer") => Layers::Outer,
                _ => return None,
            };
            Some(Selector::UncoupledTracks(class(a, "A.NetClass")?, layer))
        }
        _ => None,
    }
}

// DRU comments can contain unmatched parentheses. Preserve '#' and escaped
// quotes inside expressions and rule names before parsing S-expressions.
fn uncomment(raw: &str) -> String {
    let mut quoted = false;
    let mut text = String::with_capacity(raw.len());
    for line in raw.lines() {
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            match c {
                '#' if !quoted => break,
                '"' => quoted = !quoted,
                '\\' if quoted => {
                    text.push(c);
                    text.extend(chars.next());
                    continue;
                }
                _ => {}
            }
            text.push(c);
        }
        text.push('\n');
    }
    text
}

impl Spacing {
    pub(super) fn load(board: &Board, project: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let path = project.with_extension("kicad_dru");
        if !path.try_exists()? {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)?;
        let text = uncomment(&raw);
        let document = kiutils_sexpr::parse_rootless(&text)?;
        let settings: serde_json::Value = match std::fs::read(project.with_extension("kicad_pro")) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.into()),
        };
        // An unknown selector could apply to any net. Do not silently put
        // that net in Default and route it under the wrong custom rule.
        let net_settings = &settings["net_settings"];
        if net_settings["classes"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|c| !c["nets"].is_null() && !c["nets"].as_array().is_some_and(Vec::is_empty))
            || net_settings["netclass_patterns"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|entry| {
                    entry["pattern"]
                        .as_str()
                        .is_none_or(|p| p.trim_matches('*').contains(['*', '?', '[', ']']))
                        || entry["netclass"].as_str().is_none()
                })
        {
            eprintln!("[clearance] unsupported netclass pattern; skipping custom pass");
            return Ok(Self::default());
        }
        let groups = classes(board, net_settings);
        let mut out = Self::default();
        for rule in document.nodes.iter().filter_map(|n| list(n, "rule")) {
            for constraint in rule.iter().filter_map(|n| list(n, "constraint")) {
                if constraint.first().and_then(atom) != Some("clearance") {
                    continue;
                }
                let gap = field(constraint, "min")
                    .and_then(|s| s.strip_suffix("mm"))
                    .and_then(|s| s.parse::<f64>().ok());
                let name = rule.first().and_then(atom).unwrap_or("unnamed");
                if let (Some(gap), Some(scope)) = (gap, selector(rule, &groups))
                    && (0.0..=10.).contains(&gap)
                    && field(rule, "severity").is_none()
                {
                    eprintln!("[clearance] {name}: {gap} mm");
                    out.rules.push((scope, gap));
                } else {
                    eprintln!("[clearance] not modeled: {name}");
                }
            }
        }
        for (a, b) in differential_pairs(board) {
            out.pairs.insert(a, b);
            out.pairs.insert(b, a);
        }
        // KiCad also pairs a trailing +/- after arbitrary names, including
        // numeric lane indices not recognized by the metrics heuristic.
        let names: BTreeMap<_, _> = board.nets.iter().map(|n| (n.name.as_str(), n.id)).collect();
        for n in &board.nets {
            if let Some(prefix) = n.name.strip_suffix('+').filter(|s| !s.is_empty())
                && let Some(&mate) = names.get(format!("{prefix}-").as_str())
            {
                out.pairs.insert(n.id, mate);
                out.pairs.insert(mate, n.id);
            }
        }
        Ok(out)
    }

    fn gap(&self, a: u32, b: u32, tracks: Option<&str>) -> f64 {
        if a == b || a == 0 || b == 0 {
            return 0.;
        }
        self.rules
            .iter()
            .filter_map(|(rule, gap)| {
                let applies = match rule {
                    Selector::Between(left, right) => {
                        left.contains(&a) && right.contains(&b)
                            || right.contains(&a) && left.contains(&b)
                    }
                    Selector::UncoupledTracks(group, layers) => {
                        tracks.is_some_and(|l| layers.includes(l))
                            && (group.contains(&a) || group.contains(&b))
                            && self.pairs.get(&a) != Some(&b)
                    }
                };
                applies.then_some(*gap)
            })
            .fold(0., f64::max)
    }

    fn update(
        &self,
        index: &mut SpacingIndex,
        circuit: &Circuit<'_>,
        idx: usize,
        net: u32,
        route: Copper,
    ) -> Copper {
        index.replace(circuit, idx, net, route, |a, b, l| self.gap(a, b, l))
    }

    // Only affected nets pay for a mask. Neither this pass nor a failed
    // replacement can discard a branch of the legal input topology.
    pub(super) fn legalize(&self, solver: &mut Solver<'_>, nets: &mut [Net]) -> Checks {
        let mut checks = Checks::default();
        if self.rules.is_empty() {
            return checks;
        }
        let layers = solver.grid.layers.clone();
        let circuit = Circuit::new(solver.board, &layers, &[]);
        let maximum = self.rules.iter().map(|(_, d)| *d).fold(0., f64::max);
        let mut index = SpacingIndex::new(&circuit, nets.len(), maximum);
        for (i, n) in nets.iter().enumerate() {
            self.update(
                &mut index,
                &circuit,
                i,
                n.id,
                emit(n, &solver.grid),
            );
        }
        checks.index = Some(index);
        let (initial, changed, remaining) =
            self.sweep(solver, nets, 0..nets.len(), &circuit, None, &mut checks);
        if initial > 0 {
            eprintln!(
                "[clearance] {initial} affected nets, {changed} replaced, {} still in conflict",
                remaining.len()
            );
        }
        checks
    }

    // Rescue may change several nets at once. Only those in the undo log
    // can move during its spacing retry, so rollback remains exact.
    fn sweep(
        &self,
        solver: &mut Solver<'_>,
        nets: &mut [Net],
        indices: impl Iterator<Item = usize>,
        circuit: &Circuit<'_>,
        retry: Option<Retry>,
        checks: &mut Checks,
    ) -> (usize, usize, Nets) {
        let index = checks.index.as_mut().expect("indexed custom rules");
        let (rules, reverse) = retry
            .as_ref()
            .map_or((solver.rules, false), |r| (&r.rules, r.reverse));
        let mut remaining = index.conflicts();
        let initial = remaining.len();
        let mut changed = 0;
        for idx in indices {
            let net = &mut nets[idx];
            // An independent replacement must not undo explicit pair fitting.
            if !remaining.contains(&net.id)
                || (solver.rules.pair_gap.is_some() && self.pairs.contains_key(&net.id))
            {
                continue;
            }
            let grid = solver.grid.for_net(net.id);
            let mask = checks.mask.get_or_insert_with(|| ProbeCosts::new(grid));
            self.mask(grid, rules, solver.board, index.routes(), net.id, mask);
            let (replace, kept) = net
                .route
                .partition(grid, |p| p.resources(grid).any(|r| mask.contains(r)));
            if replace.is_empty() {
                continue;
            }
            net.route.occupy(&mut solver.grid, false);
            for reverse in [reverse, !reverse] {
                if retry.is_some() && checks.scans >= MAX_DETOUR_CHECKS {
                    break;
                }
                let Some(trial) = solver.replace_branches(
                    net,
                    &replace,
                    &kept,
                    Mode::Restricted(mask),
                    reverse,
                    rules,
                ) else {
                    continue;
                };
                let prior = std::mem::replace(&mut net.route, trial);
                let old = self.update(
                    index,
                    circuit,
                    idx,
                    net.id,
                    emit(net, &solver.grid),
                );
                if retry.is_some() {
                    checks.scans += 1;
                }
                let next = index.conflicts();
                if !next.contains(&net.id) && next.is_subset(&remaining) {
                    remaining = next;
                    changed += 1;
                    break;
                }
                net.route = prior;
                self.update(index, circuit, idx, net.id, old);
            }
            net.route.occupy(&mut solver.grid, true);
        }
        (initial, changed, remaining)
    }

    // A set of net IDs cannot distinguish two violations on the same
    // pair. Check all edited participants, not just the target net, and
    // reject the entire exchange if any still violate a class rule.
    pub(super) fn check_exchange(
        &self,
        solver: &mut Solver<'_>,
        nets: &mut [Net],
        mut edited: impl Iterator<Item = usize> + Clone,
        retry: Option<Retry>,
        checks: &mut Checks,
    ) -> bool {
        if retry.is_some() && !checks.available() {
            return false;
        }
        let Some(index) = checks.index.as_mut() else {
            return true;
        };
        let start = retry.as_ref().map(|_| std::time::Instant::now());
        let layers = solver.grid.layers.clone();
        let circuit = Circuit::new(solver.board, &layers, &[]);
        let prior: Vec<_> = edited
            .clone()
            .map(|i| {
                let n = &nets[i];
                (
                    i,
                    self.update(
                        index,
                        &circuit,
                        i,
                        n.id,
                        emit(n, &solver.grid),
                    ),
                )
            })
            .collect();
        let conflicts = if retry.is_some() {
            checks.scans += 1;
            self.sweep(solver, nets, edited.clone(), &circuit, retry, checks)
                .2
        } else {
            index.conflicts()
        };
        let accepted = edited.all(|i| !conflicts.contains(&nets[i].id));
        if !accepted {
            let index = checks.index.as_mut().unwrap();
            for (i, route) in prior {
                self.update(index, &circuit, i, nets[i].id, route);
            }
        }
        if let Some(start) = start {
            checks.elapsed += start.elapsed();
        }
        accepted
    }

    // Rebuild clearance masks from current routes for the final exact
    // keepout repair after the custom legalization index is done.
    pub(super) fn emit_routes(
        &self,
        grid: &Grid,
        nets: &[Net],
    ) -> Vec<Copper> {
        nets.iter().map(|n| emit(n, grid)).collect()
    }

    pub(super) fn emit_one(&self, grid: &Grid, net: &Net) -> Copper {
        emit(net, grid)
    }

    pub(super) fn mask_for_routes(
        &self,
        grid: &Grid,
        rules: &Rules,
        board: &Board,
        routes: &[Copper],
        net: u32,
        mask: &mut ProbeCosts,
    ) {
        if self.rules.is_empty() {
            mask.clear();
            return;
        }
        self.mask(grid, rules, board, routes, net, mask);
    }

    fn mask(
        &self,
        grid: &Grid,
        rules: &Rules,
        board: &Board,
        routes: &[(Vec<TrackSegment>, Vec<Via>)],
        net: u32,
        mask: &mut ProbeCosts,
    ) {
        mask.clear();
        for (tracks, vias) in routes {
            for s in tracks {
                let gap = self.gap(net, s.net_id, Some(&s.layer));
                let copper = self.gap(net, s.net_id, None);
                if gap > grid.profile.gap {
                    grid.visit_at_gap(rules, std::slice::from_ref(s), &[], gap, |r, _| {
                        if !matches!(r, Resource::Drill(_)) || copper == gap {
                            mask.mark(r);
                        }
                    });
                }
                if copper > grid.profile.gap && copper < gap {
                    grid.visit_at_gap(rules, std::slice::from_ref(s), &[], copper, |r, _| {
                        mask.mark(r)
                    });
                }
            }
            for v in vias {
                let gap = self.gap(net, v.net_id, None);
                if gap > grid.profile.gap {
                    grid.visit_at_gap(rules, &[], std::slice::from_ref(v), gap, |r, _| {
                        mask.mark(r)
                    });
                }
            }
        }
        for fp in &board.footprints {
            for pad in &fp.pads {
                let gap = self.gap(net, pad.net_id, None);
                if gap <= grid.profile.gap {
                    continue;
                }
                let center = fp.pad_world_pos(pad);
                let (sin, cos) = pad.rot_deg.to_radians().sin_cos();
                let hx = (pad.size_x * 0.5).max(pad.polygon_half_size[0]);
                let hy = (pad.size_y * 0.5).max(pad.polygon_half_size[1]);
                let own = grid.profile;
                let margin = hx.hypot(hy) + gap + own.diameter.max(own.width) / 2. + grid.pitch;
                let layer = match pad.copper_side.unwrap_or(fp.side) {
                    Side::Front => 0,
                    Side::Back => grid.layers.len() - 1,
                };
                grid.visit(center, (margin, margin), |id, (x, y)| {
                    let (x, y) = (x - center.0, y - center.1);
                    let dx = ((x * cos - y * sin).abs() - hx + pad.corner_radius).max(0.);
                    let dy = ((x * sin + y * cos).abs() - hy + pad.corner_radius).max(0.);
                    let d = dx.hypot(dy) - pad.corner_radius;
                    if d < gap + own.diameter / 2. - 1e-7 {
                        mask.mark(Resource::Drill(grid.holes + id));
                    }
                    if d < (gap + own.width / 2.)
                        .hypot(grid.pitch * std::f64::consts::FRAC_1_SQRT_2)
                        - 1e-7
                    {
                        for l in 0..grid.layers.len() {
                            if pad.thru_hole || l == layer {
                                mask.mark(Resource::Wire(l * grid.area + id));
                            }
                        }
                    }
                });
            }
        }
    }
}

fn emit(net: &Net, grid: &Grid) -> (Vec<TrackSegment>, Vec<Via>) {
    let mut tracks = Vec::new();
    let mut vias = Vec::new();
    let mut edges = Edges::new(&net.route.paths);
    for p in &net.route.paths {
        p.emit(net.id, grid, &mut tracks, &mut vias, &mut edges);
    }
    (tracks, vias)
}

#[test]
#[ignore = "set ORIN to the directory containing the pinned Antmicro project"]
fn orin_class_clearances() {
    let input = std::path::PathBuf::from(std::env::var_os("ORIN").expect("ORIN"))
        .join("jetson-orin-baseboard.kicad_pcb");
    let board = Board::load(&input).unwrap();
    let spacing = Spacing::load(&board, &input).unwrap();
    let net = |name| board.nets.iter().find(|n| n.name == name).unwrap().id;
    let ground = net("GND");
    // Literal, wildcard and legacy explicit class assignments.
    for rail in ["GNDD", "/Ethernet/PAIR_36", "Net-(D12-Pad1)"] {
        assert_eq!(spacing.gap(net(rail), ground, None), 0.5);
        assert_eq!(spacing.gap(ground, net(rail), Some("F.Cu")), 0.5);
    }
    let csi = net("/CSI/CSI1_0_D0_P");
    assert_eq!(spacing.gap(ground, csi, Some("In1.Cu")), 0.2);
    assert_eq!(spacing.gap(ground, csi, Some("F.Cu")), 0.);
    assert_eq!(spacing.gap(ground, csi, None), 0.);
    let positive = net("/HDMI/DP_MUX_D3+");
    assert_eq!(
        spacing.gap(positive, net("/HDMI/DP_MUX_D3-"), Some("F.Cu")),
        0.
    );
    assert_eq!(
        spacing.gap(positive, net("/HDMI/DP_MUX_D2-"), Some("F.Cu")),
        0.2
    );
    let mdi = net("GBE_MDI0_P");
    assert_eq!(spacing.gap(mdi, ground, Some("B.Cu")), 0.2);
    assert_eq!(spacing.gap(mdi, net("GBE_MDI0_N"), Some("B.Cu")), 0.);
    // The PCIe clearance constraint in the source file is commented out.
    assert_eq!(
        spacing.gap(net("/M.2/C_PCIE0_TX0_N"), ground, Some("F.Cu")),
        0.
    );
}

#[test]
fn wildcard_named_and_gap_symmetry() {
    assert!(matches_name("GND", "GND"));
    assert!(!matches_name("GND", "GNDD"));
    assert!(matches_name("USB_*", "USB_DP"));
    assert!(matches_name("*_P", "ETH_P"));
    assert!(matches_name("*CLK*", "MCLK_IN"));
    assert_eq!(named("A.NetClass == 'HV'", "A.NetClass"), Some("HV"));
    assert_eq!(named("A.NetClass == 'bad'quote'", "A.NetClass"), None);

    let g1 = Nets::from([1]);
    let g2 = Nets::from([2]);
    let mut spacing = Spacing::default();
    spacing.rules.push((Selector::Between(g1, g2), 0.4));
    spacing
        .rules
        .push((Selector::UncoupledTracks(Nets::from([3, 4]), Layers::Inner), 0.25));
    spacing.pairs.insert(3, 4);
    spacing.pairs.insert(4, 3);
    assert_eq!(spacing.gap(1, 2, None), spacing.gap(2, 1, None));
    assert_eq!(spacing.gap(1, 2, None), 0.4);
    assert_eq!(spacing.gap(1, 1, None), 0.0);
    assert_eq!(spacing.gap(0, 2, None), 0.0);
    assert_eq!(spacing.gap(3, 4, Some("In1.Cu")), 0.0);
    assert_eq!(spacing.gap(3, 5, Some("In1.Cu")), 0.25);
    assert_eq!(spacing.gap(3, 5, Some("F.Cu")), 0.0);
}
