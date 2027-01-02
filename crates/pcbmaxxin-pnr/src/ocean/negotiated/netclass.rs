//! KiCad netclass pattern matching and per-net profile resolution.

use super::{Board, widen};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// The copper one net is routed with and the clearance it keeps from
/// other nets' copper. Two nets keep the larger of their two gaps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) struct Profile {
    pub width: f64,
    pub diameter: f64,
    pub drill: f64,
    pub gap: f64,
}

impl Profile {
    pub(super) fn max(self, other: Self) -> Self {
        Self {
            width: self.width.max(other.width),
            diameter: self.diameter.max(other.diameter),
            drill: self.drill.max(other.drill),
            gap: self.gap.max(other.gap),
        }
    }
}

// What a net's single non-default class declares for coupled pairs. This must
// not change grid selection until a task explicitly declares both legs.
#[derive(Clone, Debug)]
pub(super) struct PairClass {
    pub(super) name: String,
    pub(super) width: Option<f64>,
    pub(super) gap: Option<f64>,
}
pub(super) type PairClasses = BTreeMap<u32, PairClass>;

// Nets whose class differs from Default, sorted by net ID.
#[derive(Clone)]
pub(super) struct NetClasses {
    pub(super) normal: Profile,
    pub(super) exceptions: std::sync::Arc<[(u32, Profile)]>,
}

impl std::fmt::Debug for NetClasses {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map()
            .entry(&"default", &self.normal)
            .entries(self.assigned())
            .finish()
    }
}

/// True when `s` contains a KiCad bus group `{A B}` (whitespace inside braces)
/// or unbalanced braces outside `~{...}` overbars.
pub(super) fn has_bus_group(s: &str) -> bool {
    let mut rest = s;
    while let Some(i) = rest.find('{') {
        let Some(j) = rest[i + 1..].find('}') else {
            return true;
        };
        let inside = &rest[i + 1..i + 1 + j];
        if inside.contains('{') || inside.chars().any(char::is_whitespace) {
            return true;
        }
        rest = &rest[i + 2 + j..];
    }
    rest.contains('}')
}

/// Validate that every `{...}` in `pattern` is a KiCad `~{...}` overbar (never
/// a bus group or regex quantifier) and return whether Tcl `wxRegEx` accepts it.
fn check_braces(pattern: &str) -> Option<bool> {
    if !pattern.contains(['{', '}']) {
        return Some(true);
    }
    let bytes = pattern.as_bytes();
    let mut i = 0;
    let mut tcl_regex_ok = true;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if i == 0 || bytes[i - 1] != b'~' {
                    return None;
                }
                let close = pattern[i + 1..].find('}')? + i + 1;
                let inside = &pattern[i + 1..close];
                if inside.contains('{') || inside.chars().any(char::is_whitespace) {
                    return None;
                }
                // In Tcl ARE (wxRegEx), `{` followed by a digit starts a bound
                // quantifier (valid like `{2}` or syntax error like `{3CY}`).
                // Refuse valid bounds; treat invalid `{3CY}` as wildcard-only.
                if inside.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    if inside.bytes().all(|b| b.is_ascii_digit() || b == b',') {
                        return None;
                    }
                    tcl_regex_ok = false;
                }
                i = close + 1;
            }
            b'}' => return None,
            _ => i += 1,
        }
    }
    Some(tcl_regex_ok)
}

/// The regexes that together match at least every net KiCad 9 assigns
/// with `pattern`. KiCad tries an anchored regex and an anchored wildcard
/// (EDA_COMBINED_MATCHER, CTX_NETCLASS). `None` when KiCad could match
/// more than these can show: it expands bus vectors and groups first, and
/// its Tcl regex syntax differs on escapes, numeric braces, brackets and
/// lookaround. Keep `\d` intact for the regex and literal for the wildcard.
pub(super) fn net_selector(pattern: &str) -> Option<Vec<String>> {
    if pattern.is_empty()
        || pattern.contains(['[', ']'])
        || pattern.contains("(?")
        || pattern.split(r"\d").any(|part| part.contains('\\'))
    {
        return None;
    }
    let tcl_regex_ok = check_braces(pattern)?;
    let mut wildcard = String::from("^");
    for c in pattern.chars() {
        match c {
            '?' => wildcard.push('.'),
            '*' => wildcard.push_str(".*"),
            c => wildcard.push_str(&regex::escape(&c.to_string())),
        }
    }
    wildcard.push('$');
    let mut selector = vec![wildcard];
    // Tcl rejects a leading quantifier ('+5V') and `{<digit><non-digit>}`
    // overbars like `~{3CY}`, so only the wildcard applies there.
    if tcl_regex_ok && !pattern.starts_with(['*', '+', '?']) {
        let escaped = pattern.replace('{', "\\{").replace('}', "\\}");
        let head = if escaped.starts_with('^') { "" } else { "^" };
        let tail = if escaped.ends_with('$') { "" } else { "$" };
        let anchored = format!("{head}{escaped}{tail}");
        regex::Regex::new(&anchored).ok()?;
        selector.push(anchored);
    }
    Some(selector)
}

pub(super) struct Resolved {
    pub(super) classes: NetClasses,
    pub(super) non_default: std::sync::Arc<[u32]>,
    pub(super) pairs: PairClasses,
    pub(super) targets: widen::Targets,
}

impl NetClasses {
    pub(super) fn assigned(&self) -> impl Iterator<Item = (u32, Profile)> + '_ {
        self.exceptions.iter().copied()
    }

    pub(super) fn view_count(&self) -> usize {
        self.views_for(None)
    }

    pub(super) fn profile(&self, net: u32) -> Profile {
        self.exception(net).unwrap_or(self.normal)
    }

    /// If every active net shares one profile, return it so a single view
    /// suffices without widening. Returns `None` for full-board (`None`) or
    /// multi-profile active sets.
    pub(super) fn single_profile(&self, active_nets: Option<&HashSet<u32>>) -> Option<Profile> {
        let set = active_nets?;
        let mut single: Option<Profile> = None;
        for &id in set {
            let p = self.profile(id);
            match single {
                None => single = Some(p),
                Some(prev) if prev == p => {}
                Some(_) => return None,
            }
        }
        Some(single.unwrap_or(self.normal))
    }

    /// Number of routing views required to give every active class profile its
    /// own unmerged view.
    pub(super) fn views_for(&self, active_nets: Option<&HashSet<u32>>) -> usize {
        if self.single_profile(active_nets).is_some() {
            return 1;
        }
        let mut distinct = Vec::new();
        for (id, profile) in self.assigned() {
            if active_nets.is_none_or(|set| set.contains(&id)) && !distinct.contains(&profile) {
                distinct.push(profile);
            }
        }
        1 + distinct.len()
    }

    pub(super) fn exception(&self, net: u32) -> Option<Profile> {
        let i = self
            .exceptions
            .binary_search_by_key(&net, |&(id, _)| id)
            .ok()?;
        Some(self.exceptions[i].1)
    }

    /// `None` when KiCad could assign a class this router cannot see.
    pub(super) fn resolve(
        board: &Board,
        settings: &serde_json::Value,
        normal: Profile,
        class: impl Fn(&serde_json::Value) -> Profile,
        taper: &[String],
    ) -> Option<Resolved> {
        let classes = settings["classes"].as_array()?;
        // A tapered class starts at the Default width and is widened later.
        let tapered: Vec<_> = classes
            .iter()
            .map(|c| {
                c["name"]
                    .as_str()
                    .is_some_and(|n| taper.iter().any(|t| t == n))
            })
            .collect();
        let mut targets = widen::Targets::new();
        let class = |i: usize| {
            let p = class(&classes[i]);
            if tapered[i] {
                Profile {
                    width: p.width.min(normal.width),
                    ..p
                }
            } else {
                p
            }
        };
        let full_width = |i: usize| classes[i]["track_width"].as_f64();
        // Lower numbers win. Before schema 4 KiCad ranks them in file order.
        let rank = |i: usize| {
            (
                classes[i]["priority"].as_i64().unwrap_or(i as i64),
                classes[i]["name"].as_str(),
            )
        };
        let index = |value: &serde_json::Value| {
            let name = value
                .as_str()
                .filter(|&s| !s.is_empty() && s != "Default")?;
            classes
                .iter()
                .position(|c| c["name"].as_str() == Some(name))
        };
        // Schema 3 replaced the classes' member lists with patterns.
        // Older projects have only member lists, which KiCad migrates to
        // patterns and which then replace any saved ones. Newer projects
        // may still carry member lists, but KiCad ignores them.
        let schema = settings["meta"]["version"].as_u64().unwrap_or(0);
        let mut rows = Vec::new();
        if schema < 3 {
            for class in classes.iter().filter(|c| !c["nets"].is_null()) {
                for name in class["nets"].as_array()? {
                    rows.push((name.as_str()?, &class["name"]));
                }
            }
        } else if !settings["netclass_patterns"].is_null() {
            for entry in settings["netclass_patterns"].as_array()? {
                rows.push((entry["pattern"].as_str()?, &entry["netclass"]));
            }
        }
        let mut selectors = Vec::new();
        let mut indices = Vec::new();
        for (pattern, name) in rows {
            let Some(i) = index(name) else { continue };
            // KiCad saves empty rows from its pattern table unchanged.
            if pattern.is_empty() {
                continue;
            }
            // Schema 0 wrote overbars as ~X, which KiCad rewrites to ~{X}
            // before matching. Leave that migration to KiCad.
            if schema == 0 && pattern.contains('~') {
                return None;
            }
            for regex in net_selector(pattern)? {
                selectors.push(regex);
                indices.push(i);
            }
        }
        let selectors = regex::RegexSet::new(&selectors).ok()?;
        let assignments = &settings["netclass_assignments"];
        if !assignments.is_null() && !assignments.is_object() {
            return None;
        }
        // A bus net without its own class inherits one from its members
        // (GetEffectiveNetClass). Not modelled here.
        if board
            .net_name_by_id
            .values()
            .any(|n| (n.contains("..") && n.contains('[')) || has_bus_group(n))
        {
            return None;
        }
        let mut exceptions = Vec::new();
        let mut non_default = Vec::new();
        let mut pairs = PairClasses::new();
        for (&id, name) in &board.net_name_by_id {
            // A class may match as both a wildcard and a regular expression.
            let mut hits: BTreeSet<_> =
                selectors.matches(name).iter().map(|i| indices[i]).collect();
            if let Some(assigned) = assignments.get(name) {
                hits.extend(assigned.as_array()?.iter().filter_map(index));
            }
            if id == 0 || hits.is_empty() {
                continue;
            }
            non_default.push(id);
            let target = hits
                .iter()
                .filter(|&&i| tapered[i])
                .filter_map(|&i| full_width(i));
            if let Some(target) = target.reduce(f64::max).filter(|&w| w > normal.width) {
                targets.insert(name.clone(), target);
            }
            if let Some(&i) = hits.first().filter(|_| hits.len() == 1) {
                let c = &classes[i];
                let size = |key: &str| c[key].as_f64().filter(|w| (0.01..=5.).contains(w));
                pairs.insert(
                    id,
                    PairClass {
                        name: c["name"].as_str().unwrap_or_default().into(),
                        width: size("diff_pair_width"),
                        gap: size("diff_pair_gap"),
                    },
                );
            }
            // KiCad takes the width from the highest-priority class that
            // sets one, and from Default only if none does. Keep the
            // conservative maximum for via dimensions and clearance.
            let width = hits
                .iter()
                .filter(|&&i| full_width(i).is_some_and(|w| w > 0.))
                .min_by_key(|&&i| rank(i))
                .map_or(normal.width, |&i| class(i).width);
            let p = Profile {
                width,
                ..hits.iter().fold(normal, |p, &i| p.max(class(i)))
            };
            if p != normal {
                exceptions.push((id, p));
            }
        }
        non_default.sort_unstable();
        exceptions.sort_unstable_by_key(|&(id, _)| id);
        Some(Resolved {
            classes: Self {
                normal,
                exceptions: exceptions.into(),
            },
            non_default: non_default.into(),
            pairs,
            targets,
        })
    }
}
