//! `repolens diff`: structural and stylistic drift between a base revision and HEAD.

use crate::pipeline::{Analysis, SourceFile, analyze_sources};
use crate::report::{
    CAVEATS, OrphanCandidate, Regimes, aggregate, md_table, open_git, orphan_candidates,
};
use anyhow::{Context, Result};
use repolens_core_parser::PARTS;
use repolens_features::RepoContext;
use repolens_features::git::read_tree_sources;
use repolens_features::redundancy::CloneCluster;
use repolens_features::topology::TopologySummary;
use repolens_stats::Model;
use repolens_stats::simplex::{aitchison_distance, clr, delta_for_total, multiplicative_replace};
use serde::Serialize;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::Path;

#[derive(Serialize)]
pub struct FileDrift {
    pub path: String,
    pub status: &'static str,
    /// Aitchison distance between base and head compositions (modified files only).
    pub composition_shift: Option<f64>,
    pub dominant_change: Option<String>,
    /// Change in `1 - p(human)`.
    pub ai_signal_delta: Option<f64>,
    pub guard_to_logic_delta: Option<f64>,
    pub clone_fraction_delta: Option<f64>,
}

#[derive(Serialize)]
pub struct DiffReport {
    pub base: String,
    pub head: &'static str,
    pub files_base: usize,
    pub files_head: usize,
    pub probabilities_base: Regimes,
    pub probabilities_head: Regimes,
    /// Aitchison distance between the LOC-weighted compositional centres of the two trees.
    pub repo_composition_shift: f64,
    pub files: Vec<FileDrift>,
    pub new_clone_clusters: Vec<CloneCluster>,
    pub new_orphans: Vec<OrphanCandidate>,
    pub topology_base: TopologySummary,
    pub topology_head: TopologySummary,
    pub caveats: Vec<&'static str>,
}

struct Side {
    analysis: Analysis,
    probs: [f64; 3],
    centre: Vec<f64>,
}

fn side(repo: &Path, rev: &str, model: &Model, context: RepoContext) -> Result<Side> {
    let sources = read_tree_sources(repo, rev)?
        .into_iter()
        .map(|(path, content)| SourceFile { path, content })
        .collect();
    let analysis = analyze_sources(sources, vec![], model, context)?;
    let all: Vec<usize> = (0..analysis.parsed.len()).collect();
    let (probs, centre) = aggregate(&all, &analysis)?;
    Ok(Side {
        analysis,
        probs,
        centre,
    })
}

fn regimes(p: [f64; 3]) -> Regimes {
    Regimes {
        human: p[0],
        ai_generated: p[1],
        hybrid: p[2],
    }
}

fn member_keys(c: &CloneCluster) -> Vec<String> {
    c.members
        .iter()
        .map(|m| format!("{}:{}", m.path, m.name))
        .collect()
}

pub fn run(repo: &Path, base: &str, model: &Model) -> Result<DiffReport> {
    // Both sides share the head's git context so the comparison isolates source changes.
    let git = open_git(repo, 300)?.context("diff needs a git repository")?;
    let ctx = RepoContext::from_kinematics(&git.history.kinematics);
    let (b, h) = (
        side(repo, base, model, ctx)?,
        side(repo, "HEAD", model, ctx)?,
    );
    let bi: HashMap<&str, usize> = b
        .analysis
        .parsed
        .iter()
        .enumerate()
        .map(|(i, f)| (f.path.as_str(), i))
        .collect();
    let hi: HashMap<&str, usize> = h
        .analysis
        .parsed
        .iter()
        .enumerate()
        .map(|(i, f)| (f.path.as_str(), i))
        .collect();

    let mut files = vec![];
    for (path, &j) in &hi {
        let Some(&i) = bi.get(path) else {
            files.push(FileDrift {
                path: (*path).into(),
                status: "added",
                composition_shift: None,
                dominant_change: None,
                ai_signal_delta: None,
                guard_to_logic_delta: None,
                clone_fraction_delta: None,
            });
            continue;
        };
        let (fb, fh) = (&b.analysis.parsed[i], &h.analysis.parsed[j]);
        if fb.source == fh.source {
            continue;
        }
        let comp = |f: &repolens_core_parser::ParsedFile| {
            multiplicative_replace(&f.counts, delta_for_total(f.counts.iter().sum()))
        };
        let (cb, ch) = (comp(fb)?, comp(fh)?);
        let (lb, lh) = (clr(&cb), clr(&ch));
        let k = (0..PARTS.len())
            .max_by(|x, y| (lh[*x] - lb[*x]).abs().total_cmp(&(lh[*y] - lb[*y]).abs()))
            .expect("six parts");
        let (xb, xh) = (&b.analysis.features.files[i], &h.analysis.features.files[j]);
        files.push(FileDrift {
            path: (*path).into(),
            status: "modified",
            composition_shift: Some(aitchison_distance(&cb, &ch)),
            dominant_change: Some(format!(
                "{} {}",
                PARTS[k],
                if lh[k] > lb[k] { "up" } else { "down" }
            )),
            ai_signal_delta: Some(
                b.analysis.predictions[i].probs[0] - h.analysis.predictions[j].probs[0],
            ),
            guard_to_logic_delta: Some(xh.intrinsic.guard_to_logic - xb.intrinsic.guard_to_logic),
            clone_fraction_delta: Some(xh.clone_fraction - xb.clone_fraction),
        });
    }
    for path in bi.keys().filter(|p| !hi.contains_key(*p)) {
        files.push(FileDrift {
            path: (*path).into(),
            status: "removed",
            composition_shift: None,
            dominant_change: None,
            ai_signal_delta: None,
            guard_to_logic_delta: None,
            clone_fraction_delta: None,
        });
    }
    files.sort_by(|a, b| {
        b.composition_shift
            .unwrap_or(-1.0)
            .total_cmp(&a.composition_shift.unwrap_or(-1.0))
            .then_with(|| a.path.cmp(&b.path))
    });

    let old_members: BTreeSet<String> = b
        .analysis
        .features
        .clones
        .iter()
        .flat_map(member_keys)
        .collect();
    let new_clone_clusters = h
        .analysis
        .features
        .clones
        .iter()
        .filter(|c| member_keys(c).iter().any(|k| !old_members.contains(k)))
        .cloned()
        .collect();
    let old_orphans: BTreeSet<(String, String)> = orphan_candidates(&b.analysis)
        .into_iter()
        .map(|o| (o.path, o.name))
        .collect();
    let new_orphans = orphan_candidates(&h.analysis)
        .into_iter()
        .filter(|o| !old_orphans.contains(&(o.path.clone(), o.name.clone())))
        .collect();

    Ok(DiffReport {
        base: base.to_string(),
        head: "HEAD",
        files_base: b.analysis.parsed.len(),
        files_head: h.analysis.parsed.len(),
        probabilities_base: regimes(b.probs),
        probabilities_head: regimes(h.probs),
        repo_composition_shift: aitchison_distance(&b.centre, &h.centre),
        files,
        new_clone_clusters,
        new_orphans,
        topology_base: b.analysis.features.topology.summary.clone(),
        topology_head: h.analysis.features.topology.summary.clone(),
        caveats: CAVEATS.to_vec(),
    })
}

pub fn render_markdown(d: &DiffReport) -> String {
    let (pb, ph) = (&d.probabilities_base, &d.probabilities_head);
    let mut s = format!("# RepoLens diff: `{}` -> `{}`\n\n", d.base, d.head);
    let _ = writeln!(
        s,
        "- Files: {} -> {}; repo composition shift (Aitchison): {:.3}",
        d.files_base, d.files_head, d.repo_composition_shift
    );
    let _ = writeln!(
        s,
        "- LOC-weighted regime: human {:.2} -> {:.2}, ai_generated {:.2} -> {:.2}, hybrid {:.2} -> {:.2}",
        pb.human, ph.human, pb.ai_generated, ph.ai_generated, pb.hybrid, ph.hybrid
    );
    let _ = writeln!(
        s,
        "- Orphan ratio {:.2} -> {:.2}; max call depth {} -> {}",
        d.topology_base.orphan_ratio,
        d.topology_head.orphan_ratio,
        d.topology_base.max_call_depth,
        d.topology_head.max_call_depth
    );
    s.push_str("\n## Files\n\n");
    let f = |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x:+.3}"));
    let rows: Vec<Vec<String>> = d
        .files
        .iter()
        .take(30)
        .map(|x| {
            vec![
                format!("`{}`", x.path),
                x.status.into(),
                x.composition_shift
                    .map_or("-".into(), |v| format!("{v:.3}")),
                x.dominant_change.clone().unwrap_or_else(|| "-".into()),
                f(x.ai_signal_delta),
                f(x.guard_to_logic_delta),
                f(x.clone_fraction_delta),
            ]
        })
        .collect();
    s.push_str(&md_table(
        &[
            "file",
            "status",
            "shift",
            "dominant",
            "d ai-signal",
            "d guard/logic",
            "d clone",
        ],
        &rows,
    ));
    s.push_str("\n## Newly introduced clone clusters\n\n");
    if d.new_clone_clusters.is_empty() {
        s.push_str("None.\n");
    }
    for c in &d.new_clone_clusters {
        let _ = writeln!(
            s,
            "- {}",
            c.members
                .iter()
                .map(|m| format!("`{}:{}-{}`", m.path, m.start_line, m.end_line))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    s.push_str("\n## Newly orphaned symbols\n\n");
    if d.new_orphans.is_empty() {
        s.push_str("None.\n");
    }
    for o in &d.new_orphans {
        let _ = writeln!(s, "- `{}:{}` `{}`", o.path, o.line, o.name);
    }
    let _ = writeln!(
        s,
        "\n## Caveats\n\n{}",
        d.caveats
            .iter()
            .map(|c| format!("- {c}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    s
}

pub fn render_table(d: &DiffReport) -> String {
    let mut s = format!(
        "{:<50} {:<9} {:>8}  {}\n",
        "FILE", "STATUS", "SHIFT", "DOMINANT"
    );
    for x in &d.files {
        let _ = writeln!(
            s,
            "{:<50} {:<9} {:>8}  {}",
            x.path,
            x.status,
            x.composition_shift
                .map_or("-".into(), |v| format!("{v:.3}")),
            x.dominant_change.as_deref().unwrap_or("-")
        );
    }
    let _ = writeln!(
        s,
        "\nrepo shift {:.3} | p(human) {:.2} -> {:.2} | {} new clone clusters, {} new orphans",
        d.repo_composition_shift,
        d.probabilities_base.human,
        d.probabilities_head.human,
        d.new_clone_clusters.len(),
        d.new_orphans.len()
    );
    s
}
