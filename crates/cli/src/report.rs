//! Report model, findings (risk heatmap, clone targets, orphans, style shifts) and renderers.

use crate::functions::{self, FunctionScore};
use crate::pipeline::{Analysis, Skipped};
use anyhow::{Context, Result};
use git2::Repository;
use repolens_core_parser::PARTS;
use repolens_features::git::{FilePoint, History, Kinematics, walk_history};
use repolens_features::redundancy::CloneCluster;
use repolens_features::topology::TopologySummary;
use repolens_features::{FEATURE_NAMES, FileFeatures};
use repolens_stats::pelt::detect_changes;
use repolens_stats::simplex::{Sbp, center, delta_for_total, multiplicative_replace};
use repolens_stats::{Model, REGIMES};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// Style-shift detection needs this many historical versions of a file.
const MIN_TRAJECTORY: usize = 6;
const MIN_SEGMENT: usize = 2;
/// Smallest ILR-space shift (log-ratio units) that counts as signal rather than commit-to-commit jitter.
const SHIFT_NOISE_FLOOR: f64 = 0.1;
const RISK_HIGH: f64 = 0.5;
const RISK_MEDIUM: f64 = 0.25;
/// Cognitive complexity at which the complexity amplifier reaches 0.5.
const COGNITIVE_HALF: f64 = 15.0;
/// Commits touching a file at which the churn amplifier reaches 0.5.
const CHURN_HALF: f64 = 10.0;
/// Sink calls at which the sink amplifier saturates.
const SINK_SATURATION: f64 = 2.0;

pub const CAVEATS: [&str; 6] = [
    "Authorship probabilities are statistical signals about style, not proof of who or what wrote the code.",
    "The default model is a hand-set prior that has not been validated on real-world data; train on labeled data for calibrated output.",
    "Formulaic human code (generated stubs, boilerplate, strict house style) and heavily edited AI code can both be misclassified.",
    "Orphan candidates ignore dynamic dispatch, reflection and callers outside the analysed tree; verify before deleting.",
    "Per-function scores are experimental: on held-out repositories they separate AI from human code no better than chance (AUC 0.53, 95% CI 0.44-0.66).",
    "Call and import resolution is name-based and approximate; clone detection covers functions of at least 5 lines.",
];

pub struct GitContext {
    pub history: History,
    /// Repo-relative prefix of the analysis root (empty when the root is the repository root).
    pub prefix: String,
}

impl GitContext {
    fn points(&self, path: &str) -> Option<&Vec<FilePoint>> {
        self.history
            .trajectories
            .get(&format!("{}{path}", self.prefix))
    }
}

/// Opens history for `root` if it lives in a git repository with at least one commit.
pub fn open_git(root: &Path, max_commits: usize) -> Result<Option<GitContext>> {
    let Ok(repo) = Repository::discover(root) else {
        return Ok(None);
    };
    if repo.head().is_err() {
        return Ok(None);
    }
    let workdir = repo
        .workdir()
        .context("bare repositories are not supported")?
        .canonicalize()?;
    let rel = root
        .canonicalize()?
        .strip_prefix(&workdir)?
        .to_string_lossy()
        .replace('\\', "/");
    let prefix = if rel.is_empty() {
        String::new()
    } else {
        format!("{rel}/")
    };
    Ok(Some(GitContext {
        history: walk_history(root, max_commits)?,
        prefix,
    }))
}

#[derive(Serialize)]
pub struct ModelInfo {
    pub kind: String,
    pub archetypes: Vec<String>,
    pub temperature: f64,
}

#[derive(Serialize)]
pub struct Regimes {
    pub human: f64,
    pub ai_generated: f64,
    pub hybrid: f64,
}

fn regimes(p: [f64; 3]) -> Regimes {
    Regimes {
        human: p[0],
        ai_generated: p[1],
        hybrid: p[2],
    }
}

fn argmax(p: [f64; 3]) -> &'static str {
    REGIMES[(0..3)
        .max_by(|a, b| p[*a].total_cmp(&p[*b]))
        .expect("three regimes")]
}

#[derive(Serialize)]
pub struct FileReport {
    pub path: String,
    pub language: &'static str,
    pub loc: usize,
    pub functions: usize,
    pub composition: BTreeMap<&'static str, f64>,
    pub ilr: Vec<f64>,
    pub features: BTreeMap<&'static str, f64>,
    pub archetype_weights: BTreeMap<String, f64>,
    pub probabilities: Regimes,
    pub regime: &'static str,
    pub residual: f64,
    pub max_cognitive: u32,
    pub clone_functions: usize,
    pub fan_in: u32,
    pub fan_out: u32,
    pub orphans: usize,
    pub sink_calls: usize,
    pub commits: Option<usize>,
    pub risk: f64,
}

#[derive(Serialize)]
pub struct ModuleReport {
    pub module: String,
    pub files: usize,
    pub loc: usize,
    pub composition: BTreeMap<&'static str, f64>,
    pub probabilities: Regimes,
    pub regime: &'static str,
}

#[derive(Serialize)]
pub struct RepoSummary {
    pub files: usize,
    pub loc: usize,
    pub functions: usize,
    /// LOC-weighted mean of file probabilities.
    pub probabilities: Regimes,
    pub regime: &'static str,
    /// Aitchison centre of file compositions, LOC-weighted.
    pub composition: BTreeMap<&'static str, f64>,
    pub mean_residual: f64,
}

#[derive(Serialize)]
pub struct RiskEntry {
    pub path: String,
    pub risk: f64,
    pub level: &'static str,
    pub ai_signal: f64,
    pub complexity: f64,
    pub churn: f64,
    pub sinks: f64,
    pub reasons: Vec<String>,
}

#[derive(Serialize)]
pub struct OrphanCandidate {
    pub path: String,
    pub name: String,
    pub line: usize,
}

#[derive(Serialize)]
pub struct StyleShift {
    pub path: String,
    pub commit: String,
    pub time: i64,
    /// Aitchison distance between the mean compositions of the adjacent segments.
    pub magnitude: f64,
    pub dominant_change: String,
    pub before: BTreeMap<&'static str, f64>,
    pub after: BTreeMap<&'static str, f64>,
}

#[derive(Serialize)]
pub struct GitSection {
    pub commits_analyzed: usize,
    pub kinematics: Kinematics,
    pub warnings: Vec<String>,
}

#[derive(Serialize)]
pub struct Report {
    pub tool: &'static str,
    pub version: &'static str,
    pub root: String,
    pub model: ModelInfo,
    pub summary: RepoSummary,
    pub files: Vec<FileReport>,
    /// Functions of at least `functions::MIN_LINES` lines, most AI-like first.
    pub functions: Vec<FunctionScore>,
    pub modules: Vec<ModuleReport>,
    pub risk_heatmap: Vec<RiskEntry>,
    pub clone_targets: Vec<CloneCluster>,
    pub orphan_candidates: Vec<OrphanCandidate>,
    pub style_shifts: Vec<StyleShift>,
    pub git: Option<GitSection>,
    pub topology: TopologySummary,
    pub skipped: Vec<Skipped>,
    pub caveats: Vec<&'static str>,
}

fn composition_map(c: &[f64]) -> BTreeMap<&'static str, f64> {
    PARTS.iter().copied().zip(c.iter().copied()).collect()
}

fn closed_positive(counts: &[f64; 6]) -> Result<Vec<f64>> {
    multiplicative_replace(counts, delta_for_total(counts.iter().sum()))
}

/// LOC-weighted mean probabilities and Aitchison-centre composition for a subset of files.
pub fn aggregate(idx: &[usize], a: &Analysis) -> Result<([f64; 3], Vec<f64>)> {
    let w: Vec<f64> = idx.iter().map(|i| a.parsed[*i].loc.max(1) as f64).collect();
    let total: f64 = w.iter().sum();
    let mut p = [0.0; 3];
    for (wi, i) in w.iter().zip(idx) {
        for (acc, v) in p.iter_mut().zip(a.predictions[*i].probs) {
            *acc += wi * v / total;
        }
    }
    let comps = idx
        .iter()
        .map(|i| closed_positive(&a.parsed[*i].counts))
        .collect::<Result<Vec<_>>>()?;
    Ok((p, center(&comps, &w)?))
}

fn risk_entry(f: &FileFeatures, p: [f64; 3], commits: Option<usize>) -> RiskEntry {
    let ai_signal = 1.0 - p[0];
    let cog = f64::from(f.intrinsic.max_cognitive);
    let complexity = cog / (cog + COGNITIVE_HALF);
    let churn = commits.map_or(0.0, |c| c as f64 / (c as f64 + CHURN_HALF));
    let sinks = (f.intrinsic.sink_calls as f64 / SINK_SATURATION).min(1.0);
    let amplifier = 1.0 - (1.0 - complexity) * (1.0 - churn) * (1.0 - sinks);
    let risk = ai_signal * amplifier;
    let mut reasons = vec![];
    if ai_signal >= 0.5 {
        reasons.push(format!("AI/hybrid signal {ai_signal:.2}"));
    }
    if complexity >= 0.5 {
        reasons.push(format!(
            "max cognitive complexity {}",
            f.intrinsic.max_cognitive
        ));
    }
    if churn >= 0.5 {
        reasons.push(format!("{} commits touch this file", commits.unwrap_or(0)));
    }
    if f.intrinsic.sink_calls > 0 {
        reasons.push(format!(
            "{} security-sensitive sink call(s)",
            f.intrinsic.sink_calls
        ));
    }
    let level = if risk >= RISK_HIGH {
        "high"
    } else if risk >= RISK_MEDIUM {
        "medium"
    } else {
        "low"
    };
    RiskEntry {
        path: f.path.clone(),
        risk,
        level,
        ai_signal,
        complexity,
        churn,
        sinks,
        reasons,
    }
}

fn style_shifts(ctx: &GitContext, sbp: &Sbp) -> Result<Vec<StyleShift>> {
    let mut out = vec![];
    for (key, pts) in ctx
        .history
        .trajectories
        .iter()
        .filter(|(_, p)| p.len() >= MIN_TRAJECTORY)
    {
        let Some(path) = key.strip_prefix(&ctx.prefix) else {
            continue;
        };
        let series = pts
            .iter()
            .map(|p| Ok(sbp.ilr(&closed_positive(&p.counts)?)))
            .collect::<Result<Vec<_>>>()?;
        let cps = detect_changes(&series, MIN_SEGMENT, SHIFT_NOISE_FLOOR)?;
        let bounds: Vec<usize> = std::iter::once(0)
            .chain(cps.iter().copied())
            .chain([series.len()])
            .collect();
        let mean = |a: usize, b: usize| -> Vec<f64> {
            (0..series[0].len())
                .map(|k| series[a..b].iter().map(|r| r[k]).sum::<f64>() / (b - a) as f64)
                .collect()
        };
        for (k, &cp) in cps.iter().enumerate() {
            let (before, after) = (mean(bounds[k], cp), mean(cp, bounds[k + 2]));
            let (xb, xa) = (sbp.inverse(&before), sbp.inverse(&after));
            let (cb, ca) = (
                repolens_stats::simplex::clr(&xb),
                repolens_stats::simplex::clr(&xa),
            );
            let j = (0..PARTS.len())
                .max_by(|a, b| (ca[*a] - cb[*a]).abs().total_cmp(&(ca[*b] - cb[*b]).abs()))
                .expect("six parts");
            out.push(StyleShift {
                path: path.to_string(),
                commit: pts[cp].sha.clone(),
                time: pts[cp].time,
                magnitude: before
                    .iter()
                    .zip(&after)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt(),
                dominant_change: format!(
                    "{} {}",
                    PARTS[j],
                    if ca[j] > cb[j] { "up" } else { "down" }
                ),
                before: composition_map(&xb),
                after: composition_map(&xa),
            });
        }
    }
    out.sort_by(|a, b| {
        b.magnitude
            .total_cmp(&a.magnitude)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(out)
}

pub fn orphan_candidates(a: &Analysis) -> Vec<OrphanCandidate> {
    let t = &a.features.topology;
    let mut v: Vec<OrphanCandidate> = (0..t.symbols.len())
        .filter(|i| t.orphan[*i])
        .map(|i| OrphanCandidate {
            path: t.symbols[i].path.clone(),
            name: t.symbols[i].name.clone(),
            line: t.symbols[i].line,
        })
        .collect();
    v.sort_by(|a, b| (&a.path, a.line).cmp(&(&b.path, b.line)));
    v
}

pub fn build(root: &str, a: Analysis, model: &Model, git: Option<&GitContext>) -> Result<Report> {
    let sbp = Sbp::repolens();
    let all: Vec<usize> = (0..a.parsed.len()).collect();
    let (p, c) = aggregate(&all, &a)?;
    let summary = RepoSummary {
        files: a.parsed.len(),
        loc: a.parsed.iter().map(|f| f.loc).sum(),
        functions: a.parsed.iter().map(|f| f.funcs.len()).sum(),
        probabilities: regimes(p),
        regime: argmax(p),
        composition: composition_map(&c),
        mean_residual: a.predictions.iter().map(|x| x.residual).sum::<f64>()
            / a.predictions.len() as f64,
    };

    let functions = functions::score(&a.parsed, &a.features.files, model)?;
    let mut risks = vec![];
    let mut files = vec![];
    for (i, f) in a.features.files.iter().enumerate() {
        let (pf, pred) = (&a.parsed[i], &a.predictions[i]);
        let commits = git.map(|g| g.points(&f.path).map_or(0, Vec::len));
        let risk = risk_entry(f, pred.probs, commits);
        files.push(FileReport {
            path: f.path.clone(),
            language: pf.lang.name(),
            loc: pf.loc,
            functions: pf.funcs.len(),
            composition: composition_map(&f.intrinsic.proportions),
            ilr: sbp.ilr(&closed_positive(&pf.counts)?),
            features: FEATURE_NAMES.iter().copied().zip(f.vector()).collect(),
            archetype_weights: model
                .archetypes
                .iter()
                .cloned()
                .zip(pred.weights.iter().copied())
                .collect(),
            probabilities: regimes(pred.probs),
            regime: argmax(pred.probs),
            residual: pred.residual,
            max_cognitive: f.intrinsic.max_cognitive,
            clone_functions: f.clone_functions,
            fan_in: f.topology.fan_in,
            fan_out: f.topology.fan_out,
            orphans: f.topology.orphans,
            sink_calls: f.intrinsic.sink_calls,
            commits,
            risk: risk.risk,
        });
        risks.push(risk);
    }
    risks.sort_by(|a, b| b.risk.total_cmp(&a.risk).then_with(|| a.path.cmp(&b.path)));

    let mut by_module: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, f) in a.parsed.iter().enumerate() {
        by_module
            .entry(
                f.path
                    .rsplit_once('/')
                    .map_or(".".to_string(), |(d, _)| d.to_string()),
            )
            .or_default()
            .push(i);
    }
    let modules = by_module
        .iter()
        .map(|(m, idx)| {
            let (p, c) = aggregate(idx, &a)?;
            Ok(ModuleReport {
                module: m.clone(),
                files: idx.len(),
                loc: idx.iter().map(|i| a.parsed[*i].loc).sum(),
                composition: composition_map(&c),
                probabilities: regimes(p),
                regime: argmax(p),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let git_section = git.map(|g| GitSection {
        commits_analyzed: g.history.commits.len(),
        kinematics: g.history.kinematics.clone(),
        warnings: g.history.warnings.clone(),
    });
    Ok(Report {
        tool: "repolens",
        version: env!("CARGO_PKG_VERSION"),
        root: root.to_string(),
        model: ModelInfo {
            kind: model.kind.clone(),
            archetypes: model.archetypes.clone(),
            temperature: model.temperature,
        },
        summary,
        files,
        functions,
        modules,
        risk_heatmap: risks,
        orphan_candidates: orphan_candidates(&a),
        style_shifts: git.map_or(Ok(vec![]), |g| style_shifts(g, &sbp))?,
        git: git_section,
        topology: a.features.topology.summary.clone(),
        clone_targets: a.features.clones,
        skipped: a.skipped,
        caveats: CAVEATS.to_vec(),
    })
}

pub fn md_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    if rows.is_empty() {
        return "None found.\n".to_string();
    }
    let mut s = format!(
        "| {} |\n|{}|\n",
        headers.join(" | "),
        headers.iter().map(|_| "---").collect::<Vec<_>>().join("|")
    );
    for r in rows {
        let _ = writeln!(s, "| {} |", r.join(" | "));
    }
    s
}

pub fn render_markdown(r: &Report) -> String {
    let mut s = format!("# RepoLens report: `{}`\n\n", r.root);
    let p = &r.summary.probabilities;
    let _ = writeln!(
        s,
        "- Files: {} ({} LOC, {} functions); model: **{}**",
        r.summary.files, r.summary.loc, r.summary.functions, r.model.kind
    );
    let _ = writeln!(
        s,
        "- Regime (LOC-weighted): **{}**: human {:.2}, ai_generated {:.2}, hybrid {:.2}",
        r.summary.regime, p.human, p.ai_generated, p.hybrid
    );
    let _ = writeln!(
        s,
        "- Composition: {}",
        r.summary
            .composition
            .iter()
            .map(|(k, v)| format!("{k} {v:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    s.push_str("\n## Structural risk heatmap\n\n");
    let rows: Vec<Vec<String>> = r
        .risk_heatmap
        .iter()
        .take(15)
        .map(|e| {
            vec![
                format!("`{}`", e.path),
                format!("{:.2}", e.risk),
                e.level.into(),
                e.reasons.join("; "),
            ]
        })
        .collect();
    s.push_str(&md_table(&["file", "risk", "level", "why"], &rows));
    s.push_str("\n## Clone consolidation targets\n\n");
    if r.clone_targets.is_empty() {
        s.push_str("None found.\n");
    }
    for (i, c) in r.clone_targets.iter().take(10).enumerate() {
        let _ = writeln!(
            s,
            "{}. {} functions in {} files, {} lines (Jaccard {:.2}, NCD {:.2})",
            i + 1,
            c.members.len(),
            c.files,
            c.total_lines,
            c.mean_jaccard,
            c.mean_ncd
        );
        for m in &c.members {
            let _ = writeln!(
                s,
                "   - `{}:{}-{}` `{}`",
                m.path, m.start_line, m.end_line, m.name
            );
        }
    }
    s.push_str("\n## Orphaned / dead symbol candidates\n\n");
    let rows: Vec<Vec<String>> = r
        .orphan_candidates
        .iter()
        .take(25)
        .map(|o| vec![format!("`{}:{}`", o.path, o.line), format!("`{}`", o.name)])
        .collect();
    s.push_str(&md_table(&["location", "symbol"], &rows));
    if r.orphan_candidates.len() > 25 {
        let _ = writeln!(s, "\n...and {} more.", r.orphan_candidates.len() - 25);
    }
    s.push_str("\n## Git style-shift change points\n\n");
    let rows: Vec<Vec<String>> = r
        .style_shifts
        .iter()
        .take(15)
        .map(|c| {
            vec![
                format!("`{}`", c.path),
                format!("`{:.10}`", c.commit),
                format!("{:.2}", c.magnitude),
                c.dominant_change.clone(),
            ]
        })
        .collect();
    s.push_str(&if r.git.is_some() {
        md_table(&["file", "commit", "magnitude", "dominant change"], &rows)
    } else {
        "No git history available.\n".to_string()
    });
    if let Some(g) = &r.git {
        let k = &g.kinematics;
        let _ = writeln!(
            s,
            "\n## Git kinematics\n\n- {} commits over {:.1} days; burstiness {:.2}; median diff {:.0} lines (p90 {:.0}); large-commit fraction {:.2}\n- {} files created, {:.0}% patched within 3 commits; {} revert commits",
            k.commits,
            k.span_days,
            k.burstiness,
            k.diff_size_median,
            k.diff_size_p90,
            k.large_commit_fraction,
            k.files_created,
            k.rapid_patch_rate * 100.0,
            k.revert_commits
        );
    }
    let t = &r.topology;
    let _ = writeln!(
        s,
        "\n## Topology\n\n- {} symbols, {} call edges, max call depth {}, orphan ratio {:.2}\n- fan-in mean {:.2} (max {:.0}, gini {:.2}); fan-out mean {:.2} (max {:.0}, gini {:.2})\n- file graph: {} nodes, {} components, algebraic connectivity {:.3}, lambda_max {:.3}{}",
        t.symbols,
        t.call_edges,
        t.max_call_depth,
        t.orphan_ratio,
        t.fan_in.mean,
        t.fan_in.max,
        t.fan_in.gini,
        t.fan_out.mean,
        t.fan_out.max,
        t.fan_out.gini,
        t.spectrum.nodes,
        t.spectrum.components,
        t.spectrum.algebraic_connectivity,
        t.spectrum.lambda_max,
        if t.spectrum.truncated {
            " (truncated to highest-degree files)"
        } else {
            ""
        }
    );
    s.push_str("\n## Modules\n\n");
    let rows: Vec<Vec<String>> = r
        .modules
        .iter()
        .map(|m| {
            vec![
                format!("`{}`", m.module),
                m.files.to_string(),
                m.loc.to_string(),
                m.regime.into(),
                format!("{:.2}", m.probabilities.ai_generated),
            ]
        })
        .collect();
    s.push_str(&md_table(
        &["module", "files", "loc", "regime", "p(ai)"],
        &rows,
    ));
    if !r.skipped.is_empty() {
        let _ = writeln!(
            s,
            "\n## Skipped files\n\n{}",
            r.skipped
                .iter()
                .map(|k| format!("- `{}`: {}", k.path, k.reason))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    let _ = writeln!(
        s,
        "\n## Caveats\n\n{}",
        r.caveats
            .iter()
            .map(|c| format!("- {c}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    s
}

pub fn render_table(r: &Report) -> String {
    let w = r
        .files
        .iter()
        .map(|f| f.path.len())
        .max()
        .unwrap_or(4)
        .clamp(4, 60);
    let mut s = format!(
        "{:<w$}  {:<10} {:>5} {:>4} {:>7} {:>7} {:>7}  {:<13} {:>5}\n",
        "FILE", "LANG", "LOC", "FN", "P(HUM)", "P(AI)", "P(HYB)", "REGIME", "RISK"
    );
    for f in &r.files {
        let path = if f.path.len() > w {
            format!("...{}", &f.path[f.path.len() - (w - 3)..])
        } else {
            f.path.clone()
        };
        let _ = writeln!(
            s,
            "{path:<w$}  {:<10} {:>5} {:>4} {:>7.2} {:>7.2} {:>7.2}  {:<13} {:>5.2}",
            f.language,
            f.loc,
            f.functions,
            f.probabilities.human,
            f.probabilities.ai_generated,
            f.probabilities.hybrid,
            f.regime,
            f.risk
        );
    }
    let p = &r.summary.probabilities;
    let _ = writeln!(
        s,
        "\n{} files, {} LOC | regime {} (human {:.2}, ai {:.2}, hybrid {:.2}) | model {}",
        r.summary.files,
        r.summary.loc,
        r.summary.regime,
        p.human,
        p.ai_generated,
        p.hybrid,
        r.model.kind
    );
    let _ = writeln!(
        s,
        "{} clone clusters, {} orphan candidates, {} style shifts, {} high-risk files",
        r.clone_targets.len(),
        r.orphan_candidates.len(),
        r.style_shifts.len(),
        r.risk_heatmap.iter().filter(|e| e.level == "high").count()
    );
    s
}
