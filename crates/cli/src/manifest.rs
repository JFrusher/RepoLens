//! Labeled-dataset manifests (CSV or JSONL) and the `train` / `predict` commands built on them.
//!
//! Columns: `repo` (group id; everything from one repo shares fate in train/test splits), `path`
//! (source file, relative to the manifest or absolute), `label` (human | ai_generated | hybrid),
//! optional `language` and `generator` (free-text, used by the evaluation scripts).

use crate::pipeline::{SourceFile, analyze_sources};
use crate::prior::default_model;
use crate::report::open_git;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use repolens_features::{FEATURE_NAMES, RepoContext};
use repolens_stats::{Model, REGIMES, TrainConfig, TrainRow};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Row {
    pub repo: String,
    pub path: String,
    pub label: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub generator: Option<String>,
}

pub struct Featurized {
    pub row: usize,
    pub vector: Vec<f64>,
    pub probs: [f64; 3],
}

pub fn read(path: &Path) -> Result<Vec<Row>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading manifest {}", path.display()))?;
    let rows: Vec<Row> = if matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("jsonl" | "json")
    ) {
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .enumerate()
            .map(|(i, l)| {
                serde_json::from_str(l).with_context(|| format!("manifest line {}", i + 1))
            })
            .collect::<Result<_>>()?
    } else {
        csv::Reader::from_reader(text.as_bytes())
            .deserialize()
            .collect::<Result<_, _>>()
            .context("parsing manifest CSV")?
    };
    ensure!(!rows.is_empty(), "manifest {} has no rows", path.display());
    for r in &rows {
        label_index(&r.label).with_context(|| format!("row {}:{}", r.repo, r.path))?;
    }
    Ok(rows)
}

fn label_index(label: &str) -> Result<usize> {
    REGIMES
        .iter()
        .position(|r| *r == label)
        .with_context(|| format!("label must be one of {REGIMES:?}, got {label:?}"))
}

/// Extracts per-file features repo by repo (cross-file domains see only the manifest files of that repo).
pub fn featurize(manifest: &Path, rows: &[Row], model: &Model) -> Result<Vec<Featurized>> {
    let base = manifest.parent().unwrap_or(Path::new("."));
    let mut by_repo: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_repo.entry(r.repo.as_str()).or_default().push(i);
    }
    // Walking history dominates the cost, so it runs for all repos in parallel up front.
    let contexts: HashMap<&str, RepoContext> = by_repo
        .par_iter()
        .map(|(repo, idx)| {
            let first = base.join(&rows[idx[0]].path);
            let git = open_git(first.parent().context("file has no directory")?, 300)?
                .with_context(|| {
                    format!("repo {repo}: no git history next to {}", first.display())
                })?;
            Ok((*repo, RepoContext::from_kinematics(&git.history.kinematics)))
        })
        .collect::<Result<_>>()?;
    let mut out = vec![];
    let mut skipped = 0;
    for (repo, idx) in by_repo {
        let sources = idx
            .iter()
            .map(|i| {
                let p = base.join(&rows[*i].path);
                Ok(SourceFile {
                    path: rows[*i].path.replace('\\', "/"),
                    content: std::fs::read_to_string(&p)
                        .with_context(|| format!("repo {repo}: reading {}", p.display()))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let a = analyze_sources(sources, vec![], model, contexts[repo])
            .with_context(|| format!("repo {repo}"))?;
        let by_path: HashMap<&str, usize> = a
            .parsed
            .iter()
            .enumerate()
            .map(|(i, p)| (p.path.as_str(), i))
            .collect();
        for i in idx {
            match by_path.get(rows[i].path.replace('\\', "/").as_str()) {
                Some(k) => out.push(Featurized {
                    row: i,
                    vector: a.features.files[*k].vector(),
                    probs: a.predictions[*k].probs,
                }),
                None => skipped += 1,
            }
        }
        for s in &a.skipped {
            eprintln!("skipped {repo}/{}: {}", s.path, s.reason);
        }
    }
    if skipped > 0 {
        eprintln!("{skipped} manifest rows were skipped (see messages above)");
    }
    out.sort_by_key(|f| f.row); // repos are processed grouped; callers expect manifest order
    ensure!(!out.is_empty(), "no manifest rows could be featurized");
    Ok(out)
}

pub fn train(manifest: &Path, out_model: &Path) -> Result<String> {
    let rows = read(manifest)?;
    let feats = featurize(manifest, &rows, &default_model())?;
    let train_rows: Vec<TrainRow> = feats
        .into_iter()
        .map(|f| {
            Ok(TrainRow {
                x: f.vector,
                label: label_index(&rows[f.row].label)?,
                group: rows[f.row].repo.clone(),
            })
        })
        .collect::<Result<_>>()?;
    let model = default_model().train(&train_rows, &TrainConfig::default())?;
    model.save(out_model)?;
    let repos = train_rows
        .iter()
        .map(|r| r.group.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    Ok(format!(
        "trained on {} files from {repos} repositories; temperature {:.3}; model written to {}",
        train_rows.len(),
        model.temperature,
        out_model.display()
    ))
}

pub fn predict(manifest: &Path, model_path: &Path, out: &Path) -> Result<usize> {
    let model = Model::load(model_path)?;
    let rows = read(manifest)?;
    let feats = featurize(manifest, &rows, &model)?;
    let mut w = std::io::BufWriter::new(
        std::fs::File::create(out).with_context(|| format!("creating {}", out.display()))?,
    );
    for f in &feats {
        let r = &rows[f.row];
        let line = serde_json::json!({
            "repo": r.repo, "path": r.path, "label": r.label, "language": r.language, "generator": r.generator,
            "p_human": f.probs[0], "p_ai_generated": f.probs[1], "p_hybrid": f.probs[2],
            "features": FEATURE_NAMES.iter().zip(&f.vector).collect::<std::collections::BTreeMap<_, _>>(),
        });
        writeln!(w, "{line}")?;
    }
    w.flush()?;
    if feats.len() != rows.len() {
        bail!(
            "{} of {} manifest rows were not scored; predictions written for the rest",
            rows.len() - feats.len(),
            rows.len()
        );
    }
    Ok(feats.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn featurized_rows_follow_manifest_order_across_repos() {
        let d = tempfile::tempdir().unwrap();
        repolens_features::git::testutil::commit(
            d.path(),
            &[
                ("a.py", "def a():\n    return 1\n"),
                ("b.py", "def b():\n    return 2\n"),
            ],
            "init",
            1_700_000_000,
        );
        let m = d.path().join("m.csv");
        // Interleaved repos: rows 0 and 2 belong to repo z, row 1 to repo a.
        std::fs::write(
            &m,
            "repo,path,label\nz,a.py,human\na,b.py,human\nz,b.py,human\n",
        )
        .unwrap();
        let rows = read(&m).unwrap();
        let rows_idx: Vec<usize> = featurize(&m, &rows, &crate::prior::default_model())
            .unwrap()
            .iter()
            .map(|f| f.row)
            .collect();
        assert_eq!(rows_idx, [0, 1, 2]);
    }

    #[test]
    fn rejects_bad_labels_and_reads_both_formats() {
        let d = tempfile::tempdir().unwrap();
        let csv = d.path().join("m.csv");
        std::fs::write(&csv, "repo,path,label\nr1,a.py,human\n").unwrap();
        assert_eq!(read(&csv).unwrap()[0].label, "human");
        let jl = d.path().join("m.jsonl");
        std::fs::write(
            &jl,
            "{\"repo\":\"r\",\"path\":\"a.py\",\"label\":\"hybrid\",\"generator\":\"x\"}\n",
        )
        .unwrap();
        assert_eq!(read(&jl).unwrap()[0].generator.as_deref(), Some("x"));
        std::fs::write(&csv, "repo,path,label\nr1,a.py,robot\n").unwrap();
        assert!(read(&csv).is_err());
        std::fs::write(&csv, "repo,path,label\n").unwrap();
        assert!(read(&csv).is_err());
    }
}
