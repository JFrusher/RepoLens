//! Source collection and the parse -> features -> prediction pipeline.

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use repolens_core_parser::{Lang, ParsedFile, parse};
use repolens_features::{
    RepoContext, RepoFeatures, extract, git::is_excluded, redundancy::CloneParams,
};
use repolens_stats::{Model, Prediction};
use serde::Serialize;
use std::path::Path;

const MAX_FILE_BYTES: usize = 1 << 20;

pub struct SourceFile {
    /// Forward-slash path relative to the analysis root.
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Skipped {
    pub path: String,
    pub reason: String,
}

pub struct Analysis {
    /// Sorted by path; index-aligned with `features.files` and `predictions`.
    pub parsed: Vec<ParsedFile>,
    pub features: RepoFeatures,
    pub predictions: Vec<Prediction>,
    pub skipped: Vec<Skipped>,
}

/// Reads every supported source file below `root`, honouring `.gitignore` and skipping vendored directories.
pub fn collect_dir(root: &Path) -> Result<(Vec<SourceFile>, Vec<Skipped>)> {
    ensure!(root.is_dir(), "{} is not a directory", root.display());
    let (mut out, mut skipped) = (vec![], vec![]);
    for entry in ignore::WalkBuilder::new(root).build() {
        let entry = entry?;
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(root)?
            .to_string_lossy()
            .replace('\\', "/");
        if Lang::from_path(entry.path()).is_none() || is_excluded(&rel) {
            continue;
        }
        match std::fs::read_to_string(entry.path()) {
            Ok(c) if c.len() <= MAX_FILE_BYTES => out.push(SourceFile {
                path: rel,
                content: c,
            }),
            Ok(c) => skipped.push(Skipped {
                path: rel,
                reason: format!("{} bytes exceeds the {MAX_FILE_BYTES} byte limit", c.len()),
            }),
            Err(e) => skipped.push(Skipped {
                path: rel,
                reason: e.to_string(),
            }),
        }
    }
    Ok((out, skipped))
}

pub fn analyze_sources(
    mut sources: Vec<SourceFile>,
    mut skipped: Vec<Skipped>,
    model: &Model,
    context: RepoContext,
) -> Result<Analysis> {
    sources.sort_by(|a, b| a.path.cmp(&b.path));
    if let Some(w) = sources.windows(2).find(|w| w[0].path == w[1].path) {
        bail!("duplicate path {}", w[0].path);
    }
    let results: Vec<(String, Result<ParsedFile>)> = sources
        .into_par_iter()
        .map(|s| {
            let r = Lang::from_path(Path::new(&s.path))
                .with_context(|| format!("{}: unsupported extension", s.path))
                .and_then(|l| parse(l, &s.path, s.content));
            (s.path, r)
        })
        .collect();
    let mut parsed = vec![];
    for (path, r) in results {
        match r {
            Ok(p) if p.counts.iter().sum::<f64>() > 0.0 => parsed.push(p),
            Ok(_) => skipped.push(Skipped {
                path,
                reason: "no tokens".into(),
            }),
            Err(e) => skipped.push(Skipped {
                path,
                reason: format!("{e:#}"),
            }),
        }
    }
    ensure!(
        !parsed.is_empty(),
        "no analysable source files ({} skipped)",
        skipped.len()
    );
    let features = extract(&parsed, &CloneParams::default(), context)?;
    let predictions = features
        .files
        .iter()
        .map(|f| model.predict(&f.vector()).with_context(|| f.path.clone()))
        .collect::<Result<Vec<_>>>()?;
    Ok(Analysis {
        parsed,
        features,
        predictions,
        skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prior::default_model;

    const CTX: RepoContext = RepoContext {
        diff_size_median: 10.0,
        large_commit_fraction: 0.1,
    };

    #[test]
    fn analyzes_directory_and_reports_skips() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("node_modules")).unwrap();
        std::fs::write(dir.path().join("node_modules/x.js"), "function x(){}").unwrap();
        std::fs::write(dir.path().join("a.py"), "def a():\n    return 1\n").unwrap();
        std::fs::write(dir.path().join("empty.py"), "").unwrap();
        std::fs::write(dir.path().join("notes.txt"), "hi").unwrap();
        let (src, sk) = collect_dir(dir.path()).unwrap();
        let a = analyze_sources(src, sk, &default_model(), CTX).unwrap();
        assert_eq!(
            a.parsed.iter().map(|p| p.path.as_str()).collect::<Vec<_>>(),
            ["a.py"]
        );
        assert_eq!(
            a.skipped
                .iter()
                .map(|s| s.path.as_str())
                .collect::<Vec<_>>(),
            ["empty.py"]
        );
        assert!(collect_dir(&dir.path().join("a.py")).is_err());
    }

    #[test]
    fn empty_input_is_an_error() {
        assert!(analyze_sources(vec![], vec![], &default_model(), CTX).is_err());
    }
}
