//! Per-function attribution: each function is re-parsed as a standalone file and scored by the
//! file-level model. Cross-file features (clone fraction, orphan ratio) are taken from the
//! containing file, because a lone function has no cross-file context.

use anyhow::Result;
use repolens_core_parser::{ParsedFile, parse};
use repolens_features::{FileFeatures, extract, redundancy::CloneParams};
use repolens_stats::Model;
use serde::Serialize;

/// Shorter functions have too few tokens for stable style features.
pub const MIN_LINES: usize = 8;

#[derive(Serialize)]
pub struct FunctionScore {
    pub path: String,
    pub name: String,
    pub start_line: usize,
    pub end_line: usize,
    pub p_human: f64,
    pub p_ai_generated: f64,
    pub p_hybrid: f64,
}

fn dedented_lines(f: &ParsedFile, start: usize, end: usize) -> String {
    let lines: Vec<&str> = f
        .source
        .lines()
        .skip(start - 1)
        .take(end - start + 1)
        .collect();
    let indent = lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.len() - l.trim_start().len())
        .min()
        .unwrap_or(0);
    lines
        .iter()
        .map(|l| l.get(indent..).unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// Scores every function of at least `MIN_LINES` lines; sorted by descending P(AI).
/// Functions that do not parse in isolation (e.g. a method needing its class) are skipped.
pub fn score(
    parsed: &[ParsedFile],
    file_features: &[FileFeatures],
    model: &Model,
) -> Result<Vec<FunctionScore>> {
    let mut out = vec![];
    for (f, ff) in parsed.iter().zip(file_features) {
        for func in f.funcs.iter().filter(|x| x.lines() >= MIN_LINES) {
            let text = dedented_lines(f, func.start_line, func.end_line);
            let Ok(p) = parse(f.lang, &f.path, text) else {
                continue;
            };
            if p.counts.iter().sum::<f64>() == 0.0 {
                continue;
            }
            let Ok(mut feats) = extract(&[p], &CloneParams::default(), ff.context) else {
                continue;
            };
            let mut own = feats.files.remove(0);
            own.clone_fraction = ff.clone_fraction;
            own.topology.orphan_ratio = ff.topology.orphan_ratio;
            let pred = model.predict(&own.vector())?;
            out.push(FunctionScore {
                path: f.path.clone(),
                name: func.name.clone(),
                start_line: func.start_line,
                end_line: func.end_line,
                p_human: pred.probs[0],
                p_ai_generated: pred.probs[1],
                p_hybrid: pred.probs[2],
            });
        }
    }
    out.sort_by(|a, b| {
        b.p_ai_generated
            .total_cmp(&a.p_ai_generated)
            .then_with(|| a.path.cmp(&b.path))
            .then(a.start_line.cmp(&b.start_line))
    });
    Ok(out)
}
