//! Per-file intrinsic features: composition, guards, error handling, comment alignment, ABC, variance.

use crate::naming;
use anyhow::{Result, ensure};
use repolens_core_parser::{FuncInfo, GUARD, LOGIC, ParsedFile};
use serde::Serialize;

/// Callee names that are security-sensitive sinks when matched on the whole expression.
const SINKS_FULL: &[&str] = &[
    "pickle.loads",
    "yaml.load",
    "os.system",
    "os.popen",
    "subprocess.call",
    "subprocess.run",
    "subprocess.Popen",
    "child_process.exec",
    "Runtime.getRuntime().exec",
];
/// Callee names that are sinks when matched on the last path segment.
const SINKS_LAST: &[&str] = &[
    "eval",
    "exec",
    "execSync",
    "system",
    "popen",
    "strcpy",
    "strcat",
    "sprintf",
    "gets",
    "innerHTML",
    "dangerouslySetInnerHTML",
];

/// Glue orchestrator: high fan-out, (almost) no real decisions, little arithmetic, mostly calls
/// rather than assignments. Guards and handlers are defensive wrappers, not decisions, so they are
/// subtracted from the condition count; arithmetic-heavy straight-line code is computation, not glue.
const GLUE_MIN_CALLS: u32 = 3;
const GLUE_MAX_DECISIONS: u32 = 1;

#[derive(Debug, Clone, Serialize)]
pub struct Intrinsic {
    pub proportions: [f64; 6],
    pub guard_to_logic: f64,
    pub n_functions: usize,
    /// Fraction of functions containing explicit error handling.
    pub error_wrap_rate: f64,
    /// Uniform-wrapping score `p * (1 - H2(p))` with `p = error_wrap_rate`: 1 when every function wraps
    /// errors, 0 for happy-path-only files and for a bimodal mix (half wrap, half do not).
    pub error_uniformity: f64,
    /// Spearman rho between per-function comment density and cognitive complexity (0 when undefined).
    pub comment_complexity_spearman: f64,
    /// Mutual information (bits) between tercile-binned comment density and complexity.
    pub comment_complexity_mi: f64,
    pub abc_mean_magnitude: f64,
    pub glue_prevalence: f64,
    pub naming_entropy_bits: f64,
    pub naming_entropy_norm: f64,
    pub halstead_cv: f64,
    pub nesting_var: f64,
    pub line_length_cv: f64,
    pub max_cognitive: u32,
    pub mean_cyclomatic: f64,
    pub sink_calls: usize,
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

fn variance(xs: &[f64]) -> f64 {
    let m = mean(xs);
    mean(&xs.iter().map(|x| (x - m).powi(2)).collect::<Vec<_>>())
}

/// Coefficient of variation; zero for fewer than two values or a zero mean.
pub fn cv(xs: &[f64]) -> f64 {
    let m = mean(xs);
    if xs.len() < 2 || m == 0.0 {
        0.0
    } else {
        variance(xs).sqrt() / m
    }
}

fn ranks(xs: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|a, b| xs[*a].total_cmp(&xs[*b]));
    let mut r = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && xs[idx[j + 1]] == xs[idx[i]] {
            j += 1;
        }
        for k in i..=j {
            r[idx[k]] = (i + j) as f64 / 2.0;
        }
        i = j + 1;
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let (va, vb): (f64, f64) = (
        a.iter().map(|x| (x - ma).powi(2)).sum(),
        b.iter().map(|y| (y - mb).powi(2)).sum(),
    );
    if va == 0.0 || vb == 0.0 {
        0.0
    } else {
        cov / (va * vb).sqrt()
    }
}

/// Spearman rank correlation; 0 for fewer than three points or a constant series.
pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    if a.len() < 3 {
        0.0
    } else {
        pearson(&ranks(a), &ranks(b))
    }
}

/// Mutual information in bits between rank-binned series; 0 for fewer than six points.
pub fn rank_mutual_information(a: &[f64], b: &[f64], bins: usize) -> f64 {
    let n = a.len();
    if n < 6 {
        return 0.0;
    }
    let bin = |r: f64| ((r * bins as f64 / n as f64) as usize).min(bins - 1);
    let (ra, rb) = (ranks(a), ranks(b));
    let mut joint = vec![vec![0.0; bins]; bins];
    for i in 0..n {
        joint[bin(ra[i])][bin(rb[i])] += 1.0 / n as f64;
    }
    let px: Vec<f64> = joint.iter().map(|r| r.iter().sum()).collect();
    let py: Vec<f64> = (0..bins)
        .map(|j| joint.iter().map(|r| r[j]).sum())
        .collect();
    (0..bins)
        .flat_map(|i| (0..bins).map(move |j| (i, j)))
        .filter(|(i, j)| joint[*i][*j] > 0.0)
        .map(|(i, j)| joint[i][j] * (joint[i][j] / (px[i] * py[j])).log2())
        .sum()
}

fn binary_entropy(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        0.0
    } else {
        -p * p.log2() - (1.0 - p) * (1.0 - p).log2()
    }
}

fn is_glue(f: &FuncInfo) -> bool {
    f.calls >= GLUE_MIN_CALLS
        && f.conditions.saturating_sub(f.guards) <= GLUE_MAX_DECISIONS
        && f.arith * 2 <= f.calls
        && f.assignments <= f.calls
}

fn is_sink(callee: &str) -> bool {
    SINKS_FULL.contains(&callee)
        || SINKS_LAST.contains(&callee.rsplit(['.', ':', '>']).next().unwrap_or(callee))
}

pub fn intrinsic(f: &ParsedFile) -> Result<Intrinsic> {
    let total: f64 = f.counts.iter().sum();
    ensure!(total > 0.0, "{} has no tokens", f.path);
    let proportions: [f64; 6] = std::array::from_fn(|i| f.counts[i] / total);
    let fs = &f.funcs;
    let n = fs.len();
    let nf = n.max(1) as f64;

    let wrap_rate = fs.iter().filter(|x| x.has_error_handling).count() as f64 / nf;
    let density: Vec<f64> = fs
        .iter()
        .map(|x| f64::from(x.comment_lines) / x.lines() as f64)
        .collect();
    let cognitive: Vec<f64> = fs.iter().map(|x| f64::from(x.cognitive)).collect();
    let abc: Vec<f64> = fs
        .iter()
        .map(|x| {
            (f64::from(x.assignments).powi(2)
                + f64::from(x.calls).powi(2)
                + f64::from(x.conditions).powi(2))
            .sqrt()
        })
        .collect();
    let ids: Vec<String> = f
        .defs
        .iter()
        .filter(|d| d.chars().count() >= 2 && !d.starts_with("__"))
        .cloned()
        .collect();
    let (h, hn) = naming::template_entropy(&ids);
    let line_lengths: Vec<f64> = f.line_lengths.iter().map(|l| f64::from(*l)).collect();

    Ok(Intrinsic {
        proportions,
        guard_to_logic: f.counts[GUARD] / f.counts[LOGIC].max(1.0),
        n_functions: n,
        error_wrap_rate: wrap_rate,
        error_uniformity: if n < 2 {
            0.0
        } else {
            wrap_rate * (1.0 - binary_entropy(wrap_rate))
        },
        comment_complexity_spearman: spearman(&density, &cognitive),
        comment_complexity_mi: rank_mutual_information(&density, &cognitive, 3),
        abc_mean_magnitude: mean(&abc),
        glue_prevalence: fs.iter().filter(|x| is_glue(x)).count() as f64 / nf,
        naming_entropy_bits: h,
        naming_entropy_norm: hn,
        halstead_cv: cv(&fs.iter().map(|x| x.halstead_volume).collect::<Vec<_>>()),
        nesting_var: if n < 2 {
            0.0
        } else {
            variance(
                &fs.iter()
                    .map(|x| f64::from(x.max_nesting))
                    .collect::<Vec<_>>(),
            )
        },
        line_length_cv: cv(&line_lengths),
        max_cognitive: fs.iter().map(|x| x.cognitive).max().unwrap_or(0),
        mean_cyclomatic: mean(
            &fs.iter()
                .map(|x| f64::from(x.cyclomatic))
                .collect::<Vec<_>>(),
        ),
        sink_calls: fs
            .iter()
            .flat_map(|x| &x.callees)
            .chain(&f.module_callees)
            .filter(|c| is_sink(c))
            .count(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spearman_and_mi_behave() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!((spearman(&a, &a) - 1.0).abs() < 1e-12);
        assert!((spearman(&a, &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
        assert_eq!(spearman(&a, &[1.0; 6]), 0.0);
        assert!(rank_mutual_information(&a, &a, 3) > 1.4); // log2(3) = 1.585 for perfect association
        assert_eq!(rank_mutual_information(&a, &[1.0; 6], 3), 0.0);
    }

    #[test]
    fn uniform_wrapping_is_asymmetric() {
        let score = |p: f64| p * (1.0 - binary_entropy(p));
        assert_eq!((score(0.0), score(1.0)), (0.0, 1.0));
        assert!(score(0.5) < 1e-12 && score(0.9) > score(0.7));
    }

    #[test]
    fn sink_matching() {
        assert!(
            is_sink("eval")
                && is_sink("os.system")
                && is_sink("self.exec")
                && is_sink("subprocess.run")
        );
        assert!(!is_sink("json.loads") && !is_sink("helper"));
    }
}
