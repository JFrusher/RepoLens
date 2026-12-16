//! PELT (Killick, Fearnhead & Eckley 2012) with a multivariate normal mean-shift cost.
//!
//! Each dimension is scaled by a robust noise estimate, so the cost of a segment is the sum of
//! squared deviations in noise units and the BIC-style penalty is expressed in the same units.

use anyhow::{Result, ensure};

/// Penalty multiplier: `pen = PENALTY_FACTOR * d * ln(n)`.
const PENALTY_FACTOR: f64 = 2.0;

struct Prefix {
    s1: Vec<Vec<f64>>,
    s2: Vec<Vec<f64>>,
}

impl Prefix {
    fn new(series: &[Vec<f64>], scale: &[f64]) -> Self {
        let d = scale.len();
        let mut s1 = vec![vec![0.0; series.len() + 1]; d];
        let mut s2 = vec![vec![0.0; series.len() + 1]; d];
        for (i, row) in series.iter().enumerate() {
            for k in 0..d {
                let v = row[k] / scale[k];
                s1[k][i + 1] = s1[k][i] + v;
                s2[k][i + 1] = s2[k][i] + v * v;
            }
        }
        Prefix { s1, s2 }
    }

    /// Sum of squared deviations from the segment mean over `[a, b)`.
    fn cost(&self, a: usize, b: usize) -> f64 {
        let n = (b - a) as f64;
        (0..self.s1.len())
            .map(|k| {
                let (s, q) = (self.s1[k][b] - self.s1[k][a], self.s2[k][b] - self.s2[k][a]);
                q - s * s / n
            })
            .sum()
    }
}

/// Exact penalised segmentation. Returns the indices at which a new segment starts.
pub fn pelt(
    series: &[Vec<f64>],
    scale: &[f64],
    penalty: f64,
    min_size: usize,
) -> Result<Vec<usize>> {
    ensure!(min_size >= 1, "min_size must be at least 1");
    ensure!(
        scale.iter().all(|s| *s > 0.0 && s.is_finite()),
        "noise scales must be positive"
    );
    ensure!(
        series.iter().all(|r| r.len() == scale.len()),
        "ragged series"
    );
    let n = series.len();
    if n < 2 * min_size {
        return Ok(vec![]);
    }
    let pre = Prefix::new(series, scale);
    let mut f = vec![f64::INFINITY; n + 1];
    f[0] = -penalty;
    let mut last = vec![0usize; n + 1];
    let mut candidates = vec![0usize];
    for t in min_size..=n {
        let new = t - min_size;
        if new >= min_size {
            candidates.push(new);
        }
        let (mut best, mut arg) = (f64::INFINITY, 0);
        for &s in &candidates {
            let v = f[s] + pre.cost(s, t) + penalty;
            if v < best {
                (best, arg) = (v, s);
            }
        }
        f[t] = best;
        last[t] = arg;
        candidates.retain(|&s| f[s] + pre.cost(s, t) <= f[t]);
    }
    let mut cps = vec![];
    let mut t = n;
    while t > 0 {
        let s = last[t];
        if s > 0 {
            cps.push(s);
        }
        t = s;
    }
    cps.reverse();
    Ok(cps)
}

/// Robust per-dimension noise: MAD of first differences, floored at `floor`.
pub fn noise_scale(series: &[Vec<f64>], floor: f64) -> Vec<f64> {
    let d = series.first().map_or(0, Vec::len);
    (0..d)
        .map(|k| {
            let mut diffs: Vec<f64> = series
                .windows(2)
                .map(|w| (w[1][k] - w[0][k]).abs())
                .collect();
            if diffs.is_empty() {
                return floor;
            }
            diffs.sort_by(f64::total_cmp);
            let mad = diffs[diffs.len() / 2];
            (mad / (std::f64::consts::SQRT_2 * 0.674_5)).max(floor)
        })
        .collect()
}

/// PELT with robust noise scaling and BIC-style penalty. `floor` is the smallest shift scale of interest.
pub fn detect_changes(series: &[Vec<f64>], min_size: usize, floor: f64) -> Result<Vec<usize>> {
    if series.is_empty() {
        return Ok(vec![]);
    }
    let scale = noise_scale(series, floor);
    let penalty = PENALTY_FACTOR * scale.len() as f64 * (series.len() as f64).ln();
    pelt(series, &scale, penalty, min_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn step(n1: usize, n2: usize, a: f64, b: f64) -> Vec<Vec<f64>> {
        (0..n1 + n2)
            .map(|i| {
                let jitter = if i % 2 == 0 { 0.01 } else { -0.01 };
                vec![(if i < n1 { a } else { b }) + jitter, jitter]
            })
            .collect()
    }

    #[test]
    fn finds_planted_shift() {
        assert_eq!(
            detect_changes(&step(8, 8, 0.0, 1.0), 2, 0.05).unwrap(),
            vec![8]
        );
    }

    #[test]
    fn finds_two_shifts() {
        let mut s = step(6, 6, 0.0, 1.0);
        s.extend(step(0, 6, 0.0, -1.0));
        assert_eq!(detect_changes(&s, 2, 0.05).unwrap(), vec![6, 12]);
    }

    #[test]
    fn constant_series_has_no_change() {
        assert!(
            detect_changes(&step(10, 0, 0.3, 0.3), 2, 0.05)
                .unwrap()
                .is_empty()
        );
        assert!(detect_changes(&[], 2, 0.05).unwrap().is_empty());
    }

    #[test]
    fn shift_below_noise_floor_is_ignored() {
        assert!(
            detect_changes(&step(8, 8, 0.0, 0.05), 2, 0.2)
                .unwrap()
                .is_empty()
        );
    }

    proptest! {
        #[test]
        fn change_points_are_ordered_and_respect_min_size(y in prop::collection::vec(-3.0f64..3.0, 4..40), m in 1usize..4) {
            let series: Vec<Vec<f64>> = y.iter().map(|v| vec![*v]).collect();
            let cps = detect_changes(&series, m, 0.1).unwrap();
            let mut prev = 0;
            for c in cps.iter().copied().chain([series.len()]) {
                prop_assert!(c - prev >= m);
                prev = c;
            }
        }
    }
}
