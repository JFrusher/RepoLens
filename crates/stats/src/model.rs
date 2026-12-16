//! Archetype model: NMF mixture weights -> softmax regime classifier with temperature calibration.

use crate::nmf;
use anyhow::{Context, Result, ensure};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const REGIMES: [&str; 3] = ["human", "ai_generated", "hybrid"];
const MODEL_VERSION: u32 = 3;
const INFER_ITERS: usize = 300;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub version: u32,
    /// `prior` (hand-set, uncalibrated) or `trained`.
    pub kind: String,
    pub feature_names: Vec<String>,
    pub archetypes: Vec<String>,
    /// Per-feature divisor mapping raw features into [0, 1] before factorisation.
    pub scale: Vec<f64>,
    /// Archetype matrix, `k x n`, in normalised feature units.
    pub h: Vec<Vec<f64>>,
    /// Classifier weights, `(k + n) x 3`: rows are archetype weights then features, columns `REGIMES`.
    pub coef: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
    pub temperature: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Prediction {
    /// Mixture weights over archetypes, summing to one.
    pub weights: Vec<f64>,
    /// `[p_human, p_ai_generated, p_hybrid]`.
    pub probs: [f64; 3],
    /// `||x - wH|| / ||x||`: how poorly the archetypes explain this file.
    pub residual: f64,
}

pub struct TrainRow {
    pub x: Vec<f64>,
    /// Index into `REGIMES`.
    pub label: usize,
    /// Repository id; used so calibration data never shares a repository with classifier fitting data.
    pub group: String,
}

pub struct TrainConfig {
    pub nmf_iters: usize,
    pub lr: f64,
    pub epochs: usize,
    pub l2: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            nmf_iters: 300,
            lr: 0.5,
            epochs: 2000,
            l2: 1e-2,
        }
    }
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// Classifier input: archetype weights followed by the normalised features.
fn design(weights: &[f64], xn: &[f64]) -> Vec<f64> {
    weights.iter().chain(xn).copied().collect()
}

fn logits(coef: &[Vec<f64>], bias: &[f64], input: &[f64]) -> Vec<f64> {
    (0..3)
        .map(|c| input.iter().zip(coef).map(|(v, r)| v * r[c]).sum::<f64>() + bias[c])
        .collect()
}

fn to_matrix(rows: &[Vec<f64>]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

impl Model {
    pub fn new_prior(
        feature_names: Vec<String>,
        archetypes: Vec<String>,
        h: Vec<Vec<f64>>,
        archetype_coef: Vec<Vec<f64>>,
        bias: Vec<f64>,
    ) -> Result<Self> {
        // The prior reads archetype weights only; its feature rows are zero until training.
        let mut coef = archetype_coef;
        coef.extend(vec![vec![0.0; 3]; feature_names.len()]);
        let m = Model {
            version: MODEL_VERSION,
            kind: "prior".into(),
            scale: vec![1.0; feature_names.len()],
            feature_names,
            archetypes,
            h,
            coef,
            bias,
            temperature: 1.0,
        };
        m.validate()?;
        Ok(m)
    }

    fn validate(&self) -> Result<()> {
        let (k, n) = (self.archetypes.len(), self.feature_names.len());
        ensure!(
            self.version == MODEL_VERSION,
            "unsupported model version {}",
            self.version
        );
        ensure!(
            self.h.len() == k && self.h.iter().all(|r| r.len() == n),
            "archetype matrix must be {k} x {n}"
        );
        ensure!(
            self.coef.len() == k + n
                && self.coef.iter().all(|r| r.len() == 3)
                && self.bias.len() == 3,
            "classifier must be {} x 3 (archetype weights, then features)",
            k + n
        );
        ensure!(
            self.scale.len() == n && self.scale.iter().all(|s| *s > 0.0),
            "invalid feature scale"
        );
        ensure!(self.temperature > 0.0, "temperature must be positive");
        Ok(())
    }

    fn normalise(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.scale)
            .map(|(v, s)| (v / s).clamp(0.0, 1.0))
            .collect()
    }

    pub fn predict(&self, x: &[f64]) -> Result<Prediction> {
        ensure!(
            x.len() == self.feature_names.len(),
            "expected {} features, got {}",
            self.feature_names.len(),
            x.len()
        );
        ensure!(x.iter().all(|v| v.is_finite()), "non-finite feature value");
        let xn = self.normalise(x);
        let w = nmf::infer_weights(&to_matrix(&self.h), &xn, INFER_ITERS);
        let total: f64 = w.iter().sum();
        ensure!(
            total > 0.0,
            "feature vector is not explained by any archetype (all-zero input?)"
        );
        let weights: Vec<f64> = w.iter().map(|v| v / total).collect();
        let recon = &nalgebra::RowDVector::from_row_slice(&w) * to_matrix(&self.h);
        let err: f64 = xn
            .iter()
            .zip(recon.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let norm: f64 = xn.iter().map(|v| v * v).sum::<f64>().sqrt();
        let logits: Vec<f64> = logits(&self.coef, &self.bias, &design(&weights, &xn))
            .into_iter()
            .map(|l| l / self.temperature)
            .collect();
        let p = softmax(&logits);
        Ok(Prediction {
            weights,
            probs: [p[0], p[1], p[2]],
            residual: err / norm.max(1e-12),
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("writing model {}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let m: Model = serde_json::from_str(
            &std::fs::read_to_string(path)
                .with_context(|| format!("reading model {}", path.display()))?,
        )
        .with_context(|| format!("parsing model {}", path.display()))?;
        m.validate()?;
        Ok(m)
    }

    /// Fits archetypes (unsupervised NMF, anchored at `self.h`), the classifier on repositories not
    /// held out for calibration, and the temperature on the held-out repositories.
    ///
    /// Within each regime, repositories are sorted and every fourth one (index % 4 == 1) is the
    /// calibration split, so every regime with at least 2 repositories is represented in it.
    pub fn train(&self, rows: &[TrainRow], cfg: &TrainConfig) -> Result<Model> {
        ensure!(
            rows.iter()
                .all(|r| r.x.len() == self.feature_names.len() && r.label < 3),
            "malformed training row"
        );
        let mut groups: Vec<&str> = rows.iter().map(|r| r.group.as_str()).collect();
        groups.sort_unstable();
        groups.dedup();
        ensure!(
            groups.len() >= 4,
            "training needs at least 4 repositories (got {}) so a calibration split exists",
            groups.len()
        );
        for (c, name) in REGIMES.iter().enumerate() {
            ensure!(
                rows.iter().any(|r| r.label == c),
                "no training rows for regime {name}"
            );
        }
        let calib_groups: Vec<&str> = (0..REGIMES.len())
            .flat_map(|c| {
                let mut g: Vec<&str> = rows
                    .iter()
                    .filter(|r| r.label == c)
                    .map(|r| r.group.as_str())
                    .collect();
                g.sort_unstable();
                g.dedup();
                g.into_iter()
                    .enumerate()
                    .filter(|(i, _)| i % 4 == 1)
                    .map(|(_, g)| g)
                    .collect::<Vec<_>>()
            })
            .collect();
        let is_calib = |r: &TrainRow| calib_groups.contains(&r.group.as_str());

        let mut model = self.clone();
        model.scale = (0..model.feature_names.len())
            .map(|j| rows.iter().map(|r| r.x[j]).fold(0.0, f64::max))
            .map(|m| if m < 1e-9 { 1.0 } else { m })
            .collect();
        let xs: Vec<Vec<f64>> = rows.iter().map(|r| model.normalise(&r.x)).collect();
        let h0 = DMatrix::from_fn(self.h.len(), self.h[0].len(), |k, j| {
            self.h[k][j] / model.scale[j]
        });
        let fit = nmf::fit(&to_matrix(&xs), &h0, cfg.nmf_iters)?;
        model.h = (0..fit.h.nrows())
            .map(|k| fit.h.row(k).iter().copied().collect())
            .collect();

        let ws: Vec<Vec<f64>> = (0..rows.len())
            .map(|i| {
                let w = nmf::infer_weights(&fit.h, &xs[i], INFER_ITERS);
                let t: f64 = w.iter().sum::<f64>().max(1e-12);
                design(&w.iter().map(|v| v / t).collect::<Vec<_>>(), &xs[i])
            })
            .collect();
        let (fit_idx, cal_idx): (Vec<usize>, Vec<usize>) =
            (0..rows.len()).partition(|i| !is_calib(&rows[*i]));
        for (name, idx) in [("fitting", &fit_idx), ("calibration", &cal_idx)] {
            for (c, regime) in REGIMES.iter().enumerate() {
                ensure!(
                    idx.iter().any(|i| rows[*i].label == c),
                    "{name} split has no {regime} rows; add more repositories"
                );
            }
        }
        let (mut coef, mut bias) = (self.coef.clone(), self.bias.clone());
        let n_fit = fit_idx.len() as f64;
        let class_w: Vec<f64> = (0..3)
            .map(|c| n_fit / (3.0 * fit_idx.iter().filter(|i| rows[**i].label == c).count() as f64))
            .collect();
        for _ in 0..cfg.epochs {
            let mut g_coef = vec![vec![0.0; 3]; coef.len()];
            let mut g_bias = [0.0; 3];
            for &i in &fit_idx {
                let p = softmax(&logits(&coef, &bias, &ws[i]));
                for c in 0..3 {
                    let err = (p[c] - f64::from(u8::from(c == rows[i].label)))
                        * class_w[rows[i].label]
                        / n_fit;
                    g_bias[c] += err;
                    for (k, w) in ws[i].iter().enumerate() {
                        g_coef[k][c] += err * w;
                    }
                }
            }
            for k in 0..coef.len() {
                for c in 0..3 {
                    coef[k][c] -= cfg.lr * (g_coef[k][c] + cfg.l2 * coef[k][c]);
                }
            }
            for c in 0..3 {
                bias[c] -= cfg.lr * g_bias[c];
            }
        }
        (model.coef, model.bias) = (coef, bias);

        // Temperature scaling on repositories the classifier never saw.
        let nll = |t: f64| -> f64 {
            cal_idx
                .iter()
                .map(|&i| {
                    let z: Vec<f64> = logits(&model.coef, &model.bias, &ws[i])
                        .into_iter()
                        .map(|l| l / t)
                        .collect();
                    -softmax(&z)[rows[i].label].max(1e-12).ln()
                })
                .sum::<f64>()
                / cal_idx.len() as f64
        };
        model.temperature = (0..=200)
            .map(|s| 0.25 * 32f64.powf(f64::from(s) / 200.0))
            .min_by(|a, b| nll(*a).total_cmp(&nll(*b)))
            .expect("grid is non-empty");
        model.kind = "trained".into();
        model.validate()?;
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prior() -> Model {
        let h = vec![
            vec![1.0, 0.0, 0.1],
            vec![0.0, 1.0, 0.1],
            vec![0.1, 0.1, 1.0],
        ];
        let coef = vec![
            vec![2.0, -1.0, 0.0],
            vec![-1.0, 2.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        Model::new_prior(
            vec!["a".into(), "b".into(), "c".into()],
            vec!["h".into(), "ai".into(), "mix".into()],
            h,
            coef,
            vec![0.0; 3],
        )
        .unwrap()
    }

    fn rows() -> Vec<TrainRow> {
        let mut seed = 7u64;
        let mut noise = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.1
        };
        (0..16)
            .flat_map(|g| (0..3).map(move |label| (g, label)))
            .map(|(g, label)| {
                let mut x = [0.1; 3];
                x[label] = 0.9;
                TrainRow {
                    x: x.iter().map(|v| (v + noise()).clamp(0.0, 1.0)).collect(),
                    label,
                    group: format!("r{g:02}"),
                }
            })
            .collect()
    }

    #[test]
    fn predictions_are_distributions() {
        let p = prior().predict(&[0.9, 0.1, 0.1]).unwrap();
        assert!(
            (p.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12
                && (p.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12
        );
        assert!(p.probs[0] > p.probs[1]);
        assert!(prior().predict(&[0.0; 3]).is_err());
        assert!(prior().predict(&[0.5; 2]).is_err());
    }

    #[test]
    fn training_separates_regimes_and_roundtrips() {
        let rows = rows();
        let m = prior().train(&rows, &TrainConfig::default()).unwrap();
        assert_eq!(m.kind, "trained");
        let correct = rows
            .iter()
            .filter(|r| {
                let p = m.predict(&r.x).unwrap().probs;
                (0..3).max_by(|a, b| p[*a].total_cmp(&p[*b])) == Some(r.label)
            })
            .count();
        assert!(
            correct as f64 / rows.len() as f64 > 0.95,
            "accuracy {correct}/{}",
            rows.len()
        );
        let path = std::env::temp_dir().join(format!("repolens-model-{}.json", std::process::id()));
        m.save(&path).unwrap();
        let back = Model::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            m.predict(&rows[4].x).unwrap().probs,
            back.predict(&rows[4].x).unwrap().probs
        );
    }

    #[test]
    fn too_few_repositories_is_an_error() {
        let few: Vec<TrainRow> = rows()
            .into_iter()
            .filter(|r| r.group.as_str() < "r03")
            .collect();
        assert!(prior().train(&few, &TrainConfig::default()).is_err());
    }
}
