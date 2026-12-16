//! Aitchison geometry on the simplex: closure, zero replacement, CLR and SBP-based ILR.

use anyhow::{Result, bail, ensure};
use nalgebra::DMatrix;

/// Rescales a non-negative vector to sum to one.
pub fn closure(x: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        x.iter().all(|v| v.is_finite() && *v >= 0.0),
        "composition must be finite and non-negative: {x:?}"
    );
    let s: f64 = x.iter().sum();
    ensure!(s > 0.0, "composition sums to zero");
    Ok(x.iter().map(|v| v / s).collect())
}

/// Multiplicative zero replacement (Martín-Fernández et al. 2003): every zero becomes `delta`, every
/// other part is shrunk by the common factor `1 - delta * n_zeros`, so ratios among non-zero parts
/// are preserved exactly and the result stays closed.
pub fn multiplicative_replace(x: &[f64], delta: f64) -> Result<Vec<f64>> {
    let x = closure(x)?;
    let zeros = x.iter().filter(|v| **v == 0.0).count() as f64;
    ensure!(
        delta > 0.0 && delta * zeros < 1.0,
        "delta {delta} too large for {zeros} zero parts"
    );
    let shrink = 1.0 - delta * zeros;
    Ok(x.iter()
        .map(|v| if *v == 0.0 { delta } else { v * shrink })
        .collect())
}

/// Detection-limit style delta for a composition built from `total` counted tokens.
pub fn delta_for_total(total: f64) -> f64 {
    (0.65 / total.max(1.0)).clamp(1e-6, 1e-2)
}

/// Centred log-ratio; the input must be strictly positive.
pub fn clr(x: &[f64]) -> Vec<f64> {
    let logs: Vec<f64> = x.iter().map(|v| v.ln()).collect();
    let m = logs.iter().sum::<f64>() / logs.len() as f64;
    logs.iter().map(|l| l - m).collect()
}

pub fn aitchison_distance(a: &[f64], b: &[f64]) -> f64 {
    clr(a)
        .iter()
        .zip(clr(b))
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Closed geometric mean (Aitchison centre) of strictly positive compositions with optional weights.
pub fn center(rows: &[Vec<f64>], weights: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        !rows.is_empty() && rows.len() == weights.len(),
        "need one weight per composition"
    );
    let wsum: f64 = weights.iter().sum();
    ensure!(wsum > 0.0, "weights sum to zero");
    let d = rows[0].len();
    let mut acc = vec![0.0; d];
    for (r, w) in rows.iter().zip(weights) {
        for (a, v) in acc.iter_mut().zip(r) {
            *a += w * v.ln() / wsum;
        }
    }
    closure(&acc.iter().map(|l| l.exp()).collect::<Vec<_>>())
}

/// Sequential binary partition and its orthonormal ILR basis `Psi` ((D-1) x D).
#[derive(Clone, Debug)]
pub struct Sbp {
    basis: DMatrix<f64>,
}

impl Sbp {
    /// `signs[k][j]` is +1/-1 for parts in the numerator/denominator of balance `k`, 0 if absent.
    /// The construction is validated by checking `Psi Psi^T = I`, which only holds for a valid SBP.
    pub fn new(signs: &[Vec<i8>]) -> Result<Self> {
        ensure!(!signs.is_empty(), "empty partition");
        let d = signs[0].len();
        ensure!(
            signs.len() == d - 1 && signs.iter().all(|r| r.len() == d),
            "an SBP of {d} parts needs {} rows of {d} signs",
            d - 1
        );
        let mut basis = DMatrix::zeros(d - 1, d);
        for (k, row) in signs.iter().enumerate() {
            let r = row.iter().filter(|s| **s == 1).count() as f64;
            let s = row.iter().filter(|s| **s == -1).count() as f64;
            ensure!(r > 0.0 && s > 0.0, "balance {k} needs both + and - parts");
            for (j, sg) in row.iter().enumerate() {
                basis[(k, j)] = match sg {
                    1 => (s / (r * (r + s))).sqrt(),
                    -1 => -(r / (s * (r + s))).sqrt(),
                    0 => 0.0,
                    other => bail!("sign must be -1, 0 or 1, got {other}"),
                };
            }
        }
        let gram = &basis * basis.transpose();
        ensure!(
            (gram - DMatrix::identity(d - 1, d - 1)).amax() < 1e-9,
            "signs do not form a valid sequential binary partition"
        );
        Ok(Sbp { basis })
    }

    /// Part 1 vs the rest, then part 2 vs the rest, ... (Helmert-type basis).
    pub fn sequential(d: usize) -> Self {
        let signs: Vec<Vec<i8>> = (0..d - 1)
            .map(|k| {
                (0..d)
                    .map(|j| {
                        if j == k {
                            1
                        } else if j > k {
                            -1
                        } else {
                            0
                        }
                    })
                    .collect()
            })
            .collect();
        Sbp::new(&signs).expect("sequential partition is always valid")
    }

    /// Interpretable partition of `[logic, boilerplate, guard, comment, literal, import]`:
    /// executable vs scaffolding, logic vs guard, structural vs prose-like, boilerplate vs import, comment vs literal.
    pub fn repolens() -> Self {
        Sbp::new(&[
            vec![1, -1, 1, -1, -1, -1],
            vec![1, 0, -1, 0, 0, 0],
            vec![0, 1, 0, -1, -1, 1],
            vec![0, 1, 0, 0, 0, -1],
            vec![0, 0, 0, 1, -1, 0],
        ])
        .expect("built-in partition is valid")
    }

    pub fn basis(&self) -> &DMatrix<f64> {
        &self.basis
    }

    pub fn parts(&self) -> usize {
        self.basis.ncols()
    }

    /// ILR coordinates of a strictly positive, closed composition.
    pub fn ilr(&self, x: &[f64]) -> Vec<f64> {
        let c = nalgebra::DVector::from_vec(clr(x));
        (&self.basis * c).iter().copied().collect()
    }

    /// Inverse ILR back onto the simplex.
    pub fn inverse(&self, z: &[f64]) -> Vec<f64> {
        let c = self.basis.transpose() * nalgebra::DVector::from_column_slice(z);
        let e: Vec<f64> = c.iter().map(|v| v.exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|v| v / s).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn comp() -> impl Strategy<Value = Vec<f64>> {
        prop::collection::vec(prop_oneof![Just(0.0), 0.0f64..100.0], 6)
            .prop_filter("non-zero", |v| v.iter().sum::<f64>() > 1e-6)
    }

    proptest! {
        #[test]
        fn replacement_is_positive_closed_and_ratio_preserving(x in comp(), delta in 1e-6f64..1e-2) {
            let c = closure(&x).unwrap();
            let r = multiplicative_replace(&x, delta).unwrap();
            prop_assert!(r.iter().all(|v| *v > 0.0));
            prop_assert!((r.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let nz: Vec<usize> = (0..6).filter(|i| c[*i] > 0.0).collect();
            for w in nz.windows(2) {
                prop_assert!((c[w[0]] / c[w[1]] - r[w[0]] / r[w[1]]).abs() < 1e-9 * (1.0 + c[w[0]] / c[w[1]]));
            }
        }

        #[test]
        fn ilr_roundtrip_and_isometry(a in comp(), b in comp()) {
            let (a, b) = (multiplicative_replace(&a, 1e-4).unwrap(), multiplicative_replace(&b, 1e-4).unwrap());
            for sbp in [Sbp::repolens(), Sbp::sequential(6)] {
                let (za, zb) = (sbp.ilr(&a), sbp.ilr(&b));
                prop_assert_eq!(za.len(), 5);
                let back = sbp.inverse(&za);
                for (u, v) in a.iter().zip(&back) { prop_assert!((u - v).abs() < 1e-9); }
                let euclid = za.iter().zip(&zb).map(|(p, q)| (p - q).powi(2)).sum::<f64>().sqrt();
                prop_assert!((euclid - aitchison_distance(&a, &b)).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn basis_is_orthonormal_and_orthogonal_to_ones() {
        for sbp in [Sbp::repolens(), Sbp::sequential(6), Sbp::sequential(3)] {
            let psi = sbp.basis();
            let d = psi.nrows();
            assert!((psi * psi.transpose() - DMatrix::identity(d, d)).amax() < 1e-12);
            assert!((psi * nalgebra::DVector::from_element(psi.ncols(), 1.0)).amax() < 1e-12);
        }
    }

    #[test]
    fn invalid_partition_is_rejected() {
        // Two overlapping balances that are not nested: not an SBP.
        assert!(Sbp::new(&[vec![1, 1, -1], vec![1, -1, 1]]).is_err());
        assert!(closure(&[0.0, 0.0]).is_err());
        assert!(multiplicative_replace(&[0.0, 0.0, 1.0], 0.6).is_err());
    }

    #[test]
    fn center_of_identical_rows_is_the_row() {
        let r = vec![0.2, 0.3, 0.5];
        let c = center(&[r.clone(), r.clone()], &[1.0, 3.0]).unwrap();
        assert!(c.iter().zip(&r).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}
