//! Non-negative matrix factorisation with Lee-Seung multiplicative updates (Frobenius loss).

use anyhow::{Result, ensure};
use nalgebra::{DMatrix, RowDVector};

const EPS: f64 = 1e-12;

/// Solves `min_{w >= 0} ||x - w H||^2` for fixed archetypes `H` (k x n); the problem is convex, so
/// the multiplicative iteration converges to the global optimum.
pub fn infer_weights(h: &DMatrix<f64>, x: &[f64], iters: usize) -> Vec<f64> {
    let xr = RowDVector::from_row_slice(x);
    let hht = h * h.transpose();
    let xht = &xr * h.transpose();
    let mut w = RowDVector::from_element(h.nrows(), 1.0 / h.nrows() as f64);
    for _ in 0..iters {
        let denom = (&w * &hht).add_scalar(EPS);
        w = w.component_mul(&xht).component_div(&denom);
    }
    w.iter().copied().collect()
}

pub struct Fit {
    pub w: DMatrix<f64>,
    pub h: DMatrix<f64>,
    /// Squared Frobenius reconstruction error after each iteration.
    pub loss: Vec<f64>,
}

/// Fits `X ~ W H` starting from archetypes `h0`, so factor identities stay anchored to the prior.
pub fn fit(x: &DMatrix<f64>, h0: &DMatrix<f64>, iters: usize) -> Result<Fit> {
    ensure!(
        x.iter().all(|v| v.is_finite() && *v >= 0.0),
        "NMF input must be finite and non-negative"
    );
    ensure!(
        h0.iter().all(|v| *v >= 0.0) && x.ncols() == h0.ncols(),
        "archetype matrix must be non-negative with {} columns",
        x.ncols()
    );
    let mut h = h0.map(|v| v.max(EPS));
    let mut w = DMatrix::zeros(x.nrows(), h.nrows());
    for i in 0..x.nrows() {
        let row: Vec<f64> = x.row(i).iter().copied().collect();
        for (j, v) in infer_weights(&h, &row, 50).into_iter().enumerate() {
            w[(i, j)] = v;
        }
    }
    let mut loss = Vec::with_capacity(iters);
    for _ in 0..iters {
        let num_w = x * h.transpose();
        let den_w = (&w * &h * h.transpose()).add_scalar(EPS);
        w = w.component_mul(&num_w).component_div(&den_w);
        let num_h = w.transpose() * x;
        let den_h = (w.transpose() * &w * &h).add_scalar(EPS);
        h = h.component_mul(&num_h).component_div(&den_h);
        loss.push((x - &w * &h).norm_squared());
    }
    Ok(Fit { w, h, loss })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planted() -> (DMatrix<f64>, DMatrix<f64>) {
        let h = DMatrix::from_row_slice(2, 4, &[1.0, 0.1, 0.0, 0.5, 0.0, 0.9, 1.0, 0.2]);
        let w = DMatrix::from_row_slice(5, 2, &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.8, 0.2, 0.3, 0.7]);
        (&w * &h, h)
    }

    #[test]
    fn inference_recovers_planted_weights() {
        let (x, h) = planted();
        let w = infer_weights(&h, &x.row(2).iter().copied().collect::<Vec<_>>(), 2000);
        assert!(
            (w[0] - 0.5).abs() < 1e-3 && (w[1] - 0.5).abs() < 1e-3,
            "{w:?}"
        );
    }

    #[test]
    fn fit_is_monotone_and_non_negative() {
        let (x, h) = planted();
        let start = h.map(|v| v + 0.2);
        let f = fit(&x, &start, 200).unwrap();
        assert!(
            f.loss.windows(2).all(|w| w[1] <= w[0] + 1e-9),
            "loss must not increase"
        );
        assert!(f.w.iter().chain(f.h.iter()).all(|v| *v >= 0.0));
        assert!(*f.loss.last().unwrap() < 1e-3);
    }

    #[test]
    fn rejects_negative_input() {
        let x = DMatrix::from_row_slice(1, 2, &[-1.0, 1.0]);
        assert!(fit(&x, &DMatrix::from_row_slice(1, 2, &[1.0, 1.0]), 1).is_err());
    }
}
