//! The built-in prior model: four hand-set archetypes and a hand-set archetype -> regime map.
//!
//! This is a hypothesis encoded as numbers, NOT a fitted or validated detector. The archetype rows were
//! set by hand from feature values measured on the small synthetic fixtures in `fixtures/` plus
//! intuition about each archetype; they carry no evidence about real-world repositories. It exists so
//! `repolens analyze` works out of the box; `repolens train` replaces it with data-fitted values.

use repolens_features::FEATURE_NAMES;
use repolens_stats::Model;

const ARCHETYPES: [&str; 4] = [
    "hand_crafted_domain_logic",
    "standard_boilerplate",
    "llm_synthesized_glue",
    "agentic_patchwork",
];

/// Rows follow `ARCHETYPES`, columns follow `FEATURE_NAMES`.
#[rustfmt::skip]
const H: [[f64; 18]; 4] = [
    // logic bplate guard comment literal import | g/l err_unif cmt_align glue naming linelen nest halst clone orphan | diff_med big_commit
    [0.47, 0.42, 0.02, 0.03, 0.06, 0.02,          0.05, 0.02,   0.50,     0.10, 0.15,  0.40,  0.30, 0.30, 0.02,  0.05,         0.30, 0.08],
    [0.30, 0.50, 0.02, 0.03, 0.12, 0.10,          0.05, 0.10,   0.50,     0.25, 0.15,  0.30,  0.10, 0.30, 0.30,  0.15,         0.30, 0.10],
    [0.22, 0.25, 0.15, 0.28, 0.06, 0.03,          0.40, 0.30,   0.40,     0.40, 0.30,  0.30,  0.15, 0.30, 0.60,  0.40,         0.50, 0.30],
    [0.38, 0.35, 0.08, 0.06, 0.08, 0.06,          0.20, 0.20,   0.40,     0.30, 0.25,  0.45,  0.40, 0.50, 0.45,  0.40,         0.50, 0.25],
];

/// Rows: archetypes; columns: human, ai_generated, hybrid.
const COEF: [[f64; 3]; 4] = [
    [2.0, -1.5, -0.5],
    [0.8, 0.0, 0.2],
    [-1.5, 2.5, 0.3],
    [-1.0, 0.8, 2.0],
];

pub fn default_model() -> Model {
    Model::new_prior(
        FEATURE_NAMES.iter().map(|s| (*s).to_string()).collect(),
        ARCHETYPES.iter().map(|s| (*s).to_string()).collect(),
        H.iter().map(|r| r.to_vec()).collect(),
        COEF.iter().map(|r| r.to_vec()).collect(),
        vec![0.0; 3],
    )
    .expect("built-in prior is dimensionally consistent")
}

#[cfg(test)]
mod tests {
    #[test]
    fn prior_matches_feature_layout() {
        let m = super::default_model();
        assert_eq!(
            (m.h.len(), m.h[0].len(), m.kind.as_str()),
            (4, repolens_features::FEATURE_NAMES.len(), "prior")
        );
    }
}
