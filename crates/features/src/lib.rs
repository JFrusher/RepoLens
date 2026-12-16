//! Multi-modal feature extraction: compositional/structural, redundancy, topology and git kinematics.

pub mod file;
pub mod git;
pub mod naming;
pub mod redundancy;
pub mod topology;

use anyhow::Result;
use repolens_core_parser::{PARTS, ParsedFile};
use serde::Serialize;

/// Order of the model input vector; every entry lies in [0, 1].
pub const FEATURE_NAMES: [&str; 18] = [
    "p_logic",
    "p_boilerplate",
    "p_guard",
    "p_comment",
    "p_literal",
    "p_import",
    "guard_to_logic",
    "error_uniformity",
    "comment_alignment",
    "glue_prevalence",
    "naming_entropy",
    "line_length_cv",
    "nesting_variance",
    "halstead_cv",
    "clone_fraction",
    "orphan_ratio",
    "repo_diff_size_median",
    "repo_large_commit_fraction",
];

fn squash(x: f64) -> f64 {
    x / (1.0 + x)
}

/// Repository-level working-style signals from git history, shared by every file of the repo.
/// They are the two kinematics that separated classes on held-out repos and did not drift across
/// human-only cohorts from different eras (see docs/analysis-results.md).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RepoContext {
    pub diff_size_median: f64,
    pub large_commit_fraction: f64,
}

impl RepoContext {
    pub fn from_kinematics(k: &git::Kinematics) -> Self {
        Self {
            diff_size_median: k.diff_size_median,
            large_commit_fraction: k.large_commit_fraction,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FileFeatures {
    pub path: String,
    pub intrinsic: file::Intrinsic,
    pub clone_functions: usize,
    pub clone_fraction: f64,
    pub topology: topology::FileTopology,
    pub context: RepoContext,
}

impl FileFeatures {
    /// Model input aligned with `FEATURE_NAMES`.
    pub fn vector(&self) -> Vec<f64> {
        let i = &self.intrinsic;
        let mut v: Vec<f64> = i.proportions.to_vec();
        v.extend([
            squash(i.guard_to_logic),
            i.error_uniformity,
            (i.comment_complexity_spearman + 1.0) / 2.0,
            i.glue_prevalence,
            i.naming_entropy_norm,
            squash(i.line_length_cv),
            squash(i.nesting_var),
            squash(i.halstead_cv),
            self.clone_fraction,
            self.topology.orphan_ratio,
            squash(self.context.diff_size_median / 20.0),
            self.context.large_commit_fraction,
        ]);
        debug_assert_eq!(v.len(), FEATURE_NAMES.len());
        v
    }
}

pub struct RepoFeatures {
    pub files: Vec<FileFeatures>,
    pub clones: Vec<redundancy::CloneCluster>,
    pub topology: topology::Topology,
}

/// Extracts features for a set of parsed files that together form one repository (or module).
/// Cross-file domains (clones, topology) are computed over exactly this set.
pub fn extract(
    files: &[ParsedFile],
    clone_params: &redundancy::CloneParams,
    context: RepoContext,
) -> Result<RepoFeatures> {
    let clones = redundancy::find_clones(files, clone_params);
    let topo = topology::build(files);
    let mut clone_funcs = vec![0usize; files.len()];
    for m in clones.iter().flat_map(|c| &c.members) {
        clone_funcs[m.file_idx] += 1;
    }
    let features = files
        .iter()
        .enumerate()
        .map(|(i, f)| {
            Ok(FileFeatures {
                path: f.path.clone(),
                intrinsic: file::intrinsic(f)?,
                clone_functions: clone_funcs[i],
                clone_fraction: clone_funcs[i] as f64 / f.funcs.len().max(1) as f64,
                topology: topo.per_file[i].clone(),
                context,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RepoFeatures {
        files: features,
        clones,
        topology: topo,
    })
}

pub fn part_names() -> [&'static str; 6] {
    PARTS
}

#[cfg(test)]
mod tests {
    use super::*;
    use repolens_core_parser::{Lang, parse};

    const HUMAN: &str = "import math\n\n# Haversine distance; the 0.5 factor is the half-angle identity.\ndef haversine(a, b):\n    dlat = math.radians(b[0] - a[0])\n    dlon = math.radians(b[1] - a[1])\n    h = math.sin(dlat / 2) ** 2 + math.cos(math.radians(a[0])) * math.cos(math.radians(b[0])) * math.sin(dlon / 2) ** 2\n    return 2 * 6371.0 * math.asin(math.sqrt(h))\n\ndef bearing(a, b):\n    y = math.sin(math.radians(b[1] - a[1])) * math.cos(math.radians(b[0]))\n    x = math.cos(math.radians(a[0])) * math.sin(math.radians(b[0])) - math.sin(math.radians(a[0])) * math.cos(math.radians(b[0])) * math.cos(math.radians(b[1] - a[1]))\n    return (math.degrees(math.atan2(y, x)) + 360) % 360\n\ndef nearest(points, q):\n    best = None\n    for p in points:\n        d = haversine(p, q)\n        if best is None or d < best[0]:\n            best = (d, p)\n    return best\n";
    const AI_GLUE: &str = "import logging\nimport os\n\nlogger = logging.getLogger(__name__)\n\n# Process the user data.\ndef process_user_data(data):\n    # Validate the input data.\n    if data is None:\n        return None\n    try:\n        result = transform_user_data(data)\n        logger.info(\"Processed user data\")\n        return result\n    except Exception as e:\n        logger.error(\"Error processing user data: %s\", e)\n        raise\n\n# Process the order data.\ndef process_order_data(data):\n    # Validate the input data.\n    if data is None:\n        return None\n    try:\n        result = transform_order_data(data)\n        logger.info(\"Processed order data\")\n        return result\n    except Exception as e:\n        logger.error(\"Error processing order data: %s\", e)\n        raise\n\n# Process the item data.\ndef process_item_data(data):\n    # Validate the input data.\n    if data is None:\n        return None\n    try:\n        result = transform_item_data(data)\n        logger.info(\"Processed item data\")\n        return result\n    except Exception as e:\n        logger.error(\"Error processing item data: %s\", e)\n        raise\n";

    const CTX: RepoContext = RepoContext {
        diff_size_median: 10.0,
        large_commit_fraction: 0.1,
    };

    fn feats(src: &str) -> FileFeatures {
        let f = parse(Lang::Python, "m.py", src.to_string()).unwrap();
        extract(&[f], &redundancy::CloneParams::default(), CTX)
            .unwrap()
            .files
            .remove(0)
    }

    #[test]
    fn vector_is_unit_bounded_and_aligned() {
        for src in [HUMAN, AI_GLUE] {
            let v = feats(src).vector();
            assert_eq!(v.len(), FEATURE_NAMES.len());
            assert!(v.iter().all(|x| (0.0..=1.0).contains(x)), "{v:?}");
            assert!((v[..6].iter().sum::<f64>() - 1.0).abs() < 1e-9);
            assert_eq!(v[17], 0.1);
        }
    }

    #[test]
    fn ai_glue_fixture_scores_higher_on_glue_signals_than_human_fixture() {
        let (h, a) = (feats(HUMAN).intrinsic, feats(AI_GLUE).intrinsic);
        assert!(a.guard_to_logic > h.guard_to_logic, "guard {a:?} vs {h:?}");
        assert!(a.error_uniformity > h.error_uniformity, "uniformity");
        assert!(a.error_wrap_rate > h.error_wrap_rate);
    }
}
