//! Compositional statistics, archetype decomposition and change-point detection for RepoLens.

pub mod model;
pub mod nmf;
pub mod pelt;
pub mod simplex;

pub use model::{Model, Prediction, REGIMES, TrainConfig, TrainRow};
pub use simplex::Sbp;
