//! Longitudinal git kinematics via libgit2: per-file composition trajectories x_i(t), commit
//! burstiness, diff-size distribution and add-then-patch / revert churn.
//!
//! History is followed along first parents by path only (no rename detection), so a renamed file
//! starts a new trajectory.

use anyhow::{Context, Result};
use git2::{
    Delta, DiffOptions, ObjectType, Oid, Patch, Repository, Sort, TreeWalkMode, TreeWalkResult,
};
use repolens_core_parser::{Lang, parse};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

/// A file created and modified again within this many commits counts as "added then patched".
const RAPID_PATCH_WINDOW: usize = 3;
/// Commits changing at least this many lines are "large".
const LARGE_COMMIT_LINES: usize = 500;
/// Blobs above this size are not parsed.
const MAX_BLOB_BYTES: usize = 1 << 20;
const EXCLUDED_DIRS: &[&str] = &[
    "node_modules",
    "vendor",
    "target",
    "dist",
    "build",
    "third_party",
    "__pycache__",
    ".git",
    ".venv",
    "venv",
];

/// True for paths inside vendored/generated directories that must not be analysed.
pub fn is_excluded(path: &str) -> bool {
    path.split('/').any(|s| EXCLUDED_DIRS.contains(&s))
}

#[derive(Debug, Clone, Serialize)]
pub struct CommitInfo {
    pub sha: String,
    pub time: i64,
    pub author: String,
    pub summary: String,
    pub lines_added: usize,
    pub lines_deleted: usize,
    pub files_changed: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct FilePoint {
    pub commit_idx: usize,
    pub sha: String,
    pub time: i64,
    /// Simplex token counts of the file at this commit.
    pub counts: [f64; 6],
    pub loc: usize,
    pub created: bool,
    pub lines_added: usize,
    pub lines_deleted: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Kinematics {
    pub commits: usize,
    pub span_days: f64,
    /// Goh-Barabasi burstiness `(sigma - mu) / (sigma + mu)` of inter-commit gaps: -1 regular, 0 Poisson, 1 bursty.
    pub burstiness: f64,
    pub mean_gap_seconds: f64,
    pub diff_size_mean: f64,
    pub diff_size_median: f64,
    pub diff_size_p90: f64,
    pub large_commit_fraction: f64,
    pub revert_commits: usize,
    pub files_created: usize,
    pub rapid_patch_rate: f64,
}

pub struct History {
    pub commits: Vec<CommitInfo>,
    pub trajectories: BTreeMap<String, Vec<FilePoint>>,
    pub kinematics: Kinematics,
    /// Historical blobs that could not be parsed or read; reported, not hidden.
    pub warnings: Vec<String>,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        0.0
    } else {
        sorted[((sorted.len() - 1) as f64 * q).round() as usize]
    }
}

fn kinematics(
    commits: &[CommitInfo],
    trajectories: &BTreeMap<String, Vec<FilePoint>>,
) -> Kinematics {
    let mut times: Vec<i64> = commits.iter().map(|c| c.time).collect();
    times.sort_unstable();
    let gaps: Vec<f64> = times.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let mu = gaps.iter().sum::<f64>() / gaps.len().max(1) as f64;
    let sigma =
        (gaps.iter().map(|g| (g - mu).powi(2)).sum::<f64>() / gaps.len().max(1) as f64).sqrt();
    let mut sizes: Vec<f64> = commits
        .iter()
        .map(|c| (c.lines_added + c.lines_deleted) as f64)
        .collect();
    sizes.sort_by(f64::total_cmp);
    let (mut created, mut patched) = (0usize, 0usize);
    for pts in trajectories.values() {
        for (i, p) in pts.iter().enumerate().filter(|(_, p)| p.created) {
            created += 1;
            patched += usize::from(pts[i + 1..].iter().any(|q| {
                q.commit_idx > p.commit_idx && q.commit_idx <= p.commit_idx + RAPID_PATCH_WINDOW
            }));
        }
    }
    Kinematics {
        commits: commits.len(),
        span_days: times
            .last()
            .zip(times.first())
            .map_or(0.0, |(l, f)| (l - f) as f64 / 86_400.0),
        burstiness: if gaps.len() < 2 || mu + sigma == 0.0 {
            0.0
        } else {
            (sigma - mu) / (sigma + mu)
        },
        mean_gap_seconds: mu,
        diff_size_mean: sizes.iter().sum::<f64>() / sizes.len().max(1) as f64,
        diff_size_median: quantile(&sizes, 0.5),
        diff_size_p90: quantile(&sizes, 0.9),
        large_commit_fraction: sizes
            .iter()
            .filter(|s| **s >= LARGE_COMMIT_LINES as f64)
            .count() as f64
            / sizes.len().max(1) as f64,
        revert_commits: commits
            .iter()
            .filter(|c| c.summary.to_lowercase().starts_with("revert"))
            .count(),
        files_created: created,
        rapid_patch_rate: if created == 0 {
            0.0
        } else {
            patched as f64 / created as f64
        },
    }
}

fn blob_text(repo: &Repository, oid: Oid) -> Result<Option<String>> {
    let blob = repo.find_blob(oid)?;
    if blob.size() > MAX_BLOB_BYTES || blob.is_binary() {
        return Ok(None);
    }
    Ok(std::str::from_utf8(blob.content()).ok().map(str::to_string))
}

/// Walks up to `max_commits` most recent first-parent commits (oldest first) and records trajectories.
pub fn walk_history(repo_path: &Path, max_commits: usize) -> Result<History> {
    let repo = Repository::discover(repo_path)
        .with_context(|| format!("{} is not inside a git repository", repo_path.display()))?;
    let mut walk = repo.revwalk()?;
    walk.push_head().context("repository has no HEAD commit")?;
    walk.simplify_first_parent()?;
    walk.set_sorting(Sort::TOPOLOGICAL | Sort::REVERSE)?;
    let mut oids: Vec<Oid> = walk.collect::<Result<_, _>>()?;
    if oids.len() > max_commits {
        oids.drain(..oids.len() - max_commits);
    }

    let (mut commits, mut trajectories, mut warnings) =
        (vec![], BTreeMap::<String, Vec<FilePoint>>::new(), vec![]);
    for (idx, oid) in oids.iter().enumerate() {
        let commit = repo.find_commit(*oid)?;
        let tree = commit.tree()?;
        let parent_tree = commit.parent(0).ok().map(|p| p.tree()).transpose()?;
        let diff = repo.diff_tree_to_tree(
            parent_tree.as_ref(),
            Some(&tree),
            Some(&mut DiffOptions::new()),
        )?;
        let sha = oid.to_string();
        let (mut added_total, mut deleted_total) = (0, 0);
        for i in 0..diff.deltas().len() {
            let delta = diff.get_delta(i).context("diff delta vanished")?;
            let (_, a, d) =
                Patch::from_diff(&diff, i)?.map_or(Ok((0, 0, 0)), |p| p.line_stats())?;
            added_total += a;
            deleted_total += d;
            let Some(path) = delta
                .new_file()
                .path()
                .and_then(Path::to_str)
                .map(str::to_string)
            else {
                continue;
            };
            if delta.status() == Delta::Deleted || is_excluded(&path) {
                continue;
            }
            let Some(lang) = Lang::from_path(Path::new(&path)) else {
                continue;
            };
            let entry = tree.get_path(Path::new(&path))?;
            if entry.kind() != Some(ObjectType::Blob) {
                continue;
            }
            let Some(src) = blob_text(&repo, entry.id())? else {
                warnings.push(format!(
                    "{sha:.8}:{path}: skipped (binary, non-UTF-8 or > {MAX_BLOB_BYTES} bytes)"
                ));
                continue;
            };
            let loc = src.lines().filter(|l| !l.trim().is_empty()).count();
            match parse(lang, &path, src) {
                Ok(pf) if pf.counts.iter().sum::<f64>() > 0.0 => {
                    trajectories.entry(path).or_default().push(FilePoint {
                        commit_idx: idx,
                        sha: sha.clone(),
                        time: commit.time().seconds(),
                        counts: pf.counts,
                        loc,
                        created: delta.status() == Delta::Added,
                        lines_added: a,
                        lines_deleted: d,
                    })
                }
                Ok(_) => warnings.push(format!("{sha:.8}:{path}: skipped (no tokens)")),
                Err(e) => warnings.push(format!("{sha:.8}:{path}: {e:#}")),
            }
        }
        commits.push(CommitInfo {
            sha,
            time: commit.time().seconds(),
            author: commit.author().name().unwrap_or("").to_string(),
            summary: String::from_utf8_lossy(commit.summary_bytes().unwrap_or_default())
                .into_owned(),
            lines_added: added_total,
            lines_deleted: deleted_total,
            files_changed: diff.deltas().len(),
        });
    }
    let kinematics = kinematics(&commits, &trajectories);
    Ok(History {
        commits,
        trajectories,
        kinematics,
        warnings,
    })
}

/// Reads every analysable source file of `rev` (any revspec, e.g. `HEAD~3` or `main`) as `(path, text)`.
pub fn read_tree_sources(repo_path: &Path, rev: &str) -> Result<Vec<(String, String)>> {
    let repo = Repository::discover(repo_path)
        .with_context(|| format!("{} is not inside a git repository", repo_path.display()))?;
    let tree = repo
        .revparse_single(rev)
        .with_context(|| format!("unknown revision {rev}"))?
        .peel_to_commit()?
        .tree()?;
    let mut out = vec![];
    let mut err = None;
    tree.walk(TreeWalkMode::PreOrder, |dir, entry| {
        let (Ok(name), Some(ObjectType::Blob)) = (entry.name(), entry.kind()) else {
            return TreeWalkResult::Ok;
        };
        let path = format!("{dir}{name}");
        if Lang::from_path(Path::new(&path)).is_none() || is_excluded(&path) {
            return TreeWalkResult::Ok;
        }
        match blob_text(&repo, entry.id()) {
            Ok(Some(t)) => out.push((path, t)),
            Ok(None) => {}
            Err(e) => {
                err = Some(e);
                return TreeWalkResult::Abort;
            }
        }
        TreeWalkResult::Ok
    })?;
    err.map_or(Ok(out), Err)
}

/// Helpers for building throw-away repositories in tests and fixtures.
#[doc(hidden)]
pub mod testutil {
    use git2::{IndexAddOption, Repository, Signature, Time};
    use std::path::Path;

    /// Writes `files`, stages everything and commits at `time` (unix seconds); returns the commit sha.
    pub fn commit(dir: &Path, files: &[(&str, &str)], msg: &str, time: i64) -> String {
        let repo = Repository::open(dir)
            .or_else(|_| Repository::init(dir))
            .expect("open or init repo");
        for (p, c) in files {
            let full = dir.join(p);
            std::fs::create_dir_all(full.parent().expect("file has a parent")).expect("mkdir");
            std::fs::write(full, c).expect("write file");
        }
        let mut index = repo.index().expect("index");
        index
            .add_all(["*"], IndexAddOption::DEFAULT, None)
            .expect("stage");
        index.write().expect("write index");
        let tree = repo
            .find_tree(index.write_tree().expect("tree"))
            .expect("find tree");
        let sig = Signature::new("t", "t@example.com", &Time::new(time, 0)).expect("sig");
        let parent = repo.head().ok().and_then(|h| h.peel_to_commit().ok());
        let parents: Vec<&git2::Commit> = parent.iter().collect();
        repo.commit(Some("HEAD"), &sig, &sig, msg, &tree, &parents)
            .expect("commit")
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V1: &str = "def a(x):\n    # compute\n    return x + 1\n";
    const V2: &str = "def a(x):\n    # compute\n    return x + 2\n";

    #[test]
    fn trajectories_and_kinematics() {
        let dir = tempfile::tempdir().unwrap();
        let t0 = 1_700_000_000;
        // Two quick commits then a long silence then two quick ones: bursty.
        testutil::commit(dir.path(), &[("a.py", V1), ("notes.md", "x")], "add a", t0);
        testutil::commit(dir.path(), &[("a.py", V2)], "patch a", t0 + 60);
        testutil::commit(dir.path(), &[("b.py", V1)], "add b", t0 + 86_400 * 30);
        testutil::commit(
            dir.path(),
            &[("b.py", V2)],
            "Revert patch",
            t0 + 86_400 * 30 + 60,
        );
        let h = walk_history(dir.path(), 100).unwrap();
        assert_eq!(h.commits.len(), 4);
        assert_eq!(h.trajectories.keys().collect::<Vec<_>>(), ["a.py", "b.py"]);
        let a = &h.trajectories["a.py"];
        assert_eq!(
            (a.len(), a[0].created, a[1].created, a[1].lines_added),
            (2, true, false, 1)
        );
        let k = &h.kinematics;
        // gaps are [60 s, ~30 d, 60 s]: B = (sigma - mu) / (sigma + mu) = 0.1715...
        assert!((k.burstiness - 0.1715).abs() < 1e-3, "{}", k.burstiness);
        assert_eq!((k.revert_commits, k.files_created), (1, 2));
        assert_eq!(k.rapid_patch_rate, 1.0);
        assert!(k.span_days > 29.0);
        assert!(h.warnings.is_empty());
    }

    #[test]
    fn window_keeps_most_recent_commits_and_reads_trees() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..5 {
            testutil::commit(
                dir.path(),
                &[("a.py", &format!("def a():\n    return {i}\n"))],
                "c",
                1_700_000_000 + i * 10,
            );
        }
        assert_eq!(walk_history(dir.path(), 2).unwrap().commits.len(), 2);
        let old = read_tree_sources(dir.path(), "HEAD~4").unwrap();
        assert_eq!(
            old,
            vec![("a.py".to_string(), "def a():\n    return 0\n".to_string())]
        );
        assert!(read_tree_sources(dir.path(), "nope").is_err());
        assert!(walk_history(tempfile::tempdir().unwrap().path(), 5).is_err());
        assert!(is_excluded("a/node_modules/x.js") && !is_excluded("a/src/x.js"));
    }
}
