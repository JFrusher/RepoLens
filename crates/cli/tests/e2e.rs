//! End-to-end tests over the committed fixtures and programmatically built git histories.

use repolens::{diff, manifest, pipeline, prior::default_model, report};
use repolens_features::git::testutil::commit;
use std::path::{Path, PathBuf};

const CTX: repolens_features::RepoContext = repolens_features::RepoContext {
    diff_size_median: 10.0,
    large_commit_fraction: 0.1,
};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn analyze_dir(dir: &Path) -> report::Report {
    let model = default_model();
    let (sources, skipped) = pipeline::collect_dir(dir).unwrap();
    let analysis = pipeline::analyze_sources(sources, skipped, &model, CTX).unwrap();
    report::build(&dir.display().to_string(), analysis, &model, None).unwrap()
}

const HUMAN_CORE: &str = include_str!("../../../fixtures/hybrid/core_human.py");
const GLUE_CORE: &str = include_str!("../../../fixtures/hybrid/core_glue.py");

fn human_stage(i: usize) -> String {
    (1..=i).fold(HUMAN_CORE.to_string(), |s, k| {
        format!("{s}\n\ndef extra_{k}(p):\n    return [x * {k} for x in p if x % {k}]\n")
    })
}

fn glue_stage(i: usize) -> String {
    (1..=i).fold(GLUE_CORE.to_string(), |s, k| {
        format!(
            "{s}\n\n# Process the item{k} data and return the result.\ndef process_item{k}_data(data):\n    # Validate the input data.\n    if data is None:\n        return None\n    try:\n        # Transform the item{k} data.\n        result = transform_item{k}_data(data)\n        logger.info(\"Processed item{k} data successfully\")\n        return result\n    except Exception as e:\n        logger.error(\"Error processing item{k} data: %s\", e)\n        raise\n"
        )
    })
}

#[test]
fn fixtures_separate_and_yield_actionable_findings() {
    let human = analyze_dir(&fixtures().join("human"));
    assert_eq!(human.summary.regime, "human");
    assert!(human.clone_targets.is_empty() && human.orphan_candidates.is_empty());

    let ai = analyze_dir(&fixtures().join("ai_glue"));
    assert_eq!(ai.summary.regime, "ai_generated");
    assert_eq!(
        ai.clone_targets.len(),
        4,
        "validate/process/handle/transform repeated across 3 files"
    );
    assert!(
        ai.clone_targets
            .iter()
            .all(|c| c.files == 3 && c.members.iter().all(|m| m.start_line < m.end_line))
    );
    let mut orphans: Vec<&str> = ai
        .orphan_candidates
        .iter()
        .map(|o| o.name.as_str())
        .collect();
    orphans.sort_unstable();
    assert_eq!(
        orphans,
        [
            "_format_item_response_legacy",
            "_format_order_response_legacy",
            "_format_user_response_legacy"
        ]
    );
    assert!(ai.files.iter().all(|f| f.clone_functions == 4));
}

#[test]
fn hybrid_history_reports_style_shift_at_the_first_ai_commit() {
    let dir = tempfile::tempdir().unwrap();
    let day = 86_400;
    let t0 = 1_704_067_200;
    for i in 1..=6 {
        commit(
            dir.path(),
            &[("core.py", &human_stage(i))],
            &format!("human {i}"),
            t0 + i as i64 * day,
        );
    }
    let first_ai = commit(
        dir.path(),
        &[("core.py", &glue_stage(1))],
        "ai 1",
        t0 + 7 * day,
    );
    for i in 2..=6 {
        commit(
            dir.path(),
            &[("core.py", &glue_stage(i))],
            &format!("ai {i}"),
            t0 + (6 + i) as i64 * day,
        );
    }
    let model = default_model();
    let (sources, skipped) = pipeline::collect_dir(dir.path()).unwrap();
    let analysis = pipeline::analyze_sources(sources, skipped, &model, CTX).unwrap();
    let git = report::open_git(dir.path(), 300)
        .unwrap()
        .expect("temp dir is a git repo");
    let r = report::build("hybrid", analysis, &model, Some(&git)).unwrap();

    let top = &r.style_shifts[0];
    assert_eq!(
        (top.path.as_str(), top.commit.as_str()),
        ("core.py", first_ai.as_str())
    );
    assert!(top.magnitude > 1.0, "{}", top.magnitude);
    assert_eq!(r.git.as_ref().unwrap().commits_analyzed, 12);
    assert_eq!(r.files[0].commits, Some(12));
}

#[test]
fn diff_flags_newly_added_ai_glue() {
    let dir = tempfile::tempdir().unwrap();
    let human: Vec<(String, String)> = ["geo.py", "ringbuf.py", "sched.py"]
        .iter()
        .map(|f| {
            (
                (*f).to_string(),
                std::fs::read_to_string(fixtures().join("human").join(f)).unwrap(),
            )
        })
        .collect();
    let human_refs: Vec<(&str, &str)> = human
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    commit(dir.path(), &human_refs, "human code", 1_704_067_200);
    let glue: Vec<(String, String)> = ["user", "order", "item"]
        .iter()
        .map(|n| {
            (
                format!("{n}_service.py"),
                std::fs::read_to_string(fixtures().join("ai_glue").join(format!("{n}_service.py")))
                    .unwrap(),
            )
        })
        .collect();
    let glue_refs: Vec<(&str, &str)> = glue.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    commit(dir.path(), &glue_refs, "add services", 1_704_153_600);

    let d = diff::run(dir.path(), "HEAD~1", &default_model()).unwrap();
    assert_eq!((d.files_base, d.files_head), (3, 6));
    assert_eq!(d.files.iter().filter(|f| f.status == "added").count(), 3);
    assert_eq!(d.new_clone_clusters.len(), 4);
    assert_eq!(d.new_orphans.len(), 3);
    assert!(d.probabilities_head.ai_generated > d.probabilities_base.ai_generated + 0.3);
    assert!(d.repo_composition_shift > 0.5);
    assert!(diff::run(dir.path(), "no-such-ref", &default_model()).is_err());
}

#[test]
fn train_then_predict_roundtrip_through_a_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let read = |p: PathBuf| std::fs::read_to_string(p).unwrap();
    let mut csv = String::from("repo,path,label,language,generator\n");
    for i in 0..12 {
        let (label, files): (&str, Vec<(String, String)>) = match i % 3 {
            0 => (
                "human",
                ["geo.py", "ringbuf.py", "sched.py"]
                    .iter()
                    .map(|f| ((*f).to_string(), read(fixtures().join("human").join(f))))
                    .collect(),
            ),
            1 => (
                "ai_generated",
                ["user", "order"]
                    .iter()
                    .map(|n| {
                        (
                            format!("{n}_service.py"),
                            read(fixtures().join(format!("ai_glue/{n}_service.py"))),
                        )
                    })
                    .collect(),
            ),
            // Hybrid files genuinely mix hand-written and glue-style functions in one file.
            _ => (
                "hybrid",
                vec![
                    (
                        "a.py".to_string(),
                        format!("{}\n\n{}", human_stage(3), glue_stage(3)),
                    ),
                    (
                        "b.py".to_string(),
                        format!("{}\n\n{}", human_stage(2), glue_stage(2)),
                    ),
                ],
            ),
        };
        for (name, content) in files {
            let rel = format!("r{i:02}/{name}");
            commit(
                &dir.path().join(format!("r{i:02}")),
                &[(name.as_str(), content.as_str())],
                "add",
                1_700_000_000,
            );
            csv.push_str(&format!("r{i:02},{rel},{label},python,fixture\n"));
        }
    }
    let m = dir.path().join("manifest.csv");
    std::fs::write(&m, csv).unwrap();
    let model_path = dir.path().join("model.json");
    let msg = manifest::train(&m, &model_path).unwrap();
    assert!(msg.contains("12 repositories"), "{msg}");

    let out = dir.path().join("preds.jsonl");
    let n = manifest::predict(&m, &model_path, &out).unwrap();
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), n);
    let acc = lines.iter().filter(|l| {
        let p = ["p_human", "p_ai_generated", "p_hybrid"].map(|k| l[k].as_f64().unwrap());
        let best = (0..3).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap();
        ["human", "ai_generated", "hybrid"][best] == l["label"].as_str().unwrap()
    });
    let correct = acc.count();
    assert!(
        correct * 10 >= n * 8,
        "training-set accuracy below 80% on fixture copies"
    );

    // The trained model is loadable by `analyze`.
    let trained = repolens_stats::Model::load(&model_path).unwrap();
    assert_eq!(trained.kind, "trained");
}

#[test]
fn cli_binary_formats_and_errors() {
    let bin = env!("CARGO_BIN_EXE_repolens");
    let run = |args: &[&str]| std::process::Command::new(bin).args(args).output().unwrap();
    let fx = fixtures().join("ai_glue");
    let fx = fx.to_str().unwrap();

    let json = run(&["analyze", fx, "--format", "json"]);
    assert!(
        json.status.success(),
        "{}",
        String::from_utf8_lossy(&json.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(v["summary"]["regime"], "ai_generated");
    assert_eq!(v["model"]["kind"], "prior");
    assert!(v["files"][0]["ilr"].as_array().unwrap().len() == 5);

    assert!(
        String::from_utf8_lossy(&run(&["analyze", fx, "--format", "markdown"]).stdout)
            .contains("Clone consolidation targets")
    );
    assert!(
        String::from_utf8_lossy(&run(&["analyze", fx, "--format", "table"]).stdout)
            .contains("P(AI)")
    );

    let out = std::env::temp_dir().join(format!("repolens-e2e-{}.json", std::process::id()));
    assert!(
        run(&[
            "analyze",
            fx,
            "--format",
            "json",
            "--out",
            out.to_str().unwrap()
        ])
        .status
        .success()
    );
    assert!(
        std::fs::read_to_string(&out)
            .unwrap()
            .contains("\"tool\": \"repolens\"")
    );
    std::fs::remove_file(&out).unwrap();

    let bad = run(&["analyze", "/definitely/not/here"]);
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stderr).contains("error:"));
}
