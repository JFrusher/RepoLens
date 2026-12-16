use repolens::{functions, html, pipeline, prior, report, sarif};
use std::path::Path;

const CTX: repolens_features::RepoContext = repolens_features::RepoContext {
    diff_size_median: 10.0,
    large_commit_fraction: 0.1,
};

fn fixture_report() -> report::Report {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let model = prior::default_model();
    let (src, skipped) = pipeline::collect_dir(&root).unwrap();
    let a = pipeline::analyze_sources(src, skipped, &model, CTX).unwrap();
    report::build("fixtures", a, &model, None).unwrap()
}

#[test]
fn ai_glue_functions_outrank_human_ones() {
    let r = fixture_report();
    assert!(!r.functions.is_empty());
    assert!(
        r.functions
            .iter()
            .all(|f| f.end_line - f.start_line + 1 >= functions::MIN_LINES)
    );
    assert!(
        r.functions[0].path.starts_with("ai_glue/"),
        "{:?}",
        r.functions[0].path
    );
}

#[test]
fn sarif_is_valid_shape_and_never_errors_out() {
    let v = sarif::render(&fixture_report());
    assert_eq!(v["version"], "2.1.0");
    let results = v["runs"][0]["results"].as_array().unwrap();
    assert!(!results.is_empty());
    assert!(results.iter().all(|x| x["level"] != "error"));
}

#[test]
fn html_escapes_content() {
    let mut r = fixture_report();
    r.root = "<script>x</script>".into();
    let h = html::render(&r);
    assert!(h.contains("&lt;script&gt;") && !h.contains("<script>x"));
}
