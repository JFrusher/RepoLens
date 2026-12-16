//! SARIF 2.1.0 output for code-scanning UIs (GitHub, VS Code). Severity never exceeds `warning`:
//! these are style and maintenance signals, not vulnerabilities or proof of authorship.

use crate::report::Report;
use serde_json::{Value, json};

/// Functions at or above this P(AI) are reported.
const AI_FUNCTION_MIN: f64 = 0.6;
const MAX_AI_FUNCTIONS: usize = 50;

fn location(path: &str, line: Option<(usize, usize)>) -> Value {
    let mut phys = json!({ "artifactLocation": { "uri": path } });
    if let Some((start, end)) = line {
        phys["region"] = json!({ "startLine": start, "endLine": end });
    }
    json!({ "physicalLocation": phys })
}

fn result(rule: &str, level: &str, text: String, loc: Value) -> Value {
    json!({ "ruleId": rule, "level": level, "message": { "text": text }, "locations": [loc] })
}

pub fn render(r: &Report) -> Value {
    let mut results = vec![];
    for e in r
        .risk_heatmap
        .iter()
        .filter(|e| e.level == "high" || e.level == "medium")
    {
        let level = if e.level == "high" { "warning" } else { "note" };
        results.push(result(
            "repolens/file-risk",
            level,
            format!("Risk {:.2} ({}): {}", e.risk, e.level, e.reasons.join("; ")),
            location(&e.path, None),
        ));
    }
    for f in r
        .functions
        .iter()
        .filter(|f| f.p_ai_generated >= AI_FUNCTION_MIN)
        .take(MAX_AI_FUNCTIONS)
    {
        results.push(result(
            "repolens/ai-style-function",
            "note",
            format!(
                "`{}` has AI-typical style (P(AI) {:.2}). A statistical signal, not proof of authorship.",
                f.name, f.p_ai_generated
            ),
            location(&f.path, Some((f.start_line, f.end_line))),
        ));
    }
    for o in &r.orphan_candidates {
        results.push(result(
            "repolens/orphan-candidate",
            "note",
            format!(
                "`{}` has no callers in the analysed tree; verify before deleting.",
                o.name
            ),
            location(&o.path, Some((o.line, o.line))),
        ));
    }
    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": { "driver": {
                "name": "repolens",
                "version": r.version,
                "informationUri": "https://github.com/jfrusher/repolens",
                "rules": [
                    { "id": "repolens/file-risk", "shortDescription": { "text": "File combines complexity, churn, sinks and AI-style signal" } },
                    { "id": "repolens/ai-style-function", "shortDescription": { "text": "Function style resembles AI-generated code" } },
                    { "id": "repolens/orphan-candidate", "shortDescription": { "text": "Function with no callers in the analysed tree" } }
                ]
            } },
            "results": results
        }]
    })
}
