//! Self-contained HTML report (inline CSS, no scripts, no network).

use crate::report::{Regimes, Report};
use std::fmt::Write as _;

const TOP: usize = 15;

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn bars(p: &Regimes) -> String {
    let seg = |class: &str, label: &str, v: f64| {
        format!(
            "<span class=\"seg {class}\" style=\"width:{:.1}%\" title=\"{label} {v:.2}\"></span>",
            v * 100.0
        )
    };
    format!(
        "<div class=\"bar\">{}{}{}</div><p class=\"legend\"><b class=\"human\">human {:.2}</b> <b class=\"ai\">ai generated {:.2}</b> <b class=\"hybrid\">hybrid {:.2}</b></p>",
        seg("human", "human", p.human),
        seg("ai", "ai generated", p.ai_generated),
        seg("hybrid", "hybrid", p.hybrid),
        p.human,
        p.ai_generated,
        p.hybrid
    )
}

fn table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut s = String::from("<table><thead><tr>");
    for h in headers {
        let _ = write!(s, "<th>{h}</th>");
    }
    s.push_str("</tr></thead><tbody>");
    for r in rows {
        s.push_str("<tr>");
        for c in r {
            let _ = write!(s, "<td>{c}</td>");
        }
        s.push_str("</tr>");
    }
    s.push_str("</tbody></table>");
    s
}

pub fn render(r: &Report) -> String {
    let mut body = format!(
        "<h1>RepoLens report</h1><p class=\"root\">{}</p>",
        esc(&r.root)
    );
    let _ = write!(
        body,
        "<p>{} files, {} LOC, {} functions. Model: <b>{}</b>. Regime (LOC-weighted): <b>{}</b>.</p>{}",
        r.summary.files,
        r.summary.loc,
        r.summary.functions,
        esc(&r.model.kind),
        r.summary.regime,
        bars(&r.summary.probabilities)
    );
    let risk: Vec<Vec<String>> = r
        .risk_heatmap
        .iter()
        .take(TOP)
        .map(|e| {
            vec![
                esc(&e.path),
                format!("{:.2}", e.risk),
                e.level.into(),
                esc(&e.reasons.join("; ")),
            ]
        })
        .collect();
    let _ = write!(
        body,
        "<h2>Highest-risk files</h2>{}",
        table(&["file", "risk", "level", "why"], &risk)
    );
    let funcs: Vec<Vec<String>> = r
        .functions
        .iter()
        .take(TOP)
        .map(|f| {
            vec![
                format!("{}:{}", esc(&f.path), f.start_line),
                esc(&f.name),
                format!("{:.2}", f.p_ai_generated),
            ]
        })
        .collect();
    let _ = write!(
        body,
        "<h2>Most AI-like functions</h2>{}",
        table(&["location", "function", "P(AI)"], &funcs)
    );
    let shifts: Vec<Vec<String>> = r
        .style_shifts
        .iter()
        .take(TOP)
        .map(|s| {
            vec![
                esc(&s.path),
                esc(&s.commit),
                format!("{:.2}", s.magnitude),
                esc(&s.dominant_change),
            ]
        })
        .collect();
    let _ = write!(
        body,
        "<h2>Style shifts in history</h2>{}",
        table(&["file", "commit", "magnitude", "change"], &shifts)
    );
    body.push_str("<h2>Caveats</h2><ul>");
    for c in &r.caveats {
        let _ = write!(body, "<li>{}</li>", esc(c));
    }
    body.push_str("</ul>");
    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>RepoLens report</title><style>{CSS}</style></head><body><main>{body}</main></body></html>\n"
    )
}

const CSS: &str = "body{font:15px/1.5 system-ui,sans-serif;color:#1a1a1a;background:#fff}main{max-width:62rem;margin:2rem auto;padding:0 1rem}h1{margin-bottom:0}.root{color:#555;margin-top:0}table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}th,td{text-align:left;padding:.3rem .6rem;border-bottom:1px solid #ddd;vertical-align:top}th{font-weight:600}.bar{display:flex;height:1rem;border-radius:3px;overflow:hidden;background:#eee}.seg.human{background:#0072b2}.seg.ai{background:#d55e00}.seg.hybrid{background:#009e73}.legend b{margin-right:1rem}b.human{color:#0072b2}b.ai{color:#d55e00}b.hybrid{color:#009e73}";
