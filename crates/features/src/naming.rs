//! Identifier naming-template entropy.
//!
//! Each identifier is reduced to a template such as `camel:V-N` or `Pascal:N-N-S` (case style plus a
//! verb/noun/suffix tag per word). Machine-generated code tends to reuse a few templates
//! (`handleXRequest`, `processXData`), which lowers the Shannon entropy of the template distribution.

use std::collections::HashMap;

const VERBS: &[&str] = &[
    "get",
    "set",
    "add",
    "create",
    "update",
    "delete",
    "remove",
    "fetch",
    "load",
    "save",
    "handle",
    "process",
    "parse",
    "build",
    "make",
    "init",
    "validate",
    "check",
    "is",
    "has",
    "can",
    "to",
    "from",
    "find",
    "read",
    "write",
    "send",
    "run",
    "execute",
    "apply",
    "convert",
    "format",
    "render",
    "compute",
    "calculate",
    "generate",
    "resolve",
    "register",
    "ensure",
    "normalize",
    "extract",
    "merge",
    "filter",
    "map",
    "reduce",
    "log",
    "start",
    "stop",
    "open",
    "close",
    "new",
];
const SUFFIXES: &[&str] = &[
    "handler",
    "manager",
    "service",
    "helper",
    "util",
    "utils",
    "factory",
    "builder",
    "controller",
    "provider",
    "processor",
    "wrapper",
    "validator",
    "adapter",
    "client",
    "config",
    "result",
    "response",
    "request",
    "data",
    "info",
    "context",
];

pub fn split_words(id: &str) -> Vec<String> {
    let mut words = vec![];
    for part in id.split(['_', '-', '$']) {
        let chars: Vec<char> = part.chars().collect();
        let mut cur = String::new();
        for (i, &c) in chars.iter().enumerate() {
            let boundary = i > 0
                && c.is_uppercase()
                && (chars[i - 1].is_lowercase()
                    || chars[i - 1].is_ascii_digit()
                    || chars.get(i + 1).is_some_and(|n| n.is_lowercase())
                        && chars[i - 1].is_uppercase());
            if boundary && !cur.is_empty() {
                words.push(std::mem::take(&mut cur).to_lowercase());
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            words.push(cur.to_lowercase());
        }
    }
    words
}

pub fn template(id: &str) -> String {
    let style = if id.contains('_') {
        if id.chars().all(|c| !c.is_lowercase()) {
            "CONST"
        } else {
            "snake"
        }
    } else if id.chars().next().is_some_and(char::is_uppercase) {
        "Pascal"
    } else if id.chars().any(char::is_uppercase) {
        "camel"
    } else {
        "lower"
    };
    let words = split_words(id);
    let last = words.len().saturating_sub(1);
    let tags: Vec<&str> = words
        .iter()
        .enumerate()
        .take(4)
        .map(|(i, w)| match () {
            () if i == 0 && VERBS.contains(&w.as_str()) => "V",
            () if i == last && i > 0 && SUFFIXES.contains(&w.as_str()) => "S",
            () => "N",
        })
        .collect();
    format!(
        "{style}:{}{}",
        tags.join("-"),
        if words.len() > 4 { "+" } else { "" }
    )
}

/// Template entropy (bits) at which the normalised score saturates at 1.
const ENTROPY_CAP_BITS: f64 = 4.0;

/// Shannon entropy (bits) of the template distribution and its value divided by `ENTROPY_CAP_BITS`
/// (capped at 1). Fewer than two identifiers carry no distributional information, so both are zero.
/// The plug-in estimate is biased low for small samples (`H <= log2(n)`); read it as a coarse signal.
pub fn template_entropy(ids: &[String]) -> (f64, f64) {
    if ids.len() < 2 {
        return (0.0, 0.0);
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    for id in ids {
        *counts.entry(template(id)).or_default() += 1;
    }
    let n = ids.len() as f64;
    let h: f64 = counts
        .values()
        .map(|c| *c as f64 / n)
        .map(|p| -p * p.log2())
        .sum();
    (h, (h / ENTROPY_CAP_BITS).min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_templates() {
        assert_eq!(
            split_words("parseHTTPServer_v2"),
            ["parse", "http", "server", "v2"]
        );
        assert_eq!(template("getUserData"), "camel:V-N-S");
        assert_eq!(template("UserHandler"), "Pascal:N-S");
        assert_eq!(template("MAX_SIZE"), "CONST:N-N");
        assert_eq!(template("x"), "lower:N");
    }

    #[test]
    fn templated_naming_has_lower_entropy() {
        let uniform: Vec<String> = ["getUserData", "getOrderData", "getItemData", "getCartData"]
            .map(String::from)
            .to_vec();
        let varied: Vec<String> = [
            "getUserData",
            "order_total",
            "Cart",
            "x",
            "retry_after_seconds",
            "ItemFactory",
        ]
        .map(String::from)
        .to_vec();
        let (hu, nu) = template_entropy(&uniform);
        let (hv, nv) = template_entropy(&varied);
        assert_eq!(hu, 0.0);
        assert!(hv > 1.5 && nv > nu && nv <= 1.0);
        assert_eq!(template_entropy(&["a".to_string()]), (0.0, 0.0));
    }
}
