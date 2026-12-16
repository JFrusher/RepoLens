//! Tree-sitter front end: turns one source file into the language-neutral facts RepoLens needs.
//!
//! One recursive pass classifies every leaf token into the six simplex parts
//! (`logic, boilerplate, guard, comment, literal, import`) and discovers function nodes, definition
//! names, imports and comment spans. A second per-function pass computes complexity, ABC counts,
//! Halstead volume and a set of structural subtree hashes used for clone detection.

mod lang;

use anyhow::{Context, Result, bail};
pub use lang::Lang;
use lang::{Spec, is_block};
use serde::Serialize;
use std::collections::HashSet;
use tree_sitter::{Node, Parser};

pub const PARTS: [&str; 6] = [
    "logic",
    "boilerplate",
    "guard",
    "comment",
    "literal",
    "import",
];
pub const LOGIC: usize = 0;
pub const BOILERPLATE: usize = 1;
pub const GUARD: usize = 2;
pub const COMMENT: usize = 3;
pub const LITERAL: usize = 4;
pub const IMPORT: usize = 5;

/// Pathological (e.g. minified) input is rejected instead of overflowing the stack.
const MAX_DEPTH: usize = 1500;
/// Subtrees smaller than this many named nodes are not used as clone shingles.
const MIN_SHINGLE_NODES: u32 = 4;

#[derive(Debug, Clone, Serialize)]
pub struct FuncInfo {
    pub name: String,
    /// 1-based inclusive line range.
    pub start_line: usize,
    pub end_line: usize,
    pub cyclomatic: u32,
    pub cognitive: u32,
    pub max_nesting: u32,
    /// ABC metric components: assignments, branches-as-calls, conditions.
    pub assignments: u32,
    pub calls: u32,
    pub conditions: u32,
    /// Arithmetic/bitwise operator applications (`+ - * / % ** << & | ^`, including `+=`-style forms).
    pub arith: u32,
    pub guards: u32,
    pub has_error_handling: bool,
    /// Visible outside its file/module by language convention (`pub`, `export`, capitalised Go name, ...).
    /// Unexported functions with no callers are orphan candidates; exported ones may have outside callers.
    pub exported: bool,
    pub comment_lines: u32,
    pub halstead_volume: f64,
    /// Named-node count of the function subtree.
    pub nodes: u32,
    /// Callee expressions, e.g. `os.system`, `helper`, `self.run`.
    pub callees: Vec<String>,
    pub byte_range: (usize, usize),
    /// Sorted, deduplicated structural subtree hashes (identifier- and literal-blind).
    #[serde(skip)]
    pub shingles: Vec<u64>,
}

impl FuncInfo {
    pub fn lines(&self) -> usize {
        self.end_line - self.start_line + 1
    }
}

#[derive(Debug, Clone)]
pub struct ParsedFile {
    pub path: String,
    pub lang: Lang,
    pub source: String,
    pub total_lines: usize,
    /// Non-blank lines.
    pub loc: usize,
    /// Token weights per simplex part, indexed by `LOGIC..=IMPORT`.
    pub counts: [f64; 6],
    pub funcs: Vec<FuncInfo>,
    /// Identifiers in definition position: `name` fields, assignment/`let` targets, plain parameters.
    pub defs: Vec<String>,
    /// Imported module strings as written (normalised per language).
    pub imports: Vec<String>,
    /// Calls that occur outside every function body.
    pub module_callees: Vec<String>,
    /// Character length of every non-blank line.
    pub line_lengths: Vec<u32>,
    pub has_syntax_errors: bool,
}

impl ParsedFile {
    pub fn func_source(&self, f: &FuncInfo) -> &str {
        &self.source[f.byte_range.0..f.byte_range.1]
    }
}

pub fn parse(lang: Lang, path: &str, source: String) -> Result<ParsedFile> {
    let mut parser = Parser::new();
    parser
        .set_language(&lang.ts_language())
        .context("loading grammar")?;
    let tree = parser
        .parse(&source, None)
        .with_context(|| format!("tree-sitter produced no tree for {path}"))?;
    let root = tree.root_node();

    let mut w = Walker {
        src: &source,
        sp: lang.spec(),
        lang,
        counts: [0.0; 6],
        fn_nodes: vec![],
        comments: vec![],
        defs: vec![],
        imports: vec![],
        module_callees: vec![],
        fn_depth: 0,
    };
    w.visit(root, LOGIC, 0)
        .with_context(|| format!("walking {path}"))?;

    let mut funcs = Vec::with_capacity(w.fn_nodes.len());
    for n in &w.fn_nodes {
        funcs.push(
            w.func_info(*n, &w.comments)
                .with_context(|| format!("function metrics in {path}"))?,
        );
    }
    let (counts, defs, imports, module_callees) = (w.counts, w.defs, w.imports, w.module_callees);

    let line_lengths: Vec<u32> = source
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.chars().count() as u32)
        .collect();
    Ok(ParsedFile {
        path: path.to_string(),
        lang,
        total_lines: source.lines().count(),
        loc: line_lengths.len(),
        counts,
        funcs,
        defs,
        imports,
        module_callees,
        line_lengths,
        has_syntax_errors: root.has_error(),
        source,
    })
}

struct Walker<'a> {
    src: &'a str,
    sp: &'static Spec,
    lang: Lang,
    counts: [f64; 6],
    fn_nodes: Vec<Node<'a>>,
    /// 0-based inclusive row spans of comments and docstrings.
    comments: Vec<(usize, usize)>,
    defs: Vec<String>,
    imports: Vec<String>,
    module_callees: Vec<String>,
    fn_depth: usize,
}

fn text<'a>(src: &'a str, n: Node) -> &'a str {
    &src[n.byte_range()]
}

fn is_comment(kind: &str) -> bool {
    kind.contains("comment")
}

fn is_literal(kind: &str) -> bool {
    kind.contains("string")
        && !kind.contains("string_content")
        && (kind.ends_with("string")
            || kind.ends_with("string_literal")
            || kind == "template_string")
        || kind.contains("integer")
        || kind.contains("float")
        || kind.ends_with("number_literal")
        || matches!(
            kind,
            "number"
                | "char_literal"
                | "character_literal"
                | "rune_literal"
                | "int_literal"
                | "imaginary_literal"
                | "true"
                | "false"
                | "none"
                | "null"
                | "nil"
                | "null_literal"
                | "boolean_literal"
                | "regex"
        )
}

fn is_boilerplate(kind: &str) -> bool {
    kind == "type"
        || kind == "type_identifier"
        || kind.ends_with("_type")
        || kind.starts_with("type_")
        || matches!(
            kind,
            "decorator"
                | "attribute_item"
                | "inner_attribute_item"
                | "annotation"
                | "marker_annotation"
                | "modifiers"
                | "visibility_modifier"
                | "pass_statement"
                | "empty_statement"
        )
}

fn is_punct(kind: &str) -> bool {
    !kind.is_empty() && kind.chars().all(|c| "(){}[];,.:".contains(c))
        || matches!(kind, "->" | "=>" | "::")
}

fn is_python_docstring(n: Node, lang: Lang) -> bool {
    lang == Lang::Python
        && n.kind() == "expression_statement"
        && n.named_child_count() == 1
        && n.named_child(0).is_some_and(|c| c.kind() == "string")
        && n.prev_named_sibling().is_none()
        && n.parent()
            .is_some_and(|p| p.kind() == "block" || p.kind() == "module")
}

fn single_stmt(n: Node) -> Option<Node> {
    if !is_block(n.kind()) && n.kind() != "statement_list" {
        return Some(n);
    }
    let mut cur = n.walk();
    let mut kids = n.named_children(&mut cur).filter(|c| !is_comment(c.kind()));
    let first = kids.next()?;
    if kids.next().is_some() {
        return None;
    }
    // Go wraps block bodies in a `statement_list` node.
    if first.kind() == "statement_list" {
        single_stmt(first)
    } else {
        Some(first)
    }
}

fn is_jump(n: Node, sp: &Spec) -> bool {
    let inner = if n.kind() == "expression_statement" && n.named_child_count() == 1 {
        n.named_child(0)
    } else {
        Some(n)
    };
    inner.is_some_and(|i| sp.jumps.contains(&i.kind()))
}

/// Guard = assertion, error-handler clause, or an `if` without `else` whose only statement exits early.
fn is_guard(n: Node, src: &str, sp: &Spec) -> bool {
    let k = n.kind();
    if sp.handlers.contains(&k) || sp.asserts.contains(&k) {
        return true;
    }
    if k == "macro_invocation" {
        return n.child_by_field_name("macro").is_some_and(|m| {
            let t = text(src, m);
            t.starts_with("assert") || t.starts_with("debug_assert")
        });
    }
    if sp.ifs.contains(&k) && n.child_by_field_name("alternative").is_none() {
        return n
            .child_by_field_name("consequence")
            .and_then(single_stmt)
            .is_some_and(|s| is_jump(s, sp));
    }
    false
}

impl<'a> Walker<'a> {
    fn visit(&mut self, n: Node<'a>, inherited: usize, depth: usize) -> Result<()> {
        if depth > MAX_DEPTH {
            bail!("syntax tree deeper than {MAX_DEPTH} levels");
        }
        let (kind, sp, src) = (n.kind(), self.sp, self.src);
        let is_fn = sp.functions.contains(&kind);
        if is_fn {
            self.fn_nodes.push(n);
        }
        if kind != "keyword_argument"
            && let Some(nm) = n.child_by_field_name("name")
            && nm.kind().contains("identifier")
        {
            self.defs.push(text(src, nm).to_string());
        }
        let target = match kind {
            "assignment" => n.child_by_field_name("left"),
            "let_declaration" => n.child_by_field_name("pattern"),
            _ => None,
        };
        if let Some(t) = target.filter(|t| t.kind() == "identifier") {
            self.defs.push(text(src, t).to_string());
        }
        if matches!(kind, "parameters" | "formal_parameters" | "parameter_list") {
            for i in 0..n.named_child_count() {
                if let Some(c) = n.named_child(i as _).filter(|c| c.kind() == "identifier") {
                    self.defs.push(text(src, c).to_string());
                }
            }
        }
        if sp.imports.contains(&kind) {
            self.imports.extend(parse_imports(self.lang, text(src, n)));
        }
        if self.fn_depth == 0 && sp.calls.contains(&kind) {
            self.module_callees.push(callee(n, src));
        }

        let doc = is_python_docstring(n, self.lang);
        if is_comment(kind) || doc {
            self.comments
                .push((n.start_position().row, n.end_position().row));
            self.counts[COMMENT] += text(src, n).split_whitespace().count().max(1) as f64;
            return Ok(());
        }
        if n.is_named() && is_literal(kind) {
            self.counts[LITERAL] += 1.0;
            return Ok(());
        }
        let cat = if sp.imports.contains(&kind) {
            IMPORT
        } else if is_guard(n, src, sp) {
            GUARD
        } else if is_boilerplate(kind) {
            BOILERPLATE
        } else {
            inherited
        };
        let n_children = n.child_count();
        if n_children == 0 {
            if n.byte_range().is_empty() {
                return Ok(()); // empty-file root or a MISSING node from error recovery: not a token
            }
            let c = if !n.is_named() && is_punct(kind) {
                BOILERPLATE
            } else {
                cat
            };
            self.counts[c] += 1.0;
            return Ok(());
        }
        self.fn_depth += usize::from(is_fn);
        for i in 0..n_children {
            if let Some(c) = n.child(i as _) {
                self.visit(c, cat, depth + 1)?;
            }
        }
        self.fn_depth -= usize::from(is_fn);
        Ok(())
    }

    fn func_info(&self, n: Node<'a>, comments: &[(usize, usize)]) -> Result<FuncInfo> {
        let mut m = Metrics {
            src: self.src,
            sp: self.sp,
            lang: self.lang,
            cyc: 1,
            cog: 0,
            max_nest: 0,
            assigns: 0,
            calls: 0,
            conds: 0,
            arith: 0,
            guards: 0,
            err: false,
            nodes: 0,
            callees: vec![],
            ops: HashSet::new(),
            operands: HashSet::new(),
            n_ops: 0,
            n_operands: 0,
        };
        m.walk(n, 0, 0, true)?;
        let mut shingles = vec![];
        shingle(n, &mut shingles, 0)?;
        shingles.sort_unstable();
        shingles.dedup();

        let (start, end) = (n.start_position().row, n.end_position().row);
        // Comments inside the function plus the contiguous comment block directly above it.
        let mut comment_lines: usize = comments
            .iter()
            .filter(|(s, _)| *s >= start && *s <= end)
            .map(|(s, e)| e - s + 1)
            .sum();
        let mut above = start;
        while let Some((s, _)) = comments.iter().find(|(_, e)| above > 0 && *e == above - 1) {
            comment_lines += comments
                .iter()
                .find(|(c, _)| c == s)
                .map_or(0, |(s, e)| e - s + 1);
            above = *s;
        }
        let vocab = (m.ops.len() + m.operands.len()).max(2) as f64;
        let name = func_name(n, self.src);
        Ok(FuncInfo {
            exported: is_exported(n, self.lang, &name, self.src),
            name,
            start_line: start + 1,
            end_line: end + 1,
            cyclomatic: m.cyc,
            cognitive: m.cog,
            max_nesting: m.max_nest,
            assignments: m.assigns,
            calls: m.calls,
            conditions: m.conds,
            arith: m.arith,
            guards: m.guards,
            has_error_handling: m.err,
            comment_lines: comment_lines as u32,
            halstead_volume: (m.n_ops + m.n_operands) as f64 * vocab.log2(),
            nodes: m.nodes,
            callees: m.callees,
            byte_range: (n.start_byte(), n.end_byte()),
            shingles,
        })
    }
}

struct Metrics<'a> {
    src: &'a str,
    sp: &'static Spec,
    lang: Lang,
    cyc: u32,
    cog: u32,
    max_nest: u32,
    assigns: u32,
    calls: u32,
    conds: u32,
    arith: u32,
    guards: u32,
    err: bool,
    nodes: u32,
    callees: Vec<String>,
    ops: HashSet<&'a str>,
    operands: HashSet<&'a str>,
    n_ops: u32,
    n_operands: u32,
}

impl<'a> Metrics<'a> {
    fn walk(&mut self, n: Node<'a>, nest: u32, depth: usize, root: bool) -> Result<()> {
        if depth > MAX_DEPTH {
            bail!("syntax tree deeper than {MAX_DEPTH} levels");
        }
        let (kind, sp, src) = (n.kind(), self.sp, self.src);
        if !root && sp.functions.contains(&kind) {
            return Ok(()); // nested functions are measured as their own FuncInfo
        }
        if n.is_named() {
            self.nodes += 1;
        }
        if n.child_count() == 0 {
            if !is_comment(kind) {
                let t = text(src, n);
                if n.is_named() {
                    self.n_operands += 1;
                    self.operands.insert(t);
                } else {
                    self.n_ops += 1;
                    self.ops.insert(t);
                }
            }
            return Ok(());
        }
        let mut child_nest = nest;
        if sp.branches.contains(&kind) {
            self.conds += 1;
            self.cyc += 1;
            self.cog += 1 + nest;
            child_nest = nest + 1;
            self.max_nest = self.max_nest.max(child_nest);
        } else if is_bool_op(n, src) {
            self.conds += 1;
            self.cyc += 1;
            self.cog += 1;
        }
        if sp.assigns.contains(&kind)
            && (!kind.ends_with("declarator") && kind != "var_spec"
                || n.child_by_field_name("value").is_some())
        {
            self.assigns += 1;
        }
        if is_arith(n, src) {
            self.arith += 1;
        }
        if sp.calls.contains(&kind) {
            self.calls += 1;
            self.callees.push(callee(n, src));
        }
        if sp.tries.contains(&kind)
            || (self.lang == Lang::Go && kind == "if_statement" && go_err_check(n, src))
        {
            self.err = true;
        }
        if is_guard(n, src, sp) {
            self.guards += 1;
        }
        for i in 0..n.child_count() {
            if let Some(c) = n.child(i as _) {
                self.walk(c, child_nest, depth + 1, false)?;
            }
        }
        Ok(())
    }
}

fn is_bool_op(n: Node, src: &str) -> bool {
    (n.kind() == "boolean_operator" || n.kind().contains("binary"))
        && n.child_by_field_name("operator")
            .is_some_and(|o| matches!(text(src, o), "&&" | "||" | "and" | "or" | "??"))
}

fn is_arith(n: Node, src: &str) -> bool {
    let k = n.kind();
    k.starts_with("augmented_assignment")
        || k.starts_with("compound_assignment")
        || (k.contains("binary")
            && n.child_by_field_name("operator").is_some_and(|o| {
                matches!(
                    text(src, o),
                    "+" | "-" | "*" | "/" | "%" | "**" | "//" | "<<" | ">>" | "&" | "|" | "^" | "@"
                )
            }))
}

fn go_err_check(n: Node, src: &str) -> bool {
    n.child_by_field_name("condition")
        .is_some_and(|c| text(src, c).contains("err != nil"))
}

fn clip(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(80)
        .collect()
}

fn callee(n: Node, src: &str) -> String {
    if let Some(name) = n.child_by_field_name("name") {
        return match n.child_by_field_name("object") {
            Some(obj) => clip(&format!("{}.{}", text(src, obj), text(src, name))),
            None => clip(text(src, name)),
        };
    }
    ["function", "macro", "constructor", "type"]
        .iter()
        .find_map(|f| n.child_by_field_name(f))
        .map_or_else(String::new, |c| clip(text(src, c)))
}

fn func_name(n: Node, src: &str) -> String {
    if let Some(nm) = n.child_by_field_name("name") {
        return text(src, nm).to_string();
    }
    if let Some(mut d) = n.child_by_field_name("declarator") {
        while !d.kind().contains("identifier") {
            match d.child_by_field_name("declarator") {
                Some(next) => d = next,
                None => break,
            }
        }
        return text(src, d).to_string();
    }
    if let Some(p) = n.parent()
        && p.kind() == "variable_declarator"
        && let Some(nm) = p.child_by_field_name("name")
    {
        return text(src, nm).to_string();
    }
    format!("<anonymous@{}>", n.start_position().row + 1)
}

fn is_exported(n: Node, lang: Lang, name: &str, src: &str) -> bool {
    let child_kinds = || (0..n.child_count()).filter_map(|i| n.child(i as _));
    match lang {
        Lang::Python => !name.starts_with('_'),
        Lang::Go => name.chars().next().is_some_and(char::is_uppercase),
        Lang::Rust => child_kinds().any(|c| c.kind() == "visibility_modifier"),
        Lang::Java => child_kinds().any(|c| {
            c.kind() == "modifiers"
                && (text(src, c).contains("public") || text(src, c).contains("protected"))
        }),
        Lang::C | Lang::Cpp => !child_kinds()
            .any(|c| c.kind() == "storage_class_specifier" && text(src, c) == "static"),
        Lang::JavaScript | Lang::TypeScript | Lang::Tsx => {
            let mut cur = n.parent();
            (0..5).any(|_| {
                let hit = cur.is_some_and(|p| p.kind() == "export_statement");
                cur = cur.and_then(|p| p.parent());
                hit
            })
        }
    }
}

fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5)
}

fn hash_str(s: &str) -> u64 {
    s.bytes()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| mix(h, u64::from(b)))
}

/// Bottom-up structural hash; returns `(hash, named_node_count)` and records hashes of large subtrees.
fn shingle(n: Node, out: &mut Vec<u64>, depth: usize) -> Result<(u64, u32)> {
    if depth > MAX_DEPTH {
        bail!("syntax tree deeper than {MAX_DEPTH} levels");
    }
    let mut h = hash_str(n.kind());
    let mut size = u32::from(n.is_named());
    for i in 0..n.child_count() {
        if let Some(c) = n.child(i as _) {
            if is_comment(c.kind()) {
                continue;
            }
            let (ch, cs) = shingle(c, out, depth + 1)?;
            h = mix(h, ch);
            size += cs;
        }
    }
    if n.is_named() && size >= MIN_SHINGLE_NODES {
        out.push(h);
    }
    Ok((h, size))
}

fn quoted(t: &str) -> Vec<String> {
    let mut out = vec![];
    let mut chars = t.char_indices();
    while let Some((i, q)) = chars.next() {
        if q == '"' || q == '\'' || q == '`' {
            let rest = &t[i + 1..];
            if let Some(end) = rest.find(q) {
                out.push(rest[..end].to_string());
                for _ in 0..rest[..=end].chars().count() {
                    chars.next();
                }
            }
        }
    }
    out
}

fn parse_imports(lang: Lang, t: &str) -> Vec<String> {
    let t = t.trim();
    match lang {
        Lang::Python => {
            if let Some(r) = t.strip_prefix("from ") {
                r.split_whitespace()
                    .next()
                    .map(str::to_string)
                    .into_iter()
                    .collect()
            } else if let Some(r) = t.strip_prefix("import ") {
                r.split(',')
                    .filter_map(|p| p.split_whitespace().next())
                    .map(str::to_string)
                    .collect()
            } else {
                vec![]
            }
        }
        Lang::JavaScript | Lang::TypeScript | Lang::Tsx => quoted(t).into_iter().take(1).collect(),
        Lang::Go => quoted(t),
        Lang::Rust => {
            let body = t.trim_start_matches("pub ").trim_end_matches(';');
            if let Some(r) = body.strip_prefix("extern crate ") {
                return vec![r.split_whitespace().next().unwrap_or(r).to_string()];
            }
            let Some(path) = body.strip_prefix("use ") else {
                return vec![];
            };
            match path.split_once('{') {
                None => vec![path.split(" as ").next().unwrap_or(path).trim().to_string()],
                Some((base, rest)) => {
                    let base = base.trim().trim_end_matches("::");
                    let inner = rest.rsplit_once('}').map_or(rest, |(i, _)| i);
                    inner
                        .split(',')
                        .map(|i| i.split(" as ").next().unwrap_or(i).trim())
                        .filter(|i| !i.is_empty() && !i.contains('{'))
                        .map(|i| {
                            if i == "self" || i == "*" {
                                base.to_string()
                            } else {
                                format!("{base}::{i}")
                            }
                        })
                        .collect()
                }
            }
        }
        Lang::Java => t
            .strip_prefix("import ")
            .map(|r| {
                r.trim_start_matches("static ")
                    .trim_end_matches(';')
                    .trim()
                    .to_string()
            })
            .into_iter()
            .collect(),
        Lang::C | Lang::Cpp => {
            if !t.starts_with("#include") {
                return vec![];
            }
            let r = t.trim_start_matches("#include").trim();
            let inner = r.trim_matches(|c| c == '"' || c == '<' || c == '>');
            vec![
                inner
                    .lines()
                    .next()
                    .unwrap_or(inner)
                    .trim_matches(|c| c == '"' || c == '>')
                    .to_string(),
            ]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(lang: Lang, src: &str) -> ParsedFile {
        parse(lang, "t", src.to_string()).unwrap()
    }

    const PY: &str = "import os\nfrom typing import List\n\n# explain\ndef check(x):\n    \"\"\"Doc.\"\"\"\n    if x is None:\n        return None\n    try:\n        return os.path.join(x, \"a\")\n    except Exception:\n        raise ValueError(\"bad\")\n";

    #[test]
    fn python_metrics() {
        let f = p(Lang::Python, PY);
        assert_eq!(f.funcs.len(), 1);
        let fi = &f.funcs[0];
        assert_eq!(fi.name, "check");
        assert_eq!(fi.cyclomatic, 3); // 1 + if + except
        assert_eq!(fi.cognitive, 2);
        assert_eq!(fi.arith, 0);
        assert_eq!(fi.guards, 2); // early-return if + except handler
        assert!(fi.has_error_handling);
        assert_eq!(fi.comment_lines, 2); // preceding comment + docstring
        assert_eq!(f.imports, vec!["os", "typing"]);
        assert!(f.counts.iter().all(|c| *c >= 0.0));
        assert!(
            f.counts[IMPORT] > 0.0
                && f.counts[GUARD] > 0.0
                && f.counts[COMMENT] > 0.0
                && f.counts[LITERAL] > 0.0
        );
    }

    #[test]
    fn rust_guard_and_try() {
        let f = p(
            Lang::Rust,
            "use std::fs;\nfn a(x: i32) -> Result<i32, String> {\n    if x < 0 {\n        return Err(\"neg\".into());\n    }\n    let s = fs::read_to_string(\"p\")?;\n    Ok(s.len() as i32)\n}\n",
        );
        let fi = &f.funcs[0];
        assert_eq!((fi.guards, fi.has_error_handling), (1, true));
        assert_eq!(f.imports, vec!["std::fs"]);
    }

    #[test]
    fn go_error_check_and_imports() {
        let f = p(
            Lang::Go,
            "package main\nimport (\n\t\"fmt\"\n\t\"os\"\n)\nfunc A() error {\n\tif err := f(); err != nil {\n\t\treturn err\n\t}\n\tfmt.Println(1)\n\treturn nil\n}\n",
        );
        assert_eq!(f.imports, vec!["fmt", "os"]);
        assert!(f.funcs[0].has_error_handling);
        assert_eq!(f.funcs[0].guards, 1);
    }

    #[test]
    fn js_ts_java_c_cpp_find_functions() {
        let js = p(
            Lang::JavaScript,
            "import a from './a';\nfunction f(x){ if (x && y) { return 1 } return 2 }\nconst g = () => f(1);\n",
        );
        assert_eq!(
            js.funcs.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            vec!["f", "g"]
        );
        assert_eq!(js.funcs[0].cyclomatic, 3); // 1 + if + &&
        assert_eq!(js.imports, vec!["./a"]);
        let ts = p(
            Lang::TypeScript,
            "function f(x: number): number { return x }\n",
        );
        assert_eq!(ts.funcs.len(), 1);
        let tsx = p(Lang::Tsx, "const C = () => <div/>;\n");
        assert_eq!(tsx.funcs.len(), 1);
        let java = p(
            Lang::Java,
            "import java.util.List;\nclass A { int f(int x){ if (x<0) { throw new E(); } return x; } }\n",
        );
        assert_eq!((java.funcs.len(), java.funcs[0].guards), (1, 1));
        assert_eq!(java.imports, vec!["java.util.List"]);
        let c = p(
            Lang::C,
            "#include <stdio.h>\nint f(int x){ if (x) { return 1; } return 0; }\n",
        );
        assert_eq!(
            (c.funcs[0].name.as_str(), c.imports.clone()),
            ("f", vec!["stdio.h".to_string()])
        );
        let cpp = p(
            Lang::Cpp,
            "int Foo::bar(int x){ try { return x; } catch (...) { return 0; } }\n",
        );
        assert_eq!(cpp.funcs[0].name, "Foo::bar");
        assert!(cpp.funcs[0].has_error_handling);
    }

    #[test]
    fn renamed_clone_has_same_shingles() {
        let a = p(
            Lang::Python,
            "def a(x, y):\n    if x > y:\n        return x - y\n    return y - x\n",
        );
        let b = p(
            Lang::Python,
            "def zz(p, q):\n    if p > q:\n        return p - q\n    return q - p\n",
        );
        assert_eq!(a.funcs[0].shingles, b.funcs[0].shingles);
    }

    #[test]
    fn export_detection_per_language() {
        let ex = |l, src: &str| {
            p(l, src)
                .funcs
                .iter()
                .map(|f| f.exported)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            ex(Lang::Python, "def a(): pass\ndef _b(): pass\n"),
            [true, false]
        );
        assert_eq!(ex(Lang::Rust, "pub fn a() {}\nfn b() {}\n"), [true, false]);
        assert_eq!(
            ex(Lang::Go, "package m\nfunc A() {}\nfunc b() {}\n"),
            [true, false]
        );
        assert_eq!(
            ex(Lang::JavaScript, "export function a(){}\nfunction b(){}\n"),
            [true, false]
        );
        assert_eq!(
            ex(Lang::Java, "class C { public void a(){} void b(){} }\n"),
            [true, false]
        );
        assert_eq!(
            ex(Lang::C, "int a(){return 1;}\nstatic int b(){return 1;}\n"),
            [true, false]
        );
    }

    #[test]
    fn empty_and_blank_files_have_no_tokens() {
        for src in ["", "\n\n  \n"] {
            assert_eq!(p(Lang::Python, src).counts.iter().sum::<f64>(), 0.0);
        }
    }

    #[test]
    fn extension_mapping() {
        use std::path::Path;
        assert_eq!(Lang::from_path(Path::new("a/b.tsx")), Some(Lang::Tsx));
        assert_eq!(Lang::from_path(Path::new("a/b.md")), None);
    }
}
