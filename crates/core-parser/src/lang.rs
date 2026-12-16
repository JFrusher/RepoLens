//! Supported languages and their tree-sitter node-kind tables.
//!
//! Every table lists node kinds of the *pinned* grammar versions (see workspace `Cargo.toml`).
//! A kind that does not exist in a grammar is harmless; a kind that is missing silently reduces
//! recall for that language, so the tests in `lib.rs` pin behaviour per language.

use serde::{Deserialize, Serialize};
use std::path::Path;
use tree_sitter::Language;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    Python,
    JavaScript,
    TypeScript,
    Tsx,
    Rust,
    Go,
    Java,
    C,
    Cpp,
}

impl Lang {
    /// Maps a file extension to a language. `.h` is treated as C.
    pub fn from_path(path: &Path) -> Option<Lang> {
        Some(match path.extension()?.to_str()? {
            "py" => Lang::Python,
            "js" | "mjs" | "cjs" | "jsx" => Lang::JavaScript,
            "ts" | "mts" | "cts" => Lang::TypeScript,
            "tsx" => Lang::Tsx,
            "rs" => Lang::Rust,
            "go" => Lang::Go,
            "java" => Lang::Java,
            "c" | "h" => Lang::C,
            "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx" => Lang::Cpp,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Lang::Python => "python",
            Lang::JavaScript => "javascript",
            Lang::TypeScript => "typescript",
            Lang::Tsx => "tsx",
            Lang::Rust => "rust",
            Lang::Go => "go",
            Lang::Java => "java",
            Lang::C => "c",
            Lang::Cpp => "cpp",
        }
    }

    pub(crate) fn ts_language(self) -> Language {
        match self {
            Lang::Python => tree_sitter_python::LANGUAGE.into(),
            Lang::JavaScript => tree_sitter_javascript::LANGUAGE.into(),
            Lang::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Lang::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Lang::Rust => tree_sitter_rust::LANGUAGE.into(),
            Lang::Go => tree_sitter_go::LANGUAGE.into(),
            Lang::Java => tree_sitter_java::LANGUAGE.into(),
            Lang::C => tree_sitter_c::LANGUAGE.into(),
            Lang::Cpp => tree_sitter_cpp::LANGUAGE.into(),
        }
    }

    pub(crate) fn spec(self) -> &'static Spec {
        match self {
            Lang::Python => &PYTHON,
            Lang::JavaScript | Lang::TypeScript | Lang::Tsx => &JS,
            Lang::Rust => &RUST,
            Lang::Go => &GO,
            Lang::Java => &JAVA,
            Lang::C => &C,
            Lang::Cpp => &CPP,
        }
    }
}

type Kinds = &'static [&'static str];

/// Node-kind roles for one language family.
pub(crate) struct Spec {
    /// Function-like definitions (each becomes a `FuncInfo`).
    pub functions: Kinds,
    pub imports: Kinds,
    /// Branching constructs: +1 cyclomatic, +1+nesting cognitive, nesting opener.
    pub branches: Kinds,
    pub assigns: Kinds,
    pub calls: Kinds,
    /// Constructs that mark a function as having explicit error handling.
    pub tries: Kinds,
    /// Early-exit statements; an `if` without `else` whose only statement is one of these is a guard.
    pub jumps: Kinds,
    pub ifs: Kinds,
    pub asserts: Kinds,
    /// Error-handler clauses, counted in the `guard` part of the simplex.
    pub handlers: Kinds,
}

const BLOCKS: Kinds = &["block", "statement_block", "compound_statement"];
pub(crate) fn is_block(kind: &str) -> bool {
    BLOCKS.contains(&kind)
}

static PYTHON: Spec = Spec {
    functions: &["function_definition"],
    imports: &[
        "import_statement",
        "import_from_statement",
        "future_import_statement",
    ],
    branches: &[
        "if_statement",
        "for_statement",
        "while_statement",
        "except_clause",
        "conditional_expression",
        "match_statement",
        "elif_clause",
    ],
    assigns: &["assignment", "augmented_assignment"],
    calls: &["call"],
    tries: &["try_statement"],
    jumps: &[
        "return_statement",
        "raise_statement",
        "continue_statement",
        "break_statement",
    ],
    ifs: &["if_statement"],
    asserts: &["assert_statement"],
    handlers: &["except_clause", "finally_clause"],
};

static JS: Spec = Spec {
    functions: &[
        "function_declaration",
        "function_expression",
        "arrow_function",
        "method_definition",
        "generator_function_declaration",
        "generator_function",
    ],
    imports: &["import_statement"],
    branches: &[
        "if_statement",
        "for_statement",
        "for_in_statement",
        "while_statement",
        "do_statement",
        "switch_case",
        "catch_clause",
        "ternary_expression",
    ],
    assigns: &[
        "assignment_expression",
        "augmented_assignment_expression",
        "variable_declarator",
    ],
    calls: &["call_expression", "new_expression"],
    tries: &["try_statement"],
    jumps: &[
        "return_statement",
        "throw_statement",
        "continue_statement",
        "break_statement",
    ],
    ifs: &["if_statement"],
    asserts: &[],
    handlers: &["catch_clause", "finally_clause"],
};

static RUST: Spec = Spec {
    functions: &["function_item"],
    imports: &["use_declaration", "extern_crate_declaration"],
    branches: &[
        "if_expression",
        "for_expression",
        "while_expression",
        "loop_expression",
        "match_arm",
    ],
    assigns: &[
        "assignment_expression",
        "compound_assignment_expr",
        "let_declaration",
    ],
    calls: &["call_expression", "macro_invocation"],
    tries: &["try_expression"],
    jumps: &[
        "return_expression",
        "continue_expression",
        "break_expression",
    ],
    ifs: &["if_expression"],
    asserts: &[],
    handlers: &[],
};

static GO: Spec = Spec {
    functions: &["function_declaration", "method_declaration", "func_literal"],
    imports: &["import_declaration", "package_clause"],
    branches: &[
        "if_statement",
        "for_statement",
        "expression_case",
        "default_case",
        "type_case",
        "communication_case",
    ],
    assigns: &[
        "assignment_statement",
        "short_var_declaration",
        "inc_statement",
        "dec_statement",
        "var_spec",
    ],
    calls: &["call_expression"],
    tries: &[],
    jumps: &[
        "return_statement",
        "continue_statement",
        "break_statement",
        "goto_statement",
    ],
    ifs: &["if_statement"],
    asserts: &[],
    handlers: &[],
};

static JAVA: Spec = Spec {
    functions: &[
        "method_declaration",
        "constructor_declaration",
        "lambda_expression",
    ],
    imports: &["import_declaration", "package_declaration"],
    branches: &[
        "if_statement",
        "for_statement",
        "enhanced_for_statement",
        "while_statement",
        "do_statement",
        "switch_label",
        "catch_clause",
        "ternary_expression",
    ],
    assigns: &[
        "assignment_expression",
        "variable_declarator",
        "update_expression",
    ],
    calls: &["method_invocation", "object_creation_expression"],
    tries: &["try_statement", "try_with_resources_statement"],
    jumps: &[
        "return_statement",
        "throw_statement",
        "continue_statement",
        "break_statement",
    ],
    ifs: &["if_statement"],
    asserts: &["assert_statement"],
    handlers: &["catch_clause", "finally_clause"],
};

static C: Spec = Spec {
    functions: &["function_definition"],
    imports: &["preproc_include"],
    branches: &[
        "if_statement",
        "for_statement",
        "while_statement",
        "do_statement",
        "case_statement",
        "conditional_expression",
    ],
    assigns: &[
        "assignment_expression",
        "init_declarator",
        "update_expression",
    ],
    calls: &["call_expression"],
    tries: &[],
    jumps: &[
        "return_statement",
        "continue_statement",
        "break_statement",
        "goto_statement",
    ],
    ifs: &["if_statement"],
    asserts: &[],
    handlers: &[],
};

static CPP: Spec = Spec {
    functions: &["function_definition"],
    imports: &["preproc_include", "using_declaration"],
    branches: &[
        "if_statement",
        "for_statement",
        "for_range_loop",
        "while_statement",
        "do_statement",
        "case_statement",
        "catch_clause",
        "conditional_expression",
    ],
    assigns: &[
        "assignment_expression",
        "init_declarator",
        "update_expression",
    ],
    calls: &["call_expression", "new_expression"],
    tries: &["try_statement"],
    jumps: &[
        "return_statement",
        "continue_statement",
        "break_statement",
        "goto_statement",
        "throw_statement",
    ],
    ifs: &["if_statement"],
    asserts: &[],
    handlers: &["catch_clause"],
};
