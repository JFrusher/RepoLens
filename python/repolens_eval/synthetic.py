"""Seeded synthetic corpus: human-like, AI-glue-like and hybrid repositories in Python and JavaScript.

This corpus exists to exercise the pipeline (ingestion, grouped CV, OOD splits, calibration). The
styles are caricatures written by the RepoLens authors, so scores on it say nothing about
performance on real repositories.
"""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

from .manifest import Row, write_manifest

NOUNS = [
    "user",
    "order",
    "item",
    "invoice",
    "session",
    "report",
    "ticket",
    "account",
    "product",
    "payment",
]
WORDS = [
    "clamp",
    "lerp",
    "rolling_median",
    "knn",
    "bisect_left",
    "ewma",
    "dedupe",
    "zigzag",
    "kadane",
    "rle",
]
DIALECTS = ("gpt-like", "claude-like", "copilot-like")


def _human_py(rng: random.Random, name: str) -> str:
    a, b, c = rng.randint(2, 9), rng.randint(1, 5), rng.randint(3, 11)
    return rng.choice(
        [
            f"def {name}(xs, k={a}):\n    # stride trick: every k-th sample dominates after the filter\n    acc = []\n    for i, x in enumerate(xs):\n        if i % k == 0 and x > {b}:\n            acc.append(x * {c} - i)\n    return acc\n",
            f"def {name}(s):\n    out, depth = [], 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n            if depth < 0:\n                raise ValueError('unbalanced')\n        out.append(depth * {a})\n    return out\n",
            f"def {name}(n, memo={{}}):\n    if n < {b}:\n        return n\n    if n not in memo:\n        memo[n] = {name}(n - 1) + {name}(n - {a}) % {c}\n    return memo[n]\n",
            f"def {name}(rows, key):\n    groups = {{}}\n    for r in rows:\n        groups.setdefault(r[key], []).append(r)\n    return sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[: {c}]\n",
        ]
    )


def _human_js(rng: random.Random, name: str) -> str:
    a, b = rng.randint(2, 9), rng.randint(1, 5)
    return rng.choice(
        [
            f"function {name}(xs, k = {a}) {{\n  // every k-th sample dominates after the filter\n  const acc = [];\n  for (let i = 0; i < xs.length; i++) {{\n    if (i % k === 0 && xs[i] > {b}) acc.push(xs[i] * {a} - i);\n  }}\n  return acc;\n}}\n",
            f"function {name}(s) {{\n  let depth = 0;\n  const out = [];\n  for (const ch of s) {{\n    if (ch === '(') depth++;\n    else if (ch === ')' && --depth < 0) throw new Error('unbalanced');\n    out.push(depth * {a});\n  }}\n  return out;\n}}\n",
        ]
    )


def _ai_py(noun: str, dialect: int) -> str:
    if dialect == 0:
        return f"""import logging

logger = logging.getLogger(__name__)


# Validate the {noun} data before processing.
def validate_{noun}_data(data):
    try:
        # Check that the data is not None.
        if data is None:
            return False
        return "id" in data
    except Exception as e:
        logger.error("Error validating {noun} data: %s", e)
        raise


# Process the {noun} data and return the result.
def process_{noun}_data(data):
    # Validate the input data.
    if not validate_{noun}_data(data):
        return None
    try:
        # Transform the {noun} data.
        result = transform_{noun}_data(data)
        logger.info("Processed {noun} data successfully")
        return result
    except Exception as e:
        logger.error("Error processing {noun} data: %s", e)
        raise


# Transform the {noun} data.
def transform_{noun}_data(data):
    try:
        # Copy the data to avoid mutating the input.
        result = dict(data)
        result["processed"] = True
        return result
    except Exception as e:
        logger.error("Error transforming {noun} data: %s", e)
        raise


# Legacy formatter kept for compatibility.
def _format_{noun}_response_legacy(response):
    return str(response)
"""
    if dialect == 1:
        return f'''def check_{noun}(payload):
    """Check that the {noun} payload is well formed."""
    try:
        if payload is None:
            raise ValueError("payload is required")
        if "id" not in payload:
            raise ValueError("payload must contain an id")
        return True
    except ValueError:
        return False


def run_{noun}(payload):
    """Run the {noun} workflow and return its result."""
    try:
        if not check_{noun}(payload):
            return None
        return build_{noun}(payload)
    except Exception:
        return None


def build_{noun}(payload):
    """Build the {noun} result from the payload."""
    try:
        return {{**payload, "processed": True}}
    except Exception:
        return None


def _unused_{noun}_helper(value):
    """Unused helper."""
    return value
'''
    return f"""from typing import Optional


def make_{noun}(data: Optional[dict]) -> Optional[dict]:
    # Make the {noun} record.
    try:
        if not data:
            print("No {noun} data provided")
            return None
        return compute_{noun}(data)
    except Exception as exc:
        print(f"Failed to make {noun}: {{exc}}")
        return None


def compute_{noun}(data: dict) -> dict:
    # Compute the {noun} fields.
    try:
        out = dict(data)
        out["computed"] = True
        return out
    except Exception as exc:
        print(f"Failed to compute {noun}: {{exc}}")
        return {{}}


def _legacy_{noun}_dump(data: dict) -> str:
    # Legacy dump kept for compatibility.
    return str(data)
"""


def _ai_js(noun: str, dialect: int) -> str:
    log = "console.error" if dialect != 2 else "console.log"
    return f"""/**
 * Validate the {noun} data.
 */
function validate{noun.title()}Data(data) {{
  try {{
    // Check that the data exists.
    if (!data) {{
      return false;
    }}
    return 'id' in data;
  }} catch (e) {{
    {log}('Error validating {noun} data', e);
    throw e;
  }}
}}

/**
 * Process the {noun} data.
 */
function process{noun.title()}Data(data) {{
  try {{
    // Validate the input first.
    if (!validate{noun.title()}Data(data)) {{
      return null;
    }}
    const result = {{ ...data, processed: true }};
    return result;
  }} catch (e) {{
    {log}('Error processing {noun} data', e);
    throw e;
  }}
}}

function _legacy{noun.title()}Format(x) {{
  return String(x);
}}
"""


def _file(rng: random.Random, label: str, lang: str, noun: str, dialect: int) -> str:
    n_human = rng.randint(3, 6)
    human = _human_py if lang == "python" else _human_js
    human_part = "\n\n".join(human(rng, f"{rng.choice(WORDS)}_{i}") for i in range(n_human))
    ai_part = _ai_py(noun, dialect) if lang == "python" else _ai_js(noun, dialect)
    if label == "human":
        return human_part
    if label == "ai_generated":
        # A fraction of AI files carry one hand-edited function, as real assisted code does.
        return ai_part + ("\n\n" + human(rng, f"tweak_{noun}") if rng.random() < 0.2 else "")
    return human_part + "\n\n" + ai_part


def _commit_all(repo_dir: Path) -> None:
    """The model reads git history, so each synthetic repo is a one-commit repository."""
    ident = ["-c", "user.name=synthetic", "-c", "user.email=synthetic@example.invalid"]
    for args in (["init", "-q"], ["add", "-A"], [*ident, "commit", "-qm", "synthetic corpus"]):
        subprocess.run(["git", "-C", str(repo_dir), *args], check=True, capture_output=True)


def generate(
    out: str | Path, repos_per_class: int = 8, files_per_repo: int = 4, seed: int = 0
) -> list[Row]:
    """Writes `out/<label>/<repo>/*.py|js`, `generator.txt` per repo, and `out/manifest.csv`."""
    out = Path(out)
    rng = random.Random(seed)
    rows: list[Row] = []
    for label in ("human", "ai_generated", "hybrid"):
        for i in range(repos_per_class):
            repo = f"{label}-{i:03d}"
            lang = (
                "javascript" if i % 3 == 2 else "python"
            )  # fixed share so every class has both languages
            dialect = rng.randrange(len(DIALECTS))
            generator = "human" if label == "human" else DIALECTS[dialect]
            repo_dir = out / label / repo
            repo_dir.mkdir(parents=True, exist_ok=True)
            (repo_dir / "generator.txt").write_text(generator + "\n", encoding="utf-8")
            nouns = rng.sample(NOUNS, min(files_per_repo, len(NOUNS)))
            for noun in nouns:
                path = repo_dir / f"{noun}.{'py' if lang == 'python' else 'js'}"
                path.write_text(_file(rng, label, lang, noun, dialect), encoding="utf-8")
                rows.append(Row(f"{label}/{repo}", str(path), label, lang, generator))
            _commit_all(repo_dir)
    write_manifest(rows, out / "manifest.csv", relative_to_manifest=True)
    return rows
