#!/usr/bin/env bash
# Builds three synthetic git repositories from fixtures/ under <outdir>:
#   human/   - human fixtures added one per commit, then small hand edits
#   ai/      - AI-glue fixtures added one per commit, each followed by a "fix" commit
#   hybrid/  - one file growing by 6 human functions, then 6 AI-glue functions (style shift expected)
# Dates are fixed so output is reproducible.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:?usage: make_histories.sh <outdir>}"
mkdir -p "$out"

n=0
commit() { # repo message
  n=$((n + 1))
  local d; d=$(printf '2024-01-%02dT12:00:00+0000' "$n")
  git -C "$1" add -A
  GIT_AUTHOR_DATE="$d" GIT_COMMITTER_DATE="$d" \
    git -C "$1" -c user.name=fixture -c user.email=fixture@example.com commit -q -m "$2"
}
init() { rm -rf "${out:?}/$1"; mkdir -p "$out/$1"; git -C "$out/$1" init -q -b main; n=0; }

init human
for f in "$here"/fixtures/human/*.py; do cp "$f" "$out/human/"; commit "$out/human" "add $(basename "$f")"; done
for f in "$out"/human/*.py; do echo "# reviewed" >> "$f"; commit "$out/human" "note $(basename "$f")"; done

init ai
for f in "$here"/fixtures/ai_glue/*.py; do
  cp "$f" "$out/ai/"; commit "$out/ai" "add $(basename "$f")"
  sed -i '1i # fix: tidy' "$out/ai/$(basename "$f")"; commit "$out/ai" "fix $(basename "$f")"
done

init hybrid
# Style shifts are detected per file, so one file grows: 6 human functions, then 6 glue functions.
blocks() { # dir count -> NUL-free stream of top-level def blocks, one file per block in $tmp
  python3 - "$1" "$2" "$3" <<'PY'
import pathlib, re, sys
src, count, dest = pathlib.Path(sys.argv[1]), int(sys.argv[2]), pathlib.Path(sys.argv[3])
chunks = []
for f in sorted(src.glob("*.py")):
    chunks += [c.rstrip() + "\n" for c in re.split(r"(?m)^(?=def )", f.read_text()) if c.startswith("def ")]
for i, c in enumerate(chunks[:count]):
    (dest / f"{src.name}_{i:02d}.txt").write_text(c)
PY
}
tmp="$(mktemp -d)"
blocks "$here/fixtures/human" 6 "$tmp"
blocks "$here/fixtures/ai_glue" 6 "$tmp"
for c in "$tmp"/human_*.txt "$tmp"/ai_glue_*.txt; do
  { cat "$c"; echo; } >> "$out/hybrid/core.py"; commit "$out/hybrid" "append $(basename "$c" .txt)"
done
rm -r "${tmp:?}"
echo "histories written to $out"
