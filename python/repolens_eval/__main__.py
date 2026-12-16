"""`python -m repolens_eval <command>`: ingest, synth, cv, ood, figures, corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import analysis, corpus, cv, manifest, run_analysis, synthetic, univariate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="repolens-eval", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="build a manifest from root/<label>/<repo>/ directories")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("synth", help="generate the synthetic demo corpus and its manifest")
    s.add_argument("--out", required=True)
    s.add_argument("--repos-per-class", type=int, default=8)
    s.add_argument("--files-per-repo", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("cv", help="repository-grouped k-fold cross-validation")
    s.add_argument("--manifest", required=True)
    s.add_argument("--workdir", required=True)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("ood", help="leave-one-language/generator-out evaluation")
    s.add_argument("--manifest", required=True)
    s.add_argument("--workdir", required=True)
    s.add_argument("--by", choices=["language", "generator"], required=True)

    s = sub.add_parser("figures", help="draw the evidence figures into --out")
    s.add_argument("--fixtures", required=True)
    s.add_argument(
        "--corpus", required=True, help="synth output dir (has human/ and ai_generated/)"
    )
    s.add_argument("--hybrid-repo", required=True, help="git repo from scripts/make_histories.sh")
    s.add_argument("--out", required=True)

    s = sub.add_parser(
        "corpus", help="clone labelled real repos, verify labels via commit trailers"
    )
    s.add_argument("--repos", required=True, help="CSV with url,label,name")
    s.add_argument("--out", required=True)
    s.add_argument(
        "--allow-post-2022-human",
        action="store_true",
        help="skip the pre-2022 check for human repos (they then only mean 'no AI trailers')",
    )

    s = sub.add_parser("univariate", help="per-feature ROC-AUC, human vs ai_generated, by language")
    s.add_argument("--root", required=True, help="corpus dir with human/ and ai_generated/")

    s = sub.add_parser("stats", help="run the statistical analyses and draw their figures")
    for flag in (
        "oof-dir",
        "heldout",
        "era-a",
        "era-c",
        "matched-root",
        "lolo",
        "unmatched",
        "kinematics",
        "out",
    ):
        s.add_argument(f"--{flag}", required=True)

    s = sub.add_parser("kinematics", help="git kinematics of every clone, per cohort root")
    s.add_argument("--root", action="append", required=True, help="cohort=path, repeatable")
    s.add_argument("--out", required=True)

    a = p.parse_args(argv)
    if a.cmd == "ingest":
        rows = manifest.ingest_directory(a.root, a.out)
        print(f"{len(rows)} files from {len({r.repo for r in rows})} repositories -> {a.out}")
    elif a.cmd == "synth":
        rows = synthetic.generate(a.out, a.repos_per_class, a.files_per_repo, a.seed)
        print(f"{len(rows)} files -> {Path(a.out) / 'manifest.csv'}")
    elif a.cmd == "cv":
        print(json.dumps(cv.cross_validate(a.manifest, a.workdir, a.folds, a.seed), indent=2))
    elif a.cmd == "stats":
        run_analysis.run(
            *map(Path, (a.oof_dir, a.heldout, a.era_a, a.era_c, a.matched_root, a.lolo)),
            Path(a.unmatched),
            Path(a.kinematics),
            Path(a.out),
        )
    elif a.cmd == "kinematics":
        roots = dict(r.split("=", 1) for r in a.root)
        k = analysis.kinematics({name: Path(path) for name, path in roots.items()})
        Path(a.out).write_text(json.dumps(k))
        print(f"{len(k)} repositories -> {a.out}")
    elif a.cmd == "univariate":
        rows = univariate.collect(a.root)
        groups = {"all": None, "python": {"python"}, "js_ts": {"javascript", "typescript", "tsx"}}
        print(
            json.dumps({g: univariate.feature_aucs(rows, ls) for g, ls in groups.items()}, indent=1)
        )
    elif a.cmd == "corpus":
        for c in corpus.build(
            a.repos, a.out, None if a.allow_post_2022_human else corpus.PRE_AI_CUTOFF
        ):
            print(f"{c.name}: {c.label}, {c.commits} commits, {c.ai_trailer_share:.0%} AI trailers")
    elif a.cmd == "figures":
        from . import figures

        for path in figures.build_all(*map(Path, (a.fixtures, a.corpus, a.hybrid_repo, a.out))):
            print(path)
    else:
        print(json.dumps(cv.leave_group_out(a.manifest, a.by, a.workdir), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
