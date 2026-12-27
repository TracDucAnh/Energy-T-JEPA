# find_seed0_numbers.py
# ─────────────────────────────────────────────────────────────────────────────
# Paper-wide revision after the 10M seeds (10M_SEEDS.md, section 5): every place that quotes a seed-0 number of
# tab:main (paper/*.tex, README.md, project_page/data.js and index.html), with its context and the mean ± sd that
# replaces it. Values are matched as printed (one decimal, optionally signed); the same value can mean something
# else, so every hit is reviewed by hand, never replaced automatically. Cells whose mean rounds to the seed-0
# value are skipped unless --all.
#
#   python src/find_seed0_numbers.py --table results/seeds_10M/seed_table.json --out results/seeds_10M/revision.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FILES = ["paper/*.tex", "README.md", "project_page/data.js", "project_page/index.html"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", default="results/seeds_10M/seed_table.json")
    p.add_argument("--out", default="results/seeds_10M/revision.md")
    p.add_argument("--all", action="store_true", help="also cells whose mean rounds to the seed-0 value")
    args = p.parse_args()
    table = json.loads(Path(args.table).read_text())
    files = [f for g in FILES for f in sorted(Path(".").glob(g))]
    text = {f: f.read_text(errors="ignore").splitlines() for f in files}
    L = ["# Seed-0 numbers of tab:main quoted in the paper, README and project page", "",
         "Each hit: file:line, the line, and the mean ± sd that replaces the value if the line means that cell.", ""]
    for model, cols in table.items():
        for col, c in cols.items():
            if c["seed0"] is None or c["mean"] is None:
                continue
            signed = col.startswith("Δ")
            old = f"{c['seed0']:+.1f}" if signed else f"{c['seed0']:.1f}"
            new = (f"{c['mean']:+.1f}" if signed else f"{c['mean']:.1f}") + (f" ± {c['sd']:.1f}" if c["sd"] else "")
            if old.lstrip("+") == new.split(" ")[0].lstrip("+") and not args.all:
                continue
            pat = re.compile(r"(?<![\d.])" + re.escape(old.lstrip("+")) + r"(?![\d])")
            hits = [(f, i + 1, line.strip()) for f, lines in text.items() for i, line in enumerate(lines)
                    if pat.search(line)]
            if hits:
                L += [f"## `{model}` · {col}: {old} → {new}", ""]
                L += [f"- `{f}:{n}` {line[:160]}" for f, n, line in hits] + [""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
