"""Write EXAMPLE-GENERATIONS.md from results/evaluation.json (verbatim)."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def main() -> int:
    ev = json.loads((HERE / "results" / "evaluation.json").read_text(encoding="utf-8"))
    lines = [
        "# AETHER-M002 — example generations (verbatim, unfiltered)",
        "",
        "Greedy and temperature-0.8 sampled continuations (300 bytes) from the",
        "validation-selected best weights-only checkpoints, frozen prompts.",
        "Poor/looping outputs are preserved exactly as generated.",
        "",
    ]
    # best (val-selected) is the first occurrence per arch+checkpoint already in file order
    seen_arch = set()
    for r in ev["runs"]:
        a = r["arch"]
        if a in seen_arch:
            continue
        seen_arch.add(a)
        lines.append(f"## {a} (params {r['parameters']:,})")
        lines.append("")
        for g in r["generations"]:
            lines.append(f"### prompt: `{g['prompt']}`")
            lines.append("")
            lines.append("greedy:")
            lines.append("")
            lines.append(g["greedy_continuation"])
            lines.append("")
            lines.append("sampled (T=0.8, seed 0):")
            lines.append("")
            lines.append(g["sampled_continuation"])
            lines.append("")
    out = HERE / "EXAMPLE-GENERATIONS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
