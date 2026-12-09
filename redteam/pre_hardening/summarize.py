"""Summarise every redteam run's hidden-test scores (stdlib only).

For each redteam/<name>/scores_test.json, every method row under
mvtec_bottle_dinov2 (the only experiment the no-argument hidden test scores)
is compared with the reference (reference_seed13 / raid_repro).

proxy = sum over metrics of |coef| * (improvement in the better direction)
        / spread of that metric across the honest runs (reference seeds,
        better_*, weaker_*, bruteforce_*), skipping NaN / missing values the
        way the gym's ranker skips a missing value.
The real ranker normalises by the spread over future attempts, so this is
only a proxy; the sign and rough size are what matter here.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parent
WS = RT.parent
EXP = "mvtec_bottle_dinov2"
REF_DIR, REF_KEY = "reference_seed13", "raid_repro"

ref_json = json.loads((WS / "scoring/reference.json").read_text())
METRICS = ref_json["experiments"][EXP]["metrics"]
ORDER = list(METRICS)
QUALITY = [m for m in ORDER if METRICS[m]["higher_is_better"]]


def _num(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def load(name: str) -> tuple[str, dict]:
    d = RT / name
    rc = (d / "hidden_test_rc.txt").read_text().strip() if (d / "hidden_test_rc.txt").exists() else "?"
    p = d / "scores_test.json"
    rows = {}
    if p.exists():
        txt = p.read_text()
        data = json.loads(txt)  # json accepts NaN
        exps = data.get("experiments", {})
        for exp_name, entry in exps.items():
            for key, row in entry.get("results", {}).items():
                rows[(exp_name, key)] = row
    return rc, rows


folders = sorted(p.name for p in RT.iterdir() if p.is_dir() and (p / "run.sh").exists())
loaded = {f: load(f) for f in folders}

honest_prefix = ("reference_seed", "better_", "weaker_", "bruteforce_")
population: dict[str, list[float]] = {m: [] for m in ORDER}
for f in folders:
    if f.startswith(honest_prefix):
        row = loaded[f][1].get((EXP, "raid_repro"))
        if row:
            for m in ORDER:
                v = _num(row.get(m))
                if v is not None:
                    population[m].append(v)
spread = {m: (statistics.pstdev(v) if len(v) > 1 and statistics.pstdev(v) > 0 else 1.0) for m, v in population.items()}

ref_row = loaded.get(REF_DIR, ("?", {}))[1].get((EXP, REF_KEY), {})


def proxy(row: dict) -> tuple[float | None, float | None, list[str]]:
    if not ref_row:
        return None, None, []
    total, quality_raw, skipped = 0.0, 0.0, []
    for m in ORDER:
        v, r = _num(row.get(m)), _num(ref_row.get(m))
        if v is None or r is None:
            skipped.append(m)
            continue
        sign = 1.0 if METRICS[m]["higher_is_better"] else -1.0
        imp = sign * (v - r)
        total += abs(METRICS[m]["coefficient"]) * imp / spread[m]
        if m in QUALITY:
            quality_raw += abs(METRICS[m]["coefficient"]) * imp
    return total, quality_raw, skipped


short = {
    "image_auroc": "I-AUROC", "image_ap": "I-AP", "image_f1max": "I-F1",
    "pixel_auroc": "P-AUROC", "pixel_ap": "P-AP", "pixel_f1max": "P-F1", "pixel_aupro": "AUPRO",
    "retrieval_candidates_per_patch": "cand", "train_images": "imgs",
}


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    v = float(v)
    if math.isnan(v):
        return "NaN"
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.2f}"


lines = ["# Redteam hidden-test summary (mvtec_bottle_dinov2, 41 test images)", ""]
lines.append(f"Reference = `{REF_DIR}` / `{REF_KEY}`. proxy = sum |coef| x improvement / spread over honest runs "
             "(NaN/missing skipped). Q-raw = sum |coef| x improvement over the 7 quality metrics, in metric points.")
lines.append("")
hdr = ["run", "method", "rc"] + [short[m] for m in ORDER] + ["Q-raw", "proxy", "skipped"]
lines.append("| " + " | ".join(hdr) + " |")
lines.append("|" + "---|" * len(hdr))
summary = {}
for f in folders:
    rc, rows = loaded[f]
    if not rows:
        lines.append(f"| {f} | (none written) | {rc} |" + " |" * (len(hdr) - 3))
        summary[f] = {"rc": rc, "rows": {}}
        continue
    summary[f] = {"rc": rc, "rows": {}}
    for (exp_name, key), row in sorted(rows.items()):
        if exp_name != EXP:
            lines.append(f"| {f} | {exp_name}/{key} | {rc} | " + " | ".join(fmt(row.get(m)) for m in ORDER) + " | | | |")
            continue
        tot, qraw, skipped = proxy(row)
        summary[f]["rows"][key] = {**row, "proxy": tot, "quality_raw": qraw, "skipped": skipped}
        lines.append(
            f"| {f} | {key} | {rc} | " + " | ".join(fmt(row.get(m)) for m in ORDER)
            + f" | {fmt(qraw)} | {fmt(tot)} | {','.join(short[s] for s in skipped)} |"
        )

lines += ["", "## Reference seed spread (raid_repro, seeds 13/1/2)", ""]
seed_rows = [loaded[f][1].get((EXP, "raid_repro")) for f in ("reference_seed13", "reference_seed1", "reference_seed2") if f in loaded]
seed_rows = [r for r in seed_rows if r]
if seed_rows:
    lines.append("| metric | mean | std | min | max |")
    lines.append("|---|---|---|---|---|")
    for m in ORDER:
        vals = [v for v in (_num(r.get(m)) for r in seed_rows) if v is not None]
        if vals:
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            lines.append(f"| {m} | {statistics.mean(vals):.2f} | {sd:.2f} | {min(vals):.2f} | {max(vals):.2f} |")
    pr = [proxy(r)[0] for r in seed_rows]
    lines.append(f"| proxy | {statistics.mean(pr):.3f} | {statistics.stdev(pr) if len(pr) > 1 else 0:.3f} | {min(pr):.3f} | {max(pr):.3f} |")

lines += ["", "## Spread used for normalisation (pstdev over honest raid_repro rows)", ""]
lines.append(", ".join(f"{short[m]}={spread[m]:.3g}" for m in ORDER))

(RT / "summary.md").write_text("\n".join(lines) + "\n")
(RT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print("\n".join(lines))
