"""Generate M005 training/timing visuals from recorded evidence only.

Reads run summaries/logs + selection eval JSONs and writes:
  results/visuals/m005_dashboard.html   (self-contained, inline SVG)
  results/visuals/m005_dashboard.png    (if matplotlib is available)
  results/visuals/m005_visual_data.json (extracted series, audit trail)

Usage: py -3 scripts/visualize_m005.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
M005_DIR = HERE.parent
RESULTS = M005_DIR / "results"
VIS = RESULTS / "visuals"
RUNS_DIR = RESULTS / "runs"
SEL_DIR = RESULTS / "evals" / "selection"

CONDS = ("A", "B", "C", "D")
SEEDS = (0, 1)
COLORS = {"A": "#79b8ff", "B": "#e3b341", "C": "#56d364", "D": "#f778ba"}
GREY = "#8b949e"
GRID = "#21262d"
TXT = "#c9d1d9"


def load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_path(doc, *keys):
    cur = doc
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def num(x):
    return float(x) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None


def pick_num(doc, keys):
    for k in keys:
        v = num(doc.get(k)) if isinstance(doc, dict) else None
        if v is not None:
            return v
    return None


def esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def fmt_bytes(x) -> str:
    if x == 0:
        return "0"
    if x == 999424:
        return "1M"
    if x == 2498560:
        return "2.5M"
    if x == 4997120:
        return "5M"
    return f"{x / 1e6:.1f}M"


# ---------------------------------------------------------------- data ----
def collect_runs():
    runs = {}
    for cond in CONDS:
        for seed in SEEDS:
            rd = RUNS_DIR / f"cont_{cond}_seed{seed}"
            summ = load_json(rd / "summary.json") or {}
            wall = pick_num(summ, ("wall_seconds", "wall_time_seconds",
                                    "total_wall_seconds", "elapsed_seconds",
                                    "training_wall_seconds", "wall"))
            loss_pts, val_pts = [], []
            for f in sorted(rd.glob("*.jsonl")):
                for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    b = pick_num(row, ("processed_bytes", "bytes",
                                       "cumulative_bytes", "total_bytes"))
                    lv = pick_num(row, ("loss", "train_loss"))
                    vv = pick_num(row, ("val_bpb", "validation_bpb",
                                        "val_bits_per_byte", "validation_bits_per_byte"))
                    if b is not None and lv is not None:
                        loss_pts.append((b, lv))
                    if b is not None and vv is not None:
                        val_pts.append((b, vv))
            pat = re.compile(r"step\s+(\d+)\s+bytes=(\d+)\s+loss=([\d.]+).*?val_bpb=([\d.]+)")
            for f in sorted(rd.glob("*.log")):
                for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                    m = pat.search(line)
                    if m:
                        b = float(m.group(2))
                        loss_pts.append((b, float(m.group(3))))
                        val_pts.append((b, float(m.group(4))))
            loss_pts.sort()
            val_pts.sort()
            runs[(cond, seed)] = {
                "summary": summ,
                "wall": wall,
                "status": summ.get("status"),
                "best_val": pick_num(summ, ("best_val_bits_per_byte", "best_val_bpb")),
                "loss_pts": loss_pts,
                "val_pts": val_pts,
            }
    return runs


def collect_evals():
    records = []
    for f in sorted(SEL_DIR.glob("*.json")):
        if f.name.endswith(".raw.json"):
            continue
        doc = load_json(f)
        if not doc:
            continue
        ri = doc.get("run_identity") or {}
        cond = ri.get("condition")
        seed = ri.get("parent_seed")
        m = re.search(r"milestone_(\d+)", f.name)
        mval = int(m.group(1)) if m else None
        is_parent = (mval == 19996672) or ("aether-micro-004" in str(doc.get("weights", "")))
        if cond is None:
            mm = re.search(r"cont_([A-D])_seed(\d)", f.name)
            if mm:
                cond, seed = mm.group(1), int(mm.group(2))
        x = 0 if is_parent else mval
        val_bpb = (num(get_path(doc, "validation_bpb", "bits_per_byte"))
                   or num(get_path(doc, "test_bpb", "bits_per_byte"))
                   or pick_num(doc, ("val_bpb", "validation_bpb")))
        wall = pick_num(doc, ("wall_seconds", "eval_wall_seconds",
                              "evaluation_wall_seconds", "seconds",
                              "elapsed_seconds", "wall_time_seconds", "wall"))
        if wall is None and isinstance(doc.get("timing"), dict):
            wall = pick_num(doc["timing"], ("wall_seconds", "seconds", "total_seconds"))
        proc = doc.get("procedural") or {}

        def split_rate(split, key):
            return num(get_path(proc, split, key))

        records.append({
            "file": f.name,
            "cond": cond, "seed": seed, "x": x, "is_parent": bool(is_parent),
            "val_bpb": val_bpb, "wall": wall,
            "ind_fixed": split_rate("in_distribution", "fixed_exact_rate"),
            "fmt": split_rate("unseen_formatting", "fixed_exact_rate"),
            "comb": split_rate("combinations", "fixed_exact_rate"),
            "ood": split_rate("combined_ood", "fixed_exact_rate"),
            "cf": split_rate("counterfactual", "both_fixed_exact_rate"),
            "ind_term": split_rate("in_distribution", "free_termination_rate"),
            "ind_termexact": split_rate("in_distribution", "free_terminated_and_exact_rate"),
            "ind_freeexact": split_rate("in_distribution", "free_exact_rate"),
        })
    return records


# -------------------------------------------------------------- svg bits ----
def line_chart(series, xr, yr, yfmt="{:.2f}", w=800, h=350):
    L, R, T, B = 62, 18, 16, 48
    iw, ih = w - L - R, h - T - B

    def sx(x):
        return L + (x - xr[0]) / (xr[1] - xr[0]) * iw

    def sy(y):
        return T + (yr[1] - y) / (yr[1] - yr[0]) * ih

    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif">']
    for i in range(5):
        yv = yr[0] + (yr[1] - yr[0]) * i / 4
        yy = sy(yv)
        out.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{w - R}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" font-size="11" fill="{TXT}" text-anchor="end">{yfmt.format(yv)}</text>')
    for xv in (0, 999424, 2498560, 4997120):
        if xr[0] <= xv <= xr[1]:
            xx = sx(xv)
            out.append(f'<line x1="{xx:.1f}" y1="{T}" x2="{xx:.1f}" y2="{T + ih}" stroke="{GRID}" stroke-width="1"/>')
            out.append(f'<text x="{xx:.1f}" y="{T + ih + 20}" font-size="11" fill="{TXT}" text-anchor="middle">{fmt_bytes(xv)}</text>')
    out.append(f'<text x="{w - R}" y="{h - 4}" font-size="11" fill="{GREY}" text-anchor="end">continued bytes (per trajectory)</text>')
    for s in series:
        if s.get("faint_pts"):
            pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s["faint_pts"]
                           if yr[0] <= y <= yr[1])
            if pts:
                out.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" stroke-width="1" opacity="0.30"/>')
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s["pts"] if yr[0] <= y <= yr[1])
        if pts:
            dash = ' stroke-dasharray="7 5"' if s.get("dash") else ""
            out.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" stroke-width="2.4"{dash}/>')
            for x, y in s["pts"]:
                if yr[0] <= y <= yr[1]:
                    out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.6" fill="{s["color"]}" stroke="#0e1116" stroke-width="1"/>')
    out.append("</svg>")
    return "".join(out)


def bar_chart(groups, series, ymax, yfmt="{:.2f}", w=800, h=350):
    """series: list of (label, [(value, color), ...]) one entry per group."""
    L, R, T, B = 52, 14, 18, 44
    iw, ih = w - L - R, h - T - B
    n = len(groups)
    ns = len(series)
    gw = iw / max(n, 1)
    bw = min(gw * 0.72 / max(ns, 1), 34)

    def sy(y):
        return T + (ymax - y) / ymax * ih

    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif">']
    for i in range(5):
        yv = ymax * i / 4
        yy = sy(yv)
        out.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{w - R}" y2="{yy:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" font-size="11" fill="{TXT}" text-anchor="end">{yfmt.format(yv)}</text>')
    for gi, g in enumerate(groups):
        gx = L + gi * gw + (gw - bw * ns) / 2
        for si, (label, vals) in enumerate(series):
            v, color = vals[gi]
            if v is None:
                continue
            bx = gx + si * bw
            by = sy(v)
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 2:.1f}" height="{max(T + ih - by, 0):.1f}" fill="{color}"/>')
            out.append(f'<text x="{bx + bw / 2 - 1:.1f}" y="{by - 4:.1f}" font-size="10.5" fill="{TXT}" text-anchor="middle">{v:.2f}</text>')
        out.append(f'<text x="{L + gi * gw + gw / 2:.1f}" y="{T + ih + 20}" font-size="11.5" fill="{TXT}" text-anchor="middle">{esc(g)}</text>')
    out.append("</svg>")
    return "".join(out)


def hbar_chart(items, xmax, vline=None, vline_label="", w=800, unit="s"):
    L, R, T = 118, 70, 10
    rh = 27
    iw = w - L - R
    h = T * 2 + rh * len(items) + 8

    def sx(v):
        return L + v / xmax * iw

    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif">']
    for i in range(5):
        xv = xmax * i / 4
        out.append(f'<line x1="{sx(xv):.1f}" y1="{T}" x2="{sx(xv):.1f}" y2="{h - T}" stroke="{GRID}"/>')
        out.append(f'<text x="{sx(xv):.1f}" y="{h - 2}" font-size="10.5" fill="{TXT}" text-anchor="middle">{xv:.0f}{unit}</text>')
    if vline is not None:
        out.append(f'<line x1="{sx(vline):.1f}" y1="{T}" x2="{sx(vline):.1f}" y2="{h - T - 14}" stroke="#f85149" stroke-width="1.6" stroke-dasharray="6 4"/>')
        out.append(f'<text x="{sx(vline) + 5:.1f}" y="{T + 12}" font-size="11" fill="#f85149">{esc(vline_label)}</text>')
    for i, (label, v, color) in enumerate(items):
        y = T + i * rh
        if v is None:
            out.append(f'<text x="{L - 10}" y="{y + 17}" font-size="11.5" fill="{TXT}" text-anchor="end">{esc(label)}</text>')
            out.append(f'<text x="{L + 4}" y="{y + 17}" font-size="11.5" fill="{GREY}">n/a</text>')
            continue
        out.append(f'<text x="{L - 10}" y="{y + 17}" font-size="11.5" fill="{TXT}" text-anchor="end">{esc(label)}</text>')
        out.append(f'<rect x="{L}" y="{y + 3}" width="{sx(v) - L:.1f}" height="16" fill="{color}"/>')
        out.append(f'<text x="{sx(v) + 6:.1f}" y="{y + 16}" font-size="11" fill="{TXT}">{v:.0f}{unit}</text>')
    out.append("</svg>")
    return "".join(out)


def legend_html():
    chips = "".join(
        f'<span class="chip"><span class="sw" style="background:{COLORS[c]}"></span>{c}</span>'
        for c in CONDS)
    return (chips + '<span class="chip">solid = parent seed 1</span>'
            '<span class="chip">dashed = parent seed 0</span>'
            '<span class="chip">dots = milestone evals</span>')


CSS = """
body{background:#0e1116;color:#e6edf3;font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0}
.wrap{max-width:1180px;margin:0 auto;padding:28px 20px 48px}
h1{font-size:26px;margin:0 0 6px}
.sub{color:#8b949e;margin:0 0 18px;font-size:14px}
.win{background:#161b22;border:1px solid #1f6feb;border-radius:10px;padding:14px 18px;margin:0 0 22px;font-size:15px}
.card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:18px 20px;margin:0 0 20px;overflow-x:auto}
.card h2{font-size:18px;margin:0 0 4px}
.card .note{color:#8b949e;font-size:13px;margin:0 0 12px}
.chip{display:inline-block;background:#0e1116;border:1px solid #30363d;border-radius:999px;padding:3px 10px;margin:0 6px 10px 0;font-size:12.5px;color:#c9d1d9}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{border:1px solid #30363d;padding:6px 9px;text-align:right}
th{background:#0e1116;color:#c9d1d9}
td:first-child,th:first-child{text-align:left}
tr.mean td{font-weight:700;background:#0e1116}
footer{color:#8b949e;font-size:12.5px;line-height:1.6}
code{background:#0e1116;border:1px solid #30363d;border-radius:5px;padding:1px 6px}
"""


def main() -> int:
    cfg = load_json(M005_DIR / "config.json") or {}
    cap = num(get_path(cfg, "budget", "wall_clock_cap_seconds")) or 6246.65
    runs = collect_runs()
    records = collect_evals()
    by_rs = {}
    parents = {}
    for r in records:
        if r["is_parent"]:
            parents[r["seed"]] = r
        else:
            by_rs.setdefault((r["cond"], r["seed"]), []).append(r)
    for k in by_rs:
        by_rs[k].sort(key=lambda r: r["x"])

    def series_for(key, field, log_field=None):
        pts = []
        p = parents.get(key[1])
        if p and p.get(field) is not None:
            pts.append((0, p[field]))
        pts += [(r["x"], r[field]) for r in by_rs.get(key, []) if r.get(field) is not None]
        faint = None
        if log_field:
            faint = runs[key][log_field] or None
        return {"pts": pts, "faint_pts": faint}

    def run_series(field, log_field=None):
        out = []
        for cond in CONDS:
            for seed in SEEDS:
                s = series_for((cond, seed), field, log_field)
                out.append({**s, "color": COLORS[cond], "dash": seed == 0})
        return out

    def yrange(series_list, floor, ceil, pad=0.08):
        vals = [y for s in series_list for _, y in s["pts"]
                if y is not None]
        vals += [y for s in series_list for _, y in (s.get("faint_pts") or [])]
        if not vals:
            return floor, ceil
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or (abs(hi) or 1.0)
        return (max(floor, lo - pad * span) if floor is not None else lo - pad * span,
                min(ceil, hi + pad * span) if ceil is not None else hi + pad * span)

    xr = (0, 4997120)
    val_series = run_series("val_bpb", "val_pts")
    ind_series = run_series("ind_fixed")
    v_lo, v_hi = yrange(val_series, None, None)
    svg_val = line_chart(val_series, xr, (v_lo, v_hi))
    i_lo, i_hi = yrange(ind_series, 0.0, 1.0)
    svg_ind = line_chart(ind_series, xr, (0.0, 1.0), yfmt="{:.1f}")

    # loss chart from logs (if any)
    loss_series = []
    have_loss = False
    for cond in CONDS:
        for seed in SEEDS:
            pts = runs[(cond, seed)]["loss_pts"]
            if pts:
                have_loss = True
            loss_series.append({"pts": pts, "color": COLORS[cond], "dash": seed == 0})
    svg_loss = ""
    if have_loss:
        l_lo, l_hi = yrange(loss_series, None, None)
        svg_loss = line_chart(loss_series, xr, (l_lo, l_hi))

    finals = {(r["cond"], r["seed"]): r for r in records
              if not r["is_parent"] and r["x"] == 4997120}
    order = [(c, s) for c in CONDS for s in SEEDS]
    glabels = [f"{c}{s}" for c, s in order]

    def fval(key, field):
        r = finals.get(key)
        return r.get(field) if r else None

    fmt_series = [("fmt", [(fval(k, "fmt"), COLORS[k[0]]) for k in order]),
                  ("comb", [(fval(k, "comb"), COLORS[k[0]]) for k in order])]
    svg_fmtcomb = bar_chart(glabels, fmt_series, 0.6)

    cf_labels = ["P0", "P1"] + glabels
    cf_vals = [("cf", [(parents.get(0, {}).get("cf"), "#6e7681"),
                       (parents.get(1, {}).get("cf"), "#6e7681")]
                      + [(fval(k, "cf"), COLORS[k[0]]) for k in order])]
    svg_cf = bar_chart(cf_labels, cf_vals, 0.8)

    term_series = [("term+exact", [(fval(k, "ind_termexact"), COLORS[k[0]]) for k in order]),
                   ("free_term", [(fval(k, "ind_term"), "#58a6ff") for k in order])]
    svg_term = bar_chart(glabels, term_series, 1.0)

    # timing
    train_items = [(f"{c} seed{s}", runs[(c, s)]["wall"], COLORS[c])
                   for c, s in order]
    total_train = sum(v for _, v, _ in train_items if v)
    xmax_t = max(cap * 1.08, total_train * 1.05, 1)
    svg_ttrain = hbar_chart(train_items, xmax_t, vline=cap,
                            vline_label=f"frozen cumulative cap {cap:.0f}s")
    stages = [("parent", [r for r in records if r["is_parent"]]),
              ("1M", [r for r in records if not r["is_parent"] and r["x"] == 999424]),
              ("2.5M", [r for r in records if not r["is_parent"] and r["x"] == 2498560]),
              ("5M-final", [r for r in records if not r["is_parent"] and r["x"] == 4997120])]
    eval_items = []
    total_eval = 0.0
    for label, recs in stages:
        ws = [r["wall"] for r in recs if r["wall"] is not None]
        total_eval += sum(ws)
        mean = sum(ws) / len(ws) if ws else None
        eval_items.append((f"{label} (n={len(recs)})", mean,
                           "#58a6ff" if label != "parent" else "#6e7681"))
    xmax_e = max([v for _, v, _ in eval_items if v] + [1]) * 1.25
    svg_teval = hbar_chart(eval_items, xmax_e)

    # factorial table (final milestone)
    def cell(v):
        return "—" if v is None else f"{v:.3f}"

    rows = []
    for key in order:
        r = finals.get(key, {})
        rows.append("<tr><td>%s seed%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            key[0], key[1], cell(r.get("ind_fixed")), cell(r.get("fmt")),
            cell(r.get("comb")), cell(r.get("ood")), cell(r.get("cf")),
            cell(r.get("ind_termexact")), cell(r.get("ind_term")), cell(r.get("val_bpb"))))
    for cond in CONDS:
        m = {}
        for fld in ("ind_fixed", "fmt", "comb", "ood", "cf", "ind_termexact", "ind_term", "val_bpb"):
            vs = [finals[(cond, s)].get(fld) for s in SEEDS
                  if (cond, s) in finals and finals[(cond, s)].get(fld) is not None]
            m[fld] = sum(vs) / len(vs) if vs else None
        rows.append('<tr class="mean"><td>%s mean</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
            cond, cell(m["ind_fixed"]), cell(m["fmt"]), cell(m["comb"]),
            cell(m["ood"]), cell(m["cf"]), cell(m["ind_termexact"]),
            cell(m["ind_term"]), cell(m["val_bpb"])))
    table_html = (
        '<table><tr><th>run (final 5M)</th><th>ind fixed</th><th>fmt</th><th>comb</th>'
        '<th>ood</th><th>cf both</th><th>ind term+exact</th><th>ind free-term</th><th>val BPB</th></tr>'
        + "".join(rows) + "</table>")

    # winner banner
    sel = load_json(RESULTS / "selection.json") or {}
    win = sel.get("winner") or {}
    wproc = (win.get("procedural") or {}).get("in_distribution") or {}
    win_txt = "selection.json not found (run scripts/select_m005.py)"
    if win:
        win_txt = ("Validation-selected winner: condition %s, parent seed %s, "
                   "+%s bytes — in-distribution fixed exact %.3f, validation BPB %.3f, "
                   "weights sha256 %s…" % (
                       win.get("condition"), win.get("parent_seed"),
                       f"{win.get('continued_bytes', 0):,}",
                       wproc.get("fixed_exact_rate") or -1,
                       (win.get("validation_bpb") or {}).get("bits_per_byte") or -1,
                       str(win.get("weights_sha256", ""))[:16]))

    pct_cap = 100.0 * total_train / cap if cap else 0.0
    loss_card = ""
    if svg_loss:
        loss_card = ('<div class="card"><h2>Training loss per step (logged)</h2>'
                     '<p class="note">From per-step trainer logs in each run directory. '
                     'Conditions: A natural-only, B original mixed, C original+EOA, '
                     'D diversified+EOA.</p>' + legend_html() + svg_loss + "</div>")

    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>AETHER-M005 — training &amp; timing</title>"
        f"<style>{CSS}</style></head><body><div class='wrap'>"
        "<h1>AETHER-M005 — training &amp; timing</h1>"
        '<p class="sub">333,312-parameter AETHER-Hybrid continued from two M004 parents '
        '(2 parents × 4 conditions A/B/C/D × 5M bytes ≈ 40M total). All curves are drawn '
        "from recorded run/eval JSONs — nothing here is estimated.</p>"
        f"<div class='win'>{esc(win_txt)}</div>"
        '<div class="card"><h2>Validation BPB vs processed bytes</h2>'
        '<p class="note">Lower is better. Faint lines = per-step logged validation where '
        'retained; dots = milestone selection evals; x=0 = M004 parent.</p>'
        + legend_html() + svg_val + "</div>"
        '<div class="card"><h2>In-distribution fixed-length retrieval vs bytes</h2>'
        '<p class="note">Exact-match rate at the trained answer length (selection seeds). '
        "Termination is separate below.</p>" + legend_html() + svg_ind + "</div>"
        + loss_card +
        '<div class="card"><h2>Formatting &amp; combination generalization (final)</h2>'
        '<p class="note">Unseen formatting (fmt) and unseen combinations (comb), '
        'fixed-length exact at +5M bytes.</p>' + legend_html()
        + '<p class="note">Bars: solid = fmt, pale = comb (same condition hue).</p>'
        + svg_fmtcomb + "</div>"
        '<div class="card"><h2>Counterfactual both-answer accuracy (final)</h2>'
        '<p class="note">Both the original and the replaced value must be answered '
        'exactly. P0/P1 = untouched M004 parents.</p>' + svg_cf + "</div>"
        '<div class="card"><h2>Free-length termination (final)</h2>'
        '<p class="note">Generation stops at the learned 0x00 delimiter without being '
        'given the answer length. A/B were never trained with the delimiter (expected 0). '
        'term+exact = terminated and exactly right.</p>' + svg_term + "</div>"
        '<div class="card"><h2>Training wall-clock per trajectory</h2>'
        f'<p class="note">Total {total_train:.0f}s of the frozen {cap:.0f}s cumulative '
        f'cap ({pct_cap:.1f}%). Red dashed = cap.</p>' + svg_ttrain + "</div>"
        '<div class="card"><h2>Selection-eval wall-clock (mean per stage)</h2>'
        f'<p class="note">Mean eval seconds per checkpoint; total selection-eval time '
        f'recorded: {total_eval:.0f}s across {len(records)} evals.</p>' + svg_teval + "</div>"
        '<div class="card"><h2>Final-milestone factorial table (selection evals)</h2>'
        '<p class="note">Per-run values plus condition means over the two parent seeds.</p>'
        + table_html + "</div>"
        "<footer>Generated by <code>scripts/visualize_m005.py</code> from "
        "<code>results/runs/*/summary.json</code> and "
        "<code>results/evals/selection/*.json</code>. Extracted series: "
        "<code>results/visuals/m005_visual_data.json</code>.</footer>"
        "</div></body></html>")

    VIS.mkdir(parents=True, exist_ok=True)
    (VIS / "m005_dashboard.html").write_text(html, encoding="utf-8")

    data = {
        "cap_seconds": cap,
        "total_train_wall_seconds": total_train,
        "total_eval_wall_seconds_recorded": total_eval,
        "winner": {"condition": win.get("condition"), "parent_seed": win.get("parent_seed"),
                   "continued_bytes": win.get("continued_bytes"),
                   "ind_fixed": wproc.get("fixed_exact_rate"),
                   "weights_sha256": win.get("weights_sha256")},
        "runs": {f"{c}{s}": {"wall": runs[(c, s)]["wall"], "status": runs[(c, s)]["status"],
                             "best_val": runs[(c, s)]["best_val"],
                             "n_loss_pts": len(runs[(c, s)]["loss_pts"]),
                             "n_val_pts": len(runs[(c, s)]["val_pts"])}
                 for c in CONDS for s in SEEDS},
        "evals": records,
    }
    (VIS / "m005_visual_data.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8")

    ctx = VIS / "CONTEXT.md"
    if not ctx.exists():
        ctx.write_text(
            "# results/visuals — M005 training & timing visuals\n\n"
            "Purpose: owner-facing dashboard of M005 training curves, retrieval results "
            "and wall-clock timing, generated from recorded evidence only.\n\n"
            "Key files: `m005_dashboard.html` (self-contained), `m005_dashboard.png` "
            "(if matplotlib available), `m005_visual_data.json` (extracted series).\n\n"
            "Regenerate: `py -3 scripts/visualize_m005.py` from `models/aether-micro-005/`.\n",
            encoding="utf-8")

    png_note = "skipped (matplotlib unavailable)"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 9), facecolor="#0e1116")
        fig.suptitle("AETHER-M005 — training & timing", color="#e6edf3", fontsize=16)
        for ax in axes.ravel():
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#c9d1d9")
            for sp in ax.spines.values():
                sp.set_color("#30363d")
        ax = axes[0, 0]
        for s in val_series:
            xs = [x / 1e6 for x, _ in s["pts"]]
            ys = [y for _, y in s["pts"]]
            ax.plot(xs, ys, "o-", color=s["color"], lw=1.8,
                    ls="--" if s.get("dash") else "-")
        ax.set_title("Validation BPB (lower better)", color="#e6edf3")
        ax.set_xlabel("continued MB", color="#8b949e")
        ax = axes[0, 1]
        for s in ind_series:
            xs = [x / 1e6 for x, _ in s["pts"]]
            ys = [y for _, y in s["pts"]]
            ax.plot(xs, ys, "o-", color=s["color"], lw=1.8,
                    ls="--" if s.get("dash") else "-")
        ax.set_title("In-distribution fixed exact", color="#e6edf3")
        ax.set_xlabel("continued MB", color="#8b949e")
        ax.set_ylim(0, 1)
        ax = axes[1, 0]
        ax.bar([f"{c}{s}" for c, s in order],
               [runs[k]["wall"] or 0 for k in order],
               color=[COLORS[c] for c, _ in order])
        ax.axhline(cap, color="#f85149", ls="--", lw=1.4)
        ax.set_title(f"Train wall s (red dashed = cap {cap:.0f}s)", color="#e6edf3")
        ax = axes[1, 1]
        ax.bar([f"{c}{s}" for c, s in order],
               [fval(k, "cf") or 0 for k in order],
               color=[COLORS[c] for c, _ in order])
        ax.set_title("Counterfactual both-fixed (final)", color="#e6edf3")
        ax.set_ylim(0, 0.85)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        png = VIS / "m005_dashboard.png"
        fig.savefig(png, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        png_note = f"wrote {png}"
    except Exception as e:  # noqa: BLE001
        png_note = f"skipped ({type(e).__name__}: {e})"

    print(f"wrote {VIS / 'm005_dashboard.html'}")
    print(f"wrote {VIS / 'm005_visual_data.json'}")
    print(f"png: {png_note}")
    print(f"winner: cond={win.get('condition')} seed={win.get('parent_seed')} "
          f"bytes={win.get('continued_bytes')} ind={wproc.get('fixed_exact_rate')}")
    print(f"train total {total_train:.1f}s / cap {cap:.1f}s ({pct_cap:.1f}%)")
    print(f"records={len(records)} parents={len(parents)} finals={len(finals)} "
          f"eval_wall_total={total_eval:.1f}s have_loss={have_loss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
