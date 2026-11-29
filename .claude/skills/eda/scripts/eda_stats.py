"""Compute EDA statistics for the FDA warning-letters project.

Usage (from the project root):
    python3 .claude/skills/eda/scripts/eda_stats.py [--sweep-min 10] [--out reports/eda_stats.md]

Reads only files in data/. Writes one markdown file with tables; prints its path.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--sweep-min", type=int, default=10, help="letters on one day to count as a sweep")
p.add_argument("--out", default="reports/eda_stats.md")
a = p.parse_args()

D = Path("data")
r = pd.read_csv(D / "fda_letters_results.csv", parse_dates=["date"])
out = []
def h(t): out.append(f"\n## {t}\n")
def tbl(df): out.append(df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()); out.append("")

last = r.date.max()
h("Basics")
out.append(f"- Letters: {len(r)} | first {r.date.min().date()} | last {last.date()} (year {last.year} is partial)")
out.append(f"- Unique companies: {r.company.str.lower().str.strip().nunique()}")
dup = r.company.str.lower().str.strip().value_counts()
out.append(f"- Companies with >1 letter: {(dup > 1).sum()}; top: " + ", ".join(f"{k} ({v})" for k, v in dup.head(5).items()))

h("Letters per year by category (count and %)")
ct = pd.crosstab(r.year, r.final_topic, margins=True, margins_name="Total"); tbl(ct)
tbl((pd.crosstab(r.year, r.final_topic, normalize="index") * 100).round(1))

h("Partial-year pace")
cut = (last.month, last.day)
same = r[(r.year == last.year - 1) & ((r.date.dt.month < cut[0]) | ((r.date.dt.month == cut[0]) & (r.date.dt.day <= cut[1])))]
cur = r[r.year == last.year]
out.append(f"- {last.year} to {last:%d %b}: {len(cur)} letters; {last.year-1} same period: {len(same)}")

h(f"Sweep days (>= {a.sweep_min} letters on one day)")
dc = r.date.value_counts()
sweeps = dc[dc >= a.sweep_min].sort_index()
rows = []
for d, n in sweeps.items():
    s = r[r.date == d]
    rows.append({"date": d.date(), "letters": n,
                 "top FDA subject": s.subject.value_counts().index[0],
                 "top predicted category": s.final_topic.value_counts().index[0]})
tbl(pd.DataFrame(rows).set_index("date"))
r["is_sweep"] = r.date.isin(sweeps.index)
yr = pd.DataFrame({"all": r.groupby("year").size(), "without sweeps": r[~r.is_sweep].groupby("year").size()}).fillna(0).astype(int)
tbl(yr)

h("Classifier vs FDA-subject reference")
ok = r.dropna(subset=["reference_topic"])
out.append(f"- Agreement: {(ok.final_topic == ok.reference_topic).mean():.1%} on {len(ok)} letters")
cm = pd.crosstab(ok.reference_topic, ok.final_topic); tbl(cm)
prec = {c: cm.loc[c, c] / cm[c].sum() for c in cm.columns if c in cm.index}
rec = {c: cm.loc[c, c] / cm.loc[c].sum() for c in cm.index if c in cm.columns}
tbl(pd.DataFrame({"precision": prec, "recall": rec}).round(2))

h("Predicted 'compounding' letters: FDA subject per year")
c = r[r.final_topic.str.contains("compound", case=False, na=False)]
c = c.assign(telehealth=c.subject.str.contains("Telehealth", case=False, na=False))
tbl(pd.crosstab(c.year, c.telehealth.map({True: "Telehealth subject", False: "other subject"})))

h("Keyword subjects over time")
for name, pat in {"Telehealth/Internet": "Telehealth|Internet", "OTC": "OTC|Nonprescription",
                  "Botox": "Botox", "COVID": "COVID", "HCT/P": "HCT", "API": r"\bAPI\b"}.items():
    s = r[r.subject.str.contains(pat, case=False, na=False)].groupby("year").size()
    out.append(f"- {name}: " + ", ".join(f"{y}: {n}" for y, n in s.items()))

h("Data-quality checks")
off = r.office.value_counts()
cder = [o for o in off.index if re.search(r"Drug Evaluation", o)]
out.append(f"- Office name variants for CDER: {len(cder)} -> {cder}")
out.append(f"- Missing values per column: {r.isna().sum()[r.isna().sum() > 0].to_dict()}")
m = pd.read_csv(D / "manual_check.csv")
out.append(f"- manual_check.csv: {m.manual_topic.notna().sum()} of {len(m)} rows filled")
if m.manual_topic.notna().any():
    mm = m.dropna(subset=["manual_topic"])
    out.append(f"  - classifier vs manual: {(mm.final_topic == mm.manual_topic).mean():.1%}")
bt = D / "prophet_backtest.csv"
if bt.exists():
    h("Prophet backtest"); tbl(pd.read_csv(bt).set_index("series"))

h("README sync check")
readme = Path("README.md").read_text(encoding="utf-8")
nums = re.findall(r"\*\*([\d,]+) letters", readme) + re.findall(r"the ([\d,]+) medical letters", readme)
out.append(f"- Letter totals mentioned in README: {sorted(set(nums))} | in data: {len(r)}")
k = re.search(r"k = (\d+)\) found", readme)
out.append(f"- K-Means k in README: {k.group(1) if k else '?'} | clusters in data: {r.kmeans_cluster.nunique()}")
out.append("- Figures in figures/: " + ", ".join(f"{f.name} ({pd.Timestamp(f.stat().st_mtime, unit='s'):%Y-%m-%d})" for f in sorted(Path('figures').glob('*.png'))))
out.append(f"- Results file modified: {pd.Timestamp((D/'fda_letters_results.csv').stat().st_mtime, unit='s'):%Y-%m-%d}")

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text("# EDA statistics (auto-generated)\n" + "\n".join(map(str, out)), encoding="utf-8")
print(a.out)
