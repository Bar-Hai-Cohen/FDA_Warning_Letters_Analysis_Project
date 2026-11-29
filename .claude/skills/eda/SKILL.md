---
name: eda
description: Exploratory data analysis and insights for the FDA warning-letters project. Use when asked to analyze the data, tables or charts, find insights or trends, check data quality, validate the classifier, or check whether README/figures match the data.
---

# EDA & insights – FDA warning letters

Goal: turn the existing files in `data/` and `figures/` into checked, numbered insights.
Do NOT re-scrape, re-embed or re-run DeBERTa. Work only from existing files.

## Step 1 – Compute the statistics (always first)
```
python3 .claude/skills/eda/scripts/eda_stats.py
```
Read the output `reports/eda_stats.md` fully. Every number you report must come from
this file or from your own pandas code – never from memory or from README.md.
(If `tabulate` is missing: `pip install tabulate`.)

## Step 2 – Look at the charts
Open with the Read tool (images): `figures/enforcement_trends.png`,
`figures/letters_by_kmeans_cluster.png`, `data/fda_monthly_trends_lowess.png`,
`data/fda_prophet_forecast.png`. For each: what it shows, and whether it agrees
with `reports/eda_stats.md` (legend names, number of clusters, counts).

## Step 3 – Check these questions every time
1. **Sweeps:** which single days have many letters (sweep table)? What share of each
   year's growth disappears when sweeps are excluded ("without sweeps" column)?
2. **Counts vs shares:** for each category, does a change in % come from the category
   itself or from the denominator (other categories growing)?
3. **Classifier traps:** precision/recall per category. For predicted "compounding",
   how many have an FDA *Telehealth* subject (likely GLP-1 marketing, not pharmacies)?
4. **Partial year:** compare the current year only with the same period last year.
5. **New topics:** keyword subjects that appear or jump in one year (Telehealth, OTC, Botox…).
6. **Forecast:** is Prophet better than naive in the backtest? If not, say so.
7. **Data quality:** office-name variants, missing values, empty manual check.
8. **Sync:** do README numbers, k, and figures match the current data?

To dig deeper, write short pandas snippets on `data/fda_letters_results.csv`
(columns: url, company, date, year, office, subject, kmeans_cluster, semantic_cluster,
final_topic, reference_topic, kmeans_name, semantic_name).

## Step 4 – Write `reports/INSIGHTS.md`
Structure:
- **Top 5 insights** – each: one-sentence finding · evidence (number + base, e.g.
  "67 of 340 letters") · chart or table it comes from · implication.
- **Problems in data / charts / README** – concrete, with file names.
- **Recommended next steps** – ordered, each one actionable.
- **Caveats** – partial year, low silhouette, approximate reference label.

Rules: facts separate from hypotheses; no causal claims; mark 2026 as partial.
External context (e.g. a known FDA campaign on a sweep date) only if you verify it
with a web search and cite the source – otherwise write "possible campaign, unverified".

## Step 5 – Report back
In chat: the top 5 insights in short form + path to `reports/INSIGHTS.md`.
Do not edit the notebook, README.md or figures unless the user asks – propose instead.
