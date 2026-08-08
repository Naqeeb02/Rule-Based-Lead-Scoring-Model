# Rule-Based Lead Scoring Model

## Overview

This project ranks a set of fictional B2B leads by likelihood to convert using a transparent, deterministic rule-based scoring system rather than machine learning. Every score can be traced back to a documented rule, which makes the model easy to explain to a sales team and simple to tune.

## Objective

Given lead data such as industry, company size, job title, website activity, email engagement, and conversion actions, the script calculates a score from 0 to 105, ranks the leads, and groups them into Hot, Warm, and Cold categories.

## Project Files

- [lead_scoring.py](lead_scoring.py) — main Python script that loads, validates, scores, ranks, and exports the leads.
- [index.html](index.html) — browser-based frontend dashboard that visualizes the ranked results.
- [ranked_leads.csv](ranked_leads.csv) — ranked output with each criterion score and the final total score.
- [leads.csv](leads.csv) — exported raw lead dataset.
- [outputs/scoring_summary.csv](outputs/scoring_summary.csv) — summary of Hot/Warm/Cold categories.
- [requirements.txt](requirements.txt) — Python dependencies required to run the project.
- [.gitignore](.gitignore) — ignores local environment and generated cache files.

## Dataset

- 25 fictional leads are defined directly in [lead_scoring.py](lead_scoring.py), so the results are fully reproducible.
- All company names and metrics are demo data only.

## Scoring Criteria

The model uses six scoring criteria with a maximum total of 105 points:

- Industry fit: up to 20
- Company size: up to 15
- Job role: up to 15
- Website engagement: up to 15
- Email/content engagement: up to 15
- Conversion intent: up to 25

## Lead Categories

Thresholds are configurable at the top of [lead_scoring.py](lead_scoring.py):

- Hot: 80 to 105
- Warm: 55 to 79
- Cold: below 55

## How to Run

### Option 1: Use the local virtual environment

```bash
cd c:\Users\hp\Downloads\files
.venv\Scripts\python.exe lead_scoring.py
```

### Option 2: Install dependencies and run

```bash
pip install -r requirements.txt
python lead_scoring.py
```

The script regenerates [leads.csv](leads.csv), [ranked_leads.csv](ranked_leads.csv), and [outputs/scoring_summary.csv](outputs/scoring_summary.csv) each time it runs.

## Frontend Visual

Open the dashboard in a browser with:

```bash
python -m http.server 8000
```

Then visit:

```text
http://localhost:8000/index.html
```

## Example Results

The latest run produced the following category breakdown:

- Hot: 10 leads
- Warm: 4 leads
- Cold: 11 leads

## Notes

- The project is intentionally rule-based and transparent rather than predictive.
- The scoring weights are manually defined and can be adjusted in [lead_scoring.py](lead_scoring.py).
- The virtual environment is stored in [.venv](.venv) and should not be shared as a deliverable unless required.
