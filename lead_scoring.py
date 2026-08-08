"""
lead_scoring.py
================
Rule-Based Lead Scoring Model

Ranks fictional B2B leads by likelihood to convert using a fully
transparent, deterministic point system (no machine learning).

Pipeline:
    1. load_leads()              -> build the mock dataset
    2. validate_data()           -> sanity-check the raw data
    3. calculate_scores()        -> apply all 6 scoring criteria
    4. classify_leads()          -> bucket leads into Hot / Warm / Cold
    5. rank_leads()               -> sort leads best-to-worst
    6. export_results()          -> write CSV outputs
    7. print_summary()           -> readable terminal report

Run with:
    python lead_scoring.py
"""

import os
import sys
import pandas as pd

# --------------------------------------------------------------------------
# 0. CONFIGURATION / CONSTANTS
#    Everything that defines "how scoring works" lives here. To retune the
#    model, edit these dictionaries/values only -- nothing else in the file
#    needs to change.
# --------------------------------------------------------------------------

OUTPUT_DIR = "outputs"
LEADS_CSV = "leads.csv"
RANKED_CSV = "ranked_leads.csv"
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "scoring_summary.csv")

# --- Criterion 1: Industry Fit (max 20) -----------------------------------
# Assumed target market: a B2B software/services vendor selling primarily
# into Technology, Finance, and Healthcare, with secondary interest in
# Logistics and Education.
INDUSTRY_SCORES = {
    "Technology": 20,
    "Finance": 15,
    "Healthcare": 15,
    "Logistics": 12,
    "Education": 10,
    "Retail": 8,
    "Construction": 5,
    "Other": 2,
}

# --- Criterion 2: Company Size (max 15) -----------------------------------
COMPANY_SIZE_SCORES = {
    "500+": 15,
    "201-500": 12,
    "51-200": 10,
    "11-50": 6,
    "1-10": 3,
}

# --- Criterion 3: Job Role / Decision-Making Authority (max 15) ----------
JOB_ROLE_SCORES = {
    "CEO/Founder/Owner": 15,
    "Director": 13,
    "VP/Head": 12,
    "Manager": 8,
    "Senior Specialist": 5,
    "Junior/Assistant": 2,
}

# --- Criterion 4: Website Engagement (max 15) -----------------------------
# website_activity describes the single best action a lead took on the site.
WEBSITE_ENGAGEMENT_SCORES = {
    "pricing_page": 15,   # visited a pricing/plans page -> strong buying signal
    "multiple_pages": 10,  # browsed several pages in a session
    "single_visit": 5,    # visited the site once, one page
    "no_visit": 0,
}

# --- Criterion 5: Email / Content Engagement (max 15) ---------------------
# Engagement level is derived from three raw signals: email_open_rate (%),
# email_clicks (count), and content_downloaded (bool). Thresholds below are
# the exact, documented definition of High / Medium / Low / None.
EMAIL_ENGAGEMENT_SCORES = {
    "High": 15,
    "Medium": 10,
    "Low": 5,
    "None": 0,
}


def _email_engagement_level(open_rate: float, clicks: int, downloaded: bool) -> str:
    """
    Classify email/content engagement into High / Medium / Low / None.

    Definitions (documented in README):
      High   : open_rate >= 60%  AND (clicks >= 2 OR a resource was downloaded)
      Medium : open_rate >= 30%  OR  clicks >= 1
      Low    : open_rate > 0%    (opened at least one email, no clicks/downloads)
      None   : open_rate == 0%  AND clicks == 0 AND no download
    """
    if open_rate >= 60 and (clicks >= 2 or downloaded):
        return "High"
    if open_rate >= 30 or clicks >= 1:
        return "Medium"
    if open_rate > 0:
        return "Low"
    return "None"


# --- Criterion 6: Conversion Intent (max 25) ------------------------------
# Strongest single behavioral signal a lead has shown. Higher-effort,
# higher-commitment actions score more because they correlate most closely
# with sales-readiness (a demo request implies active buying intent; a CTA
# click could just be curiosity).
CONVERSION_INTENT_SCORES = {
    "demo_request": 25,
    "consultation_request": 20,
    "brochure_download": 10,
    "cta_click": 8,
    "none": 0,
}

# --- Maximum possible score -------------------------------------------------
MAX_SCORE = (
    max(INDUSTRY_SCORES.values())
    + max(COMPANY_SIZE_SCORES.values())
    + max(JOB_ROLE_SCORES.values())
    + max(WEBSITE_ENGAGEMENT_SCORES.values())
    + max(EMAIL_ENGAGEMENT_SCORES.values())
    + max(CONVERSION_INTENT_SCORES.values())
)  # 20 + 15 + 15 + 15 + 15 + 25 = 105

# --- Lead classification thresholds (configurable constants) ---------------
HOT_THRESHOLD = 80    # total_score >= 80          -> Hot
WARM_THRESHOLD = 55   # 55 <= total_score < 80      -> Warm
# anything below WARM_THRESHOLD                     -> Cold

REQUIRED_COLUMNS = [
    "lead_id", "company_name", "industry", "company_size", "job_title",
    "website_activity", "email_open_rate", "email_clicks",
    "content_downloaded", "conversion_action", "last_engagement_days",
]


# --------------------------------------------------------------------------
# 1. MOCK DATASET
#    25 fictional leads defined explicitly (not randomly generated) so the
#    project is 100% reproducible on every run.
# --------------------------------------------------------------------------

def load_leads() -> pd.DataFrame:
    """Build and return the mock lead dataset as a DataFrame."""
    leads = [
        # lead_id, company_name, industry, company_size, job_title,
        # website_activity, email_open_rate, email_clicks, content_downloaded,
        # conversion_action, last_engagement_days
        (1, "AlphaTech Solutions", "Technology", "500+", "CEO/Founder/Owner", "pricing_page", 78, 5, True, "demo_request", 1),
        (2, "Nova Logistics", "Logistics", "201-500", "Director", "multiple_pages", 62, 3, True, "consultation_request", 3),
        (3, "Prime Healthcare", "Healthcare", "500+", "VP/Head", "pricing_page", 70, 4, True, "demo_request", 2),
        (4, "Vertex Systems", "Technology", "51-200", "Manager", "multiple_pages", 45, 2, False, "brochure_download", 10),
        (5, "BluePeak Finance", "Finance", "201-500", "Director", "pricing_page", 65, 3, True, "demo_request", 4),
        (6, "Horizon Retail", "Retail", "11-50", "Manager", "single_visit", 20, 0, False, "cta_click", 15),
        (7, "SecureCore Technologies", "Technology", "500+", "CEO/Founder/Owner", "pricing_page", 80, 6, True, "demo_request", 1),
        (8, "UrbanEdge Construction", "Construction", "51-200", "Senior Specialist", "no_visit", 5, 0, False, "none", 45),
        (9, "NextGen Education", "Education", "11-50", "Junior/Assistant", "single_visit", 10, 0, False, "none", 60),
        (10, "CloudBridge Services", "Technology", "201-500", "VP/Head", "multiple_pages", 55, 2, True, "consultation_request", 6),
        (11, "Meridian Health Group", "Healthcare", "51-200", "Director", "pricing_page", 58, 3, False, "brochure_download", 8),
        (12, "Ironclad Manufacturing", "Other", "500+", "Manager", "single_visit", 25, 1, False, "cta_click", 20),
        (13, "Summit Capital Partners", "Finance", "500+", "CEO/Founder/Owner", "pricing_page", 68, 4, True, "demo_request", 2),
        (14, "Greenfield Agriculture", "Other", "11-50", "Junior/Assistant", "no_visit", 0, 0, False, "none", 90),
        (15, "Pinnacle Consulting Group", "Other", "51-200", "Director", "multiple_pages", 40, 1, False, "brochure_download", 12),
        (16, "Redwood Logistics", "Logistics", "11-50", "Manager", "single_visit", 15, 0, False, "none", 30),
        (17, "Sapphire Software Labs", "Technology", "51-200", "VP/Head", "pricing_page", 60, 3, True, "consultation_request", 5),
        (18, "Coastal Retail Co", "Retail", "1-10", "Junior/Assistant", "no_visit", 0, 0, False, "none", 100),
        (19, "Ember Energy Solutions", "Other", "201-500", "Manager", "multiple_pages", 35, 1, False, "cta_click", 18),
        (20, "Lighthouse Legal Services", "Other", "11-50", "Senior Specialist", "single_visit", 20, 0, False, "none", 40),
        (21, "Crestview Realty", "Other", "1-10", "Manager", "no_visit", 5, 0, False, "none", 70),
        (22, "Falcon Freight Systems", "Logistics", "500+", "Director", "pricing_page", 50, 2, True, "consultation_request", 7),
        (23, "BrightPath Learning", "Education", "51-200", "VP/Head", "multiple_pages", 42, 1, False, "brochure_download", 14),
        (24, "Titan Steelworks", "Construction", "201-500", "Manager", "single_visit", 18, 0, False, "cta_click", 25),
        (25, "Vantage Insurance Group", "Finance", "51-200", "Director", "pricing_page", 52, 2, True, "demo_request", 3),
    ]

    columns = [
        "lead_id", "company_name", "industry", "company_size", "job_title",
        "website_activity", "email_open_rate", "email_clicks",
        "content_downloaded", "conversion_action", "last_engagement_days",
    ]
    return pd.DataFrame(leads, columns=columns)


# --------------------------------------------------------------------------
# 2. VALIDATION
# --------------------------------------------------------------------------

def validate_data(df: pd.DataFrame) -> None:
    """
    Validate the raw lead dataset before scoring.
    Raises ValueError with a clear message on the first problem found.
    Nothing here is silently ignored.
    """
    errors = []

    # Required columns present
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    if missing_cols:
        # Can't safely check anything else without the columns.
        raise ValueError("Data validation failed:\n- " + "\n- ".join(errors))

    # No missing values in required columns
    na_counts = df[REQUIRED_COLUMNS].isna().sum()
    cols_with_na = na_counts[na_counts > 0]
    if not cols_with_na.empty:
        errors.append(f"Missing values found in columns: {cols_with_na.to_dict()}")

    # Duplicate lead IDs
    dup_ids = df["lead_id"][df["lead_id"].duplicated()].tolist()
    if dup_ids:
        errors.append(f"Duplicate lead_id values found: {dup_ids}")

    # Valid industry values
    bad_industry = set(df["industry"]) - set(INDUSTRY_SCORES.keys())
    if bad_industry:
        errors.append(f"Invalid industry values: {sorted(bad_industry)}")

    # Valid company_size values
    bad_size = set(df["company_size"]) - set(COMPANY_SIZE_SCORES.keys())
    if bad_size:
        errors.append(f"Invalid company_size values: {sorted(bad_size)}")

    # Valid job_title values
    bad_job = set(df["job_title"]) - set(JOB_ROLE_SCORES.keys())
    if bad_job:
        errors.append(f"Invalid job_title values: {sorted(bad_job)}")

    # Valid website_activity values
    bad_web = set(df["website_activity"]) - set(WEBSITE_ENGAGEMENT_SCORES.keys())
    if bad_web:
        errors.append(f"Invalid website_activity values: {sorted(bad_web)}")

    # Valid conversion_action values
    bad_intent = set(df["conversion_action"]) - set(CONVERSION_INTENT_SCORES.keys())
    if bad_intent:
        errors.append(f"Invalid conversion_action values: {sorted(bad_intent)}")

    # Valid numeric ranges
    if not df["email_open_rate"].between(0, 100).all():
        errors.append("email_open_rate must be between 0 and 100.")
    if (df["email_clicks"] < 0).any():
        errors.append("email_clicks must not be negative.")
    if (df["last_engagement_days"] < 0).any():
        errors.append("last_engagement_days must not be negative.")

    if errors:
        raise ValueError("Data validation failed:\n- " + "\n- ".join(errors))

    print(f"[validate_data] OK - {len(df)} leads passed validation.\n")


# --------------------------------------------------------------------------
# 3. INDIVIDUAL CRITERION SCORING FUNCTIONS
# --------------------------------------------------------------------------

def score_industry(df: pd.DataFrame) -> pd.Series:
    return df["industry"].map(INDUSTRY_SCORES)


def score_company_size(df: pd.DataFrame) -> pd.Series:
    return df["company_size"].map(COMPANY_SIZE_SCORES)


def score_job_role(df: pd.DataFrame) -> pd.Series:
    return df["job_title"].map(JOB_ROLE_SCORES)


def score_website_engagement(df: pd.DataFrame) -> pd.Series:
    return df["website_activity"].map(WEBSITE_ENGAGEMENT_SCORES)


def score_email_engagement(df: pd.DataFrame) -> pd.Series:
    levels = df.apply(
        lambda row: _email_engagement_level(
            row["email_open_rate"], row["email_clicks"], row["content_downloaded"]
        ),
        axis=1,
    )
    return levels.map(EMAIL_ENGAGEMENT_SCORES)


def score_conversion_intent(df: pd.DataFrame) -> pd.Series:
    return df["conversion_action"].map(CONVERSION_INTENT_SCORES)


# --------------------------------------------------------------------------
# 4. TOTAL SCORE CALCULATION
# --------------------------------------------------------------------------

def calculate_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add one score column per criterion plus a total_score column."""
    df = df.copy()

    df["industry_score"] = score_industry(df)
    df["company_size_score"] = score_company_size(df)
    df["job_role_score"] = score_job_role(df)
    df["website_score"] = score_website_engagement(df)
    df["engagement_score"] = score_email_engagement(df)
    df["intent_score"] = score_conversion_intent(df)

    score_cols = [
        "industry_score", "company_size_score", "job_role_score",
        "website_score", "engagement_score", "intent_score",
    ]
    df["total_score"] = df[score_cols].sum(axis=1)

    return df


# --------------------------------------------------------------------------
# 5. CLASSIFICATION
# --------------------------------------------------------------------------

def classify_leads(df: pd.DataFrame) -> pd.DataFrame:
    """Assign a Hot / Warm / Cold category based on total_score."""
    df = df.copy()

    def _category(score: int) -> str:
        if score >= HOT_THRESHOLD:
            return "Hot"
        if score >= WARM_THRESHOLD:
            return "Warm"
        return "Cold"

    df["lead_category"] = df["total_score"].apply(_category)
    return df


# --------------------------------------------------------------------------
# 6. RANKING
# --------------------------------------------------------------------------

def rank_leads(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort leads by total_score DESC, with company_name ASC as a deterministic
    tiebreaker, then assign rank 1..N.
    """
    df = df.sort_values(
        by=["total_score", "company_name"], ascending=[False, True]
    ).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


# --------------------------------------------------------------------------
# 7. EXPORT
# --------------------------------------------------------------------------

def export_results(raw_df: pd.DataFrame, ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Write leads.csv, ranked_leads.csv, and outputs/scoring_summary.csv."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Original mock input data
    raw_df.to_csv(LEADS_CSV, index=False)

    # Full ranked dataset with per-criterion transparency columns
    ranked_columns = [
        "rank", "lead_id", "company_name", "industry", "company_size", "job_title",
        "industry_score", "company_size_score", "job_role_score",
        "website_score", "engagement_score", "intent_score",
        "total_score", "lead_category",
    ]
    ranked_df[ranked_columns].to_csv(RANKED_CSV, index=False)

    # Summary by category
    summary_df = (
        ranked_df.groupby("lead_category")["total_score"]
        .agg(lead_count="count", average_score="mean",
             minimum_score="min", maximum_score="max")
        .reset_index()
        .rename(columns={"lead_category": "category"})
    )
    summary_df["average_score"] = summary_df["average_score"].round(1)

    # Keep a sensible Hot -> Warm -> Cold display order if present
    category_order = ["Hot", "Warm", "Cold"]
    summary_df["category"] = pd.Categorical(
        summary_df["category"], categories=category_order, ordered=True
    )
    summary_df = summary_df.sort_values("category").reset_index(drop=True)

    summary_df.to_csv(SUMMARY_CSV, index=False)

    print(f"[export_results] Wrote {LEADS_CSV}")
    print(f"[export_results] Wrote {RANKED_CSV}")
    print(f"[export_results] Wrote {SUMMARY_CSV}\n")

    return summary_df


# --------------------------------------------------------------------------
# 8. TERMINAL SUMMARY
# --------------------------------------------------------------------------

def print_summary(ranked_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    print("=" * 60)
    print("RULE-BASED LEAD SCORING RESULTS")
    print("=" * 60)
    print(f"Total leads scored : {len(ranked_df)}")
    print(f"Maximum possible score : {MAX_SCORE}")
    print(f"Thresholds -> Hot: >= {HOT_THRESHOLD} | Warm: >= {WARM_THRESHOLD} | Cold: < {WARM_THRESHOLD}\n")

    print(f"{'Rank':<5}{'Company':<28}{'Score':<8}{'Category':<8}")
    print("-" * 60)
    for _, row in ranked_df.iterrows():
        print(f"{row['rank']:<5}{row['company_name']:<28}{row['total_score']:<8}{row['lead_category']:<8}")

    print("\n" + "=" * 60)
    print("SUMMARY BY CATEGORY")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    print()


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main() -> None:
    raw_df = load_leads()

    try:
        validate_data(raw_df)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    scored_df = calculate_scores(raw_df)
    classified_df = classify_leads(scored_df)
    ranked_df = rank_leads(classified_df)

    summary_df = export_results(raw_df, ranked_df)
    print_summary(ranked_df, summary_df)


if __name__ == "__main__":
    main()
