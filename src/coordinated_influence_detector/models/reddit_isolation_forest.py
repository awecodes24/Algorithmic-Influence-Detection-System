"""Detect behavioral anomalies among Reddit accounts."""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from coordinated_influence_detector.db import get_conn, query_dataframe

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    'age_days', 'posts_per_day', 'comments_per_day', 'comment_ratio',
    'karma_score', 'avg_score', 'subreddit_count', 'active_days',
    'hour_entropy', 'duplicate_ratio', 'avg_post_interval',
    'avg_comment_interval', 'night_activity_ratio', 'burstiness_score',
    'engagement_rate'
]

CONTAMINATION = 0.1

CORE_COLUMNS = [
    'age_days', 'posts_per_day', 'comments_per_day', 'comment_ratio',
    'karma_score', 'avg_score', 'subreddit_count', 'active_days',
    'hour_entropy', 'duplicate_ratio', 'night_activity_ratio',
    'engagement_rate'
]

CONDITIONAL_COLUMNS = ['avg_post_interval', 'avg_comment_interval', 'burstiness_score']


def load_features():
    conn = get_conn()
    df = query_dataframe(conn, f"""
        SELECT account_id, {', '.join(FEATURE_COLUMNS)}
        FROM features
    """)
    conn.close()

    logger.info(f"Loaded {len(df)} accounts with computed features")

    before = len(df)
    df = df.dropna(subset=CORE_COLUMNS)
    dropped = before - len(df)
    if dropped:
        logger.warning(
            f"Dropped {dropped} accounts missing CORE features -- "
            f"unexpected for an account with any recorded activity, worth "
            f"checking reddit_preprocessor.py output for those account_ids"
        )

    for col in CONDITIONAL_COLUMNS:
        n_missing = int(df[col].isna().sum())
        if not n_missing:
            continue
        median = df[col].median()
        if pd.isna(median):

            median = 0.0
            logger.warning(
                f"'{col}': 0/{len(df)} accounts have this feature -- "
                f"imputing 0.0 for all of them (revisit once more data "
                f"makes a real median possible)"
            )
        else:
            logger.info(
                f"'{col}': imputing {n_missing}/{len(df)} accounts missing "
                f"this feature with the column median ({median:.4f})"
            )
        df[col] = df[col].fillna(median)

    return df

def run_isolation_forest(df):
    if len(df) < 10:
        raise ValueError(
            f"Only {len(df)} accounts have complete features -- "
            f"too few to train a meaningful model. Collect more data first."
        )

    X = df[FEATURE_COLUMNS].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    logger.info(f"Training Isolation Forest (contamination={CONTAMINATION})...")
    model = IsolationForest(
        n_estimators=100,
        contamination=CONTAMINATION,
        random_state=42
    )
    model.fit(X_scaled)

    raw_scores = model.decision_function(X_scaled)

    anomaly_scores = 1 - (raw_scores - raw_scores.min()) / \
                         (raw_scores.max() - raw_scores.min())

    df = df.copy()
    df['anomaly_score'] = anomaly_scores

    return df.sort_values('anomaly_score', ascending=False)

def save_scores(df):
    conn = get_conn()
    c = conn.cursor()

    now = datetime.now(timezone.utc).isoformat()
    saved = 0

    for _, row in df.iterrows():
        c.execute("""
            INSERT INTO scores (account_id, anomaly_score, scored_at)
            VALUES (?, ?, ?)
            ON CONFLICT(account_id) DO UPDATE SET
                anomaly_score = excluded.anomaly_score,
                scored_at = excluded.scored_at
        """, (row['account_id'], float(row['anomaly_score']), now))
        saved += 1

    conn.commit()
    conn.close()
    logger.info(f"Saved anomaly scores for {saved} accounts to scores table")

def print_top_suspicious(df, n=20):
    print(f"\n{'━'*70}")
    print(f"  TOP {n} MOST ANOMALOUS ACCOUNTS")
    print(f"{'━'*70}")
    print(f"{'account_id':<20}{'score':>8}{'posts/day':>12}{'burstiness':>12}{'karma':>10}")
    print(f"{'-'*70}")

    for _, row in df.head(n).iterrows():
        print(
            f"{row['account_id'][:18]:<20}"
            f"{row['anomaly_score']:>8.4f}"
            f"{row['posts_per_day']:>12.3f}"
            f"{row['burstiness_score']:>12.3f}"
            f"{row['karma_score']:>10.1f}"
        )
    print(f"{'━'*70}\n")

if __name__ == "__main__":
    logger.info("Running Isolation Forest on real Reddit data\n")

    df = load_features()
    df = run_isolation_forest(df)
    save_scores(df)
    print_top_suspicious(df)

    logger.info(
        "NOTE: contamination=0.1 is an assumption, not a measured value -- "
        "there's no ground truth for real data. After reviewing the top "
        "suspicious accounts above, manually spot-check a few (read their "
        "actual posts/comments) to sanity-check whether the ranking looks "
        "reasonable before trusting it further."
    )
