"""Run the dependency-ordered Reddit analysis pipeline."""

from __future__ import annotations

import subprocess
import sys

from coordinated_influence_detector.config import BASE_DIR, ensure_runtime_ready
from coordinated_influence_detector.db import init_db

STEPS = [
    ("Feature engineering", "coordinated_influence_detector.pipeline.reddit_preprocessor"),
    ("Isolation Forest", "coordinated_influence_detector.models.reddit_isolation_forest"),
    ("HDBSCAN clustering", "coordinated_influence_detector.models.reddit_hdbscan"),
    ("Cosine similarity", "coordinated_influence_detector.models.reddit_cosine_similarity"),
    ("Content coordination", "coordinated_influence_detector.models.reddit_content_coordination"),
    ("Temporal coordination", "coordinated_influence_detector.models.reddit_temporal_coordination"),
    ("NetworkX / PageRank", "coordinated_influence_detector.models.reddit_networkx"),
    ("Account pair evidence", "coordinated_influence_detector.models.build_account_pairs"),
    ("Composite Influence Score", "coordinated_influence_detector.pipeline.composite_score"),
]


def run_step(label, module):
    print("\n" + "=" * 64)
    print(f"  {label}")
    print(f"  python -m {module}")
    print("=" * 64)

    result = subprocess.run(
        [sys.executable, "-m", module],
        cwd=BASE_DIR,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {result.returncode}"
        )

def main():
    ensure_runtime_ready()
    init_db()

    for index, (label, module) in enumerate(STEPS, start=1):
        print(f"\nSTEP {index}/{len(STEPS)}")
        run_step(label, module)

    print("\n" + "=" * 64)
    print("  REDDIT ANALYSIS PIPELINE COMPLETE")
    print("=" * 64)
    print("Run: streamlit run src/coordinated_influence_detector/dashboard.py")
    print(
        "\nOptional: python -m coordinated_influence_detector.models.update_coordination_evidence\n"
        "  Standalone pair-level evidence diagnostic (account_pairs\n"
        "  only). Does NOT feed the dashboard or influence_score --\n"
        "  composite_score.py above already computed the fuller\n"
        "  evidence_status/assessment using content + temporal +\n"
        "  account_pairs combined. Running this after would overwrite\n"
        "  that with a narrower answer, so it's left out of the\n"
        "  automated steps above -- run it by hand only when you want\n"
        "  to inspect account_pairs evidence in isolation."
    )

if __name__ == "__main__":
    main()
