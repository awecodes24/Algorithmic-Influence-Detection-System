"""Orchestrate the Cresci-2017 benchmark pipeline."""

from __future__ import annotations

import subprocess
import sys

from pathlib import Path

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

DATABASE = (
    PROJECT_ROOT
    / "data"
    / "benchmarks"
    / "cresci-2017.db"
)

FINAL_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "cresci"
    / "final"
)


def run(
    module: str,
    *arguments: str,
) -> None:

    command = [
        sys.executable,
        "-m",
        module,
        *arguments,
    ]

    print(
        "\n"
        + "=" * 75
    )

    print(
        "RUNNING:",
        " ".join(command),
    )

    print(
        "=" * 75
    )

    subprocess.run(
        command,
        check=True,
        cwd=PROJECT_ROOT,
    )

def main():

    database = str(
        DATABASE
    )

    run(
        "coordinated_influence_detector.benchmarks.cresci.split",
        "--database",
        database,
    )

    run(
        "coordinated_influence_detector.benchmarks.cresci.features",
        "--database",
        database,
    )

    run(
        "coordinated_influence_detector.benchmarks.cresci.temporal",
        "--database",
        database,
        "--window",
        "5",
    )

    run(
        "coordinated_influence_detector.benchmarks.cresci.final_features",
        "--database",
        database,
    )

    model_path = (
        FINAL_OUTPUT
        / "cresci_final_model.joblib"
    )

    if not model_path.exists():

        run(
            "coordinated_influence_detector.benchmarks.cresci.train",
            "--database",
            database,
        )

    else:

        print(
            "\nFinal model already exists:"
        )

        print(
            f"  {model_path}"
        )

        print(
            "Skipping retraining."
        )

        print(
            "Use train.py --overwrite to "
            "intentionally retrain."
        )

    run(
        "coordinated_influence_detector.benchmarks.cresci.category_evaluation",
        "--database",
        database,
        "--model",
        str(
            model_path
        ),
        "--output-dir",
        str(
            FINAL_OUTPUT
        ),
        "--overwrite",
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "CRESCI-2017 PIPELINE COMPLETE"
    )

    print(
        "=" * 75
    )

    print(
        f"Final output: {FINAL_OUTPUT}"
    )

if __name__ == "__main__":
    main()
