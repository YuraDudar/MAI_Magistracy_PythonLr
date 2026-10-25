"""Эксперимент ЛР 2: token_jaccard, tfidf_cosine и логистическая регрессия на учебном корпусе.

Запуск: python scripts/experiment_lab2.py --out reports/lab2_experiment.json
MLflow (pip install -e ".[mlops]") пишет в --tracking-uri; без пакета или с --no-mlflow
сохраняется только JSON. Результат детерминирован при тех же данных, конфигурации и seed.
"""

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

from school_lab.config import load_similarity_config
from school_lab.experiment import SEED, log_to_mlflow, run_experiment
from school_lab.parsing import load_assignments

ROOT = Path(__file__).resolve().parent.parent


def git_commit() -> str:
    """Хеш коммита; суффикс -dirty, если код, конфигурация или данные отличаются от коммита."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src", "configs", "data"], cwd=ROOT)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head.stdout.strip() + ("-dirty" if changed.returncode else "")


def environment() -> dict[str, str]:
    versions = {}
    for package in ("scikit-learn", "pydantic", "mlflow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": git_commit(),
        **versions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/similarity.toml")
    parser.add_argument("--assignments", type=Path, default=ROOT / "data/assignments.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/lab2")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rounds", type=int, default=1000, help="Число бутстреп-выборок")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/lab2_experiment.json")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    assignments = {a.assignment_id: a for a in load_assignments(args.assignments)}
    result = run_experiment(
        load_similarity_config(args.config),
        assignments,
        args.data_dir,
        seed=args.seed,
        rounds=args.rounds,
        folds=args.folds,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"environment": environment(), **result}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for name, block in result["methods"].items():
        m = block["eval"]
        print(f"{name:14} threshold={block['threshold']:<7} P={m['precision']} R={m['recall']} F1={m['f1']}")
    if not args.no_mlflow:
        try:
            run_ids = log_to_mlflow(result, args.tracking_uri)
        except ImportError:
            print("mlflow не установлен: pip install -e .[mlops]; сохранён только JSON", file=sys.stderr)
        else:
            print(f"MLflow: {args.tracking_uri}, runs: {', '.join(run_ids)}")


if __name__ == "__main__":
    main()
