"""Замеры ЛР 2: конвейер признаков с индексом, top-k обоими методами и полный перебор пар.

Запуск: python scripts/bench_lab2.py --out reports/lab2_bench.json
Масштабные корпуса синтетические (копии сдач учебного корпуса с новыми id) и нужны только
для нагрузки, не для оценки качества. Время и память измеряются в разных прогонах:
tracemalloc замедляет выполнение.
"""

import argparse
import cProfile
import json
import platform
import pstats
import random
import statistics
import sys
import tempfile
import tracemalloc
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

from school_lab.config import load_similarity_config
from school_lab.features import CodeFeatures
from school_lab.models import Assignment
from school_lab.parsing import load_assignments
from school_lab.pipeline import features_from
from school_lab.services import RecordError
from school_lab.similarity import SimilarityService, TfidfCosine, TokenJaccard
from school_lab.sources import JSONLSource

ROOT = Path(__file__).resolve().parent.parent
CONFIG = load_similarity_config(ROOT / "configs/similarity.toml")


def make_corpus(path: Path, size: int, seed: int) -> None:
    """size сдач: случайные копии учебного корпуса с новыми submission_id и student_id."""
    base = [
        json.loads(line)
        for split in ("tune", "eval")
        for line in (ROOT / f"data/lab2/{split}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rng = random.Random(seed)
    with path.open("w", encoding="utf-8") as handle:
        for i in range(size):
            item = dict(rng.choice(base))
            item["submission_id"] = f"bench-{i:06d}"
            item["student_id"] = f"bench-student-{i:06d}"
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def build(path: Path, assignments: dict[str, Assignment], method: Any) -> SimilarityService:
    errors: list[RecordError] = []
    service = SimilarityService(method, CONFIG, assignments)
    service.add_all(features_from(JSONLSource(path), assignments, CONFIG, errors))
    assert not errors
    return service


def timed(action: Callable[[], object]) -> float:
    start = perf_counter()
    action()
    return (perf_counter() - start) * 1000


def summary(runs: list[float]) -> dict[str, Any]:
    return {"median_ms": round(statistics.median(runs), 2), "runs_ms": [round(r, 2) for r in runs]}


def peak_mib(action: Callable[[], object]) -> float:
    tracemalloc.start()
    try:
        action()
        return round(tracemalloc.get_traced_memory()[1] / 2**20, 2)
    finally:
        tracemalloc.stop()


def all_pairs(service: SimilarityService) -> int:
    """Все пары разных сдач внутри каждого задания: только score, без объектов результата."""
    count = 0
    for assignment in {service.get(i).assignment_id for i in service.ids()}:
        items = [service.get(i) for i in service.ids(assignment)]
        for index, left in enumerate(items):
            for right in items[index + 1 :]:
                service._score(left, right)
                count += 1
    return count


def measure(
    path: Path,
    size: int,
    assignments: dict[str, Assignment],
    fit: list[CodeFeatures],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Все замеры одного размера корпуса; каждый повторяется args.repeats раз."""
    repeats, k = args.repeats, args.k
    row: dict[str, Any] = {}
    row["ingest"] = summary([timed(lambda: build(path, assignments, TokenJaccard())) for _ in range(repeats)])
    row["ingest"]["per_record_us"] = round(row["ingest"]["median_ms"] * 1000 / size, 2)
    row["ingest"]["peak_mib"] = peak_mib(lambda: build(path, assignments, TokenJaccard()))

    token = build(path, assignments, TokenJaccard())
    # Запросы только среди сдач с признаками, иначе сравнение завершается сразу и замер ничего не измеряет.
    comparable = [i for i in token.ids() if not token.get(i).is_empty]
    queries = random.Random(args.seed).sample(comparable, min(args.queries, len(comparable)))
    row["compared_per_query"] = round(
        statistics.mean(len(token.ids(token.get(q).assignment_id)) - 1 for q in queries), 1
    )

    def query_median(service: SimilarityService, chosen: list[str]) -> float:
        return statistics.median(timed(partial(service.top_k, q, k)) for q in chosen)

    row["top_k_token"] = summary([query_median(token, queries) for _ in range(repeats)])
    cold, warm = [], []
    for _ in range(repeats):
        tfidf = build(path, assignments, TfidfCosine(fit))
        cold.append(query_median(tfidf, queries[:1]))
        warm.append(query_median(tfidf, queries[1:]))
    row["top_k_tfidf_cold"] = summary(cold)
    row["top_k_tfidf_warm"] = summary(warm)
    row["tfidf_peak_mib"] = peak_mib(lambda: build(path, assignments, TfidfCosine(fit)).top_k(queries[0], k))

    if size <= args.all_pairs_max:
        pairs = all_pairs(token)
        row["all_pairs_token"] = summary([timed(lambda: all_pairs(token)) for _ in range(repeats)])
        row["all_pairs_token"]["pairs"] = pairs
        row["all_pairs_token"]["per_pair_us"] = round(row["all_pairs_token"]["median_ms"] * 1000 / pairs, 3)
    return row


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 5000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--queries", type=int, default=20, help="Число запросов top-k на размер")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--all-pairs-max", type=int, default=1000, help="Полный перебор только до этого размера"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "reports/lab2_bench.json")
    args = parser.parse_args()

    assignments = {a.assignment_id: a for a in load_assignments(ROOT / "data/assignments.json")}
    tune_path = ROOT / "data/lab2/tune.jsonl"
    fit = [f for f in features_from(JSONLSource(tune_path), assignments, CONFIG, [])]
    results: dict[str, Any] = {
        "params": {**{k: v for k, v in vars(args).items() if k != "out"}, "config": CONFIG.version},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "cpu": cpu_name()},
        "sizes": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for size in args.sizes:
            path = Path(tmp) / f"bench-{size}.jsonl"
            make_corpus(path, size, args.seed)
            results["sizes"][str(size)] = measure(path, size, assignments, fit, args)
            print(size, json.dumps(results["sizes"][str(size)], ensure_ascii=False))

        profile_size = 1000 if 1000 in args.sizes else args.sizes[0]
        profiler = cProfile.Profile()
        profiler.runcall(build, Path(tmp) / f"bench-{profile_size}.jsonl", assignments, TokenJaccard())
        stats = pstats.Stats(profiler).sort_stats("tottime")
        top = []
        for (file, line, name), (_, calls, tottime, cumtime, _) in list(stats.stats.items()):  # type: ignore[attr-defined]
            top.append(
                {
                    "function": f"{Path(file).name}:{line}:{name}",
                    "calls": calls,
                    "tottime_ms": tottime * 1000,
                    "cumtime_ms": cumtime * 1000,
                }
            )
        top.sort(key=lambda item: -item["tottime_ms"])
        results["profile_ingest"] = {
            "size": profile_size,
            "top_by_tottime": [
                {**t, "tottime_ms": round(t["tottime_ms"], 1), "cumtime_ms": round(t["cumtime_ms"], 1)}
                for t in top[:10]
            ],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
