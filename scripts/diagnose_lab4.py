"""Показывает сводку и журнал одного задания."""

import argparse
import json
from pathlib import Path

from school_lab.job_store import JobStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("out/lab4/jobs.sqlite"))
    parser.add_argument("--job")
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error("База заданий не найдена")
    store = JobStore(args.db)
    result = store.summary()
    if args.job:
        job = store.job(args.job)
        if job is None:
            parser.error("Задание не найдено")
        result["job"] = job.model_dump()
        with store.connection() as db:
            result["events"] = [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT payload FROM events WHERE job_id=? ORDER BY number", (args.job,)
                )
            ]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
