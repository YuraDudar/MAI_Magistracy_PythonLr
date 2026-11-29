"""Готовит локальные тестовые токены для примера из README."""

import json
import secrets
from pathlib import Path


def main() -> None:
    path = Path("out/lab3-access.json")
    path.parent.mkdir(exist_ok=True)
    identities = [
        {"role": "student", "subject": "student-001"},
        {"role": "teacher", "subject": "teacher-01", "assignments": ["assignment-01"]},
    ]
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump({secrets.token_urlsafe(32): who for who in identities}, handle, indent=2)
    except FileExistsError:
        print(f"Конфигурация уже существует: {path}")
    else:
        print(f"Конфигурация создана: {path}")


if __name__ == "__main__":
    main()
