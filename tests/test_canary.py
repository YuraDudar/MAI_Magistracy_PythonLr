import copy
import json
from pathlib import Path
from runpy import run_path

import pytest


def test_canary_detects_regression_and_pair_change() -> None:
    compare = run_path("scripts/canary_lab4.py")["compare"]
    reference = json.loads(Path("reports/lab2_experiment.json").read_text(encoding="utf-8"))
    candidate = copy.deepcopy(reference)
    assert not compare(reference, candidate)["logreg"]["regression"]
    candidate["methods"]["logreg"]["eval"]["recall"] -= 0.1
    assert compare(reference, candidate)["logreg"]["regression"]
    candidate["predictions"]["logreg"][0]["right_id"] = "other"
    with pytest.raises(ValueError, match="пары"):
        compare(reference, candidate)
