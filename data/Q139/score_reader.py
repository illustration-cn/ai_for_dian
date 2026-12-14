import csv
from pathlib import Path


def load_scores(path: Path) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            result.append(
                {
                    "name": row["name"],
                    "scores": [
                        float(row["math"]),
                        float(row["english"]),
                        float(row["python"]),
                    ],
                }
            )
    return result

