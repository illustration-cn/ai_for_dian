from pathlib import Path

from score_reader import load_scores


def main() -> None:
    rows = load_scores(Path("score.csv"))
    for row in rows:
        average = sum(row["scores"]) / len(row["scores"])
        print(f"{row['name']}: {average:.1f}")


if __name__ == "__main__":
    main()

