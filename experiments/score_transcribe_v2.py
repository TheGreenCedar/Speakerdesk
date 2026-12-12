"""Score anonymous native replay logs against the same reference clips.

Each input is stdout from one replay_crops test. Pass the logs in a shuffled
order. The scorer never reads model names. It reports slots in argument order.
"""
import argparse
import json
import statistics
import unicodedata
from pathlib import Path


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum())


def distance(reference, observed):
    previous = list(range(len(reference) + 1))
    for j, y in enumerate(observed, start=1):
        row = [j]
        for i, x in enumerate(reference, start=1):
            row.append(min(previous[i] + 1, row[-1] + 1, previous[i - 1] + (x != y)))
        previous = row
    return previous[-1]


def report(log, clips, exclude):
    lines = log.read_text().splitlines()
    if not any(line.startswith("test result: ok. 1 passed") for line in lines):
        raise ValueError("expected one completed replay")
    [result] = [json.loads(line) for line in lines if line.startswith("{")]
    rows = result["rows"]
    if sorted(row["id"] for row in rows) != sorted(clips):
        raise ValueError("replay did not cover exactly the reference clips")
    errors, chars, empty_outputs, false_starts = {}, {}, [], []
    for row in rows:
        key = row["id"]
        if key in exclude:
            continue
        ref, hyp = normalized(clips[key]["text"]), normalized(row["text"])
        if not ref:
            if hyp:
                false_starts.append(key)
            continue
        if not hyp:
            empty_outputs.append(key)
        errors[key] = distance(ref, hyp)
        chars[key] = len(ref)
    warm = [row["ms"] for row in rows[1:] if row["id"] not in exclude]
    total = sum(chars.values())
    scores = {
        "reference_characters": total,
        "edits": sum(errors.values()),
        "error_percent": round(100 * sum(errors.values()) / total, 2) if total else None,
        "empty_outputs": empty_outputs,
        "false_starts": false_starts,
        "load_ms": result["load_ms"],
        "first_crop_ms": round(rows[0]["ms"], 1),
        "warm_crops": len(warm),
        "warm_median_ms": round(statistics.median(warm), 1) if warm else None,
        "mlx_peak_bytes": result["mlx_peak_bytes"],
        "edits_by_clip": errors,
    }
    if "timing" in rows[0]:
        scores["timed_units"] = sum(
            span["samples"] is not None
            for row in rows if row["id"] not in exclude
            for span in row["timing"]
        )
    inputs = [(row["id"], row["lang"], row["samples"]) for row in rows]
    return inputs, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--exclude", action="append", default=[], help="clip ID for a sensitivity check")
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())
    if set(args.exclude) - clips.keys():
        parser.error("unknown clip ID")
    inputs, scores = zip(*(report(log, clips, args.exclude) for log in args.logs))
    if any(items != inputs[0] for items in inputs[1:]):
        parser.error("clip order, language prompts or sample counts differ between runs")
    print(json.dumps({"excluded": args.exclude, "slots": scores}, indent=2))


if __name__ == "__main__":
    main()
