"""Run one LLM experiment over the test split with resumable progress.

    python -m src.llm.run_experiment --mode zero_shot --model qwen2.5:7b --name qwen2.5-7b_zero_shot
    python -m src.llm.run_experiment --mode few_shot  --model qwen2.5:7b --name qwen2.5-7b_few_shot --limit 20

Every answer is appended to results/llm/<name>/responses.jsonl as soon as it arrives. Re-running the
same command skips rows already in that file, so an interrupted run continues where it stopped.
"""

import argparse
import csv
import json
import time

from .classifier import DEFAULT_MODEL, RESULTS, classify, read_split, select_few_shot


def load_done(path):
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["test_row_index"] for line in f if line.strip()}


def subset_indices(path):
    with path.open(newline="", encoding="utf-8") as f:
        return [int(r["test_row_index"]) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero_shot", "few_shot"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--name", required=True, help="experiment folder under results/llm/")
    ap.add_argument("--limit", type=int, help="only the first N rows (speed test)")
    ap.add_argument("--subset", help="CSV with a test_row_index column")
    args = ap.parse_args()

    test_rows = read_split("test")
    indices = subset_indices(RESULTS / args.subset) if args.subset else list(range(len(test_rows)))
    if args.limit:
        indices = indices[: args.limit]
    examples = select_few_shot(read_split("train")) if args.mode == "few_shot" else None

    out_dir = RESULTS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "responses.jsonl"
    done = load_done(out)
    todo = [i for i in indices if i not in done]
    print(f"{args.name}: {len(indices)} rows, {len(done)} already done, {len(todo)} to run", flush=True)

    start = time.perf_counter()
    with out.open("a", encoding="utf-8") as f:
        for n, i in enumerate(todo, 1):
            rec = classify(test_rows[i]["text"], args.mode, examples, args.model)
            rec.update(test_row_index=i, model=args.model, mode=args.mode)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                elapsed = time.perf_counter() - start
                eta = elapsed / n * (len(todo) - n)
                print(f"  {n}/{len(todo)}  {elapsed / n:.1f}s/row  ETA {eta / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
