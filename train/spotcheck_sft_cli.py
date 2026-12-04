"""30-row stratified human spot-check CLI for Run 2 SFT training data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "rag") not in sys.path:
    sys.path.insert(0, str(ROOT / "rag"))

from corpus_io import format_rag_context_line, load_jsonl  # noqa: E402


def build_spotcheck_sample(train_rows: list[dict], n: int = 30, seed: int = 42) -> list[dict]:
    """Deterministically sample n stratified rows across all Run 2 categories & works."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        by_type[r["type"]].append(r)

    types_sorted = sorted(by_type.keys())
    # Hamilton proportional allocation ensuring >= 3 per category
    exact = {t: (len(by_type[t]) / len(train_rows)) * n for t in types_sorted}
    quotas = {t: max(2, int(exact[t])) for t in types_sorted}
    while sum(quotas.values()) > n:
        t_max = max(types_sorted, key=lambda x: quotas[x])
        quotas[t_max] -= 1
    while sum(quotas.values()) < n:
        t_rem = max(types_sorted, key=lambda x: exact[x] - quotas[x])
        quotas[t_rem] += 1

    picked: list[dict] = []
    for t in types_sorted:
        pool = list(by_type[t])
        rng.shuffle(pool)
        # Round-robin across works inside each category
        by_w: dict[str, list[dict]] = defaultdict(list)
        for item in pool:
            by_w[item["work"]].append(item)
        works = ["MBH", "RAM", "BG"]
        taken = 0
        w_idx = 0
        while taken < quotas[t]:
            w = works[w_idx % 3]
            if by_w[w]:
                picked.append(by_w[w].pop())
                taken += 1
            elif any(by_w.values()):
                for ow in works:
                    if by_w[ow]:
                        picked.append(by_w[ow].pop())
                        taken += 1
                        break
            else:
                break
            w_idx += 1

    rng.shuffle(picked)
    return picked[:n]


def main() -> None:
    parser = argparse.ArgumentParser(description="30-row human spot-check CLI for Run 2 SFT data.")
    parser.add_argument("--train", type=Path, default=Path("train/data/sft_r2_train_1800.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("train/data/sft_r2_spotcheck_30.jsonl"))
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--build-sample-only", action="store_true", help="Print sample counts and exit without prompting.")
    args = parser.parse_args()

    train_rows = load_jsonl(ROOT / args.train if not args.train.is_absolute() else args.train)
    sample = build_spotcheck_sample(train_rows, n=args.n, seed=args.seed)

    if args.build_sample_only:
        print(
            f"Spot-check sample ({len(sample)} rows, seed={args.seed}): "
            f"types={dict(Counter(r['type'] for r in sample))} | works={dict(Counter(r['work'] for r in sample))}"
        )
        return

    corpus_by_id = {r["verse_id"]: r for r in load_jsonl(ROOT / args.corpus if not args.corpus.is_absolute() else args.corpus)}
    out_path = ROOT / args.output if not args.output.is_absolute() else args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict] = {}
    if out_path.exists():
        for rec in load_jsonl(out_path):
            done[rec["sft_id"]] = rec

    print(
        f"Run 2 SFT Human Spot-Check CLI | {len(sample)} items | Graded: {len(done)}/{len(sample)}"
    )

    for idx, row in enumerate(sample, start=1):
        sid = row["sft_id"]
        if sid in done:
            continue
        assistant = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
        print("\n" + "=" * 80)
        print(f"[{idx:02d}/{len(sample)}] {sid} | {row['work']} | {row['type']} | gold_ids={row.get('gold_ids')}")
        if row.get("removed_gold_id"):
            print(f"REMOVED GOLD ID: {row['removed_gold_id']}")
        print("-" * 40 + " 5 CONTEXT VERSES " + "-" * 22)
        for vid in row["context_ids"]:
            print(format_rag_context_line(corpus_by_id[vid]))
        print("-" * 40 + " QUESTION & ASSISTANT " + "-" * 18)
        print(f"QUESTION:  {row['question']}")
        print(f"ASSISTANT: {assistant}")
        print("-" * 80)

        g = input("grade [ok/minor/bad/q]: ").strip().lower()
        if g == "q":
            print("Saved. Re-run to resume.")
            break
        while g not in ("ok", "minor", "bad"):
            g = input("grade [ok/minor/bad/q]: ").strip().lower()
            if g == "q":
                print("Saved. Re-run to resume.")
                return
        note = input("optional note (Enter to skip): ").strip()
        rec = {"sft_id": sid, "work": row["work"], "type": row["type"], "grade": g, "note": note}
        done[sid] = rec
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    counts = Counter(r["grade"] for r in done.values())
    tot = len(done)
    print(f"\nSpot-check summary ({tot}/{len(sample)} graded -> {out_path}):")
    for k in ("ok", "minor", "bad"):
        c = counts.get(k, 0)
        pct = (100.0 * c / tot) if tot else 0.0
        print(f"  {k}: {c} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
