# -*- coding: utf-8 -*-
"""Run CARSA on the small synthetic Chinese specification sample.

This script demonstrates the public code path without shipyard documents.
The sample is designed for software testing and does not reproduce paper metrics.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench_v3")
sys.path.insert(0, BENCH)

import carsa_lib as L  # noqa: E402
import e28_strict_eval as E  # noqa: E402


def load_all():
    canon = L.load_canon()
    reqs = L.load_reqs()
    with open(os.path.join(L.ROOT, "bench_v2", "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    held = set(split["held_docs"])
    lexicon = L.load_lexicon()
    alias = L.load_alias()
    isa = L.load_isa()
    question_path = os.path.join(L.E0, "test_questions_v3.jsonl")
    questions = [json.loads(line) for line in open(question_path, encoding="utf-8") if line.strip()]
    questions = [q for q in questions if q.get("n_answer", 0) >= 1]
    return canon, reqs, held, lexicon, alias, isa, questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "examples", "sample_output.json"))
    args = parser.parse_args()

    canon, reqs, held, lexicon, alias, isa, questions = load_all()
    runner = E.Runner(canon, reqs, held, lexicon, alias, isa, scope="train")

    def run_soft(q):
        return runner.score(q, "soft", evidence=True)

    rows = E.evaluate(run_soft, questions, "gap")
    summary = E.agg(rows)
    result = {
        "note": "Synthetic software sample. Numbers are not paper results.",
        "n_questions": len(questions),
        "summary": summary,
        "rows": [
            {
                "qid": row["qid"],
                "gold": row["gold"],
                "predicted": row["pred"],
                "n_gold": row["n_gold"],
                "n_predicted": row["n_pred"],
                "precision": row["p"],
                "recall": row["r"],
                "f1": row["f1"],
            }
            for row in rows
        ],
    }

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
