"""Запуск одного эксперимента.

python run_experiment.py baseline --model deepseek/deepseek-v4-flash --tag ds_baseline
python run_experiment.py gepa --model deepseek/deepseek-v4-flash --auto medium --seed 0 --tag ds_medium

Результат: results/<tag>.json
  - время, токены, число вызовов LM;
  - для GEPA: все кандидаты-промпты, их скоры на val, лучший промпт;
  - оценки на train (2 повтора), val (2 повтора), test=AIME 2025 (5 повторов).
"""
import argparse
import json
import os
import time

import dspy

from common import (MAIN_MODEL, evaluate, init_dataset, make_lm, make_program, metric_with_feedback,
                    usage_since)

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "gepa"])
    ap.add_argument("--model", default=MAIN_MODEL)
    ap.add_argument("--auto", default="light", choices=["light", "medium", "heavy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--train-repeats", type=int, default=2)
    ap.add_argument("--test-repeats", type=int, default=5)
    ap.add_argument("--debug", action="store_true", help="мини-прогон для проверки кода")
    a = ap.parse_args()

    train, val, test = init_dataset()
    if a.debug:
        train, val, test = train[:3], val[:3], test[:3]
        a.train_repeats, a.test_repeats = 1, 2
    lm = make_lm(a.model)
    dspy.configure(lm=lm)
    program = make_program()

    out = {"tag": a.tag, "mode": a.mode, "model": a.model, "auto": a.auto if a.mode == "gepa" else None,
           "seed": a.seed, "sizes": {"train": len(train), "val": len(val), "test": len(test)}}

    if a.mode == "gepa":
        reflection_lm = make_lm(a.model)  # как в исходном ноутбуке: рефлексирует та же модель
        optimizer = dspy.GEPA(
            metric=metric_with_feedback,
            **({"max_metric_calls": 25} if a.debug else {"auto": a.auto}),
            num_threads=a.threads,
            track_stats=True,
            reflection_minibatch_size=3,
            reflection_lm=reflection_lm,
            log_dir=os.path.join(RES, "gepa_logs", a.tag),
            seed=a.seed,
        )
        t0 = time.time()
        program = optimizer.compile(program, trainset=train, valset=val)
        dr = program.detailed_results
        out["gepa"] = {
            "seconds": time.time() - t0,
            "task_lm_usage": usage_since(lm, 0),
            "reflection_lm_usage": usage_since(reflection_lm, 0),
            "total_metric_calls": dr.total_metric_calls,
            "num_full_val_evals": dr.num_full_val_evals,
            "best_idx": dr.best_idx,
            "val_aggregate_scores": list(dr.val_aggregate_scores),
            "parents": [list(p) if p else [] for p in dr.parents],
            "discovery_eval_counts": list(dr.discovery_eval_counts),
            "candidates": [c.predict.signature.instructions for c in dr.candidates],
        }
        print(f"[{a.tag}] GEPA done in {out['gepa']['seconds']:.0f}s, best val={max(dr.val_aggregate_scores):.3f}",
              flush=True)

    out["instructions"] = program.predict.signature.instructions
    out["eval"] = {
        "train": evaluate(program, train, lm, repeats=a.train_repeats, threads=a.threads, label=f"{a.tag}/train"),
        "val": evaluate(program, val, lm, repeats=a.train_repeats, threads=a.threads, label=f"{a.tag}/val"),
        "test": evaluate(program, test, lm, repeats=a.test_repeats, threads=a.threads, label=f"{a.tag}/test"),
    }
    with open(os.path.join(RES, f"{a.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    program.save(os.path.join(RES, f"{a.tag}_program.json"))
    print(f"[{a.tag}] DONE  train={out['eval']['train']['mean']:.1f}  val={out['eval']['val']['mean']:.1f}  "
          f"test={out['eval']['test']['mean']:.1f}±{out['eval']['test']['std']:.1f}", flush=True)


if __name__ == "__main__":
    main()
