"""Общие функции для ДЗ по GEPA: подключение к LLM, датасеты, метрики, оценка."""
import os
import random
import statistics
import time

import dspy
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# Провайдер переключается в .env: LLM_PROVIDER=openrouter -> OpenRouter, иначе шлюз zebrains.
# Имя модели ("openai/<id>") не меняется, а api_base/api_key не входят в ключ кэша dspy,
# поэтому уже полученные ответы переиспользуются при смене провайдера.
if os.environ.get("LLM_PROVIDER") == "openrouter":
    API_BASE, API_KEY = "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"]
else:
    API_BASE, API_KEY = os.environ["LLM_API_BASE"], os.environ["LLM_API_KEY"]

MAIN_MODEL = "deepseek/deepseek-v4-flash"


def make_lm(model=MAIN_MODEL, temperature=1.0, max_tokens=32000, **kw):
    # Шлюз совместим с OpenAI API, поэтому идём через провайдера litellm "openai/"
    return dspy.LM(
        f"openai/{model}",
        api_base=API_BASE,
        api_key=API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
        num_retries=8,
        **kw,
    )


# ---------------------------------------------------------------- датасеты
def init_dataset():
    """Тот же сплит, что и в исходном ноутбуке.

    train/val: AIME 2022-2024 (90 задач, перемешаны с seed=0, 45/45)
    test:      AIME 2025 (30 задач) - модель/оптимизатор их не видят
    """
    from datasets import load_dataset

    train_split = load_dataset("AI-MO/aimo-validation-aime")["train"]
    train_split = [
        dspy.Example({"problem": x["problem"], "solution": x["solution"], "answer": x["answer"]}).with_inputs("problem")
        for x in train_split
    ]
    random.Random(0).shuffle(train_split)
    tot = len(train_split)

    test_split = load_dataset("MathArena/aime_2025")["train"]
    test_split = [
        dspy.Example({"problem": x["problem"], "answer": x["answer"]}).with_inputs("problem") for x in test_split
    ]
    return train_split[: tot // 2], train_split[tot // 2 :], test_split


# ---------------------------------------------------------------- программа
class GenerateResponse(dspy.Signature):
    """Solve the problem and provide the answer in the correct format."""

    problem = dspy.InputField()
    answer = dspy.OutputField()


def make_program():
    return dspy.ChainOfThought(GenerateResponse)


# ---------------------------------------------------------------- метрики
def _parse_int(x):
    try:
        return int(str(x).strip())
    except (ValueError, TypeError):
        return None


def metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
    llm = _parse_int(getattr(prediction, "answer", None))
    return int(llm is not None and llm == int(example["answer"]))


def metric_with_feedback(example, prediction, trace=None, pred_name=None, pred_trace=None):
    correct_answer = int(example["answer"])
    written_solution = example.get("solution", "")
    raw = getattr(prediction, "answer", None)
    llm_answer = _parse_int(raw)
    if llm_answer is None:
        fb = (
            f"The final answer must be a valid integer and nothing else. You responded with '{raw}', "
            f"which couldn't be parsed as a python integer. Please ensure your answer is a valid integer "
            f"without any additional text or formatting. The correct answer is '{correct_answer}'."
        )
        if written_solution:
            fb += (
                f" Here's the full step-by-step solution:\n{written_solution}\n\nThink about what takeaways you "
                f"can learn from this solution to improve your future answers and approach to similar problems "
                f"and ensure your final answer is a valid integer."
            )
        return dspy.Prediction(score=0, feedback=fb)

    score = int(correct_answer == llm_answer)
    fb = (
        f"Your answer is correct. The correct answer is '{correct_answer}'."
        if score
        else f"Your answer is incorrect. The correct answer is '{correct_answer}'."
    )
    if written_solution:
        fb += (
            f" Here's the full step-by-step solution:\n{written_solution}\n\nThink about what takeaways you can "
            f"learn from this solution to improve your future answers and approach to similar problems."
        )
    return dspy.Prediction(score=score, feedback=fb)


# ---------------------------------------------------------------- учёт токенов
def usage_since(lm, start_idx):
    """Суммарные токены и число вызовов LM по lm.history начиная с индекса start_idx."""
    p = c = n = 0
    for h in lm.history[start_idx:]:
        u = h.get("usage") or {}
        p += u.get("prompt_tokens", 0) or 0
        c += u.get("completion_tokens", 0) or 0
        n += 1
    return {"calls": n, "prompt_tokens": p, "completion_tokens": c}


# ---------------------------------------------------------------- оценка
def evaluate(program, dataset, lm, repeats=1, threads=16, label=""):
    """Оценка с повторами. Каждый повтор - свой rollout_id, чтобы обойти кэш dspy
    и получить независимую выборку (temperature=1). Возвращает mean/std по повторам."""
    scores, per_example = [], []
    t0, h0 = time.time(), len(lm.history)
    for r in range(repeats):
        lm_r = lm.copy(rollout_id=r)
        with dspy.context(lm=lm_r):
            ev = dspy.Evaluate(devset=dataset, metric=metric, num_threads=threads, display_progress=True,
                               max_errors=10_000, provide_traceback=False)
            res = ev(program)
        scores.append(res.score)
        per_example.append([float(s) for (_, _, s) in res.results])
        # история копии LM не попадает в исходный lm.history - соберём вручную
        lm.history.extend(lm_r.history)
        print(f"[{label}] repeat {r + 1}/{repeats}: {res.score:.2f}%", flush=True)
    return {
        "label": label,
        "repeats": repeats,
        "scores": scores,
        "mean": statistics.mean(scores),
        "std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
        "per_example": per_example,
        "seconds": time.time() - t0,
        "usage": usage_since(lm, h0),
    }
