# Разбор ошибок baseline: сколько неверных ответов - это проблема формата (ответ не парсится как int),
# а сколько - неверное число. Ответы берутся из кэша dspy (те же запросы, что в итоговой оценке).
import json, dspy, collections
from common import *
_, val, test = init_dataset()
out = {}
for tag, model in [("ds_baseline", MAIN_MODEL), ("luna_baseline", "gpt-5.6-luna"),
                   ("ds_light_s0", MAIN_MODEL), ("ds_light_s1", MAIN_MODEL),
                   ("ds_medium", MAIN_MODEL), ("ds_heavy", MAIN_MODEL), ("luna_light", "gpt-5.6-luna")]:
    lm = make_lm(model if model.startswith("deepseek") else "openai/" + model)
    prog = make_program()
    if "baseline" not in tag:
        prog.load(f"results/{tag}_program.json")
    c = collections.Counter(); ex_fmt = []
    for r in range(5):
        with dspy.context(lm=lm.copy(rollout_id=r)):
            for e in test:
                try:
                    p = prog(problem=e["problem"]); a = p.answer
                except Exception as ex:
                    c["ошибка/обрыв"] += 1; continue
                try:
                    ok = int(str(a).strip()) == int(e["answer"]); c["верно" if ok else "неверное число"] += 1
                except ValueError:
                    c["неверный формат"] += 1
                    if len(ex_fmt) < 3: ex_fmt.append(str(a)[:60])
    out[tag] = {"counts": dict(c), "format_examples": ex_fmt}
    print(tag, dict(c), ex_fmt, flush=True)
json.dump(out, open("results/format_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
