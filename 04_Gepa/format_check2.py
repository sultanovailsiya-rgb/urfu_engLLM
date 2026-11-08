# Сколько ответов "в неверном формате" содержат правильное число (т.е. ошибка только в оформлении)
import re, json, dspy
from common import *
_, _, test = init_dataset()
res = {}
for tag, model in [("ds_baseline", MAIN_MODEL), ("luna_baseline", "openai/gpt-5.6-luna")]:
    lm = make_lm(model); prog = make_program(); fmt = hit = 0
    for r in range(5):
        with dspy.context(lm=lm.copy(rollout_id=r)):
            for e in test:
                a = str(prog(problem=e["problem"]).answer).strip()
                if re.fullmatch(r"-?\d+", a): continue
                fmt += 1
                nums = re.findall(r"\d+", a)
                hit += bool(nums) and int(nums[0]) == int(e["answer"])
    res[tag] = {"format_errors": fmt, "correct_number_inside": hit}; print(tag, res[tag])
json.dump(res, open("results/format_check2.json", "w"), indent=1)
