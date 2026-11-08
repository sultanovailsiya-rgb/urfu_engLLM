"""Собирает итоговый ноутбук ДЗ_GEPA.ipynb из results/*.json и исполняет его (выводы встраиваются).
Текст выводов берётся из conclusions.md (секции разделены строками '## ...')."""
import os
import re

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = os.path.dirname(os.path.abspath(__file__))
md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())


def conclusions():
    p = os.path.join(ROOT, "conclusions.md")
    if not os.path.exists(p):
        return {}
    parts = re.split(r"^<!--\s*(\w+)\s*-->\s*$", open(p, encoding="utf-8").read(), flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


C = conclusions()
cells = [
    md("""
# ДЗ: улучшение промптов с помощью GEPA

**Задача:** решение олимпиадных задач AIME, `dspy.ChainOfThought`, метрика — точное совпадение целого ответа.

**Сплит данных (Задание 4):**
* **train** — 45 задач AIME 2022–2024: на них GEPA делает рефлексию (смотрит ошибки и разборы решений);
* **val** — другие 45 задач AIME 2022–2024: на них GEPA выбирает лучшего кандидата (Pareto-фронт);
* **test** — 30 задач **AIME 2025**, которые оптимизатор **не видел**; каждая решается 5 раз (temperature=1), считаем среднее и разброс.

**Провайдер (Задание 1):** вместо бесплатной `nemotron` на OpenRouter (которая упала на rate limit, 0%) —
OpenAI-совместимый шлюз, модель **`deepseek/deepseek-v4-flash`**. Для сравнения провайдеров — **`openai/gpt-5.6-luna`**.
Модель-решатель и модель-рефлексия в каждом прогоне одна и та же (как в исходном ноутбуке).

*Техническая деталь:* первая половина вызовов шла через корпоративный шлюз zebrains, затем прогоны были
остановлены и продолжены с контрольных точек GEPA через **OpenRouter** (та же модель, в ~10 раз дешевле).
Уже полученные ответы брались из дискового кэша dspy, поэтому результаты не пересчитывались.
Время GEPA суммируется по обеим сессиям из логов; точный счётчик токенов при перезапуске не сохранился,
поэтому токены GEPA даны оценкой (вызовы метрики × средний расход на одно решение).

Код экспериментов: `common.py` (данные, метрики, оценка) и `run_experiment.py` (один прогон → `results/<tag>.json`).
Ниже — только загрузка сохранённых результатов, повторный запуск GEPA не нужен.
"""),
    md("## Как запускались эксперименты"),
    code("""
# Каждый эксперимент запускался отдельным процессом (все параллельно):
#   python run_experiment.py baseline --tag ds_baseline
#   python run_experiment.py gepa --auto light  --seed 0 --tag ds_light_s0
#   python run_experiment.py gepa --auto light  --seed 1 --tag ds_light_s1
#   python run_experiment.py gepa --auto medium --tag ds_medium
#   python run_experiment.py gepa --auto heavy  --tag ds_heavy
#   python run_experiment.py baseline --model openai/gpt-5.6-luna --tag luna_baseline
#   python run_experiment.py gepa --auto light --model openai/gpt-5.6-luna --tag luna_light
import inspect, common
print(inspect.getsource(common.metric_with_feedback)[:600], '...')
"""),
    code("""
import json, glob, os
import pandas as pd
import matplotlib.pyplot as plt
pd.set_option('display.max_colwidth', 200)

ORDER = ['ds_baseline', 'ds_light_s0', 'ds_light_s1', 'ds_medium', 'ds_heavy', 'luna_baseline', 'luna_light']
R = {}
for t in ORDER:
    p = f'results/{t}.json'
    if os.path.exists(p):
        R[t] = json.load(open(p, encoding='utf-8'))
print('Загружено:', list(R))

import re as _re
def gepa_minutes(t):
    # Время GEPA по логу: прогоны прерывались (смена провайдера), поэтому суммируем по сессиям.
    # Сессия завершилась -> 'GEPA done in Xs'; прервана -> последнее значение elapsed прогресс-бара GEPA.
    txt = open(f'results/logs/{t}.log', encoding='utf-8', errors='ignore').read().replace(chr(13), chr(10))
    total = 0.0
    for chunk in txt.split('===== RESUME'):
        m = _re.search(r'GEPA done in (\d+)s', chunk)
        if m:
            total += int(m.group(1)); continue
        bars = _re.findall(r'GEPA Optimization:[^\[]*\[((?:\d+:)?\d+:\d+)<', chunk)
        if bars:
            parts = [int(x) for x in bars[-1].split(':')]
            total += sum(v * 60 ** i for i, v in enumerate(reversed(parts)))
    return round(total / 60, 1)

def est_tokens_m(d):
    # Оценка токенов GEPA = число вызовов метрики x средний расход на одно решение этой модели.
    # Средний расход берём из baseline той же модели: он считался без кэша (в GEPA-прогонах часть
    # ответов после перезапуска взята из кэша, и их usage записан как 0).
    base = 'ds_baseline' if 'deepseek' in d['model'] else 'luna_baseline'
    us = [R[base]['eval'][k]['usage'] for k in ('train', 'val', 'test')]
    per = sum(u['prompt_tokens'] + u['completion_tokens'] for u in us) / sum(u['calls'] for u in us)
    calls_gepa = d.get('gepa', {}).get('total_metric_calls', 0)
    return round(calls_gepa * per / 1e6, 2), round(per)

def row(t, d):
    g = d.get('gepa', {})
    e = d['eval']
    tok = lambda u: (u or {}).get('prompt_tokens', 0) + (u or {}).get('completion_tokens', 0)
    return {
        'эксперимент': t,
        'модель': d['model'].split('/')[-1],
        'режим': d['auto'] or 'без оптимизации',
        'seed': d['seed'] if d['auto'] else '',
        'train, %': round(e['train']['mean'], 1),
        'val, %': round(e['val']['mean'], 1),
        'test (AIME 2025), %': round(e['test']['mean'], 1),
        'test std, п.п.': round(e['test']['std'], 1),
        'лучший val внутри GEPA': round(max(g['val_aggregate_scores']) * 100, 1) if g else None,
        'кандидатов': len(g['candidates']) if g else None,
        'вызовов метрики': g.get('total_metric_calls'),
        'время GEPA, мин': gepa_minutes(t) if g else None,
        'токены GEPA, млн (оценка)': est_tokens_m(d)[0] if g else None,
        'длина промпта, симв': len(d['instructions']),
    }

df = pd.DataFrame([row(t, d) for t, d in R.items()]).set_index('эксперимент')
df
"""),
    md("## Задание 1. Смена провайдера: качество, время, стабильность"),
    code("""
t1 = df.loc[[t for t in ['ds_baseline', 'ds_light_s0', 'ds_light_s1'] if t in df.index],
            ['режим', 'seed', 'test (AIME 2025), %', 'test std, п.п.', 'val, %', 'время GEPA, мин', 'вызовов метрики', 'токены GEPA, млн (оценка)']]
t1
"""),
    code("""
# Стабильность: результаты по каждому из 5 повторов теста
rep = pd.DataFrame({t: R[t]['eval']['test']['scores'] for t in R}).T
rep.columns = [f'повтор {i+1}' for i in rep.columns]
rep['min'], rep['max'] = rep.min(axis=1), rep.max(axis=1)
rep.round(1)
"""),
    code("""
# Ход оптимизации: скор кандидатов на val в порядке их появления
fig, ax = plt.subplots(figsize=(9, 4))
for t, d in R.items():
    if 'gepa' in d:
        s = [x * 100 for x in d['gepa']['val_aggregate_scores']]
        best = [max(s[:i + 1]) for i in range(len(s))]
        ax.plot(range(len(s)), best, marker='o', label=t)
ax.set_xlabel('номер кандидата'); ax.set_ylabel('лучший val, %'); ax.set_title('GEPA: лучший скор на val по мере поиска')
ax.grid(alpha=.3); ax.legend(); plt.show()
"""),
    md(C.get("task1", "_выводы будут добавлены после прогона_")),
    md("## Задание 2. Сравнение стратегий: light / medium / heavy"),
    code("""
t2 = df.loc[[t for t in ['ds_baseline', 'ds_light_s0', 'ds_light_s1', 'ds_medium', 'ds_heavy'] if t in df.index],
            ['режим', 'train, %', 'val, %', 'test (AIME 2025), %', 'test std, п.п.', 'кандидатов', 'вызовов метрики',
             'время GEPA, мин', 'токены GEPA, млн (оценка)', 'длина промпта, симв']]
t2
"""),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
x = t2.index
axes[0].bar(x, t2['test (AIME 2025), %'], yerr=t2['test std, п.п.'], capsize=4, color='#4C72B0')
axes[0].set_title('Качество на test, %')
axes[1].bar(x, t2['время GEPA, мин'].fillna(0), color='#DD8452'); axes[1].set_title('Время оптимизации, мин')
axes[2].bar(x, t2['токены GEPA, млн (оценка)'].fillna(0), color='#55A868'); axes[2].set_title('Токены на оптимизацию, млн')
for a in axes: a.tick_params(axis='x', rotation=35); a.grid(axis='y', alpha=.3)
plt.tight_layout(); plt.show()
"""),
    md(C.get("task2", "_выводы будут добавлены после прогона_")),
    md("## Задание 3. Анализ полученных промптов"),
    code("""
import re
def stats(p):
    return {
        'символов': len(p), 'слов': len(p.split()), 'строк': p.count('\\n') + 1,
        'пунктов списка': len(re.findall(r'^\\s*(?:[-*•]|\\d+[.)])\\s', p, flags=re.M)),
        'про формат ответа': bool(re.search(r'integer|format|digits|boxed|LaTeX', p, re.I)),
        'есть примеры': bool(re.search(r'example|e\\.g\\.|for instance|например', p, re.I)),
        'тематические подсказки': len(re.findall(r'\\b(?:triangle|modulo|mod |probability|polynomial|base|circle|logarithm|sequence|combinator|count)', p, re.I)),
        'проверка ответа': bool(re.search(r'verify|check|double-check|sanity', p, re.I)),
    }
pd.DataFrame({t: stats(d['instructions']) for t, d in R.items()}).T
"""),
    code("""
for t, d in R.items():
    print('=' * 100); print(f'{t}  (test={d["eval"]["test"]["mean"]:.1f}%)'); print('=' * 100)
    print(d['instructions']); print()
"""),
    md(C.get("task3", "_выводы будут добавлены после прогона_")),
    md("## Задание 4. Устойчивость и обобщающая способность"),
    code("""
t4 = df[['модель', 'режим', 'train, %', 'val, %', 'test (AIME 2025), %', 'test std, п.п.', 'лучший val внутри GEPA']].copy()
t4['train−test, п.п.'] = (t4['train, %'] - t4['test (AIME 2025), %']).round(1)
for m in t4['модель'].unique():
    base = t4[(t4['модель'] == m) & (t4['режим'] == 'без оптимизации')]
    if len(base):
        b = base.iloc[0]
        for c in ['train, %', 'val, %', 'test (AIME 2025), %']:
            t4.loc[t4['модель'] == m, f'Δ {c.split(",")[0]} к baseline'] = (t4.loc[t4['модель'] == m, c] - b[c]).round(1)
t4
"""),
    code("""
fig, ax = plt.subplots(figsize=(10, 4))
t4[['train, %', 'val, %', 'test (AIME 2025), %']].plot.bar(ax=ax, width=.8)
ax.set_ylabel('%'); ax.set_title('train / val / test по экспериментам'); ax.grid(axis='y', alpha=.3)
plt.xticks(rotation=30); plt.tight_layout(); plt.show()
"""),
    code("""
# По-задачная картина на test: доля верных из 5 повторов, baseline vs лучший GEPA по каждой модели
import numpy as np
def per_task(t):
    pe = np.array(R[t]['eval']['test']['per_example'])
    return pe.mean(axis=0)
cols = {t: per_task(t) for t in R}
pt = pd.DataFrame(cols)
pt.index = [f'#{i+1}' for i in pt.index]
pt.style.background_gradient(cmap='RdYlGn', vmin=0, vmax=1).format('{:.1f}')
"""),
    md("""
### Из чего состоят ошибки на test

Скрипты `format_check.py` / `format_check2.py` повторно прогоняют те же запросы (ответы берутся из кэша dspy)
и раскладывают 150 ответов (30 задач × 5 повторов) на категории:
* **верно**;
* **неверный формат** — поле `answer` не парсится как целое (например, `\boxed{588}`);
* **неверное число**;
* **ошибка/обрыв** — модель упёрлась в `max_tokens=32000` и не успела выдать поле ответа.
"""),
    code("""
fc = json.load(open('results/format_check.json', encoding='utf-8'))
cats = ['верно', 'неверный формат', 'неверное число', 'ошибка/обрыв']
err = pd.DataFrame({t: {c: v['counts'].get(c, 0) for c in cats} for t, v in fc.items()}).T
err['примеры неверного формата'] = [', '.join(repr(x) for x in fc[t]['format_examples'][:2]) for t in err.index]
err
"""),
    code("""
# Сколько ответов «в неверном формате» на самом деле содержат правильное число
fc2 = json.load(open('results/format_check2.json', encoding='utf-8'))
pd.DataFrame(fc2).T.rename(columns={'format_errors': 'ошибок формата', 'correct_number_inside': 'из них число верное'})
"""),
    md(C.get("task4", "_выводы будут добавлены после прогона_")),
    md("## Итоговый анализ"),
    md(C.get("final", "_выводы будут добавлены после прогона_")),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": ROOT}})
out = os.path.join(ROOT, "ДЗ_GEPA.ipynb")
nbf.write(nb, out)
print("written", out)
