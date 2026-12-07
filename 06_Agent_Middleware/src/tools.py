"""Три инструмента для учебного агента."""
import ast
import math
import operator
import time

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool


_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
              ast.Mod: operator.mod, ast.Pow: operator.pow}


def _number(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _number(node.operand)
        if isinstance(node.op, ast.USub):
            value = -value
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _number(node.left), _number(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError
        value = _OPERATORS[type(node.op)](left, right)
    else:
        raise ValueError
    if isinstance(value, complex) or abs(value) > 10**100 or not math.isfinite(value):
        raise ValueError
    return value


@tool
def calculator(expression: str) -> str:
    """Вычисляет арифметическое выражение с числами, скобками и операторами Python."""
    try:
        if len(expression) > 200:
            raise ValueError
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 80:
            raise ValueError
        return str(_number(tree.body))
    except (SyntaxError, ValueError, ArithmeticError):
        return "Ошибка: проверьте выражение, делитель и размер чисел."


def _request_json(url, params):
    response = httpx.get(url, params=params, timeout=15)
    response.raise_for_status()
    return response.json()


@tool
def weather(city: str) -> str:
    """Получает текущую температуру по названию города на латинице, например Moscow."""
    if not city.strip():
        return "Ошибка: укажите город."
    try:
        locations = _request_json("https://geocoding-api.open-meteo.com/v1/search",
                                  {"name": city.strip(), "count": 1, "language": "en"})
        if not locations.get("results"):
            return "Ошибка: город не найден. Попробуйте название на латинице."
        place = locations["results"][0]
        data = _request_json("https://api.open-meteo.com/v1/forecast",
                             {"latitude": place["latitude"], "longitude": place["longitude"],
                              "current": "temperature_2m"})
        temperature = data["current"]["temperature_2m"]
        if not isinstance(temperature, (float, int)) or not math.isfinite(temperature):
            raise ValueError
        return f"{place['name']}: {temperature} {data['current_units']['temperature_2m']}"
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
        return "Ошибка: Open-Meteo не вернул текущую температуру."


@tool
def web_search(query: str) -> str:
    """Ищет свежие новости в интернете и возвращает заголовки со ссылками."""
    if not query.strip():
        return "Ошибка: введите поисковый запрос."
    for attempt in range(2):
        try:
            results = DDGS(timeout=12).news(query.strip(), max_results=3)
            rows = [f"{item['title']} — {item['url']}" for item in results
                    if item.get("title") and item.get("url")]
        except (DDGSException, OSError, ValueError):
            rows = []
        if rows:
            return "\n".join(rows)
        time.sleep(1)
    return "Ошибка: поиск сейчас недоступен."

