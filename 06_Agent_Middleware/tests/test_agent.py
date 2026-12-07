import pytest


@pytest.mark.parametrize(("expression", "expected"), [
    ("17 * 24 + 3", "411"), ("-(2 + 3) / 2", "-2.5"), ("2 ** 3", "8"),
    ("__import__('os')", "Ошибка"), ("10**100000", "Ошибка"),
    ("1/0", "Ошибка"), ("True + 1", "Ошибка"), ("", "Ошибка"),
])
def test_calculator(expression, expected):
    from src.tools import calculator
    result = calculator.invoke({"expression": expression})
    assert result == expected or (expected == "Ошибка" and result.startswith(expected))


@pytest.mark.parametrize(("name", "argument"), [("weather", "city"), ("web_search", "query")])
def test_empty_tool_input(name, argument):
    from src import tools
    assert getattr(tools, name).invoke({argument: " "}).startswith("Ошибка")


def test_weather(monkeypatch):
    from src import tools
    answers = iter([{"results": [{"name": "Moscow", "latitude": 55, "longitude": 37}]},
                    {"current": {"temperature_2m": -2.5}, "current_units": {"temperature_2m": "°C"}}])
    monkeypatch.setattr(tools, "_request_json", lambda *args: next(answers))
    assert tools.weather.invoke({"city": "Moscow"}) == "Moscow: -2.5 °C"


def test_search(monkeypatch):
    from src import tools
    class Search:
        def __init__(self, **kwargs):
            pass
        def news(self, *args, **kwargs):
            return [{"title": "Новости", "url": "https://example.org/news"}]
    monkeypatch.setattr(tools, "DDGS", Search)
    assert "https://example.org/news" in tools.web_search.invoke({"query": "LangChain"})


def test_sqlite_history(tmp_path):
    from src.agent import session
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    class Reply(FakeMessagesListChatModel):
        def bind_tools(self, *args, **kwargs):
            return self
    root = tmp_path
    model = Reply(responses=[AIMessage(content="Привет!")])
    cfg = {"configurable": {"thread_id": "first"}}
    with session(root / "state.sqlite", root / "calls.log", model=model) as graph:
        graph.invoke({"messages": [{"role": "user", "content": "Привет"}]}, cfg)
    with session(root / "state.sqlite", root / "calls.log", model=model) as graph:
        assert len(graph.get_state(cfg).values["messages"]) == 2
        assert not graph.get_state({"configurable": {"thread_id": "other"}}).values
    assert "no tool" in (root / "calls.log").read_text(encoding="utf-8")

@pytest.mark.parametrize("asynchronous", [False, True])
def test_failure_logged_and_propagated(tmp_path, asynchronous):
    import asyncio
    import json
    from types import SimpleNamespace
    from langchain_core.messages import HumanMessage
    from src.agent import Journal

    path = tmp_path / "journal.log"
    journal = Journal(path)
    request = SimpleNamespace(state={"messages": [HumanMessage(content="Посчитай", id="turn")]},
                              tool_call={"name": "calculator", "args": {"expression": "1+2"}})
    def fail(_):
        raise RuntimeError("unavailable")
    async def afail(arg):
        return fail(arg)
    try:
        with pytest.raises(RuntimeError, match="unavailable"):
            if asynchronous:
                asyncio.run(journal.awrap_tool_call(request, afail))
            else:
                journal.wrap_tool_call(request, fail)
    finally:
        journal.close()
    entry = json.loads(path.read_text(encoding="utf-8"))
    assert entry["tool"] == "calculator" and entry["turn"] == "turn"
    assert "RuntimeError" in entry["result"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_graph_tool_calls(tmp_path, asynchronous):
    import asyncio
    import json
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from src.agent import session, async_session
    class Replies(FakeMessagesListChatModel):
        def bind_tools(self, *args, **kwargs):
            return self
    model = Replies(responses=[
        AIMessage(content="", tool_calls=[{"id": "test-call", "name": "calculator",
                                          "args": {"expression": "6*7"}}]),
        AIMessage(content="42"),
    ])
    db, log = tmp_path / "db", tmp_path / "calls"
    input_ = {"messages": [{"role": "user", "content": "6*7?"}]}
    cfg = {"configurable": {"thread_id": "test"}}
    async def run_async():
        async with async_session(db, log, model=model) as graph:
            return await graph.ainvoke(input_, cfg)
    if asynchronous:
        result = asyncio.run(run_async())
    else:
        with session(db, log, model=model) as graph:
            result = graph.invoke(input_, cfg)
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert result["messages"][-1].content == "42"
    assert [(entry["tool"], entry["result"]) for entry in entries] == [("calculator", "42")]
