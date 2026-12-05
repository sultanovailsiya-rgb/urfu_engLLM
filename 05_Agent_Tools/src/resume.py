"""Продолжение диалога в новом процессе Python."""
import json
import sys
from uuid import uuid4

from langchain_core.messages import HumanMessage
from .agent import session


def main():
    db_path, log_path, thread_id, question = sys.argv[1:]
    config = {"configurable": {"thread_id": thread_id}}
    with session(db_path, log_path) as graph:
        prior = graph.get_state(config).values.get("messages", [])
        user = HumanMessage(content=question, id=str(uuid4()))
        state = graph.invoke({"messages": [user]}, config)
        print(json.dumps({"prior_ids": [m.id for m in prior], "turn": user.id,
                          "answer": state["messages"][-1].content}, ensure_ascii=True))


if __name__ == "__main__":
    main()
