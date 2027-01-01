"""1相談の直列グラフ。本文と認証済みの呼び出し関数は状態に載せない。"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    rounds: int
    position: int
    count: int
    tool: str
    topic: str
    route: str
    reason: str


def run_graph(messages, ask, analyze_risk, search, report, policy, topics, ground, summarize):
    # 顧客・金額は相談中不変。再利用キーを他の相談と共有しない。
    history, documents, result, ids = {}, {}, {}, set()
    uses, replies = [], []
    report["calls"] = []
    answer = {}
    skipped = []

    def infer(state):
        turn = state["rounds"] + 1
        report.update(stage="inference", rounds=turn)
        message = ask(messages)
        if message["role"] != "assistant":
            raise ValueError("role")
        messages.append(message)
        uses[:] = [b["toolUse"] for b in message["content"] if "toolUse" in b]
        route = "finalize" if not uses else "hold" if turn == 5 else "dispatch"
        return {"rounds": turn, "position": 0, "route": route, "tool": "", "topic": "",
                "reason": "推論回数の上限です。" if route == "hold" else ""}

    def dispatch(state):
        report["stage"] = "dispatch"
        use = uses[state["position"]]
        uid, name, args = use["toolUseId"], use["name"], use["input"]
        if not uid or uid in ids:
            raise ValueError("tool_id")
        ids.add(uid)
        if name == "risk" and args == {}:
            topic, route = "", "risk"
        elif name == policy and isinstance(args, dict) and set(args) == {"topic"} and args["topic"] in topics:
            topic, route = args["topic"], "policy"
        else:
            raise ValueError("not_allowed")
        if (name, topic) in history:
            route = "reuse"
        elif len(history) >= 4:
            route = "skip"
        return {"tool": name, "topic": topic, "route": route,
                "reason": "照会回数の上限です。" if route == "skip" else ""}

    def skip(state):
        skipped.append(state["topic"] or state["tool"])
        return {"count": len(history)}

    def reply(state, output):
        uid = uses[state["position"]]["toolUseId"]
        history.setdefault((state["tool"], state["topic"]), uid)
        replies.append({"toolResult": {"toolUseId": uid, "content": [{"json": output}]}})
        return {"count": len(history)}

    def reuse(state):
        return reply(state, {"previousToolUseId": history[state["tool"], state["topic"]]})

    def risk(state):
        report["stage"] = "a2a"
        report["calls"].append("risk")
        result.update(analyze_risk())
        return reply(state, dict(result))

    def lookup(state):
        report["stage"] = "policy"
        report["calls"].append(state["topic"])
        output = {"results": [], "references": []}
        for doc in search(state["topic"]):
            source = doc["source"]
            if source in documents:
                if documents[source]["text"] != doc["text"]:
                    raise ValueError("changed_policy")
                output["references"].append(source)
            else:
                documents[source] = doc
                output["results"].append(doc)
        return reply(state, output)

    def collect(state):
        position = state["position"] + 1
        if position < len(uses):
            return {"position": position, "route": "dispatch"}
        if len(history) >= 4:
            return {"position": position, "route": "final_infer"}
        messages.append({"role": "user", "content": replies.copy()})
        replies.clear()
        return {"position": position, "route": "infer"}

    def final_infer(state):
        # 未完のtoolUse群を再送せず、取得済みの根拠だけで最後の1回を使う。
        turn = state["rounds"] + 1
        report.update(stage="final_inference", rounds=turn)
        message = summarize(result, documents, skipped)
        messages.append(message)
        return {"rounds": turn, "reason": "照会上限到達・最終回答"}

    def finalize(state):
        report["stage"] = "grounding"
        answer.update(ground(messages[-1], result, documents, state["count"] >= 4))
        return {"reason": answer.get("hold", "完了")}

    def hold(state):
        answer["hold"] = state["reason"]
        return {"reason": state["reason"]}

    graph = StateGraph(State)
    for name, node in {"skip": skip, "final_infer": final_infer,
                       "infer": infer, "dispatch": dispatch, "risk": risk, "policy": lookup,
                       "reuse": reuse, "collect": collect, "finalize": finalize, "hold": hold}.items():
        graph.add_node(name, node)
    graph.add_edge("final_infer", "finalize")
    graph.add_edge(START, "infer")
    for name in ("infer", "dispatch", "collect"):
        graph.add_conditional_edges(name, lambda state: state["route"])
    for name in ("risk", "policy", "reuse", "skip"):
        graph.add_edge(name, "collect")
    for name in ("finalize", "hold"):
        graph.add_edge(name, END)
    graph.compile().invoke({"rounds": 0, "count": 0}, config={"recursion_limit": 512})
    return answer
