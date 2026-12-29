"""同期A2Aの実測区間を、相談側の1つのMLflowトレースに保存する。"""
import sys
import time
from contextlib import contextmanager
from copy import deepcopy


class LoanTrace:
    def __init__(self, request_id, enabled):
        self.request_id = request_id
        self.enabled = enabled
        self.roots = []
        self.stack = []

    @contextmanager
    def span(self, name, kind, inputs=None, **attributes):
        if not self.enabled:
            yield {}
            return
        node = dict(name=name, kind=kind, inputs=deepcopy(inputs), attributes=attributes,
                    start=time.time_ns(), children=[], status="ERROR")
        (self.stack[-1]["children"] if self.stack else self.roots).append(node)
        self.stack.append(node)
        try:
            yield node
            node["status"] = "OK"
        finally:
            node["end"] = time.time_ns()
            node["outputs"] = deepcopy(node.get("outputs", {"error": name}))
            self.stack.pop()

    def publish(self, sdk):
        """終了済みの区間を時刻順に親へ結び、ルートを最後に閉じる。"""
        def emit(node, parent=None):
            span = sdk.start_span_no_context(
                name=node["name"], span_type=node["kind"], parent_span=parent,
                inputs=node["inputs"], start_time_ns=node["start"],
                attributes={**node["attributes"], "app.request_id": self.request_id},
                metadata={"mlflow.trace.session": self.request_id} if parent is None else None)
            try:
                for child in node["children"]:
                    emit(child, span)
            finally:
                span.end(outputs=node["outputs"], status=node["status"], end_time_ns=node["end"])
            return span.trace_id

        return emit(self.roots[0])

    def save(self, sdk):
        if sdk is None:
            return
        try:
            trace_id = self.publish(sdk)
            print("MLflow Trace ID", trace_id, flush=True)
            sdk.flush_trace_async_logging()
        except Exception as exc:
            print("MLflow 送信未確認", type(exc).__name__, file=sys.stderr)
