"""別プロセスで実行し、グローバルなパッチを他のテストへ持ち込まない。"""
import os
import subprocess
import sys
import unittest
from pathlib import Path


class TraceTest(unittest.TestCase):
    def test_offline(self):
        self.run_case("local")

    def test_a2a(self):
        self.run_case("a2a")

    def test_remote_unsampled(self):
        self.run_case("00")

    def test_remote_sampled(self):
        self.run_case("01")

    def test_inherited_id_in_local_experiment(self):
        self.run_case("file")

    def test_duplicate_parent(self):
        self.run_case("duplicate")

    def test_invalid_parent(self):
        self.run_case("invalid")

    def run_case(self, flag):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), flag],
            cwd=Path(__file__).resolve().parents[1], timeout=60,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("NoOpSpan", result.stdout)
        self.assertNotIn("Failed to start span", result.stdout)
        self.assertNotIn("Failed to send trace", result.stdout)
        print(result.stdout.strip())


def offline(flag):
    import asyncio
    import io
    import json
    import tempfile
    from unittest.mock import patch, Mock
    from botocore.stub import Stubber
    from urllib3.response import HTTPResponse
    from botocore.awsrequest import AWSResponse
    sys.path.insert(0, os.getcwd())
    from deploy.dbx_probe import app
    import httpx
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(MLFLOW_TRACKING_URI="file://" + tmp + "/store", MLFLOW_ALLOW_FILE_STORE="true",
                          MLFLOW_USE_DEFAULT_TRACER_PROVIDER="false", MLFLOW_DISABLE_TELEMETRY="true",
                          AWS_EC2_METADATA_DISABLED="true", MLFLOW_DISABLE_AGENT_HINT="1",
                          INFERENCE_GATEWAY_ID="test", MODEL_ID="jp.amazon.nova-2-lite-v1:0")
        os.environ["AWS_CONFIG_FILE"] = os.devnull
        os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
        os.environ.pop("AWS_PROFILE", None)
        import mlflow
        exp = mlflow.create_experiment("offline", artifact_location="file://" + tmp)
        os.environ["MLFLOW_EXPERIMENT_ID"] = exp
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON
        upstream = "0123456789abcdef0123456789abcdef"
        parent = "0123456789abcdef"
        remote = flag in ("00", "01")
        headers = {} if flag == "local" else {"traceparent": f"00-{upstream}-{parent}-{flag}"}
        a2a = flag == "a2a"
        if a2a:
            os.environ.update(A2A_GATEWAY_ID="demo", ADVISOR_AUD="22222222-2222-4222-8222-222222222222",
                              ENTRA_ISSUER="https://login.microsoftonline.com/11111111-1111-4111-8111-111111111111/v2.0")
        if flag in ("file", "duplicate", "a2a"):
            headers = [("traceparent", f"00-{upstream}-{parent}-01")] * (2 if flag == "duplicate" else 1)
        calls = []

        def send(self, request):
            calls.append(request.url)
            assert request.url == app.gateway("INFERENCE") + "/inference/model/jp.amazon.nova-2-lite-v1%3A0/invoke"
            assert request.headers["Authorization"] == b"Bearer test-only-secret"
            sent = json.loads(request.body)["system"][0]["text"]
            assert sent == (app.SYSTEM if len(calls) < 3 else app.FINAL_SYSTEM)
            assert sent.startswith(app.SYSTEM)
            assert all(rule in sent for rule in ("termsを優先", "参考格付", "比較専用", "境界値", "Python", "独自に判定"))
            assert ("追加照会は禁止" in sent) == (len(calls) == 3)
            if len(calls) == 1:
                tools = [("risk", {}), ("risk", {})]
            elif len(calls) == 2:
                tools = [(app.POLICY, {"topic": topic}) for topic in app.TOPICS[:4]]
                history = json.loads(request.body)["messages"][-1]["content"]
                assert history[1]["toolResult"]["content"][0]["json"] == {"previousToolUseId": "1-0"}
            else:
                tools = []
                body = json.loads(request.body)
                assert "toolConfig" not in body and "追加照会は禁止" in body["system"][0]["text"]
                assert len(body["messages"]) == 1
                data = json.loads(body["messages"][0]["content"][0]["text"])
                assert data["未実行"] == ["担保"] and data["信用分析"]["grade"] == "C"
            content = [{"toolUse": {"name": name, "input": args, "toolUseId": f"{len(calls)}-{i}"}}
                       for i, (name, args) in enumerate(tools)]
            if not tools:
                content = [{"text": json.dumps({"mode": "hold", "answer": "規程不足"})}]
            reply = {"stopReason": "tool_use" if tools else "end_turn", "output": {"message": {"role": "assistant", "content": content}},
                "usage": {"inputTokens": 19, "outputTokens": 11, "totalTokens": 30}}
            return AWSResponse(request.url, 200, {"content-type": "application/json"},
                               HTTPResponse(body=io.BytesIO(json.dumps(reply).encode()), preload_content=False))

        risk = Mock(return_value={"grade": "C"})
        search = Mock(return_value=[])
        report = {}

        def work(amount, question, customer, request_id=None):
            session = app.boto3.session.Session(aws_access_key_id="mock", aws_secret_access_key="mock",
                                                region_name="ap-northeast-1")
            sts = session.client("sts")
            identity = session.client("bedrock-agentcore")
            with Stubber(sts) as stub:
                stub.add_response("get_caller_identity", {"Account": "123456789012"})
                sts.get_caller_identity()
            with Stubber(identity) as stub:
                stub.add_response("get_workload_access_token", {"workloadAccessToken": "test-only-secret"})
                identity.get_workload_access_token(workloadName="sample")
            with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as c:
                HTTPXClientInstrumentor.instrument_client(c, tracer_provider=app.PROVIDER)
                c.post("https://test.invalid/mcp", headers={"Authorization": "Bearer test-only-secret"})
            with app.closing(app.inference_client("test-only-secret")) as client:
                result = app.consult(amount, question, lambda m, final=False: app.infer(client, m, None if final else []),
                                     risk, search, report, customer)
                assert result["hold"] and result["answer"] == "規程不足"
            if a2a:
                assert request_id == "aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa"
            return {"ok": True, "result": result}

        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url="http://test") as c:
                payload = {"amount_jpy": 1, "question": "mock-question"}
                if a2a:
                    payload.update(customer_id="C001", request_id="aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa")
                    msg = dict(kind="message", messageId="m", role="user", parts=[dict(kind="data", data=payload)])
                    payload = dict(jsonrpc="2.0", id=1, method="message/send", params=dict(message=msg))
                task = asyncio.create_task(c.post("/api/a2a" if a2a else "/analyze", headers=headers, json=payload))
                while not task.done():
                    await asyncio.sleep(0.02)
                r = await task
                assert r.status_code == 200 and "error" not in r.json()

        from contextlib import ExitStack
        with ExitStack() as stack:
            stack.enter_context(patch.object(app, "advise", work))
            if remote:
                from mlflow.entities.trace_location import UnityCatalog
                location = UnityCatalog("mock", "test", "runtime")
                location._otel_spans_table_name = "mock.test.runtime_otel_spans"
                with patch("mlflow.tracing.provider._resolve_experiment_uc_location", return_value=location):
                    server = app.create_app()
            else:
                server = app.create_app()
            assert app.PROVIDER.sampler is ALWAYS_ON
            stack.enter_context(patch("botocore.httpsession.URLLib3Session.send", send))
            if remote:
                # UCへの送信を捕捉し、実テーブルには接続しない。
                log = stack.enter_context(patch("mlflow.tracing.export.mlflow_v3.TracingClient.log_spans"))
                # ルート作成時はトレース情報もUC形式で送る。ローカルファイルには書かない。
                start = stack.enter_context(patch("mlflow.tracing.export.mlflow_v3.TracingClient.start_trace",
                                                  side_effect=lambda info: info))
            asyncio.run(run())
            mlflow.flush_trace_async_logging()
        if remote:
            # 同じプロセスで異なる上流の要求を並行受信しても親を混ぜない。
            from opentelemetry import trace as otel
            async def inspect(scope, receive, send):
                await asyncio.sleep(0)
                ctx = otel.get_current_span().get_span_context()
                assert not ctx.is_valid
                assert not scope["headers"]
                assert app.PROVIDER.id_generator.generate_trace_id() == scope["expected"]
                assert app.PROVIDER.id_generator.generate_trace_id() != scope["expected"]

            async def check_isolation():
                before = otel.get_current_span().get_span_context()
                entry = app.InboundTrace(inspect)
                async def invoke(key):
                    value = f"00-{key:032x}-{parent}-{flag}".encode()
                    scope = dict(type="http", path="/analyze", method="POST",
                                 headers=[(b"traceparent", value)], expected=key)
                    await entry(scope, None, None)
                    assert otel.get_current_span().get_span_context() == before
                await asyncio.gather(invoke(123), invoke(456))
            asyncio.run(check_isolation())
        risk.assert_called_once_with()
        assert [call.args[0] for call in search.call_args_list] == app.TOPICS[:3]
        assert report["calls"] == ["risk", *app.TOPICS[:3]]
        if remote:
            spans = [s for call in log.call_args_list for s in call.args[1]]
            assert spans, "no UC export"
            start.assert_called_once()
            assert start.call_args.args[0].trace_id == spans[0].trace_id
            assert all(call.args[0] == location.full_otel_spans_table_name for call in log.call_args_list)
            assert all(s.trace_id.endswith(upstream) for s in spans)
            root, = [s for s in spans if s.parent_id is None]
            assert "test-only-secret" not in str([s.to_dict() for s in spans])
        else:
            traces = mlflow.MlflowClient().search_traces(locations=[exp])
            assert len(traces) == 1
            trace = traces[0]
            spans = trace.data.spans
            assert trace.info.trace_id.endswith(upstream) == (flag == "file" or a2a)
            assert "test-only-secret" not in str(trace.to_dict())
            root, = [s for s in spans if s.parent_id is None]
            assert trace.info.token_usage == {"input_tokens": 57, "output_tokens": 33, "total_tokens": 90}
        assert root.name == ("POST /api/a2a" if a2a else "POST /analyze")
        print(flag, root.trace_id, root.parent_id, len(spans))
        ids = {s.span_id for s in spans}
        assert len(ids) == len(spans)
        assert all(s is root or s.parent_id in ids for s in spans)
        assert all(s.trace_id == root.trace_id for s in spans)
        graph, = [s for s in spans if s.name == "LangGraph"]
        assert graph.parent_id == root.span_id
        names = [s.name for s in spans]
        for name in ("LangGraph", "POST", "risk", "reuse", "skip", "final_infer", "STS.GetCallerIdentity",
                     "Bedrock AgentCore.GetWorkloadAccessToken"):
            assert names.count(name) == 1, name
        assert names.count("policy") == 3
        assert any(s.name == "dispatch" and "担保" in str(s.outputs) and "照会回数" in str(s.outputs)
                   for s in spans)
        llms = [s for s in spans if s.span_type == "LLM"]
        assert sum(s.attributes["mlflow.chat.tokenUsage"]["total_tokens"] for s in llms) == 90
        assert len(calls) == len(llms) == 3 and names.count("infer") == 2
        assert any(app.POLICY in str(s.outputs) for s in llms)
        for llm in llms:
            assert "invoke_model" in llm.name and "mock-question" in str(llm.inputs)
            assert any(s.name in ("infer", "final_infer") and s.span_id == llm.parent_id for s in spans)
            assert llm.attributes["mlflow.chat.tokenUsage"]["total_tokens"] == 30
        assert not any(s.name.startswith("chat ") or "gen_ai.usage.input_tokens" in s.attributes for s in spans)
        assert sum("mlflow.chat.tokenUsage" in s.attributes for s in spans) == 3
        for span in spans:
            if span.span_type != "LLM":
                assert "mock-question" not in str((span.inputs, span.outputs))


if __name__ == "__main__":
    offline(sys.argv[1])
