"""別プロセスで実行し、グローバルなパッチを他のテストへ持ち込まない。"""
import os
import subprocess
import sys
import unittest
from pathlib import Path


class TraceTest(unittest.TestCase):
    def test_offline(self):
        subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True,
                       cwd=Path(__file__).resolve().parents[1], timeout=60)


def offline():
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
        server = app.create_app()
        calls = []

        def send(self, request):
            calls.append(request.url)
            assert request.url == app.gateway("INFERENCE") + "/inference/model/jp.amazon.nova-2-lite-v1%3A0/invoke"
            assert request.headers["Authorization"] == b"Bearer test-only-secret"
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

        def work(amount, question, customer):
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
            return {"ok": True}

        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url="http://test") as c:
                task = asyncio.create_task(c.post("/analyze", json={"amount_jpy": 1, "question": "mock-question"}))
                while not task.done():
                    await asyncio.sleep(0.02)
                r = await task
                assert r.status_code == 200

        with patch.object(app, "advise", work), patch("botocore.httpsession.URLLib3Session.send", send):
            asyncio.run(run())
        mlflow.flush_trace_async_logging()
        traces = mlflow.MlflowClient().search_traces(locations=[exp])
        print([[s.name for s in t.data.spans] for t in traces])
        assert len(traces) == 1
        risk.assert_called_once_with()
        assert [call.args[0] for call in search.call_args_list] == app.TOPICS[:3]
        assert report["calls"] == ["risk", *app.TOPICS[:3]]
        trace = traces[0]
        spans = trace.data.spans
        print("usage", trace.info.token_usage)
        assert "test-only-secret" not in str(trace.to_dict())
        root, = [s for s in spans if s.parent_id is None]
        assert root.name == "POST /analyze"
        names = [s.name for s in spans]
        for name in ("LangGraph", "POST", "risk", "reuse", "skip", "final_infer", "STS.GetCallerIdentity",
                     "Bedrock AgentCore.GetWorkloadAccessToken"):
            assert names.count(name) == 1, name
        assert names.count("policy") == 3
        assert any(s.name == "dispatch" and "担保" in str(s.outputs) and "照会回数" in str(s.outputs)
                   for s in spans)
        llms = [s for s in spans if s.span_type == "LLM"]
        assert len(calls) == len(llms) == 3 and names.count("infer") == 2
        assert any(app.POLICY in str(s.outputs) for s in llms)
        for llm in llms:
            assert "invoke_model" in llm.name and "mock-question" in str(llm.inputs)
            assert any(s.name in ("infer", "final_infer") and s.span_id == llm.parent_id for s in spans)
            assert llm.attributes["mlflow.chat.tokenUsage"]["total_tokens"] == 30
        assert not any(s.name.startswith("chat ") or "gen_ai.usage.input_tokens" in s.attributes for s in spans)
        assert sum("mlflow.chat.tokenUsage" in s.attributes for s in spans) == 3
        assert trace.info.token_usage == {"input_tokens": 57, "output_tokens": 33, "total_tokens": 90}
        for span in spans:
            if span.span_type != "LLM":
                assert "mock-question" not in str((span.inputs, span.outputs))


if __name__ == "__main__":
    offline()
