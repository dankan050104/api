import io
import json
import os
import sys
import unittest
from contextlib import AsyncExitStack
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/agent_lab"))
import loan
from loan_mcp import company


class LoanTest(unittest.TestCase):
    def test_boundaries(self):
        c = company("C001")
        for amount, expected in [(20000000, [3]), (20000001, [3,4,5])]:
            r = loan.assess(c["years"], c["debt_jpy"], amount)
            rules = loan.articles(r["grade"], amount, r["ratio"])
            self.assertEqual([a["article"] for a in rules], expected)
        for amount in [0, -1, 1.2, True]:
            with self.assertRaises(ValueError):
                loan.assess(c["years"], c["debt_jpy"], amount)
        for change in [{"year": 2024}, {"sales": None}, {"operating_cf": 0}, {"debt": 0}]:
            rows = c["years"][:-1] + [{**c["years"][-1], **change}]
            self.assertIn("hold", loan.assess(rows, c["debt_jpy"], 1))

    def test_comment(self):
        client = Mock()
        client.invoke_model.return_value = {"ResponseMetadata": {"RequestId": "aws-id"},
            "body": io.BytesIO(json.dumps({"usage": {"totalTokens": 33}, "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": "確認事項"}]}}}).encode())}
        with patch.object(loan, "gateway", return_value=client), patch.dict(os.environ, MODEL_ID="test"):
            trace = loan.LoanTrace("test", True)
            text = loan.comment({"name": "private", "trend": []}, trace)
        node = trace.roots[0]
        self.assertEqual(json.loads(client.invoke_model.call_args.kwargs["body"])["inferenceConfig"]["maxTokens"], 1024)
        self.assertIn("messages", node["inputs"])
        self.assertEqual(node["outputs"]["content"][0]["text"], text)
        self.assertEqual(node["attributes"]["mlflow.chat.tokenUsage"]["total_tokens"], 33)
        self.assertEqual(node["attributes"]["aws.request.id"], "aws-id")
        self.assertEqual(text, "確認事項")
        self.assertNotIn(b"private", client.invoke_model.call_args.kwargs["body"])


class LoanHTTP(unittest.IsolatedAsyncioTestCase):
    async def test_analysis_error(self):
        # A2Aの送受信を同一プロセス内で検証し、外部接続は行わない。
        client = Mock()
        app = loan.specialist("risk", True)
        http = loan.httpx.AsyncClient(transport=loan.httpx.ASGITransport(app=app))
        with patch.object(loan.httpx, "AsyncClient", return_value=http), patch.object(
                loan, "gateway", return_value=client), patch.dict(os.environ, MODEL_ID="test"), patch.object(
                loan, "call", side_effect=[{"debt_jpy": 180000000}, {"years": company("C001")["years"]}]):
            client.invoke_model.return_value = {"ResponseMetadata": {"RequestId": "aws-test"},
                "body": io.BytesIO(b'{"stopReason":"max_tokens","usage":{"outputTokens":1024}}')}
            trace = loan.LoanTrace(str(loan.uuid.uuid4()), True)
            with self.assertRaisesRegex(RuntimeError, "A2A risk.*出力トークン上限.*1024 / 1024.*max_tokens.*aws-test"):
                await loan.delegate("risk", trace, customer_id="C001", amount_jpy=30000000)
            client.invoke_model.assert_called_once()

    async def test_scenarios(self):
        with patch.dict(os.environ, AGENT_EXPERIMENT_ID=""):
            async with AsyncExitStack() as stack:
                await loan.start(stack, Mock(llm=False))
                trace = loan.LoanTrace(str(loan.uuid.uuid4()), True)
                for customer, grade, score, rules in [
                    ("C001","C",50,[3,4,5]), ("C002","A",100,[4]),
                    ("C003","B",65,[4]), ("C004","D",5,[3,4,5])]:
                    r = await loan.consult(customer, 30000000, trace)
                    self.assertEqual((r["grade"],r["score"]), (grade,score))
                    self.assertEqual([a["article"] for a in r["articles"]], rules)
                    if customer == "C001":
                        self.assertEqual(r["forecast_jpy"], 36000000)
                        self.assertEqual(r["metrics"]["追加後償還年数"], 10.5)
                with patch.dict(loan.ENDPOINTS, policy="http://127.0.0.1:1/"):
                    hold = await loan.consult("C005", 30000000, trace)
                    self.assertIn("hold",hold)
                    self.assertFalse({"grade","score","articles"} & hold.keys())
                    with self.assertRaisesRegex(RuntimeError, "A2A policy"):
                        await loan.consult("C001", 30000000, trace)
                with self.assertRaisesRegex(RuntimeError, "MCP customer"):
                    await loan.consult("C999", 30000000, trace)

    async def test_single_trace(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "MLFLOW_ALLOW_FILE_STORE": "true", "MLFLOW_ENABLE_TELEMETRY": "false",
            "MLFLOW_DISABLE_AGENT_HINT": "1", "AGENT_EXPERIMENT_ID": ""}):
            import mlflow
            old_uri = mlflow.get_tracking_uri()
            try:
                mlflow.set_tracking_uri(Path(tmp).as_uri())
                exp = mlflow.set_experiment("loan-local")
                args = Mock(external=False, customers=["C001","C005"], amount=30000000,
                            llm=False, details=True)
                with patch.object(loan, "AgentTrace", return_value=Mock(sdk=mlflow)):
                    await loan.main(args)
                traces = mlflow.search_traces(locations=[exp.experiment_id], return_type="list")
                self.assertEqual(len(traces), 2)
                full, hold = sorted(traces, key=lambda t: -len(t.data.spans))
                self.assertEqual(len(full.data.spans), 21)
                self.assertNotIn("policy.lookup", [s.name for s in hold.data.spans])
                for t in traces:
                    spans = t.data.spans
                    nodes = {s.span_id: s for s in spans}
                    self.assertEqual([s.name for s in spans if not s.parent_id], ["融資相談支援"])
                    for s in spans:
                        self.assertIsNotNone(s.inputs, s.name)
                        self.assertIsNotNone(s.outputs, s.name)
                        self.assertEqual(s.attributes["app.request_id"], t.info.trace_metadata["mlflow.trace.session"])
                        if s.parent_id:
                            parent = nodes[s.parent_id]
                            self.assertTrue(parent.start_time_ns <= s.start_time_ns <= s.end_time_ns <= parent.end_time_ns)
                        if s.name in loan.NAMES.values():
                            self.assertEqual(nodes[s.parent_id].name, "A2A → " + s.name)
                self.assertIn("C001", full.info.request_preview)
                self.assertIn("サンプル商事", full.info.response_preview)
            finally:
                mlflow.set_tracking_uri(old_uri)
