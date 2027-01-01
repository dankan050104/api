import base64
import os
import unittest
from unittest.mock import patch
import asyncio, json
from deploy.dbx_probe import app


class ProbeTest(unittest.TestCase):
    def setUp(self):
        def start(p):
            self.addCleanup(p.stop)
            return p.start()
        self.enter = start
        self.enter(patch.dict(os.environ, MLFLOW_EXPERIMENT_ID=""))
        self.enter(patch.dict(os.environ, DATABRICKS_CLIENT_ID="app", EXPECTED_SP="app",
                              UC_CREDENTIAL="example", EXPECTED_ROLE="arn:aws:iam::123:role/demo"))
        self.generate = self.enter(patch.object(app, "WorkspaceClient")).return_value.credentials.generate_temporary_service_credential
        self.session = self.enter(patch.object(app.boto3, "Session"))
        self.sts = self.session.return_value.client
        os.environ.update(WORKLOAD_NAME="dbx", OAUTH_PROVIDER="provider", ENTRA_CLIENT="client",
                          ENTRA_ISSUER="issuer", REGISTRY_AUD="registry", RUNTIME_AUD="runtime", MCP_AUD="mcp", INFERENCE_AUD="inference",
                          MCP_GATEWAY_ID="mcp", A2A_GATEWAY_ID="a2a", INFERENCE_GATEWAY_ID="llm", MODEL_ID="nova")
        self.identity = self.sts.return_value
        self.identity.get_workload_access_token.return_value = {"workloadAccessToken": "wat"}
        self.identity.get_resource_oauth2_token.side_effect = [
            self.token("registry", "Registry.Discover.Agent"), self.token("runtime", "RiskAgent.Invoke"),
            self.token("mcp", "MCP.Invoke"), self.token("inference", "Gateway.Invoke")]
        self.generate.return_value.expiration_time = 2000
        self.enter(patch.object(app, "time", return_value=1))
        self.sts.return_value.get_caller_identity.return_value = {"Arn": "arn:aws:sts::123:assumed-role/demo/session"}

    def token(self, aud, role):
        data = dict(iss="issuer", azp="client", aud=aud, roles=[role], ver="2.0", nbf=0, exp=2)
        return {"accessToken": "x." + base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=") + ".y"}

    def test_wrong_audience(self):
        self.identity.get_resource_oauth2_token.side_effect = [self.token("runtime", "Registry.Discover.Agent")]
        self.assertEqual(app.probe({})["stage"], "registry_claims")

    def test_wrong_role_claim(self):
        self.identity.get_resource_oauth2_token.side_effect = [
            self.token("registry", "Registry.Discover.Agent"), self.token("runtime", "Gateway.Invoke")]
        self.assertEqual(app.probe({})["stage"], "runtime_claims")

    def test_aws_denied(self):
        self.identity.get_workload_access_token.side_effect = app.ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "private"}}, "GetWorkloadAccessToken")
        report = app.probe({})
        self.assertEqual(report["aws_error"], "AccessDeniedException")
        self.assertNotIn("private", str(report))
        self.identity.get_resource_oauth2_token.assert_not_called()

    def test_credentials(self):
        self.assertTrue(app.probe({})["ok"])
        self.identity.get_workload_access_token.assert_called_once_with(workloadName="dbx")
        self.assertEqual([c.kwargs for c in self.identity.get_resource_oauth2_token.call_args_list],
                         [dict(workloadIdentityToken="wat", oauth2Flow="M2M", resourceCredentialProviderName="provider",
                               scopes=[f"api://{aud}/.default"]) for aud in ("registry", "runtime", "mcp", "inference")])
        self.generate.assert_called_once_with(credential_name="example")
        self.sts.return_value.get_caller_identity.assert_called_once_with()
        self.assertEqual(self.session.call_args.kwargs["aws_session_token"], self.generate.return_value.aws_temp_credentials.session_token)

    def test_wrong_role(self):
        self.sts.return_value.get_caller_identity.return_value["Arn"] = "arn:aws:sts::123:assumed-role/demo2/session"
        self.assertEqual(app.probe({})["stage"], "role_match")

    def test_reject(self):
        self.generate.return_value.expiration_time = 1000
        self.assertFalse(app.probe({})["ok"])
        self.generate.return_value.expiration_time = 2000
        self.generate.return_value.aws_temp_credentials.session_token = None
        self.assertFalse(app.probe({})["ok"])
        self.generate.side_effect = RuntimeError("private")
        self.assertNotIn("private", str(app.probe({})))
        self.sts.assert_not_called()
        os.environ["DATABRICKS_CLIENT_ID"] = "wrong"
        self.assertEqual(app.probe({})["stage"], "app_identity")

    def test_home_and_bad_amount(self):
        async def check():
            transport = app.httpx.ASGITransport(app=app.create_app())
            async with app.httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                self.assertIn("サンプル商事", (await c.get("/")).text)
                for cid in ("C006", None, [], "C001 "):
                    res = await c.post("/analyze", json={"amount_jpy": 1, "customer_id": cid})
                    self.assertEqual(res.status_code, 400)
                for amount in (0, -1, True, 1.1, "1", None):
                    self.assertEqual((await c.post("/analyze", json={"amount_jpy": amount})).status_code, 400)
                self.assertEqual((await c.get("/analyze")).status_code, 405)
        asyncio.run(check())
        self.generate.assert_not_called()

    def simulate(self, fault="", customer="C001", request_id=None):
        os.environ.update(REGISTRY_ID="demo", RISK_NAME="risk")
        url = "https://bedrock-agentcore.ap-northeast-1.amazonaws.com/runtimes/arn%3Aaws%3Abedrock-agentcore%3Aap-northeast-1%3A123%3Aruntime%2Frisk-abc/invocations/"
        card = url + ".well-known/agent-card.json"
        self.calls = []
        def handle(request):
            self.calls.append(request)
            if len(self.calls) == 1:
                r = {"registryArn": "arn:aws:agent-registry:ap-northeast-1:123:registry/demo",
                     "status": "APPROVED", "name": "aws-autodetected-123-ap-northeast-1-risk-abc",
                     "recordType": "AGENT", "recordId": "123",
                     "descriptors": {"a2aAgentCard": {"source": {"fromUrl": {
                         "url": "https://wrong.example" if fault == "url" else card}}}}}
                records = {"empty": [], "multiple": [r, r]}.get(fault, [r])
                return app.httpx.Response(200, json={"registryRecords": records})
            if len(self.calls) == 2:
                return app.httpx.Response(200, json={"url": url.rstrip("/") if fault == "direct" else app.gateway("A2A") + "/risk/invocations", "protocolVersion": "0.3.0",
                    "skills": [] if fault == "skill" else [{"id": "risk"}]})
            payload = json.loads(request.content)
            if len(self.calls) == 3:
                r = {"registryArn": "arn:aws:agent-registry:ap-northeast-1:123:registry/demo",
                     "status": "APPROVED", "name": "aws-autodetected-123-ap-northeast-1-mcp",
                     "recordType": "GATEWAY", "descriptors": {"mcpServer": {"data": json.dumps({
                         "remotes": [{"url": "bad" if fault == "mcp" else app.gateway("MCP") + "/mcp"}]})}}}
                return app.httpx.Response(200, json={"registryRecords": [r]})
            if request.url.path == "/mcp":
                method = payload["method"]
                if method == "notifications/initialized":
                    return app.httpx.Response(202)
                if method == "initialize":
                    result = {"protocolVersion": "2025-03-26"}
                elif not payload["params"]:
                    result = {"tools": [{"name": "credit___get_credit_information"}], "nextCursor": "2"}
                else:
                    from pathlib import Path
                    tool = json.loads((Path(__file__).resolve().parents[1]/"deploy/policy_mcp/tools.json").read_text())[0]
                    tool["name"] = app.POLICY
                    result = {"tools": [tool]}
                return app.httpx.Response(200, headers={"Mcp-Session-Id": "sid"},
                    json={"jsonrpc": "2.0", "id": payload["id"], "result": result})
            rid = payload["id"]
            data = {"request_id": "wrong" if fault == "id" else rid, "grade": "C", "score": 50,
                    "comment": "分析", "trend": [{"年度": 2025}]}
            return app.httpx.Response(200, json={"jsonrpc": "2.0", "id": rid,
                "result": {"parts": [{"kind": "data", "data": data}]}})
        client = app.httpx.Client(transport=app.httpx.MockTransport(handle))
        import io
        def invoke(**kwargs):
            payload = json.loads(kwargs["body"])
            self.model_inputs.append(payload)
            first = len(payload["messages"]) == 1
            msg = use("1") if first else final("risk")
            reply = {"stopReason": "tool_use" if first else "end_turn", "output": {"message": msg}}
            return {"body": io.BytesIO(json.dumps(reply).encode())}
        self.model_inputs = []
        with patch.object(app.httpx, "Client", return_value=client), patch.object(app, "inference_client") as sdk:
            sdk.return_value.invoke_model.side_effect = invoke
            return app.advise(30000000, customer_id=customer, request_id=request_id)

    def test_forward_request_id(self):
        rid = "aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa"
        report = self.simulate(request_id=rid)
        self.assertEqual(report["business_id"], rid)
        self.assertEqual(json.loads(self.calls[-1].content)["params"]["message"]["parts"][0]["data"]["request_id"], rid)

    def test_customer_switch(self):
        self.assertTrue(self.simulate(customer="C005")["ok"])
        self.assertEqual(json.loads(self.calls[-1].content)["params"]["message"]["parts"][0]["data"]["customer_id"], "C005")
        self.assertIn("サンプルテクノロジー", str(self.model_inputs))
        self.assertNotIn("サンプル商事", str(self.model_inputs))

    def test_analysis(self):
        report = self.simulate()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["result"]["score"], 50)
        search, card, _, init, notify, page1, page2, rpc = self.calls
        self.assertEqual(str(rpc.url), app.gateway("A2A") + "/risk/invocations")
        self.assertEqual(page2.headers["mcp-session-id"], "sid")
        self.assertNotIn("credit___", str(self.model_inputs))
        self.assertEqual(len({req.headers["authorization"] for req in [search, card, init]}), 3)
        self.assertNotEqual(search.headers["authorization"], card.headers["authorization"])
        self.assertEqual(card.headers["authorization"], rpc.headers["authorization"])
        self.assertNotIn(card.headers["authorization"][7:], str(report))
        self.assertEqual(json.loads(rpc.content)["params"]["message"]["parts"][0]["data"],
                         dict(customer_id="C001", amount_jpy=30000000, request_id=report["business_id"]))

    def test_untrusted_card(self):
        self.assertFalse(self.simulate("url")["ok"])
        self.assertEqual(len(self.calls), 1)

    def test_no_match(self):
        self.assertFalse(self.simulate("empty")["ok"])
        self.assertEqual(len(self.calls), 1)

    def test_ambiguous(self):
        self.assertFalse(self.simulate("multiple")["ok"])
        self.assertEqual(len(self.calls), 1)

    def test_missing_skill(self):
        self.assertFalse(self.simulate("skill")["ok"])
        self.assertEqual(len(self.calls), 2)

    def test_mismatched_id(self):
        self.assertFalse(self.simulate("id")["ok"])

    def test_direct_runtime_rejected(self):
        self.assertFalse(self.simulate("direct")["ok"])
        self.assertEqual(len(self.calls), 2)

    def test_wrong_mcp_endpoint(self):
        self.assertFalse(self.simulate("mcp")["ok"])
        self.assertEqual(len(self.calls), 3)


def use(uid, name="risk", **args):
    return {"role": "assistant", "content": [{"toolUse": {"toolUseId": uid, "name": name, "input": args}}]}


def final(mode):
    return {"role": "assistant", "content": [{"text": json.dumps({"mode": mode, "answer": "説明"})}]}


class DynamicTest(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from unittest.mock import Mock
        text = (Path(__file__).resolve().parents[1]/"deploy/loan_policy/corporate_lending.md").read_text()
        self.doc = dict(policy_id="001", version=1, source="s3://test/current/main.md", text=text)
        self.search = Mock(return_value=[self.doc])
        self.risk = Mock(return_value=dict(grade="C", registered_grade={"grade": "A"}, ratio=[21, 2]))
        self.report = {}
        self.policy = use("p", app.POLICY, topic=app.TOPICS[0])

    def run_flow(self, *steps, amount=30000000):
        items = iter(steps)
        def ask(messages, final=False):
            self.is_final = final
            self.messages = messages
            return next(items)
        return app.consult(amount, "相談", ask, self.risk, self.search, self.report)

    def test_isolated_graphs(self):
        for cid in ("C001", "C005"):
            steps = iter([use("same-id"), final("risk")])
            def ask(messages):
                prompt = json.loads(messages[0]["content"][0]["text"])
                self.assertEqual(prompt["顧客"], app.CUSTOMERS[cid])
                return next(steps)
            result = app.consult(1, "相談", ask, self.risk, self.search, self.report, cid)
            self.assertIn("answer", result)
            self.assertEqual(self.report["rounds"], 2)
        self.assertEqual(self.risk.call_count, 2)

    def test_policy_only(self):
        self.assertIn("sources", self.run_flow(self.policy, final("policy")))
        self.risk.assert_not_called()

    def test_reverse_order_and_duplicates(self):
        result = self.run_flow(self.policy, use("r"), use("r2"),
                               use("p2", app.POLICY, topic=app.TOPICS[0]), final("terms"))
        self.risk.assert_called_once()
        self.search.assert_called_once()
        self.assertEqual(json.dumps(self.messages).count('"registered_grade"'), 1)
        self.assertEqual(json.dumps(self.messages).count('"policy_id"'), 1)
        for expected in ["C2", "3.20%", "本部融資委員会", "返済計画書"]:
            self.assertIn(expected, result["terms"])

    def test_other_amount(self):
        for amount, row in [(20000000, "C1"), (20000001, "C2"), (30000001, "C3")]:
            result = self.run_flow(use("r"), self.policy, final("terms"), amount=amount)
            self.assertIn(row, result["terms"])
        self.assertEqual(self.risk.call_count, 3)

    def test_no_evidence(self):
        self.assertIn("hold", self.run_flow(use("r"), final("terms")))
        self.search.return_value = []
        self.assertIn("hold", self.run_flow(self.policy, final("policy")))

    def test_forbidden(self):
        for msg in [use("a", "credit___get_credit_information"), use("b", customer_id="C002"),
                    use("c", app.POLICY, topic="個別顧客情報")]:
            with self.assertRaises(ValueError):
                self.run_flow(msg)
        self.risk.assert_not_called()
        self.search.assert_not_called()

    def four_calls(self):
        return [use("r"), self.policy, use("d", app.POLICY, topic="決裁権限"),
                use("c", app.POLICY, topic="担保")]

    def test_malformed_final_body(self):
        from unittest.mock import Mock, patch
        client = Mock()
        client.invoke_model.return_value = {"body": Mock()}
        client.invoke_model.return_value["body"].read.return_value = b"invalid-json"
        with patch.dict("os.environ", MODEL_ID="mock"):
            self.assertIsNone(app.infer(client, [], None))
        client.invoke_model.assert_called_once()

    def test_limit_terms(self):
        result = self.run_flow(*self.four_calls(), final("terms"))
        self.assertTrue(self.is_final)
        self.assertEqual(self.report["rounds"], 5)
        self.assertEqual(self.report["calls"], ["risk", app.TOPICS[0], "決裁権限", "担保"])
        self.assertEqual(result["answer"], "説明")
        self.assertNotIn("hold", result)
        for value in ("C2", "3.20%", "本部融資委員会", "返済計画書"):
            self.assertIn(value, result["terms"])
        self.assertEqual(len(self.messages), 1)
        data = json.loads(self.messages[0]["content"][0]["text"])
        self.assertEqual(data["相談内容"]["希望額円"], 30000000)
        self.assertEqual(data["信用分析"]["grade"], "C")
        self.assertEqual(data["取得済み規程"], [self.doc])

    def test_partial_answer(self):
        self.search.return_value = []
        result = self.run_flow(*self.four_calls(), final("terms"))
        self.assertIn("hold", result)
        self.assertNotIn("terms", result)
        self.assertEqual(result["answer"], "説明")
        self.assertEqual(result["sources"], [])

    def test_child_hold(self):
        self.risk.return_value = {"hold": "財務実績が3期未満です"}
        result = self.run_flow(*self.four_calls(), final("hold"))
        self.assertEqual(result["hold"], "財務実績が3期未満です")
        self.assertEqual(result["answer"], "説明")
        self.assertNotIn("terms", result)

    def test_invalid_final(self):
        for reply in (use("extra"), None, {"role": "assistant", "content": [{"text": "bad"}]}):
            with self.subTest(reply=reply):
                result = self.run_flow(*self.four_calls(), reply)
                self.assertIn("hold", result)
                self.assertEqual(self.report["rounds"], 5)
                self.assertEqual(len(self.report["calls"]), 4)

    def test_batch_reuse_at_limit(self):
        batch = self.four_calls() + [use("repeat"), use("extra", app.POLICY, topic="資金使途")]
        msg = {"role": "assistant", "content": [m["content"][0] for m in batch]}
        self.assertIn("terms", self.run_flow(msg, final("terms")))
        self.risk.assert_called_once()
        self.assertEqual(self.search.call_count, 3)
        self.assertEqual(self.report["rounds"], 2)
        self.assertEqual(json.loads(self.messages[0]["content"][0]["text"])["未実行"], ["資金使途"])

    def test_limit_forbidden(self):
        batch = self.four_calls() + [use("extra", "credit___get_credit_information")]
        with self.assertRaises(ValueError):
            self.run_flow({"role": "assistant", "content": [m["content"][0] for m in batch]})

    def test_upper_bounds(self):
        batch = {"role": "assistant", "content": [use(str(i), app.POLICY, topic=t)["content"][0]
                                                   for i, t in enumerate(app.TOPICS)]}
        self.assertIn("answer", self.run_flow(batch, final("policy")))
        self.assertTrue(self.is_final)
        payload = json.loads(self.messages[0]["content"][0]["text"])
        self.assertEqual(payload["未実行"], [app.TOPICS[4]])
        self.assertEqual(len(payload["取得済み規程"]), 1)
        self.assertEqual(self.search.call_count, 4)
        self.assertIn("hold", self.run_flow(*(use(str(i)) for i in range(5))))
        self.risk.assert_called_once()
        self.assertEqual(self.report["rounds"], 5)

    def test_timeout_not_retried(self):
        self.risk.side_effect = app.httpx.ReadTimeout("timeout")
        with self.assertRaises(app.httpx.ReadTimeout):
            self.run_flow(use("a"), use("b"))
        self.risk.assert_called_once()

    def test_policy_arguments(self):
        def handle(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["method"], "tools/call")
            self.assertEqual(payload["params"], {"name": "policy___search_loan_policy",
                "arguments": {"product": "法人追加融資", "as_of": "2026-12-31", "topic": app.TOPICS[1]}})
            return app.httpx.Response(200, json={"jsonrpc": "2.0", "id": payload["id"],
                "result": {"content": [{"type": "text", "text": json.dumps({"results": [self.doc]})}]}})
        with app.httpx.Client(transport=app.httpx.MockTransport(handle)) as client:
            policy = app.Policy(client, "https://test/mcp", "test")
            policy.day = "2026-12-31"
            self.assertEqual(policy.search(app.TOPICS[1]), [self.doc])

    def test_same_document_across_topics(self):
        self.run_flow(self.policy, use("b", app.POLICY, topic=app.TOPICS[1]), final("policy"))
        self.assertEqual(self.search.call_count, 2)
        self.assertEqual(json.dumps(self.messages).count('"policy_id"'), 1)

    def test_exact_ratio_and_missing_grade(self):
        self.risk.return_value["ratio"] = [10, 1]
        result = self.run_flow(use("r"), self.policy, final("terms"))
        self.assertNotIn("返済計画書", result["terms"])
        self.risk.return_value.pop("grade")
        self.assertIn("hold", self.run_flow(use("r"), self.policy, final("terms")))
