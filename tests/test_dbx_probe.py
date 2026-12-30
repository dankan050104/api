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
        self.enter(patch.dict(os.environ, DATABRICKS_CLIENT_ID="app", EXPECTED_SP="app",
                              UC_CREDENTIAL="example", EXPECTED_ROLE="arn:aws:iam::123:role/demo"))
        self.generate = self.enter(patch.object(app, "WorkspaceClient")).return_value.credentials.generate_temporary_service_credential
        self.session = self.enter(patch.object(app.boto3, "Session"))
        self.sts = self.session.return_value.client
        os.environ.update(WORKLOAD_NAME="dbx", OAUTH_PROVIDER="provider", ENTRA_CLIENT="client",
                          ENTRA_ISSUER="issuer", REGISTRY_AUD="registry", RUNTIME_AUD="runtime")
        self.identity = self.sts.return_value
        self.identity.get_workload_access_token.return_value = {"workloadAccessToken": "wat"}
        self.identity.get_resource_oauth2_token.side_effect = [
            self.token("registry", "Registry.Discover.Agent"), self.token("runtime", "RiskAgent.Invoke")]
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
                               scopes=[f"api://{aud}/.default"]) for aud in ("registry", "runtime")])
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
                for amount in (0, -1, True, 1.1, "1", None):
                    self.assertEqual((await c.post("/analyze", json={"amount_jpy": amount})).status_code, 400)
                self.assertEqual((await c.get("/analyze")).status_code, 405)
        asyncio.run(check())
        self.generate.assert_not_called()

    def simulate(self, fault=""):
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
                return app.httpx.Response(200, json={"url": url.rstrip("/"), "protocolVersion": "0.3.0",
                    "skills": [] if fault == "skill" else [{"id": "risk"}]})
            rid = json.loads(request.content)["id"]
            data = {"request_id": "wrong" if fault == "id" else rid, "grade": "C", "score": 50,
                    "comment": "分析", "trend": [{"年度": 2025}]}
            return app.httpx.Response(200, json={"jsonrpc": "2.0", "id": rid,
                "result": {"parts": [{"kind": "data", "data": data}]}})
        client = app.httpx.Client(transport=app.httpx.MockTransport(handle))
        with patch.object(app.httpx, "Client", return_value=client):
            return app.advise(30000000)

    def test_analysis(self):
        report = self.simulate()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["result"]["score"], 50)
        search, card, rpc = self.calls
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
