"""実際のApps認証の内側をASGIで模擬する。"""
import asyncio
import os
import unittest
import uuid
from unittest.mock import patch

import httpx
from a2a.types import AgentCard, SendMessageSuccessResponse
from deploy.dbx_probe import app

URL = "https://demo.gateway.bedrock-agentcore.ap-northeast-1.amazonaws.com/advisor/api/a2a"
TENANT = "11111111-1111-4111-8111-111111111111"
AUD = "22222222-2222-4222-8222-222222222222"
ENV = dict(ADVISOR_AUD=AUD, A2A_GATEWAY_ID="demo", MLFLOW_EXPERIMENT_ID="",
           ENTRA_ISSUER=f"https://login.microsoftonline.com/{TENANT}/v2.0")
CARD = "/api/.well-known/agent-card.json"


class AdvisorTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rid = str(uuid.uuid4())
        self.data = dict(customer_id="C001", amount_jpy=30000000, question="  融資条件  ", request_id=self.rid)
        self.message = dict(kind="message", messageId="incoming", contextId="context", role="user",
                            parts=[dict(kind="data", data=self.data)])
        self.body = dict(jsonrpc="2.0", id=17, method="message/send", params=dict(message=self.message))
        with patch.dict(os.environ, ENV, clear=True), patch.object(app, "advise") as self.work:
            server = app.create_app()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url="https://wrong.example")
        self.addAsyncCleanup(self.client.aclose)

    async def rpc(self):
        task = asyncio.create_task(self.client.post("/api/a2a", json=self.body))
        for _ in range(250):
            if task.done():
                return task.result().json()
            await asyncio.sleep(0.02)
        task.cancel()
        self.fail("A2A response timed out")

    async def test_card(self):
        card = AgentCard.model_validate((await self.client.get(CARD)).json())
        self.assertEqual((card.url, card.protocol_version, card.skills[0].id), (URL, "0.3.0", "loan_advice"))
        scope = f"api://{AUD}/.default"
        self.assertEqual(card.security, [{"entra": [scope]}])
        self.assertEqual(list(card.security_schemes), ["entra"])
        scheme = card.security_schemes["entra"].root
        self.assertEqual(scheme.type, "oauth2")
        flow = scheme.flows.client_credentials
        self.assertEqual(flow.token_url, f"https://login.microsoftonline.com/{TENANT}/oauth2/v2.0/token")
        self.assertEqual(list(flow.scopes), [scope])
        self.assertIn("LoanAdvisor.Invoke", flow.scopes[scope])
        for forbidden in ("databricks", "wrong.example", "client_secret", "access_token"):
            self.assertNotIn(forbidden, card.model_dump_json().lower())
        self.work.assert_not_called()

    async def test_invalid_public_config(self):
        for key, value in (("ADVISOR_PUBLIC_URL", "https://demo.aws.databricksapps.com/api/a2a"),
                           ("ADVISOR_AUD", "not-a-guid"), ("A2A_GATEWAY_ID", "demo.evil/path"),
                           ("A2A_GATEWAY_ID", ""), ("ENTRA_ISSUER", ""),
                           ("ENTRA_ISSUER", ENV["ENTRA_ISSUER"] + "?redirect=evil")):
            with self.subTest(key=key, value=value), patch.dict(os.environ, {**ENV, key: value}, clear=True):
                with self.assertRaisesRegex(ValueError, key):
                    app.create_app()

    async def test_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.create_app()), base_url="https://demo.example") as c:
                self.assertEqual((await c.get(CARD)).status_code, 404)
                self.assertEqual((await c.post("/api/a2a")).status_code, 404)
                self.assertEqual((await c.get("/")).status_code, 200)

    async def test_complete(self):
        self.work.return_value = dict(ok=True, stage="complete", result=dict(terms="C2", score=50,
            sources=["s3://private"], internal="private"))
        reply = SendMessageSuccessResponse.model_validate(await self.rpc())
        self.work.assert_called_once_with(30000000, "融資条件", "C001", request_id=self.rid)
        self.assertEqual((reply.id, reply.result.role, reply.result.context_id), (17, "agent", "context"))
        self.assertNotEqual(reply.result.message_id, "incoming")
        self.assertEqual(reply.result.parts[0].root.data, dict(request_id=self.rid, customer_id="C001",
            amount_jpy=30000000, result=dict(terms="C2", score=50)))

    async def test_hold(self):
        self.data["customer_id"] = "C005"
        self.work.return_value = dict(ok=True, result=dict(hold="決算不足"))
        self.assertEqual((await self.rpc())["result"]["parts"][0]["data"]["result"], {"hold": "決算不足"})

    async def test_bad_inputs(self):
        for key, bad in (("customer_id", "C999"), ("amount_jpy", True), ("amount_jpy", 0),
                         ("question", " "), ("question", "あ"*1001), ("request_id", "bad")):
            with patch.dict(self.data, {key: bad}):
                self.assertEqual((await self.rpc())["error"]["code"], -32602)
        for key in list(self.data):
            with patch.dict(self.data):
                del self.data[key]
                self.assertEqual((await self.rpc())["error"]["code"], -32602)
        for bad in (dict(role="agent"),dict(parts=[]),dict(parts=self.message["parts"]*2),
                    dict(parts=[dict(kind="text", text="test")])):
            with patch.dict(self.message, bad):
                self.assertEqual((await self.rpc())["error"]["code"], -32602)
        self.work.assert_not_called()

    async def test_protocol(self):
        for key,value,code in [("method","message/stream",-32601),("jsonrpc","1.0",-32600),("id",True,-32600)]:
            with patch.dict(self.body, {key:value}):
                self.assertEqual((await self.rpc())["error"]["code"], code)
        r = await self.client.post("/api/a2a", content="{", headers={"content-type":"application/json"})
        self.assertEqual(r.json()["error"]["code"], -32700)
        self.work.assert_not_called()

    async def test_failure(self):
        for report in (dict(ok=False, error_type="private"),dict(ok=True,result=dict(answer="s3://private"))):
            self.work.return_value = report
            reply = await self.rpc()
            self.assertEqual(reply["error"]["code"], -32603)
            self.assertNotIn("private", str(reply))
