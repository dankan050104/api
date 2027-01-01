import asyncio
import json
import os
import unittest
import uuid
from unittest.mock import patch

import httpx
from a2a.types import AgentCard
from botocore.exceptions import ClientError
from risk_runtime import agent_card_url, create_app


# サンプル商事の直近3期。登録格付だけ意図的にBに変え、試算Cと区別する。
KEYS = "year sales operating_profit assets equity current_assets current_liabilities debt receivables operating_cf"
YEARS = [dict(zip(KEYS.split(), row)) for row in [
    (2023, 400, 32, 300, 105, 150, 100, 100, 50, 30),
    (2024, 450, 30, 340, 108, 170, 120, 130, 75, 25),
    (2025, 504, 25, 400, 112, 200, 160, 180, 120, 20)]]
MCP = {"MCP_GATEWAY_ID":"credit-gw", "MCP_SCOPE":"credit-scope"}


def gateway(url, *, headers, json):
    from json import dumps
    req = httpx.Request("POST", url)
    if json["method"] == "notifications/initialized":
        return httpx.Response(202, request=req)
    if json["method"] == "initialize":
        result = {"protocolVersion":"2025-03-26"}
    else:
        cid = json["params"]["arguments"]["customer_id"]
        record = dict(customer_id=cid, years=YEARS, debt_jpy=180000000,
                      grade_history=[dict(year=2025, grade="B", reason="mock-private")])
        if cid == "C005":
            record.update(years=YEARS[-1:], grade_history=[])
        if cid == "C999":
            record = {"error":{"code":"NOT_FOUND"}}
        if cid == "C003":
            record["customer_id"] = "C001"
        result = {"content":[{"type":"text","text":dumps(record)}]}
    return httpx.Response(200, request=req, headers={"Mcp-Session-Id":"session"},
                          json={"jsonrpc":"2.0","id":json["id"],"result":result})


class RiskTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, **MCP,
            ENTRA_ISSUER="https://login.microsoftonline.com/11111111-1111-1111-1111-111111111111/v2.0",
            RISK_AUD="22222222-2222-2222-2222-222222222222"))
        self.mcp = self.enterContext(patch("risk_runtime.httpx.Client")).return_value.__enter__.return_value.post
        self.mcp.side_effect = gateway

    async def test_card_url(self):
        public = "https://test-gw.gateway.bedrock-agentcore.ap-northeast-1.amazonaws.com/risk/invocations"
        scope = "api://22222222-2222-2222-2222-222222222222/.default"
        for value in (public, public + "/"):
            with self.subTest(value=value), patch.dict(os.environ, PUBLIC_AGENT_URL=value):
                transport = httpx.ASGITransport(app=create_app(agent_card_url()))
                async with httpx.AsyncClient(transport=transport, base_url="https://example.org") as client:
                    response = await client.get("/.well-known/agent-card.json")
                self.assertEqual(response.status_code, 200)
                AgentCard.model_validate_json(response.content)
                card = response.json()
                self.assertEqual(card["url"], public)
                self.assertEqual(card["version"], "2.0.0")
                self.assertEqual(card["protocolVersion"], "0.3.0")
                self.assertEqual(card["preferredTransport"], "JSONRPC")
                self.assertEqual(card["skills"][0]["id"], "risk")
                self.assertEqual(card["security"], [{"entra": [scope]}])
                flow = card["securitySchemes"]["entra"]["flows"]["clientCredentials"]
                self.assertEqual(flow["tokenUrl"], "https://login.microsoftonline.com/"
                                 "11111111-1111-1111-1111-111111111111/oauth2/v2.0/token")
                self.assertEqual(list(flow["scopes"]), [scope])
                self.assertIn("RiskAgent.Invoke", flow["scopes"][scope])
                self.assertNotIn("AgentCard.Read", response.text)
                self.mcp.assert_not_called()

    def test_invalid_card_auth(self):
        for key, invalid in (("RISK_AUD", "not-guid"), ("ENTRA_ISSUER", os.environ["ENTRA_ISSUER"] + "/extra")):
            for value in (None, invalid):
                with self.subTest(key=key, value=value), patch.dict(os.environ):
                    os.environ.pop(key)
                    if value:
                        os.environ[key] = value
                    with self.assertRaisesRegex(ValueError, key):
                        create_app("https://example.org/")

    def test_invalid_card_url(self):
        public = "https://test-gw.gateway.bedrock-agentcore.ap-northeast-1.amazonaws.com/risk/invocations"
        with patch.dict(os.environ, AGENTCORE_RUNTIME_URL="https://example.org/direct"):
            os.environ.pop("PUBLIC_AGENT_URL", None)
            with self.assertRaisesRegex(ValueError, "PUBLIC_AGENT_URL"):
                agent_card_url()
        for value in ["", public.replace("https:", "http:"), public + "?key=x", " ",
                      public.replace("/risk/", "/other/"), public.replace(".com/", ".com.example.org/")]:
            with self.subTest(value=value), patch.dict(os.environ, PUBLIC_AGENT_URL=value):
                with self.assertRaisesRegex(ValueError, "PUBLIC_AGENT_URL"):
                    agent_card_url()

    async def test_rpc(self):
        url = "https://example.org/"
        transport = httpx.ASGITransport(app=create_app(url))
        config = dict(AWS_REGION="ap-northeast-1",
                      OAUTH_PROVIDER="test-provider", GATEWAY_SCOPE="api://test/.default",
                      GATEWAY_ID="test-gw", MODEL_ID="test-model")
        with patch.dict(os.environ, config), patch("risk_runtime.boto3.client") as aws, patch("risk_runtime.httpx.post") as post:
            identity = aws.return_value
            oauth = identity.get_resource_oauth2_token
            oauth.side_effect = lambda **kw: {"accessToken":"mock-" + kw["scopes"][0]}
            reply = {"output":{"message":{"content":[{"text":"回収条件を確認"}]}}, "stopReason":"end_turn"}
            post.return_value = httpx.Response(200, request=httpx.Request("POST",url), json=reply)
            async with httpx.AsyncClient(transport=transport, base_url=url,
                                         headers={"Authorization":"Bearer mock-inbound"}) as client:
                self.assertEqual((await client.get("/ping")).status_code, 200)
                card = (await client.get("/.well-known/agent-card.json")).json()
                self.assertEqual(card["skills"][0]["id"], "risk")
                self.assertEqual(card["securitySchemes"]["entra"]["type"], "oauth2")
                async def send(customer="C001", amount=30000000, headers=None):
                    rid = str(uuid.uuid4())
                    data = dict(customer_id=customer, amount_jpy=amount, request_id=rid)
                    msg = dict(role="user", kind="message", messageId=rid, metadata={"collect":True},
                               parts=[dict(kind="data",data=data)])
                    rpc = dict(jsonrpc="2.0",method="message/send",id=rid,params={"message":msg})
                    response = (await client.post("/", json=rpc, headers=headers)).json()
                    self.assertNotIn("mock-",json.dumps(response))
                    self.assertEqual(response["id"],rid)
                    result = response["result"]["parts"][0]["data"]
                    self.assertEqual(result["request_id"],rid)
                    return result
                self.assertIn("error", await send("C００１"))
                self.assertIn("error", await send(amount=-1))
                self.assertIn("Workload Access Token", (await send())["error"])
                aws.assert_not_called()
                client.headers["X-Amz-Bedrock-AgentCore-Identity-WAT"] = "mock-wat"
                ok = await send()
                self.assertEqual((ok["score"],ok["grade"],ok["comment"]), (50,"C","回収条件を確認"))
                self.assertEqual(ok["registered_grade"], {"year":2025,"grade":"B"})
                self.assertEqual(post.call_args.kwargs["headers"]["Authorization"],"Bearer mock-api://test/.default")
                self.assertNotIn("mock-private",str(post.call_args))
                self.assertEqual([c.kwargs["scopes"] for c in oauth.call_args_list],
                                 [["credit-scope"], ["api://test/.default"]])
                init, notification, tool = self.mcp.call_args_list
                self.assertEqual(init.kwargs["json"]["params"]["protocolVersion"],"2025-03-26")
                self.assertNotIn("id",notification.kwargs["json"])
                self.assertEqual(notification.kwargs["json"]["method"],"notifications/initialized")
                self.assertEqual(tool.args[0],"https://credit-gw.gateway.bedrock-agentcore.ap-northeast-1.amazonaws.com/mcp")
                self.assertEqual(tool.kwargs["headers"]["Authorization"],"Bearer mock-credit-scope")
                self.assertEqual(tool.kwargs["headers"]["Mcp-Session-Id"],"session")
                self.assertEqual(tool.kwargs["json"]["params"], {
                    "name":"credit___get_credit_information","arguments":{"customer_id":"C001"}})
                held = await send("C005")
                self.assertIn("hold",held)
                self.assertIsNone(held["registered_grade"])
                self.assertIn("NOT_FOUND",(await send("C999"))["error"])
                self.assertIn("error",await send("C003"))
                self.assertEqual(oauth.call_count,5)
                post.assert_called_once()
                oauth.reset_mock()
                del client.headers["X-Amz-Bedrock-AgentCore-Identity-WAT"]
                one, two = await asyncio.gather(
                    send(headers={"WorkloadAccessToken": "mock-first"}),
                    send(headers={"X-Amz-Bedrock-AgentCore-Identity-WAT": "mock-second",
                                  "WorkloadAccessToken": "mock-ignored"}))
                self.assertEqual((one["score"], two["score"]), (50, 50))
                self.assertCountEqual([c.kwargs["workloadIdentityToken"] for c in oauth.call_args_list],
                                      ["mock-first", "mock-second"] * 2)
                self.assertIn("Workload Access Token", (await send())["error"])
                client.headers["X-Amz-Bedrock-AgentCore-Identity-WAT"] = "mock-wat"
                post.return_value = httpx.Response(200,request=httpx.Request("POST",url),json={"stopReason":"max_tokens"})
                self.assertIn("max_tokens",(await send())["error"])
                oauth.side_effect = ClientError({"Error":{"Code":"AccessDeniedException"}},"GetResourceOauth2Token")
                self.assertIn("AccessDenied",(await send())["error"])
                self.assertEqual(post.call_count, 4)
                identity.get_workload_access_token.assert_not_called()

    async def test_cloudwatch(self):
        import io
        from contextlib import redirect_stdout
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from risk_runtime import XRAY, W3C
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.addCleanup(provider.shutdown)
        config = dict(AWS_REGION="ap-northeast-1", OAUTH_PROVIDER="provider",
                      GATEWAY_SCOPE="scope", GATEWAY_ID="gw", MODEL_ID="model")
        url = "https://example.org/"
        logs = io.StringIO()
        parent = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"
        async def send(customer, headers):
            rid = str(uuid.uuid4())
            msg = dict(role="user", kind="message", messageId=rid, parts=[dict(kind="data",
                       data=dict(customer_id=customer,amount_jpy=30000000,request_id=rid))])
            rpc = dict(jsonrpc="2.0",method="message/send",id=rid,params={"message":msg})
            response = (await client.post("/",json=rpc,headers=headers)).json()
            self.assertNotIn("spans",response["result"].get("metadata") or {})
            return rid
        with (patch.dict(os.environ,config), patch("risk_runtime.otel.get_tracer",provider.get_tracer),
              patch("risk_runtime.boto3.client") as aws, patch("risk_runtime.httpx.post") as post,
              redirect_stdout(logs)):
            aws.return_value.get_resource_oauth2_token.return_value={"accessToken":"mock-token"}
            post.return_value=httpx.Response(200,request=httpx.Request("POST",url),
                headers={"x-amzn-requestid":"first, second"},
                json={"output":{"message":{"content":[{"text":"mock-body"}]}},"stopReason":"end_turn"})
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(url)),
                    base_url=url, headers={"WorkloadAccessToken":"mock-wat"}) as client:
                normal, held = await asyncio.gather(send("C001",{"traceparent":parent}),send("C005",{}))
                headers = post.call_args.kwargs["headers"]
                post.assert_called_once()
                post.return_value=httpx.Response(503,request=httpx.Request("POST",url))
                failed = await send("C001", {"X-Amzn-Trace-Id":headers["X-Amzn-Trace-Id"]})
        spans = exporter.get_finished_spans()
        def by_request(rid):
            return {s.name:s for s in spans if s.attributes.get("app.request_id")==rid}
        ok = by_request(normal)
        self.assertEqual(set(ok),{"mcp.token","mcp.initialize","mcp.notifications/initialized","mcp.tools/call","risk.analyze","risk.assess","GetResourceOauth2Token","gateway.invoke"})
        root = ok["risk.analyze"]
        self.assertEqual(root.parent.span_id,int(parent.split("-")[2],16))
        gateway = ok["gateway.invoke"]
        self.assertEqual(gateway.parent.span_id,root.context.span_id)
        self.assertEqual(gateway.attributes["gateway.request_ids"],("first","second"))
        from opentelemetry import trace
        for fmt in (W3C,XRAY):
            ctx=trace.get_current_span(fmt.extract(headers)).get_span_context()
            self.assertEqual((ctx.trace_id,ctx.span_id),(root.context.trace_id,gateway.context.span_id))
        calls = [c for c in self.mcp.call_args_list if c.kwargs["json"]["method"] == "tools/call"]
        for fmt in (W3C, XRAY):
            contexts = [trace.get_current_span(fmt.extract(c.kwargs["headers"])).get_span_context() for c in calls]
            self.assertIn((root.context.trace_id,ok["mcp.tools/call"].context.span_id),
                          [(c.trace_id,c.span_id) for c in contexts])
        self.assertEqual(set(by_request(held)),{"mcp.token","mcp.initialize","mcp.notifications/initialized","mcp.tools/call","risk.analyze","risk.assess"})
        self.assertNotEqual(by_request(held)["risk.analyze"].context.trace_id,root.context.trace_id)
        self.assertEqual(by_request(failed)["risk.analyze"].parent.span_id,gateway.context.span_id)
        self.assertFalse(by_request(failed)["gateway.invoke"].status.is_ok)
        self.assertNotIn("mock-",logs.getvalue()+"".join(s.to_json() for s in spans))

    async def test_mcp_errors(self):
        from risk_runtime import analyze, LoanTrace
        data = {"customer_id":"C001","amount_jpy":30000000}
        with (patch.dict(os.environ,AWS_REGION="ap-northeast-1"),
              patch("risk_runtime.access_token",return_value="mock-token") as token,
              patch("risk_runtime.infer") as infer):
            for fault in ("http","timeout","version","rpc","tool","json","id"):
                def broken(*args, **kwargs):
                    response = gateway(*args, **kwargs)
                    if fault == "version":
                        return httpx.Response(200,request=response.request,json={
                            "jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18"}})
                    if kwargs["json"]["method"] != "tools/call":
                        return response
                    if fault == "timeout":
                        raise httpx.ReadTimeout("mock-secret")
                    if fault == "http":
                        return httpx.Response(403,request=response.request)
                    body = response.json()
                    if fault == "rpc":
                        body["error"] = {"message":"mock-secret"}
                    if fault == "tool":
                        body["result"]["isError"] = True
                    if fault == "json":
                        body["result"]["content"][0]["text"] = "mock-secret"
                    if fault == "id":
                        body["id"] = 99
                    return httpx.Response(200,request=response.request,json=body)
                self.mcp.side_effect = broken
                with self.subTest(fault=fault), self.assertRaises(RuntimeError) as caught:
                    await analyze(data, LoanTrace("rid",False),"mock-wat")
                self.assertNotIn("mock-",str(caught.exception))
                self.assertEqual(token.call_count,1)
                token.reset_mock()
                infer.assert_not_called()
