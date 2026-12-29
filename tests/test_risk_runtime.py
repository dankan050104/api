import asyncio
import json
import os
import unittest
import uuid
from unittest.mock import patch

import httpx
from botocore.exceptions import ClientError
from risk_runtime import create_app


class RiskTest(unittest.IsolatedAsyncioTestCase):
    async def test_rpc(self):
        url = "https://example.org/"
        transport = httpx.ASGITransport(app=create_app(url))
        config = dict(AWS_REGION="ap-northeast-1",
                      OAUTH_PROVIDER="test-provider", GATEWAY_SCOPE="api://test/.default",
                      GATEWAY_ID="test-gw", MODEL_ID="test-model")
        with patch.dict(os.environ, config), patch("risk_runtime.boto3.client") as aws, patch("risk_runtime.httpx.post") as post:
            identity = aws.return_value
            oauth = identity.get_resource_oauth2_token
            oauth.return_value = {"accessToken":"mock-outbound"}
            reply = {"output":{"message":{"content":[{"text":"回収条件を確認"}]}}, "stopReason":"end_turn"}
            post.return_value = httpx.Response(200, request=httpx.Request("POST",url), json=reply)
            async with httpx.AsyncClient(transport=transport, base_url=url,
                                         headers={"Authorization":"Bearer mock-inbound"}) as client:
                self.assertEqual((await client.get("/ping")).status_code, 200)
                card = (await client.get("/.well-known/agent-card.json")).json()
                self.assertEqual(card["skills"][0]["id"], "risk")
                self.assertEqual(card["securitySchemes"]["entra"]["scheme"], "bearer")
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
                self.assertIn("hold", await send("C005"))
                self.assertIn("error", await send("C999"))
                self.assertIn("error", await send(amount=-1))
                self.assertIn("Workload Access Token", (await send())["error"])
                aws.assert_not_called()
                client.headers["X-Amz-Bedrock-AgentCore-Identity-WAT"] = "mock-wat"
                ok = await send()
                self.assertEqual((ok["score"],ok["grade"],ok["comment"]), (50,"C","回収条件を確認"))
                self.assertEqual(post.call_args.kwargs["headers"]["Authorization"],"Bearer mock-outbound")
                oauth.assert_called_once_with(workloadIdentityToken="mock-wat", resourceCredentialProviderName="test-provider",
                                              oauth2Flow="M2M",scopes=["api://test/.default"])
                del client.headers["X-Amz-Bedrock-AgentCore-Identity-WAT"]
                one, two = await asyncio.gather(
                    send(headers={"WorkloadAccessToken": "mock-first"}),
                    send(headers={"X-Amz-Bedrock-AgentCore-Identity-WAT": "mock-second",
                                  "WorkloadAccessToken": "mock-ignored"}))
                self.assertEqual((one["score"], two["score"]), (50, 50))
                self.assertCountEqual([c.kwargs["workloadIdentityToken"] for c in oauth.call_args_list],
                                      ["mock-wat", "mock-first", "mock-second"])
                self.assertIn("Workload Access Token", (await send())["error"])
                client.headers["X-Amz-Bedrock-AgentCore-Identity-WAT"] = "mock-wat"
                post.return_value = httpx.Response(200,request=httpx.Request("POST",url),json={"stopReason":"max_tokens"})
                self.assertIn("max_tokens",(await send())["error"])
                oauth.side_effect = ClientError({"Error":{"Code":"AccessDeniedException"}},"GetResourceOauth2Token")
                self.assertIn("AccessDenied",(await send())["error"])
                self.assertEqual(post.call_count, 4)
                identity.get_workload_access_token.assert_not_called()
