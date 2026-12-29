"""Step09 A2A。外部入口のJWT検証はAgentCore Runtimeで実施する。"""
import asyncio
import json
import os
import uuid

import boto3
import httpx
import uvicorn
from a2a.server.agent_execution import AgentExecutor
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (AgentCapabilities, AgentCard, AgentSkill, DataPart,
                       HTTPAuthSecurityScheme, Message, Part, SecurityScheme)
from botocore.config import Config
from botocore.exceptions import ClientError
from starlette.responses import JSONResponse

from loan_domain import assess, load
from loan_trace import LoanTrace


def infer(trend, trace, wat):
    """RuntimeのAWS資格情報でIdentityを呼び、出口専用のJWTを取得する。"""
    if not wat or not wat.strip():
        raise RuntimeError("RuntimeのWorkload Access Tokenがありません。A2A受信ヘッダーを確認してください")
    stage = "Identity初期化"
    try:
        region = os.environ["AWS_REGION"]
        identity = boto3.client("bedrock-agentcore", region_name=region,
                                config=Config(connect_timeout=5, read_timeout=25,
                                              retries={"total_max_attempts": 1}))
        stage = "GetResourceOauth2Token"
        with trace.span(stage, "TOOL"):
            token = identity.get_resource_oauth2_token(
                workloadIdentityToken=wat, resourceCredentialProviderName=os.environ["OAUTH_PROVIDER"],
                oauth2Flow="M2M", scopes=[os.environ["GATEWAY_SCOPE"]]).get("accessToken")
            if not token:
                raise ValueError("missing access token")
        stage = "Gateway推論"
        model = os.environ["MODEL_ID"]
        url = (f"https://{os.environ['GATEWAY_ID']}.gateway.bedrock-agentcore."
               f"{region}.amazonaws.com/inference/model/{model}/invoke")
        prompt = ("架空企業の売上（百万円）、営業利益率（%）、回収日数（日）の推移から、"
                  "変化と担当者が確認すべき質問を日本語で簡潔に記述。数値・格付・融資可否は出力しない。")
        body = {"messages": [{"role": "user", "content": [
            {"text": prompt + json.dumps(trend, ensure_ascii=False)}]}],
            "inferenceConfig": {"temperature": 0, "maxTokens": 1024}}
        with trace.span("bedrock.invoke", "LLM", inputs=body, model=model) as span:
            response = httpx.post(url, headers={"Authorization": "Bearer " + token},
                                  json=body, timeout=75, follow_redirects=False)
            attrs = span.setdefault("attributes", {})
            attrs["aws.request.id"] = response.headers.get("x-amzn-requestid", "")
            stage = f"Gateway HTTP {response.status_code} 要求ID {attrs['aws.request.id']}"
            response.raise_for_status()
            reply = response.json()
            if reply["stopReason"] != "end_turn":
                stage += " " + ("max_tokens (1024)" if reply["stopReason"] == "max_tokens" else "生成未完了")
                raise ValueError()
            text = reply["output"]["message"]["content"][0]["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError()
            span["outputs"] = {"text": text}
            attrs["mlflow.chat.tokenUsage"] = {k: reply["usage"][v] for k, v in (
                ("input_tokens","inputTokens"), ("output_tokens","outputTokens"),
                ("total_tokens","totalTokens")) if v in reply.get("usage", {})}
            return text
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        aws_id = exc.response.get("ResponseMetadata", {}).get("RequestId", "不明")
        raise RuntimeError(f"{stage}: {code}（AWS要求ID {aws_id}）") from None
    except Exception as exc:
        raise RuntimeError(f"{stage}: {type(exc).__name__}") from None


async def analyze(data, trace, wat):
    customer = data["customer_id"]
    amount = data["amount_jpy"]
    if not isinstance(customer, str) or type(amount) is not int or amount <= 0:
        raise ValueError()
    with trace.span("risk.assess", "CHAIN", inputs={"customer_id":customer, "amount_jpy":amount}) as span:
        company = load("companies.json")[customer]
        result = assess(company["years"], company["debt_jpy"], amount)
        span["outputs"] = result.copy()
    if "hold" not in result:
        result["comment"] = await asyncio.to_thread(infer, result["trend"], trace, wat)
    return result


class RiskExecutor(AgentExecutor):
    async def execute(self, context, event_queue):
        request_id, metadata = None, {}
        try:
            msg = context.message
            if not msg or msg.role != "user" or len(msg.parts) != 1 or not isinstance(msg.parts[0].root, DataPart):
                raise ValueError()
            data = msg.parts[0].root.data
            request_id = str(uuid.UUID(str(data["request_id"])))
            trace = LoanTrace(request_id, (msg.metadata or {}).get("collect") is True)
            if trace.enabled:
                metadata["spans"] = trace.roots
            with trace.span("信用リスク分析", "AGENT", inputs={"request_id":request_id}) as span:
                # A2A SDK stores lower-case HTTP headers per call. Follow AgentCore SDK precedence.
                call = context.call_context
                headers = call.state.get("headers", {}) if call else {}
                wat = headers.get("x-amz-bedrock-agentcore-identity-wat") or headers.get("workloadaccesstoken")
                result = await analyze(data, trace, wat)
                span["outputs"] = result
        except (ValueError, TypeError, KeyError):
            result = {"error":"顧客ID・希望額・要求ID・入力形式を確認してください"}
        except RuntimeError as exc:
            result = {"error":str(exc)}
        await event_queue.enqueue_event(Message(role="agent", messageId=uuid.uuid4().hex,
            parts=[Part(root=DataPart(data=dict(result, request_id=request_id)))], metadata=metadata))

    async def cancel(self, context, event_queue):
        raise NotImplementedError("同期応答のみ")


async def ping(request):
    return JSONResponse({"status":"Healthy"})


def create_app(url):
    title = "信用リスク分析"
    card = AgentCard(name=title, description="架空企業の参考格付と確認事項", version="1.0.0",
        url=url, capabilities=AgentCapabilities(), defaultInputModes=["application/json"],
        defaultOutputModes=["application/json"], skills=[AgentSkill(id="risk", name=title,
            description="customer_id、amount_jpy、request_idから分析", tags=["loan"])],
        securitySchemes={"entra":SecurityScheme(root=HTTPAuthSecurityScheme(scheme="bearer", bearerFormat="JWT"))},
        security=[{"entra":[]}])
    handler = DefaultRequestHandler(agent_executor=RiskExecutor(), task_store=InMemoryTaskStore())
    app = A2AStarletteApplication(agent_card=card, http_handler=handler).build()
    app.add_route("/ping", ping, methods=["GET"])
    return app


if __name__ == "__main__":
    uvicorn.run(create_app(os.environ["AGENTCORE_RUNTIME_URL"]), host="0.0.0.0", port=9000,
                access_log=False)
