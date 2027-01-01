"""Step09 A2A。外部入口のJWT検証はAgentCore Runtimeで実施する。"""
import asyncio
import json
import os
import re
import uuid
from contextlib import contextmanager, suppress

from opentelemetry import trace as otel
from opentelemetry.context import Context
from opentelemetry.propagators.aws import AwsXRayPropagator
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

import boto3
import httpx
import uvicorn
from a2a.server.agent_execution import AgentExecutor
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (AgentCapabilities, AgentCard, AgentSkill, DataPart,
                       ClientCredentialsOAuthFlow, Message, OAuth2SecurityScheme,
                       OAuthFlows, Part, SecurityScheme)
from botocore.config import Config
from botocore.exceptions import ClientError
from starlette.responses import JSONResponse

from loan_domain import assess
from loan_trace import LoanTrace


W3C = TraceContextTextMapPropagator()
XRAY = AwsXRayPropagator()


def inbound_context(headers):
    """受信した親だけを抽出する。別要求やbaggageは引き継がない。"""
    ctx = W3C.extract({"traceparent": headers.get("traceparent", "")}, context=Context())
    if otel.get_current_span(ctx).get_span_context().is_valid:
        return ctx
    return XRAY.extract({"X-Amzn-Trace-Id": headers.get("x-amzn-trace-id", "")}, context=Context())


@contextmanager
def cloud_span(name, request_id, kind=SpanKind.INTERNAL, parent=None):
    # 例外の本文やスタックには認証情報が含まれ得るため型だけを残す。
    with otel.get_tracer("loan.risk").start_as_current_span(
        name, kind=kind, context=parent, attributes={"app.request_id":request_id},
        record_exception=False, set_status_on_exception=False
    ) as current:
        try:
            yield current
        except BaseException as exc:
            current.set_status(StatusCode.ERROR)
            current.set_attribute("error.type",type(exc).__name__)
            raise


def correlate(current, request_id, response=None):
    """標準ログに照合キーのみを送る。ログ障害で推論結果を失わない。"""
    with suppress(Exception):
        ctx = current.get_span_context()
        if not ctx.is_valid:
            return
        fields = dict(request_id=request_id, trace_id=format(ctx.trace_id,"032x"),
                      span_id=format(ctx.span_id,"016x"), event="risk.accepted")
        if response is not None:
            ids = response.headers.get_list("x-amzn-requestid", split_commas=True)
            fields.update(event="gateway.response", gateway_request_ids=ids,
                          http_status=response.status_code)
            if ids:
                current.set_attribute("gateway.request_ids",ids)
            current.set_attribute("http.response.status_code",response.status_code)
        print(json.dumps(fields),flush=True)


def access_token(trace, wat, scope_key):
    """RuntimeのAWS資格情報でIdentityを呼び、出口専用のJWTを取得する。"""
    if not wat or not wat.strip():
        raise RuntimeError("RuntimeのWorkload Access Tokenがありません。A2A受信ヘッダーを確認してください")
    stage = "Identity初期化"
    try:
        region = os.environ["AWS_REGION"]
        identity = boto3.client("bedrock-agentcore", region_name=region,
                                config=Config(connect_timeout=5, read_timeout=25,
                                              retries={"total_max_attempts": 1}))
        stage = "mcp.token" if scope_key == "MCP_SCOPE" else "GetResourceOauth2Token"
        with cloud_span(stage, trace.request_id, SpanKind.CLIENT), trace.span(stage, "TOOL"):
            token = identity.get_resource_oauth2_token(
                workloadIdentityToken=wat, resourceCredentialProviderName=os.environ["OAUTH_PROVIDER"],
                oauth2Flow="M2M", scopes=[os.environ[scope_key]]).get("accessToken")
            if not token:
                raise ValueError("missing access token")
            return token
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        aws_id = exc.response.get("ResponseMetadata", {}).get("RequestId", "不明")
        raise RuntimeError(f"{stage}: {code}（AWS要求ID {aws_id}）") from None
    except Exception as exc:
        raise RuntimeError(f"{stage}: {type(exc).__name__}") from None


def mcp_request(client, url, headers, trace, method, params, rpc_id=None):
    """このGatewayのJSON応答を扱う。初期化通知には応答本文がない。"""
    payload = {"jsonrpc": "2.0", "method": method, "params": params}
    if rpc_id is not None:
        payload["id"] = rpc_id
    with cloud_span("mcp." + method, trace.request_id, SpanKind.CLIENT) as current:
        outbound = headers.copy()
        W3C.inject(outbound)
        XRAY.inject(outbound)
        response = client.post(url, headers=outbound, json=payload)
        correlate(current, trace.request_id, response)
        response.raise_for_status()
        if rpc_id is None:
            return
        body = response.json()
        if (body.get("jsonrpc") != "2.0" or type(body.get("id")) is not int
                or body["id"] != rpc_id or "error" in body):
            raise ValueError()
        result = body["result"]
        if method == "initialize":
            if result["protocolVersion"] != headers["MCP-Protocol-Version"]:
                raise ValueError()
            if session := response.headers.get("mcp-session-id"):
                headers["Mcp-Session-Id"] = session
            return
        if result.get("isError", False) is not False:
            raise ValueError()
        item, = result["content"]
        if item["type"] != "text":
            raise ValueError()
        return json.loads(item["text"])


def credit_data(customer, trace, wat):
    token = access_token(trace, wat, "MCP_SCOPE")
    stage = "設定"
    try:
        url = (f"https://{os.environ['MCP_GATEWAY_ID']}.gateway.bedrock-agentcore."
               f"{os.environ['AWS_REGION']}.amazonaws.com/mcp")
        version = "2025-03-26"
        headers = {"Authorization": "Bearer " + token, "MCP-Protocol-Version": version,
                   "Accept": "application/json, text/event-stream"}
        with httpx.Client(timeout=25, follow_redirects=False) as client, trace.span("credit.lookup", "TOOL"):
            stage = "initialize"
            mcp_request(client, url, headers, trace, stage, {
                "protocolVersion": version, "capabilities": {},
                "clientInfo": {"name": "risk-agent", "version": "1.0.0"}}, 1)
            stage = "notifications/initialized"
            mcp_request(client, url, headers, trace, stage, {})
            stage = "tools/call"
            record = mcp_request(client, url, headers, trace, stage, {
                "name": "credit___get_credit_information", "arguments": {"customer_id": customer}}, 2)
            stage = "応答検証"
            if "error" in record:
                code = record["error"]["code"]
                if code in ("NOT_FOUND", "INVALID_INPUT", "INVALID_DATA", "SOURCE_UNAVAILABLE"):
                    stage = code
                raise ValueError()
            years, debt, history = record["years"], record["debt_jpy"], record["grade_history"]
            if (record["customer_id"] != customer or type(debt) is not int or debt < 0
                    or not isinstance(years, list) or not 1 <= len(years) <= 5
                    or not all(isinstance(row, dict) for row in years)
                    or not isinstance(history, list)):
                raise ValueError()
            registered = None
            for row in history:
                year, grade = row["year"], row["grade"]
                if (type(year) is not int or not isinstance(grade, str) or not grade.strip()
                        or (registered and year <= registered["year"])):
                    raise ValueError()
                registered = {"year": year, "grade": grade}
            return years, debt, registered
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"信用情報MCP {stage}: HTTP {exc.response.status_code}") from None
    except Exception as exc:
        raise RuntimeError(f"信用情報MCP {stage}: {type(exc).__name__}") from None


def infer(trend, trace, wat):
    token = access_token(trace, wat, "GATEWAY_SCOPE")
    stage = "Gateway推論"
    try:
        region = os.environ["AWS_REGION"]
        model = os.environ["MODEL_ID"]
        url = (f"https://{os.environ['GATEWAY_ID']}.gateway.bedrock-agentcore."
               f"{region}.amazonaws.com/inference/model/{model}/invoke")
        prompt = ("架空企業の売上（百万円）、営業利益率（%）、回収日数（日）の推移から、"
                  "変化と担当者が確認すべき質問を日本語で簡潔に記述。数値・格付・融資可否は出力しない。")
        body = {"messages": [{"role": "user", "content": [
            {"text": prompt + json.dumps(trend, ensure_ascii=False)}]}],
            "inferenceConfig": {"temperature": 0, "maxTokens": 1024}}
        with (cloud_span("gateway.invoke", trace.request_id, SpanKind.CLIENT) as current,
              trace.span("bedrock.invoke", "LLM", inputs=body, model=model) as span):
            headers = {"Authorization": "Bearer " + token}
            W3C.inject(headers)
            XRAY.inject(headers)
            response = httpx.post(url, headers=headers,
                                  json=body, timeout=75, follow_redirects=False)
            correlate(current, trace.request_id, response)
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
    except Exception as exc:
        raise RuntimeError(f"{stage}: {type(exc).__name__}") from None


async def analyze(data, trace, wat):
    customer = data["customer_id"]
    amount = data["amount_jpy"]
    if (not isinstance(customer, str) or not re.fullmatch(r"C[0-9]{3}", customer)
            or type(amount) is not int or amount <= 0):
        raise ValueError()
    years, debt, registered = await asyncio.to_thread(credit_data, customer, trace, wat)
    with (cloud_span("risk.assess", trace.request_id),
          trace.span("risk.assess", "CHAIN", inputs={"customer_id":customer, "amount_jpy":amount}) as span):
        result = assess(years, debt, amount)
        result["registered_grade"] = registered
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
            call = context.call_context
            headers = call.state.get("headers", {}) if call else {}
            with (cloud_span("risk.analyze", request_id, SpanKind.SERVER, inbound_context(headers)) as root,
                  trace.span("信用リスク分析", "AGENT", inputs={"request_id":request_id}) as span):
                correlate(root, request_id)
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


def agent_card_url():
    """Runtime起動時にCardへ掲載する信用リスク分析の実行先を決める。"""
    public = os.getenv("PUBLIC_AGENT_URL", "")
    if not re.fullmatch(
        r"https://[a-z0-9-]+\.gateway\.bedrock-agentcore\.ap-northeast-1\.amazonaws\.com/risk/invocations/?",
        public,
    ):
        raise ValueError("PUBLIC_AGENT_URL に東京のA2A Gatewayの /risk/invocations を指定してください")
    return public.removesuffix("/")


def create_app(url):
    guid = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    issuer = os.getenv("ENTRA_ISSUER", "")
    audience = os.getenv("RISK_AUD", "")
    if not re.fullmatch(r"https://login\.microsoftonline\.com/" + guid + r"/v2\.0", issuer):
        raise ValueError("Invalid ENTRA_ISSUER")
    if not re.fullmatch(guid, audience):
        raise ValueError("Invalid RISK_AUD")

    # 公開するのは分析実行用の権限。Registryの同期用資格はCardに含めない。
    scope = f"api://{audience}/.default"
    flow = ClientCredentialsOAuthFlow(
        tokenUrl=issuer.removesuffix("/v2.0") + "/oauth2/v2.0/token",
        scopes={scope: "信用リスク分析APIのアプリロール RiskAgent.Invoke を事前に付与"},
    )
    auth = OAuth2SecurityScheme(flows=OAuthFlows(clientCredentials=flow))
    title = "信用リスク分析"
    card = AgentCard(
        name=title, version="2.0.0", protocolVersion="0.3.0", preferredTransport="JSONRPC",
        description="架空企業の決算と借入から追加融資時の信用リスクを分析する。融資可否の最終決裁は行わない。",
        url=url, capabilities=AgentCapabilities(streaming=False),
        defaultInputModes=["application/json"], defaultOutputModes=["application/json"],
        skills=[AgentSkill(
            id="risk", name=title, tags=["loan", "credit-risk"],
            description="userのDataPartを1件指定。customer_id（Cと半角数字3桁）、"
                        "amount_jpy（追加融資希望額、正の整数円）、request_id（UUID）が必須。"
                        "参考格付・点数・財務推移・確認事項、または保留理由やエラーを返す。",
        )],
        securitySchemes={"entra": SecurityScheme(root=auth)},
        security=[{"entra": [scope]}],
    )
    handler = DefaultRequestHandler(agent_executor=RiskExecutor(), task_store=InMemoryTaskStore())
    app = A2AStarletteApplication(agent_card=card, http_handler=handler).build()
    app.add_route("/ping", ping, methods=["GET"])
    return app


if __name__ == "__main__":
    uvicorn.run(create_app(agent_card_url()), host="0.0.0.0", port=9000,
                access_log=False)
