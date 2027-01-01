"""Databricks AppsのOAuth認証後に受けるA2A 0.3の同期相談。"""
import re
import uuid

from a2a.types import (AgentCapabilities, AgentCard, AgentSkill, DataPart,
                       ClientCredentialsOAuthFlow, Message, OAuth2SecurityScheme,
                       OAuthFlows, Part, SecurityScheme,
                       SendMessageRequest, SendMessageSuccessResponse)
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

RPC_PATH = "/api/a2a"
CARD_PATH = "/api/.well-known/agent-card.json"
FIELDS = {"customer_id", "amount_jpy", "question", "request_id"}
RESULT_FIELDS = ("grade", "score", "trend", "terms", "hold", "answer")


def rpc_error(call_id, code, message):
    return JSONResponse({"jsonrpc": "2.0", "id": call_id,
                         "error": {"code": code, "message": message}},
                        headers={"Cache-Control": "no-store"})


def advisor_routes(gateway_url, issuer, audience, validate, advise):
    # 公開するのはGateway入口の認証契約。Appsへの転送用資格情報は含めない。
    guid = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    if not re.fullmatch(guid, audience):
        raise ValueError("Invalid ADVISOR_AUD")
    if not re.fullmatch(r"https://login\.microsoftonline\.com/" + guid + r"/v2\.0", issuer):
        raise ValueError("Invalid ENTRA_ISSUER")
    scope = f"api://{audience}/.default"
    flow = ClientCredentialsOAuthFlow(
        tokenUrl=issuer.removesuffix("/v2.0") + "/oauth2/v2.0/token",
        scopes={scope: "融資相談支援APIのアプリロール LoanAdvisor.Invoke を事前に付与"},
    )
    auth = OAuth2SecurityScheme(flows=OAuthFlows(clientCredentials=flow))
    card = AgentCard(
        name="融資相談支援", description="架空企業の信用分析と融資規程に基づく相談支援",
        version="1.0.0", url=gateway_url + "/advisor" + RPC_PATH,
        capabilities=AgentCapabilities(streaming=False),
        defaultInputModes=["application/json"], defaultOutputModes=["application/json"],
        skills=[AgentSkill(id="loan_advice", name="法人融資相談", tags=["loan"],
                           description="userのDataPart 1件。customer_id、amount_jpy（正の整数円）、"
                                       "question（1〜1000字）、request_id（UUID）を指定。")],
        securitySchemes={"entra": SecurityScheme(root=auth)},
        security=[{"entra": [scope]}])

    async def agent_card(request):
        return JSONResponse(card.model_dump(mode="json", by_alias=True, exclude_none=True))

    async def send(request):
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return rpc_error(None, -32600, "application/json required")
        try:
            body = await request.json()
        except ValueError:
            return rpc_error(None, -32700, "Parse error")
        if (not isinstance(body, dict) or body.get("jsonrpc") != "2.0"
                or type(body.get("id")) not in (str, int) or not isinstance(body.get("method"), str)):
            return rpc_error(None, -32600, "Invalid request")
        call_id = body["id"]
        if body["method"] != "message/send":
            return rpc_error(call_id, -32601, "Method not found")
        try:
            msg = SendMessageRequest.model_validate(body).params.message
            if (msg.role != "user" or not msg.message_id.strip() or msg.task_id is not None
                    or len(msg.parts) != 1 or not isinstance(msg.parts[0].root, DataPart)):
                raise ValueError()
            data = msg.parts[0].root.data
            if set(data) != FIELDS or not isinstance(data["request_id"], str):
                raise ValueError()
            rid = str(uuid.UUID(data["request_id"]))
            amount, question, customer = validate(data)
        except ValueError:
            return rpc_error(call_id, -32602, "Invalid consultation parameters")

        report = await run_in_threadpool(advise, amount, question, customer, request_id=rid)
        if not report.get("ok"):
            return rpc_error(call_id, -32603, "Consultation unavailable")
        result = report["result"]
        public = {key: result[key] for key in RESULT_FIELDS if key in result}
        # 取得元のS3 URIや内部診断を外部の応答に含めない。
        if any("s3://" in str(v).lower() or "amazonaws.com" in str(v).lower() for v in public.values()):
            return rpc_error(call_id, -32603, "Consultation unavailable")
        payload = dict(request_id=rid, customer_id=customer, amount_jpy=amount, result=public)
        reply = Message(role="agent", messageId=uuid.uuid4().hex, contextId=msg.context_id,
                        parts=[Part(root=DataPart(data=payload))])
        response = SendMessageSuccessResponse(id=call_id, result=reply)
        return JSONResponse(response.model_dump(mode="json", by_alias=True, exclude_none=True),
                            headers={"Cache-Control": "no-store"})

    return [Route(CARD_PATH, agent_card, methods=["GET"]), Route(RPC_PATH, send, methods=["POST"])]
