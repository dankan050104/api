"""法人融資の調査演習。標準実行はループバックのみ。"""
import argparse
import asyncio
import json
import io
import os
import socket
import sys
import uuid
from contextlib import AsyncExitStack, redirect_stdout
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from botocore.exceptions import BotoCoreError, ClientError
from a2a.types import DataPart, Message, MessageSendParams, Part, SendMessageRequest, SendMessageResponse
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agent import AgentTrace, gateway
from local_mlflow import local_mlflow
from lab import stop
from loan_trace import LoanTrace
from loan_domain import articles, assess, load
from loan_mcp import SERVICES

NAMES = {"risk": "信用リスク分析", "policy": "規程確認"}
ENDPOINTS = load("loan_endpoints.json")


async def call(service, trace, **requests):
    """1つのMCPに接続し、公開ツールを確認してから実行する。"""
    result = {}
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=15) as http:
            async with streamable_http_client(ENDPOINTS[service], http_client=http) as (read, write, _):
                async with ClientSession(read, write) as session:
                    with trace.span(f"{service}.tools/list", "TOOL", inputs={"url": ENDPOINTS[service]}, service=service) as span:
                        await session.initialize()
                        names = [t.name for t in (await session.list_tools()).tools]
                        span["outputs"] = {"tools": names}
                        if not requests.keys() <= set(names):
                            raise ValueError("必要なツールなし")
                    for name, args in requests.items():
                        with trace.span(name, "TOOL", inputs=args, tool=name, service=service) as span:
                            reply = await session.call_tool(name, args)
                            if reply.isError or not reply.content:
                                raise ValueError("照会失敗")
                            values = reply.structuredContent or json.loads(reply.content[0].text)
                            if not isinstance(values, dict) or not values:
                                raise ValueError("応答形式が不正")
                            span["outputs"] = values
                            result.update(values)
    except Exception as exc:
        raise RuntimeError(f"MCP {service} の照会失敗（未登録・接続・応答を確認）") from exc
    print("  MCP", service, *requests, flush=True)
    return result


class AnalysisError(RuntimeError):
    """呼び出し元に返せる定性分析のエラー。"""


def comment(report, trace):
    """定性分析だけを依頼。顧客名・識別子・契約は渡さない。"""
    model = os.environ["MODEL_ID"]
    prompt = ("架空企業の3期分の推移です。売上は百万円、利益率は%、回収期間は日。"
              "変化の説明と営業担当が確認すべき質問を日本語で簡潔に返してください。"
              "数値・点数・格付け・融資判断は出力しないでください。")
    body = {"messages": [{"role": "user", "content": [
        {"text": prompt + json.dumps(report["trend"], ensure_ascii=False)}]}],
        "inferenceConfig": {"temperature": 0, "maxTokens": 1024}}
    with trace.span("bedrock.invoke", "LLM", inputs=body, model=model) as span:
        attrs = span.setdefault("attributes", {})
        try:
            response = gateway().invoke_model(modelId=model, body=json.dumps(body).encode(),
                                              contentType="application/json")
            attrs["aws.request.id"] = response["ResponseMetadata"]["RequestId"]
            reply = json.loads(response["body"].read())
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "unknown")
            request_id = exc.response.get("ResponseMetadata", {}).get("RequestId", "不明")
            attrs["aws.request.id"] = request_id
            raise AnalysisError(f"Bedrock定性分析の呼び出し失敗（{code}、AWS要求ID {request_id}）") from exc
        except BotoCoreError as exc:
            raise AnalysisError(f"Bedrock定性分析の接続失敗（{type(exc).__name__}）") from exc
        attrs["stop_reason"] = reply["stopReason"]
        usage = reply.get("usage", {})
        attrs["mlflow.chat.tokenUsage"] = {key: usage[field] for key, field in (
            ("input_tokens", "inputTokens"), ("output_tokens", "outputTokens"),
            ("total_tokens", "totalTokens")) if field in usage}
        span["outputs"] = reply.get("output", {}).get("message", {})
        if reply["stopReason"] != "end_turn":
            reason = reply["stopReason"]
            detail = f"stopReason={reason}"
            if reason == "max_tokens":
                limit = body["inferenceConfig"]["maxTokens"]
                detail = f"出力トークン上限に到達、出力 {usage.get('outputTokens', '不明')} / {limit}、{detail}"
            raise AnalysisError(f"Bedrock定性分析が未完了（{detail}、AWS要求ID {attrs['aws.request.id']}）")
        return reply["output"]["message"]["content"][0]["text"]


async def risk(data, trace, llm):
    key = {"customer_id": data["customer_id"]}
    bank = await call("bank", trace, get_loans=key, get_transactions=key)
    history = await call("finance", trace, get_financial_metrics=key)
    with trace.span("risk.assess", "CHAIN", inputs={
            **history, "debt_jpy": bank["debt_jpy"], "amount_jpy": data["amount_jpy"]}) as span:
        result = assess(history["years"], bank["debt_jpy"], data["amount_jpy"])
        span["outputs"] = result
    if "hold" in result:
        return result
    if llm:
        result["comment"] = await asyncio.to_thread(comment, result, trace)
    else:
        first, last = result["trend"][0], result["trend"][-1]
        checks = []
        if last["回収日数"] > first["回収日数"]:
            checks.append("売掛金の回収が長期化。支払条件と滞留先を確認")
        if last["営業利益率"] < first["営業利益率"]:
            checks.append("営業利益率が低下。原価と販管費の変動を確認")
        if sum(bank["monthly_net_jpy"]) < 0:
            checks.append("直近3か月は純流出。資金使途と返済原資を確認")
        result["comment"] = "。".join(checks or ["直近の受注状況と投資計画を確認"])
    return result


def message(role, data, metadata=None):
    return Message(role=role, metadata=metadata, messageId=uuid.uuid4().hex, parts=[Part(root=DataPart(data=data))])


def specialist(name, llm):
    from a2a.server.agent_execution import AgentExecutor
    from a2a.server.apps import A2AStarletteApplication
    from a2a.server.request_handlers import DefaultRequestHandler
    from a2a.server.tasks import InMemoryTaskStore
    from a2a.types import AgentCard, AgentCapabilities, AgentSkill

    class Executor(AgentExecutor):
        async def execute(self, context, event_queue):
            data = context.message.parts[0].root.data
            request_id = str(uuid.UUID(data["request_id"]))
            trace = LoanTrace(request_id, (context.message.metadata or {}).get("collect") is True)
            fields = ("customer_id", "amount_jpy") if name == "risk" else ("grade", "amount_jpy", "ratio")
            params = {k: data[k] for k in fields}
            try:
                with trace.span(NAMES[name], "AGENT", inputs=params, service=name) as agent_span:
                    if name == "risk":
                        answer = await risk(data, trace, llm)
                    else:
                        with trace.span("policy.lookup", "TOOL", inputs=params) as span:
                            answer = {"articles": articles(data["grade"], data["amount_jpy"], data["ratio"])}
                            span["outputs"] = answer
                    agent_span["outputs"] = answer
            except AnalysisError as exc:
                answer = {"error": str(exc)}
            except Exception as exc:
                answer = {"error": str(exc) if isinstance(exc, RuntimeError) and
                          str(exc).startswith("MCP ") else "専門処理に失敗"}
            await event_queue.enqueue_event(message("agent", dict(answer, request_id=request_id),
                                                    {"spans": trace.roots} if trace.enabled else None))

        async def cancel(self, context, event_queue):
            raise NotImplementedError("同期メッセージのみ")

    title = NAMES[name]
    card = AgentCard(name=title, description=title, url=ENDPOINTS[name], version="1.0",
                     capabilities=AgentCapabilities(), defaultInputModes=["application/json"],
                     defaultOutputModes=["application/json"],
                     skills=[AgentSkill(id=name, name=title, description=title, tags=["loan"])])
    handler = DefaultRequestHandler(agent_executor=Executor(), task_store=InMemoryTaskStore())
    return A2AStarletteApplication(agent_card=card, http_handler=handler).build()


async def delegate(name, trace, **args):
    url = ENDPOINTS[name]
    print("A2A →", NAMES[name], flush=True)
    with trace.span(f"A2A → {NAMES[name]}", "CHAIN", inputs=args, service=name) as span:
        async with httpx.AsyncClient(trust_env=False, timeout=150) as http:
            try:
                card = (await http.get(url + ".well-known/agent-card.json")).raise_for_status().json()
                if name not in [s["id"] for s in card["skills"]]:
                    raise ValueError("Agent Card不一致")
                data = dict(args, request_id=trace.request_id)
                req = SendMessageRequest(id=uuid.uuid4().hex,
                        params=MessageSendParams(message=message("user", data, {"collect": trace.enabled})))
                response = await http.post(url, json=req.model_dump(mode="json", by_alias=True, exclude_none=True))
                rpc = SendMessageResponse.model_validate(response.raise_for_status().json()).root
                result = rpc.result.parts[0].root.data
                if rpc.id != req.id or result.pop("request_id") != trace.request_id:
                    raise ValueError("応答ID不一致")
            except Exception as exc:
                raise RuntimeError(f"A2A {name} の通信または応答に問題があります") from exc
            if trace.enabled:
                children = (rpc.result.metadata or {}).get("spans")
                if children:
                    span["children"] = children
                else:
                    print("専門Agentのスパン未受信", name, file=sys.stderr)
            span["outputs"] = result
            if "error" in result:
                raise RuntimeError(f"A2A {name}：{result['error']}")
            return result


async def consult(customer, amount, trace):
    key = {"customer_id": customer}
    profile = await call("customer", trace, get_customer_profile=key, get_contracts=key)
    bank = await call("bank", trace, get_balance=key, get_transactions=key, get_loans=key)
    forecast = await call("finance", trace, forecast_cashflow={
        k: bank[k] for k in ("balance_jpy", "monthly_net_jpy")})
    report = await delegate("risk", trace, **key, amount_jpy=amount)
    if "hold" not in report:
        report.update(await delegate("policy", trace, amount_jpy=amount,
                                     grade=report["grade"], ratio=report["ratio"]))
    return {**profile, **bank, **forecast, **report}


def display(r, amount, details):
    print(f"\n【架空企業・調査メモ】{r['name']}（{r['industry']}） 追加希望 {amount:,}円")
    print("契約", "・".join(r["contracts"]))
    print(f"預金 {r['balance_jpy']:,}円 ／ 借入 {r['debt_jpy']:,}円")
    print(f"直近3か月の純増減 {sum(r['monthly_net_jpy']):+,}円 ／ 同じペースの3か月後 {r['forecast_jpy']:,}円")
    if "hold" in r:
        print("判定保留 —", r["hold"] + "。追加資料を依頼してください。規程照会は省略しました。")
        return
    print(f"参考格付 {r['grade']} ／ 売上前年比 {r['growth']:+g}% ／ 償還年数 {r['before']:g} → {r['metrics']['追加後償還年数']:g}年")
    if details:
        print("検算用内訳", r["score"], "点")
        for key, value in r["metrics"].items():
            print(f"  {key} {value:g}  {r['points'][key]}点")
    print("確認事項", r["comment"])
    for a in r["articles"]:
        print(f"第{a['article']}条", a["text"])
    if not r["articles"]:
        print("演習用3条項の該当なし")
    print("融資の可否は担当者が判断します。")


async def start(stack, args):
    processes = {}
    for url in ENDPOINTS.values():
        port = urlsplit(url).port
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"ポート {port} は使用中です") from exc
    for name, url in ENDPOINTS.items():
        port = urlsplit(url).port
        cmd = [sys.executable, str(Path(__file__).resolve()), "--serve", name]
        if args.llm and name == "risk":
            cmd.append("--llm")
        proc = await asyncio.create_subprocess_exec(*cmd, env={**os.environ, "PYTHONUNBUFFERED":"1"})
        stack.push_async_callback(stop, proc)
        processes[port] = proc
    for port, proc in processes.items():
        for _ in range(300):
            if proc.returncode is not None:
                raise RuntimeError(f"起動失敗 {port}")
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                await asyncio.sleep(0.1)
                continue
            writer.close()
            await writer.wait_closed()
            break
        else:
            raise RuntimeError(f"起動待ちタイムアウト {port}")


async def main(args):
    async with AsyncExitStack() as stack:
        if not args.external:
            await start(stack, args)
        if "MLFLOW_TRACING_ENABLED" in os.environ:
            sdk = local_mlflow()
        else:
            sdk = AgentTrace(None, os.getenv("AGENT_EXPERIMENT_ID")).sdk
        for customer in args.customers:
            trace = LoanTrace(str(uuid.uuid4()), sdk is not None)
            print("\n要求ID", trace.request_id, customer, flush=True)
            question = f"{customer} の追加融資 {args.amount:,}円について、資金繰り・信用リスク・必要な手続きを確認してください。"
            try:
                with trace.span("融資相談支援", "AGENT", inputs=question, service="consult") as root:
                    report = await consult(customer, args.amount, trace)
                    with redirect_stdout(io.StringIO()) as output:
                        display(report, args.amount, args.details)
                    root["outputs"] = output.getvalue().strip()
                    print(root["outputs"])
            finally:
                trace.save(sdk)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("customers", nargs="*", default=["C001"])
    parser.add_argument("--amount", type=int, default=30000000)
    parser.add_argument("--details", action="store_true", help="演習用の採点内訳を表示")
    parser.add_argument("--llm", action="store_true", help="信用リスクの定性分析にBedrockを使用")
    parser.add_argument("--external", action="store_true", help="起動済みサービスへ接続")
    parser.add_argument("--serve", choices=ENDPOINTS)
    args = parser.parse_args()
    if args.amount <= 0:
        parser.error("希望額は正の整数円で指定")
    if args.llm and args.external:
        parser.error("外部起動時の --llm はriskサーバー側で指定")
    if args.llm and not all(os.getenv(k) for k in ("AWS_PROFILE","AWS_REGION","MODEL_ID","GATEWAY_ID")):
        parser.error("AWS_PROFILE、AWS_REGION、MODEL_ID、GATEWAY_ID が必要です")
    for name, url in ENDPOINTS.items():
        addr = urlsplit(url)
        if not addr.port or url != f"http://127.0.0.1:{addr.port}/" + ("mcp" if name in SERVICES else ""):
            parser.error("無認証の演習は127.0.0.1限定です")
    if args.serve:
        name = args.serve
        port = urlsplit(ENDPOINTS[name]).port
        if name in SERVICES:
            from mcp.server.fastmcp import FastMCP
            server = FastMCP(name, host="127.0.0.1", port=port, log_level="ERROR",
                             stateless_http=True, json_response=True)
            for tool in SERVICES[name]:
                server.add_tool(tool)
            server.run(transport="streamable-http")
        else:
            import uvicorn
            uvicorn.run(specialist(name, args.llm),
                        host="127.0.0.1", port=port, log_level="error")
    else:
        try:
            asyncio.run(main(args))
        except RuntimeError as exc:
            parser.exit(1, str(exc)+"\n")


if __name__ == "__main__":
    cli()
