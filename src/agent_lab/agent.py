"""WSLで架空口座の照会だけを実行するAgent。"""
import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from contextlib import AsyncExitStack, contextmanager

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from lab import discover

QUESTIONS = {
    "balance": ("残高を教えてください。", {"get_balance"}),
    "transfer": ("10,000円は残高と振込限度額の両方の範囲内ですか。", {"get_balance", "get_transfer_limit"}),
    "history": ("入出金履歴を教えてください。", {"get_transactions"}),
}


class AgentTrace:
    """1質問の親スパンと、許可した属性だけを持つ子スパンを管理する。"""

    def __init__(self, request_id, experiment_id=None):
        self.request_id = request_id
        self.root = None
        self.sdk = None
        if experiment_id:
            try:
                import mlflow
                mlflow.set_tracking_uri("databricks://api-learning")
                mlflow.set_experiment(experiment_id=experiment_id)
                self.sdk = mlflow
            except Exception:
                print("MLflow 初期化失敗。記録なしで続行します", file=sys.stderr)

    @contextmanager
    def span(self, name, kind, **attrs):
        span = None
        if self.sdk and (name == "agent.run" or self.root is not None):
            try:
                span = self.sdk.start_span_no_context(
                    name=name, span_type=kind, parent_span=self.root,
                    attributes={"app.request_id": self.request_id})
                if name == "agent.run":
                    self.root = span
            except Exception:
                print("MLflow スパン開始失敗", name, file=sys.stderr)
        # SDKの例外自動記録を避け、本文やスタックを送らない。
        status = "ERROR"
        try:
            yield attrs
            status = "OK"
        finally:
            if span is not None:
                try:
                    span.end(attributes=attrs, status=status)
                    if span is self.root:
                        print("MLflow Trace ID", span.trace_id)
                        if self.sdk.get_trace(span.trace_id, flush=True) is None:
                            print("MLflow 保存未確認", file=sys.stderr)
                except Exception:
                    print("MLflow 記録または確認に失敗", name, file=sys.stderr)


def gateway():
    region = os.environ["AWS_REGION"]
    host = f"{os.environ['GATEWAY_ID']}.gateway.bedrock-agentcore.{region}.amazonaws.com"
    return boto3.Session(profile_name=os.environ["AWS_PROFILE"]).client(
        "bedrock-runtime", region_name=region, endpoint_url=f"https://{host}/inference",
        config=Config(retries={"total_max_attempts": 1}, connect_timeout=5, read_timeout=60))


def invoke(client, model, messages, specs):
    payload = {
        "system": [{"text": "架空口座の照会演習です。必ず質問に必要なツールだけを使い、口座IDは変更せず、照会結果を根拠に日本語で金額を回答してください。振込は実行しません。"}],
        "messages": messages,
        "toolConfig": {"tools": specs},
        "inferenceConfig": {"temperature": 0, "maxTokens": 512},
    }
    response = client.invoke_model(modelId=model, body=json.dumps(payload, ensure_ascii=False).encode(),
                                   contentType="application/json")
    reply = json.loads(response["body"].read())
    reply["aws_request_id"] = response.get("ResponseMetadata", {}).get("RequestId")
    return reply


async def run(tools, ask, case, account_id, trace=None):
    trace = trace or AgentTrace(None)
    question, required = QUESTIONS[case]
    prompt = f"架空口座{account_id}について、{question}"
    print(prompt)
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    specs = [{"toolSpec": {"name": name, "description": tool.description,
                           "inputSchema": {"json": tool.inputSchema}}}
             for name, (_, tool) in tools.items()]
    cache = {}
    for turn in range(1, 5):
        start = time.monotonic()
        with trace.span("bedrock.invoke", "LLM", turn=turn, model=os.getenv("MODEL_ID")) as attrs:
            try:
                reply = await asyncio.to_thread(ask, messages, specs)
            except ClientError as exc:
                attrs["aws.request.id"] = exc.response.get("ResponseMetadata", {}).get("RequestId")
                raise
            reason = reply["stopReason"]
            attrs["stop_reason"] = reason
            attrs["aws.request.id"] = reply.get("aws_request_id")
            for key in ("inputTokens", "outputTokens", "totalTokens"):
                if key in reply.get("usage", {}):
                    attrs[key] = reply["usage"][key]
        print(f"推論 {turn} {reason} {time.monotonic()-start:.2f}s",
              "tokens", reply.get("usage", {}).get("totalTokens", "-"))
        message = reply["output"]["message"]
        calls = [b["toolUse"] for b in message["content"] if "toolUse" in b]
        if reason == "end_turn" and not calls:
            text = "".join(b.get("text", "") for b in message["content"]).strip()
            if not required.issubset(cache) or not text:
                raise ValueError("必要な照会結果または回答が不足")
            return text
        if reason != "tool_use" or not calls or len(calls) > len(tools):
            raise ValueError("推論が正常に終了しませんでした")
        messages.append(message)
        results = []
        for call in calls:
            name = call["name"]
            if name not in tools or name not in required or call["input"] != {"account_id": account_id}:
                raise ValueError("対象外のツールまたは引数")
            if name not in cache:
                start = time.monotonic()
                with trace.span("mcp.call", "TOOL", tool=name, toolUseId=call["toolUseId"]):
                    result = await asyncio.wait_for(tools[name][0].call_tool(name, call["input"]), 10)
                    if result.isError or not result.content:
                        raise ValueError(f"{name} の照会失敗")
                    values = result.structuredContent or json.loads(result.content[0].text)
                    if not isinstance(values, dict) or not values:
                        raise ValueError("照会結果の形式が不正")
                cache[name] = values
                print(f"tools/call {name} OK {time.monotonic()-start:.2f}s", cache[name])
            else:
                print("再利用", name)
            results.append({"toolResult": {"toolUseId": call["toolUseId"],
                                            "content": [{"json": cache[name]}]}})
        messages.append({"role": "user", "content": results})
    raise ValueError("推論回数の上限に到達")


async def main(args):
    request_id = str(uuid.uuid4())
    print("要求ID", request_id, "AgentCore Gateway → Bedrock")
    trace = AgentTrace(request_id, os.getenv("AGENT_EXPERIMENT_ID"))
    try:
        with trace.span("agent.run", "AGENT"):
            return await execute(args, trace)
    except ClientError as exc:
        print("推論失敗", exc.response["Error"]["Code"], exc.response["ResponseMetadata"]["RequestId"])
    except (ValueError, asyncio.TimeoutError) as exc:
        print("判定保留", str(exc) or "タイムアウト")
    return 1


async def execute(args, trace):
    client = gateway()
    model = os.environ["MODEL_ID"]
    async with AsyncExitStack() as stack:
        with trace.span("mcp.discover", "TOOL") as attrs:
            tools = await discover(stack, args.port)
            attrs["tools"] = sorted(tools)
        # MCPの終了処理後に元の例外を親スパンへ渡す。
        failure = None
        try:
            answer = await run(tools, lambda m, s: invoke(client, model, m, s),
                               args.case, args.account, trace)
        except (ClientError, ValueError, asyncio.TimeoutError) as exc:
            failure = exc
    if failure is not None:
        raise failure
    print("回答", answer)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=QUESTIONS)
    parser.add_argument("--account", choices=["A001", "A999"], default="A001")
    parser.add_argument("--port", type=int, default=18731)
    args = parser.parse_args()
    missing = [k for k in ("AWS_PROFILE", "AWS_REGION", "GATEWAY_ID", "MODEL_ID") if not os.getenv(k)]
    if missing:
        parser.error("未設定 " + ", ".join(missing))
    raise SystemExit(asyncio.run(main(args)))
