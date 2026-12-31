"""架空口座のMCP実習。引数なしで一時サーバー3台を起動し、終了時に停止する。"""
import argparse
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp import FastMCP

HOST = "127.0.0.1"


def account(account_id: str) -> None:
    if account_id != "A001":
        raise ValueError("未登録の架空口座")


def get_balance(account_id: str) -> dict:
    """架空口座の現在残高を円で照会する。"""
    account(account_id)
    return {"balance_jpy": 12000}


def get_transactions(account_id: str) -> dict:
    """架空口座の入出金履歴を照会する。"""
    account(account_id)
    return {"transactions": [{"type": "deposit", "amount_jpy": 2000}]}


def get_transfer_limit(account_id: str) -> dict:
    """架空口座の振込限度額を円で照会する。振込は実行しない。"""
    account(account_id)
    return {"limit_jpy": 50000}


TOOLS = (get_balance, get_transactions, get_transfer_limit)


def serve(index: int, port: int) -> None:
    tool = TOOLS[index]
    server = FastMCP(tool.__name__, host=HOST, port=port, log_level="ERROR",
                     stateless_http=True, json_response=True)
    server.add_tool(tool)
    server.run(transport="streamable-http")


async def stop(process):
    if process.returncode is None:
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 3)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()


async def discover(stack, base_port):
    """起動した子プロセスの待受を確認してから、MCPで実際の定義を取得する。"""
    servers = []
    for i in range(len(TOOLS)):
        port = base_port + i
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(Path(__file__).resolve()), "--serve", str(i),
            "--port", str(port))
        stack.push_async_callback(stop, proc)
        servers.append((port, proc))
    found = {}
    http = await stack.enter_async_context(httpx.AsyncClient(trust_env=False, timeout=10))
    for port, proc in servers:
        for _ in range(150):
            if proc.returncode is not None:
                raise RuntimeError(f"ポート{port}の起動失敗")
            try:
                _, writer = await asyncio.open_connection(HOST, port)
            except OSError:
                await asyncio.sleep(0.1)
                continue
            writer.close()
            await writer.wait_closed()
            break
        else:
            raise TimeoutError(f"ポート{port}の起動待ちがタイムアウト")
        url = f"http://{HOST}:{port}/mcp"
        read, write, _ = await stack.enter_async_context(
            streamable_http_client(url, http_client=http))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        for tool in (await session.list_tools()).tools:
            if tool.name in found or tool.name not in {t.__name__ for t in TOOLS}:
                raise ValueError("重複または未許可のツール")
            found[tool.name] = (session, tool)
            print("tools/list", url, tool.name)
    if len(found) != len(TOOLS):
        raise RuntimeError("必要なツールが不足")
    return found


async def check(account_id, port):
    async with AsyncExitStack() as stack:
        tools = await discover(stack, port)
        failed = False
        for name, (client, _) in tools.items():
            result = await client.call_tool(name, {"account_id": account_id})
            failed |= bool(result.isError)
            print("tools/call", name, "ERROR" if result.isError else "OK",
                  json.dumps(result.structuredContent, ensure_ascii=False)
                  if result.structuredContent is not None else result.content[0].text)
        return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18731)
    parser.add_argument("--serve", type=int, choices=range(len(TOOLS)), help=argparse.SUPPRESS)
    parser.add_argument("--account", choices=["A001", "A999"], default="A001")
    args = parser.parse_args()
    if args.serve is not None:
        serve(args.serve, args.port)
    else:
        sys.exit(asyncio.run(check(args.account, args.port)))
