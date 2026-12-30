"""融資相談支援Agent。資格情報を要求間で共有しない。"""
import base64
import json
import os
import re
import uuid
from pathlib import Path
from time import time
from urllib.parse import quote

import boto3
import httpx
import uvicorn
from botocore.exceptions import ClientError
from databricks.sdk import WorkspaceClient
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route


def probe(tokens):
    """呼出元の要求専用辞書にだけトークンを格納し、外部には判定だけを返す。"""
    report = {}
    stage = "app_identity"
    try:
        if os.environ["DATABRICKS_CLIENT_ID"] != os.environ["EXPECTED_SP"]:
            return {"ok": False, "stage": stage}
        workspace = WorkspaceClient(auth_type="oauth-m2m")
        stage = "generate_temporary_service_credential"
        result = workspace.credentials.generate_temporary_service_credential(
            credential_name=os.environ["UC_CREDENTIAL"]
        )
        stage = "temporary_credentials"
        keys = result.aws_temp_credentials
        if not (keys and keys.access_key_id and keys.secret_access_key and keys.session_token
                and result.expiration_time and result.expiration_time > time() * 1000):
            return {"ok": False, "stage": stage}
        stage = "sts_get_caller_identity"
        session = boto3.Session(region_name="ap-northeast-1",
                           aws_access_key_id=keys.access_key_id,
                           aws_secret_access_key=keys.secret_access_key,
                           aws_session_token=keys.session_token)
        arn = session.client("sts").get_caller_identity()["Arn"]
        expected = os.environ["EXPECTED_ROLE"].replace(":iam:", ":sts:").replace(":role/", ":assumed-role/")
        if not arn.startswith(expected + "/"):
            return {"ok": False, "stage": "role_match"}
        report = {"temporary_credentials": True, "role_match": True}
        stage = "workload_access_token"
        identity = session.client("bedrock-agentcore")
        wat = identity.get_workload_access_token(workloadName=os.environ["WORKLOAD_NAME"])["workloadAccessToken"]
        if not wat:
            return {**report, "ok": False, "stage": stage}
        report[stage] = True
        for target, role in (("registry", "Registry.Discover.Agent"), ("runtime", "RiskAgent.Invoke")):
            stage = target + "_token"
            audience = os.environ[target.upper() + "_AUD"]
            token = identity.get_resource_oauth2_token(
                workloadIdentityToken=wat, oauth2Flow="M2M",
                resourceCredentialProviderName=os.environ["OAUTH_PROVIDER"],
                scopes=[f"api://{audience}/.default"],
            )["accessToken"]
            stage = target + "_claims"
            # 取得結果の照合専用。署名検証とアクセス許可の判断は接続先が行う。
            _, payload, _ = token.split(".")
            claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
            roles = claims.get("roles")
            if not (claims.get("iss") == os.environ["ENTRA_ISSUER"]
                    and claims.get("azp") == os.environ["ENTRA_CLIENT"]
                    and claims.get("aud") == audience and claims.get("ver") == "2.0"
                    and isinstance(roles, list) and role in roles
                    and claims["nbf"] <= time() < claims["exp"]):
                return {**report, "ok": False, "stage": stage}
            tokens[target] = token
            report[stage] = True
        return {**report, "ok": True}
    except ClientError as exc:
        return {**report, "ok": False, "stage": stage, "aws_error": exc.response["Error"]["Code"],
                "request_id": exc.response.get("ResponseMetadata", {}).get("RequestId")}
    except Exception as exc:
        # SDKの例外本文に資格情報が含まれる可能性があるため型だけを表示する。
        return {**report, "ok": False, "stage": stage, "error_type": type(exc).__name__}


def discover(client, token):
    """認証情報を送る前に、自動検出名から復元したRuntimeとCard参照先を照合する。"""
    account = os.environ["EXPECTED_ROLE"].split(":")[4]
    registry = f"arn:aws:agent-registry:ap-northeast-1:{account}:registry/" + os.environ["REGISTRY_ID"]
    name = os.environ["RISK_NAME"]
    prefix = f"aws-autodetected-{account}-ap-northeast-1-"
    response = client.post("https://agent-registry.ap-northeast-1.api.aws/discoverable-records-search",
                           headers={"Authorization": "Bearer " + token},
                           json={"registryIds": [registry], "searchQuery": name, "searchType": "KEYWORD"})
    body = response.raise_for_status().json()
    matches = [r for r in body["registryRecords"] if r.get("registryArn") == registry
               and r.get("status") == "APPROVED" and r.get("recordType") == "AGENT"
               and r["name"].startswith(prefix + name + "-")]
    if len(matches) != 1 or body.get("nextToken"):
        raise ValueError("candidate_count")
    record = matches[0]
    runtime = record["name"][len(prefix):]
    if not re.fullmatch(re.escape(name) + r"-[A-Za-z0-9]+", runtime):
        raise ValueError("runtime")
    arn = f"arn:aws:bedrock-agentcore:ap-northeast-1:{account}:runtime/{runtime}"
    url = "https://bedrock-agentcore.ap-northeast-1.amazonaws.com/runtimes/" + quote(arn, safe="") + "/invocations/"
    card = record["descriptors"]["a2aAgentCard"]["source"]["fromUrl"]["url"]
    if card != url + ".well-known/agent-card.json":
        raise ValueError("card_url")
    return record["recordId"], card, url


def advise(amount):
    rid = str(uuid.uuid4())
    tokens = {}
    report = probe(tokens)
    report["business_id"] = rid
    if not report["ok"]:
        return report
    report["ok"] = False
    try:
        report["stage"] = "registry_search"
        with httpx.Client(timeout=150, follow_redirects=False) as client:
            record, card_url, url = discover(client, tokens["registry"])
            report["record_id"] = record
            report["stage"] = "agent_card"
            headers = {"Authorization": "Bearer " + tokens["runtime"],
                       "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": rid}
            card = client.get(card_url, headers=headers).raise_for_status().json()
            if (card["url"].rstrip("/") != url.rstrip("/") or card["protocolVersion"] != "0.3.0"
                    or not any(skill["id"] == "risk" for skill in card["skills"])):
                return report
            report["skill"] = "risk"
            report["stage"] = "a2a"
            data = {"customer_id": "C001", "amount_jpy": amount, "request_id": rid}
            message = {"role": "user", "messageId": rid, "kind": "message",
                       "parts": [{"kind": "data", "data": data}]}
            rpc = {"jsonrpc": "2.0", "id": rid, "method": "message/send", "params": {"message": message}}
            body = client.post(url, json=rpc, headers=headers).raise_for_status().json()
            if body.get("id") != rid or "error" in body or body.get("jsonrpc") != "2.0":
                return report
            part = body["result"]["parts"][0]
            result = part["data"]
            if part["kind"] != "data" or result.get("request_id") != rid or "error" in result:
                return report
            if result.get("hold"):
                report["result"] = {"hold": result["hold"]}
            else:
                if not result["comment"] or not result["trend"] or type(result["score"]) is not int:
                    return report
                report["result"] = {k: result[k] for k in ("grade", "score", "trend", "comment")}
            report.update(ok=True, stage="complete", amount_jpy=amount)
    except httpx.HTTPStatusError as exc:
        report["http_status"] = exc.response.status_code
        report["aws_request_id"] = exc.response.headers.get("x-amzn-requestid")
    except Exception as exc:
        report["error_type"] = type(exc).__name__
    return report


async def analyze(request):
    try:
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise ValueError()
        amount = (await request.json())["amount_jpy"]
        if type(amount) is not int or not 1 <= amount <= 9007199254740991:
            raise ValueError()
    except (KeyError, TypeError, ValueError):
        return JSONResponse({"ok": False, "stage": "amount_jpy"}, status_code=400)
    report = await run_in_threadpool(advise, amount)
    return JSONResponse(report, status_code=200 if report["ok"] else 502, headers={"Cache-Control": "no-store"})


def create_app():
    page = Path(__file__).with_name("index.html").read_text(encoding="utf-8")

    async def home(request):
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    return Starlette(routes=[Route("/", home), Route("/analyze", analyze, methods=["POST"])])


if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ["DATABRICKS_APP_PORT"]))
