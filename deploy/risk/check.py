"""WSLで利用者が実行するJWT①の疎通試験。C001は実推論を伴う。"""
import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path
from urllib.parse import quote

import boto3
import httpx


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/agent_lab"))
from local_mlflow import local_mlflow
from loan_trace import LoanTrace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("customer", choices=["C005", "C001"])
    args = parser.parse_args()
    rid = str(uuid.uuid4())
    sdk = local_mlflow()
    trace = LoanTrace(rid, sdk is not None)
    print("要求ID", rid, flush=True)
    try:
        with trace.span("信用リスク分析依頼（WSL）", "CHAIN",
                        inputs={"customer_id": args.customer, "amount_jpy": 30000000}) as span:
            span["outputs"] = invoke(args, rid)
    finally:
        trace.save(sdk)


def invoke(args, rid):
    arn = os.environ["RISK_RUNTIME_ARN"]
    if not re.fullmatch(r"arn:aws:bedrock-agentcore:ap-northeast-1:\d{12}:runtime/[A-Za-z0-9_-]+", arn):
        raise SystemExit("東京リージョンのRuntime ARNを指定してください")
    url = "https://bedrock-agentcore.ap-northeast-1.amazonaws.com/runtimes/" + quote(arn, safe="") + "/invocations/"
    identity = boto3.Session(profile_name="extvol-test", region_name="ap-northeast-1").client("bedrock-agentcore")
    wat = identity.get_workload_access_token(workloadName="api-learning-loan-advisor-wsl")["workloadAccessToken"]
    token = identity.get_resource_oauth2_token(workloadIdentityToken=wat, oauth2Flow="M2M",
        resourceCredentialProviderName="api-learning-loan-advisor-entra-m2m",
        scopes=["api://8e565077-7ae9-4b92-b679-14b075f70e5b/.default"])["accessToken"]
    headers = {"Authorization":"Bearer " + token, "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id":rid}
    data = dict(customer_id=args.customer, amount_jpy=30000000, request_id=rid)
    msg = dict(role="user", messageId=rid, kind="message", parts=[dict(kind="data",data=data)])
    rpc = dict(jsonrpc="2.0", id=rid, method="message/send", params={"message":msg})
    with httpx.Client(timeout=150, follow_redirects=False) as client:
        status = client.post(url, json=rpc).status_code
        if status not in (401,403):
            raise SystemExit(f"無認証時の拒否を確認できません HTTP {status}")
        card = client.get(url + ".well-known/agent-card.json", headers=headers).raise_for_status().json()
        if card["url"].rstrip("/") != url.rstrip("/") or "risk" not in [s["id"] for s in card["skills"]]:
            raise SystemExit("Agent CardのURLまたはskill不一致")
        path = Path("temp/risk_dist/agent-card.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
        response = client.post(url, headers=headers, json=rpc).raise_for_status()
        body = response.json()
        if "error" in body or body.get("id") != rid:
            raise SystemExit("A2A応答または要求IDが不正")
        result = body["result"]["parts"][0]["data"]
        if result.get("request_id") != rid or "error" in result:
            raise SystemExit(result.get("error","要求ID不一致"))
        if args.customer == "C005":
            if not result.get("hold"):
                raise SystemExit("判定保留が必要")
        elif (result.get("score"),result.get("grade")) != (50,"C") or not result.get("comment"):
            raise SystemExit("分析結果が期待値と不一致")
        print("無認証",status,"認証あり",response.status_code,"要求ID",rid,"Card",path)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return {key: result[key] for key in ("request_id","grade","score","hold") if key in result}


if __name__ == "__main__":
    main()
