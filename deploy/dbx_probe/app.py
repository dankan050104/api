"""Databricks Apps専用。起動時に一度だけ資格情報とAWSの実行主体を確認する。"""
import base64
import json
import os
from time import time

import boto3
import uvicorn
from botocore.exceptions import ClientError
from databricks.sdk import WorkspaceClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route


def probe():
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
            report[stage] = True
        return {**report, "ok": True}
    except ClientError as exc:
        return {**report, "ok": False, "stage": stage, "aws_error": exc.response["Error"]["Code"],
                "request_id": exc.response.get("ResponseMetadata", {}).get("RequestId")}
    except Exception as exc:
        # SDKの例外本文に資格情報が含まれる可能性があるため型だけを表示する。
        return {**report, "ok": False, "stage": stage, "error_type": type(exc).__name__}


def create_app():
    report = probe()

    async def status(request):
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    return Starlette(routes=[Route("/", status)])


if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ["DATABRICKS_APP_PORT"]))
