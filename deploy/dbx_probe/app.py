"""Databricks Apps専用。起動時に一度だけ資格情報とAWSの実行主体を確認する。"""
import os
from time import time

import boto3
import uvicorn
from databricks.sdk import WorkspaceClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route


def probe():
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
        sts = boto3.client("sts", region_name="ap-northeast-1",
                           aws_access_key_id=keys.access_key_id,
                           aws_secret_access_key=keys.secret_access_key,
                           aws_session_token=keys.session_token)
        arn = sts.get_caller_identity()["Arn"]
        expected = os.environ["EXPECTED_ROLE"].replace(":iam:", ":sts:").replace(":role/", ":assumed-role/")
        if not arn.startswith(expected + "/"):
            return {"ok": False, "stage": "role_match"}
        return {"ok": True, "temporary_credentials": True, "role_match": True}
    except Exception as exc:
        # SDKの例外本文に資格情報が含まれる可能性があるため型だけを表示する。
        return {"ok": False, "stage": stage, "error_type": type(exc).__name__}


def create_app():
    report = probe()

    async def status(request):
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    return Starlette(routes=[Route("/", status)])


if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ["DATABRICKS_APP_PORT"]))
