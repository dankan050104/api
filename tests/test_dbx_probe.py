import base64
import os
import unittest
from unittest.mock import patch
import asyncio, json
from deploy.dbx_probe import app


class ProbeTest(unittest.TestCase):
    def setUp(self):
        def start(p):
            self.addCleanup(p.stop)
            return p.start()
        self.enter = start
        self.enter(patch.dict(os.environ, DATABRICKS_CLIENT_ID="app", EXPECTED_SP="app",
                              UC_CREDENTIAL="example", EXPECTED_ROLE="arn:aws:iam::123:role/demo"))
        self.generate = self.enter(patch.object(app, "WorkspaceClient")).return_value.credentials.generate_temporary_service_credential
        self.session = self.enter(patch.object(app.boto3, "Session"))
        self.sts = self.session.return_value.client
        os.environ.update(WORKLOAD_NAME="dbx", OAUTH_PROVIDER="provider", ENTRA_CLIENT="client",
                          ENTRA_ISSUER="issuer", REGISTRY_AUD="registry", RUNTIME_AUD="runtime")
        self.identity = self.sts.return_value
        self.identity.get_workload_access_token.return_value = {"workloadAccessToken": "wat"}
        self.identity.get_resource_oauth2_token.side_effect = [
            self.token("registry", "Registry.Discover.Agent"), self.token("runtime", "RiskAgent.Invoke")]
        self.generate.return_value.expiration_time = 2000
        self.enter(patch.object(app, "time", return_value=1))
        self.sts.return_value.get_caller_identity.return_value = {"Arn": "arn:aws:sts::123:assumed-role/demo/session"}

    def token(self, aud, role):
        data = dict(iss="issuer", azp="client", aud=aud, roles=[role], ver="2.0", nbf=0, exp=2)
        return {"accessToken": "x." + base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=") + ".y"}

    def test_wrong_audience(self):
        self.identity.get_resource_oauth2_token.side_effect = [self.token("runtime", "Registry.Discover.Agent")]
        self.assertEqual(app.probe()["stage"], "registry_claims")

    def test_wrong_role_claim(self):
        self.identity.get_resource_oauth2_token.side_effect = [
            self.token("registry", "Registry.Discover.Agent"), self.token("runtime", "Gateway.Invoke")]
        self.assertEqual(app.probe()["stage"], "runtime_claims")

    def test_aws_denied(self):
        self.identity.get_workload_access_token.side_effect = app.ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "private"}}, "GetWorkloadAccessToken")
        report = app.probe()
        self.assertEqual(report["aws_error"], "AccessDeniedException")
        self.assertNotIn("private", str(report))
        self.identity.get_resource_oauth2_token.assert_not_called()

    def test_startup(self):
        endpoint = app.create_app().routes[0].endpoint
        for _ in range(2):
            self.assertEqual(json.loads(asyncio.run(endpoint(None)).body), {"ok": True, "role_match": True, "temporary_credentials": True,
                "workload_access_token": True, "registry_claims": True, "runtime_claims": True})
        self.identity.get_workload_access_token.assert_called_once_with(workloadName="dbx")
        self.assertEqual([c.kwargs for c in self.identity.get_resource_oauth2_token.call_args_list],
                         [dict(workloadIdentityToken="wat", oauth2Flow="M2M", resourceCredentialProviderName="provider",
                               scopes=[f"api://{aud}/.default"]) for aud in ("registry", "runtime")])
        self.generate.assert_called_once_with(credential_name="example")
        self.sts.return_value.get_caller_identity.assert_called_once_with()
        self.assertEqual(self.session.call_args.kwargs["aws_session_token"], self.generate.return_value.aws_temp_credentials.session_token)

    def test_wrong_role(self):
        self.sts.return_value.get_caller_identity.return_value["Arn"] = "arn:aws:sts::123:assumed-role/demo2/session"
        self.assertEqual(app.probe()["stage"], "role_match")

    def test_reject(self):
        self.generate.return_value.expiration_time = 1000
        self.assertFalse(app.probe()["ok"])
        self.generate.return_value.expiration_time = 2000
        self.generate.return_value.aws_temp_credentials.session_token = None
        self.assertFalse(app.probe()["ok"])
        self.generate.side_effect = RuntimeError("private")
        self.assertNotIn("private", str(app.probe()))
        self.sts.assert_not_called()
        os.environ["DATABRICKS_CLIENT_ID"] = "wrong"
        self.assertEqual(app.probe()["stage"], "app_identity")
