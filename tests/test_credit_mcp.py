"""ローカル専用。S3クライアントを生成前に差し替える。"""
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError
from deploy.credit_mcp import lambda_function as tool
from src.agent_lab.loan_domain import assess

ROOT = Path(tool.__file__).parent
RAW = (ROOT / "data" / tool.KEY).read_bytes()


class CreditTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", CREDIT_BUCKET="fixture")
        env.start()
        self.addCleanup(env.stop)
        client = patch.object(tool.boto3, "client")
        self.get = client.start().return_value.get_object
        self.addCleanup(client.stop)

    def call(self, customer="C001", raw=RAW):
        self.get.return_value = {"Body": io.BytesIO(raw)}
        return tool.lambda_handler({"customer_id": customer}, None)

    def test_contract(self):
        schema, = json.loads((ROOT / "tools.json").read_text())
        self.assertEqual(schema["name"], "get_credit_information")
        self.assertEqual(schema["inputSchema"]["required"], ["customer_id"])
        result = self.call()
        self.get.assert_called_once_with(Bucket="fixture", Key="credit/credit_information.json")
        self.assertEqual(result["customer_id"], "C001")
        self.assertEqual(result["debt_jpy"], 180_000_000)
        self.assertEqual(len(result), 10)
        self.assertNotIn("C002", json.dumps(result))

    def test_regression(self):
        old = json.loads((ROOT.parents[1] / "src/agent_lab/companies.json").read_text())
        self.assertTrue(all(c["name"].startswith("サンプル") for c in old.values()))
        self.assertEqual(set(json.loads(RAW)), set(old))
        for cid, expected in zip(sorted(old), [("C",50), ("A",100), ("B",65), ("D",5), None]):
            with self.subTest(cid=cid):
                r = self.call(cid)
                self.assertEqual(r["debt_jpy"], old[cid]["debt_jpy"])
                self.assertEqual(len(r["years"]), 1 if cid == "C005" else 5)
                for past, new in zip(old[cid]["years"], r["years"][-3:]):
                    self.assertTrue(past.items() <= new.items())
                result = assess(r["years"], r["debt_jpy"], 30_000_000)
                if expected:
                    self.assertEqual((result["grade"], result["score"]), expected)
                else:
                    self.assertEqual(result, {"hold": "財務実績が3期未満です"})
                if cid == "C001":
                    self.assertEqual(result["metrics"]["追加後償還年数"], 10.5)
                months = r["deposit_history"]
                self.assertEqual([m["month"] for m in months], [f"2026-{n:02}" for n in range(1,13)])
                self.assertEqual(months[-1]["closing_jpy"], old[cid]["balance_jpy"])
                for prev, m in zip(months, months[1:]):
                    self.assertEqual(prev["closing_jpy"] + m["inflow_jpy"] - m["outflow_jpy"], m["closing_jpy"])
                for p in r["repayment_history"]:
                    self.assertIn(p["loan_id"], {x["loan_id"] for x in r["loans"]})

    def test_assignments(self):
        def read(name):
            return json.loads((ROOT / "data/authorization" / (name + ".json")).read_text())
        branches = {b["branch_id"] for b in read("branches")}
        staff = {e["employee_id"]: e["branch_id"] for e in read("employees")}
        self.assertEqual((len(branches), len(staff)), (2,5))
        self.assertTrue(set(staff.values()) <= branches)
        rows = read("customer_assignments")
        self.assertEqual({r["customer_id"] for r in rows}, set(json.loads(RAW)))
        for row in rows:
            self.assertEqual(staff[row["employee_id"]], row["branch_id"])

    def test_input(self):
        for event in [None, {}, {"customer_id":"C001","employee_id":"U002"},
                      *({"customer_id": v} for v in [1, None, "C1", "C００１", "../C001", "C001\n"])]:
            self.assertEqual(tool.lambda_handler(event,None), {"error":{"code":"INVALID_INPUT"}})
        self.get.assert_not_called()

    def test_unavailable(self):
        self.assertEqual(self.call("C999"), {"error":{"code":"NOT_FOUND"}})
        self.get.side_effect = ClientError({"Error":{"Code":"AccessDenied","Message":"internal"}}, "GetObject")
        self.assertEqual(self.call(), {"error":{"code":"SOURCE_UNAVAILABLE"}})

    def test_invalid(self):
        for raw in [b"{", b"[]", b'{"C001":{},"C001":{}}', b'{"C001":null}',
                    RAW.replace(b'"sales"', b'"missing"'), RAW.replace(b'80000000', b'80000001', 1),
                    RAW.replace(b'"C002"', b'"C001"')]:
            self.assertEqual(self.call(raw=raw), {"error":{"code":"INVALID_DATA"}})
