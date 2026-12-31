"""GatewayとBedrockへの接続を伴わない規程照会試験。"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError
from deploy.policy_mcp import lambda_function as tool

EVENT = {"product": "法人追加融資", "as_of": "2026-12-31", "topic": "返済計画書の徴求条件"}


def document(number="001", version=1, score=0.6):
    text = (f"# 試験規程\n\n規程番号　融規第{number}号　第{version}版  \n"
            "所管　融資部　施行日　2026年12月31日  \n本文\n別表末尾")
    return {"content": {"text": text}, "score": score,
            "location": {"type": "S3", "s3Location": {"uri": f"s3://fixture/current/{number}.md"}}}


class PolicyTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", KNOWLEDGE_BASE_ID="TESTKB1234")
        env.start()
        self.addCleanup(env.stop)
        client = patch.object(tool.boto3, "client")
        self.client = client.start()
        self.addCleanup(client.stop)
        self.retrieve = self.client.return_value.retrieve

    def call(self, rows, **inputs):
        self.retrieve.return_value = {"retrievalResults": rows}
        return tool.lambda_handler({**EVENT, **inputs}, None)

    def test_tool_and_retrieve(self):
        schema, = json.loads(Path(tool.__file__).with_name("tools.json").read_text())
        self.assertEqual(schema["name"], "search_loan_policy")
        self.assertEqual(set(schema["inputSchema"]["required"]), set(EVENT))
        self.assertEqual(set(schema["inputSchema"]["properties"]), set(EVENT))
        rows = [document("005"), document(), document("003", score=0)]
        result = self.call(rows)["results"]
        self.client.assert_called_once_with("bedrock-agent-runtime")
        self.retrieve.assert_called_once_with(knowledgeBaseId="TESTKB1234",
            retrievalQuery={"text": EVENT["topic"]},
            retrievalConfiguration={"vectorSearchConfiguration": {
                "numberOfResults": 3, "overrideSearchType": "SEMANTIC"}})
        self.assertEqual([r["policy_id"] for r in result], ["005", "001", "003"])
        self.assertEqual(result[0], dict(policy_id="005", version=1, effective_date="2026-12-31",
            source="s3://fixture/current/005.md", text=rows[0]["content"]["text"], score=0.6))

    def test_invalid_input(self):
        for event in [None, {}, dict(EVENT, customer_id="C001"), dict(EVENT, product="住宅ローン"),
                      *(dict(EVENT, as_of=d) for d in ("2026-02-29","20261231",None)),
                      *(dict(EVENT, topic=t) for t in ("  ", "あ"*501, 1))]:
            self.assertEqual(tool.lambda_handler(event, None), {"error":{"code":"INVALID_INPUT"}})
        self.client.assert_not_called()

    def test_empty_and_date(self):
        self.assertEqual(self.call([],topic="あ"*500), {"results":[]})
        self.assertEqual(self.call([document()],as_of="2026-12-30"), {"results":[]})
        self.assertEqual(len(self.call([document()],topic="金")["results"]),1)

    def test_duplicate(self):
        result = self.call([document(),document(score=0.1)])["results"]
        self.assertEqual([r["score"] for r in result],[0.6])
        self.assertEqual(self.call([document(),document(version=2)]),{"error":{"code":"INVALID_DATA"}})

    def test_bad_response(self):
        for rows in (None, [{}], [document()]*4, [document(score=float("nan"))],
                     [dict(document(),location={})], [dict(document(),content={"text":"本文のみ"})]):
            self.assertEqual(self.call(rows),{"error":{"code":"INVALID_DATA"}})

    def test_unavailable(self):
        with patch.dict("os.environ", KNOWLEDGE_BASE_ID=""):
            self.assertEqual(self.call([]), {"error":{"code":"SOURCE_UNAVAILABLE"}})
        self.client.assert_not_called()
        self.retrieve.side_effect = ClientError({"Error":{"Code":"AccessDeniedException","Message":"private"}},"Retrieve")
        self.assertEqual(self.call([]), {"error":{"code":"SOURCE_UNAVAILABLE"}})
