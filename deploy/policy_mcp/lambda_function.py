"""融資規程の原文候補を返す。質問・本文・SDK例外をログに出力しない。"""
import math
import os
import re
from datetime import date

import boto3
from botocore.exceptions import BotoCoreError, ClientError

LIMIT = 3
HEADER = re.compile(
    r"^# [^\n]+\n+規程番号\s+融規第([0-9]{3})号\s+第([1-9][0-9]*)版\s+"
    r"所管[^\n]+施行日\s+([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日\s+\S"
)


def policy_candidates(rows, as_of):
    """分割なしの現行版だけを扱い、検索順位を保つ。"""
    if not isinstance(rows, list) or len(rows) > LIMIT:
        raise ValueError()
    candidates = {}
    for row in rows:
        text = row["content"]["text"]
        header = HEADER.match(text)
        source = row["location"]["s3Location"]["uri"]
        score = row["score"]
        if (not header or row["location"]["type"] != "S3"
                or not re.fullmatch(r"s3://[^/\s]+/current/[^/\s]+\.md", source)
                or type(score) not in (float, int) or not math.isfinite(score)):
            raise ValueError()
        number, version, year, month, day = header.groups()
        effective = date(int(year), int(month), int(day))
        if effective > as_of:
            continue
        if number in candidates:
            previous = candidates[number]
            if previous["text"] != text or previous["source"] != source:
                raise ValueError()
            continue
        candidates[number] = {
            "policy_id": number, "version": int(version), "effective_date": effective.isoformat(),
            "text": text, "source": source, "score": score,
        }
    return list(candidates.values())


def lambda_handler(event, context):
    if (not isinstance(event, dict) or set(event) != {"product", "as_of", "topic"}
            or event["product"] != "法人追加融資"
            or not isinstance(event["topic"], str) or not 1 <= len(event["topic"].strip()) <= 500
            or not isinstance(event["as_of"], str)
            or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", event["as_of"])):
        return {"error": {"code": "INVALID_INPUT"}}
    try:
        as_of = date.fromisoformat(event["as_of"])
    except ValueError:
        return {"error": {"code": "INVALID_INPUT"}}

    kb_id = os.getenv("KNOWLEDGE_BASE_ID")
    if not kb_id:
        return {"error": {"code": "SOURCE_UNAVAILABLE"}}
    try:
        response = boto3.client("bedrock-agent-runtime").retrieve(
            knowledgeBaseId=kb_id,
            retrievalQuery={"text": event["topic"].strip()},
            retrievalConfiguration={"vectorSearchConfiguration": {
                "numberOfResults": LIMIT, "overrideSearchType": "SEMANTIC",
            }},
        )
    except (BotoCoreError, ClientError, OSError):
        return {"error": {"code": "SOURCE_UNAVAILABLE"}}
    try:
        return {"results": policy_candidates(response["retrievalResults"], as_of)}
    except (KeyError, ValueError, TypeError, OverflowError):
        return {"error": {"code": "INVALID_DATA"}}
