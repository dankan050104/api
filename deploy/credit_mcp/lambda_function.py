"""AgentCore Gatewayの単一ツール用Lambda。全社データを応答・ログに残さない。"""
import json
import os
import re
from contextlib import closing

import boto3
from botocore.exceptions import BotoCoreError, ClientError

KEY = "credit/credit_information.json"
FIELDS = ("years", "loans", "deposit_history", "repayment_history", "grade_history",
          "collateral", "credit_limit", "credit_alerts")
YEAR = "year sales operating_profit ordinary_profit net_income assets equity current_assets current_liabilities debt receivables inventory operating_cf"


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def check_rows(rows, integers="", strings=""):
    if not isinstance(rows, list):
        raise ValueError()
    for row in rows:
        if not isinstance(row, dict) or any(type(row[k]) is not int for k in integers.split()):
            raise ValueError()
        if any(not isinstance(row[k], str) or not row[k] for k in strings.split()):
            raise ValueError()


def select_customer(customer_id, record):
    """単位は決算のみ百万円。履歴不足の判断は呼び出し側のassessに委ねる。"""
    if not isinstance(record, dict) or set(record) != set(FIELDS):
        raise ValueError()
    years, loans = record["years"], record["loans"]
    check_rows(years, YEAR)
    check_rows(loans, "balance_jpy", "loan_id lender type maturity purpose")
    check_rows(record["deposit_history"], "inflow_jpy outflow_jpy closing_jpy", "month")
    check_rows(record["repayment_history"], "due_jpy paid_jpy days_overdue", "loan_id due_date")
    check_rows(record["grade_history"], "year", "grade reason")
    check_rows([record["collateral"]], "valuation_jpy", "asset guarantee")
    limit = record["credit_limit"]
    check_rows([limit], "limit_jpy used_jpy")
    alerts = record["credit_alerts"]
    if not isinstance(alerts, list) or any(not isinstance(v, str) for v in alerts):
        raise ValueError()
    if not 1 <= len(years) <= 5 or len({x["loan_id"] for x in loans}) != len(loans):
        raise ValueError()
    for field, key in (("years", "year"), ("grade_history", "year"), ("deposit_history", "month")):
        keys = [r[key] for r in record[field]]
        if keys != sorted(set(keys)):
            raise ValueError()
    if any(r["balance_jpy"] < 0 or type(r["annual_rate_pct"]) not in (int, float)
           or not 0 <= r["annual_rate_pct"] <= 100 for r in loans):
        raise ValueError()
    debt = sum(r["balance_jpy"] for r in loans)
    used = sum(r["balance_jpy"] for r in loans if r["lender"] == "当行")
    if debt != years[-1]["debt"] * 1_000_000 or used != limit["used_jpy"]:
        raise ValueError()
    return {"customer_id": customer_id, **record, "debt_jpy": debt}


def lambda_handler(event, context):
    if (not isinstance(event, dict) or set(event) != {"customer_id"}
            or not isinstance(event["customer_id"], str)
            or not re.fullmatch(r"C[0-9]{3}", event["customer_id"])):
        return {"error": {"code": "INVALID_INPUT"}}
    customer_id = event["customer_id"]
    bucket = os.getenv("CREDIT_BUCKET")
    if not bucket:
        return {"error": {"code": "SOURCE_UNAVAILABLE"}}
    try:
        response = boto3.client("s3").get_object(Bucket=bucket, Key=KEY)
        with closing(response["Body"]) as stream:
            raw = stream.read()
    except (BotoCoreError, ClientError, OSError):
        return {"error": {"code": "SOURCE_UNAVAILABLE"}}
    try:
        records = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
        if not isinstance(records, dict):
            raise ValueError()
        if customer_id not in records:
            return {"error": {"code": "NOT_FOUND"}}
        return select_customer(customer_id, records[customer_id])
    except (ValueError, KeyError, TypeError):
        return {"error": {"code": "INVALID_DATA"}}
