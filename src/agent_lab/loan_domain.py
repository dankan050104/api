"""教育用の架空規程。財務金額は百万円、APIの金額は円。"""
import json
from fractions import Fraction
from pathlib import Path


def load(name):
    return json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))


def assess(years, debt_jpy, amount_jpy):
    """丸め前の分数で境界判定し、表示値と条項判定用の分子・分母を返す。"""
    if type(amount_jpy) is not int or amount_jpy <= 0:
        raise ValueError("希望額は正の整数円で指定してください")
    if len(years) < 3:
        return {"hold": "財務実績が3期未満です"}
    rows = years[-3:]
    keys = "year sales operating_profit assets equity current_assets current_liabilities debt receivables operating_cf".split()
    if any(type(r.get(k)) is not int for r in rows for k in keys):
        return {"hold": "必要な財務値が欠損しています"}
    if any(b["year"] != a["year"] + 1 for a, b in zip(rows, rows[1:])):
        return {"hold": "財務実績が連続していません"}
    if any(r[k] <= 0 for r in rows for k in ("assets", "sales", "current_liabilities", "operating_cf")):
        return {"hold": "分母が非正のため計算できません"}
    y = rows[-1]
    if y["debt"] * 1000000 != debt_jpy:
        return {"hold": "財務と勘定系の借入残高が一致しません"}
    after = Fraction(debt_jpy + amount_jpy, y["operating_cf"] * 1000000)
    metrics = {
        "自己資本比率(%)": (Fraction(100*y["equity"], y["assets"]), [40,25,15,5]),
        "営業利益率(%)": (Fraction(100*y["operating_profit"], y["sales"]), [10,6,3,1]),
        "流動比率(%)": (Fraction(100*y["current_assets"], y["current_liabilities"]), [150,120,100,80]),
        "追加後償還年数": (after, [3,5,8,12]),
        "回収日数": (Fraction(365*y["receivables"], y["sales"]), [30,45,60,90]),
    }
    points = {k: 5*sum(v >= b if bounds[0] > bounds[-1] else v <= b for b in bounds)
              for k,(v,bounds) in metrics.items()}
    score = sum(points.values())
    grade = "ABCD"[sum(score < b for b in (80,60,40))]
    trend = [{"年度": r["year"], "売上": r["sales"],
              "営業利益率": round(100*r["operating_profit"]/r["sales"], 2),
              "回収日数": round(365*r["receivables"]/r["sales"], 1)} for r in rows]
    return {"grade": grade, "score": score, "points": points, "trend": trend,
            "growth": round(100*(y["sales"]/rows[-2]["sales"]-1), 2),
            "before": round(y["debt"]/y["operating_cf"], 2),
            "ratio": [after.numerator, after.denominator],
            "metrics": {k: round(float(v), 2) for k,(v,_) in metrics.items()}}


def articles(grade, amount_jpy, ratio):
    if grade not in ("A", "B", "C", "D") or type(amount_jpy) is not int or amount_jpy <= 0:
        raise ValueError("規程検索の入力不正")
    years = Fraction(*ratio)
    return [r for r in load("review_rules.json")["articles"]
            if grade in r.get("grades", []) or
            ("amount_jpy_gt" in r and amount_jpy > r["amount_jpy_gt"]) or
            ("years_gt" in r and years > r["years_gt"])]
