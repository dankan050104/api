"""各部門が公開するMCP。財務部門の予測は勘定系から得た月次純増減を入力とする。"""
from loan_domain import load


def company(customer_id):
    data = load("companies.json")
    if customer_id not in data:
        raise ValueError("未登録の架空企業")
    return data[customer_id]


def get_customer_profile(customer_id: str) -> dict:
    """顧客の社名と業種を照会。"""
    c = company(customer_id)
    return {"name": c["name"], "industry": c["industry"]}


def get_contracts(customer_id: str) -> dict:
    """契約種別を照会。"""
    return {"contracts": company(customer_id)["contracts"]}


def get_balance(customer_id: str) -> dict:
    """法人の預金残高を円で照会。"""
    return {"balance_jpy": company(customer_id)["balance_jpy"]}


def get_transactions(customer_id: str) -> dict:
    """月次純入出金を円で照会。"""
    return {"monthly_net_jpy": company(customer_id)["monthly_net_jpy"]}


def get_loans(customer_id: str) -> dict:
    """借入合計を円で照会。"""
    return {"debt_jpy": company(customer_id)["debt_jpy"]}


def get_financial_metrics(customer_id: str) -> dict:
    """財務実績を百万円単位で照会。"""
    return {"years": company(customer_id)["years"]}


def forecast_cashflow(balance_jpy: int, monthly_net_jpy: list[int]) -> dict:
    """直近3か月の平均純増減が続く場合の3か月後残高。"""
    if len(monthly_net_jpy) != 3:
        raise ValueError("3か月分の実績が必要")
    return {"forecast_jpy": balance_jpy + sum(monthly_net_jpy)}


SERVICES = {"customer": (get_customer_profile, get_contracts),
            "bank": (get_balance, get_transactions, get_loans),
            "finance": (get_financial_metrics, forecast_cashflow)}
