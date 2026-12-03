"""국내장(코스피·코스닥) 데이터가 실제로 받아지는지 확인하는 시험 스크립트.
결과는 docs/data/kr_probe.json 에 적는다. (앱에는 아직 쓰이지 않음)"""
import json, time, traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests

OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "kr_probe.json"
res = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
URL = "https://scanner.tradingview.com/korea/scan"
H = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}


def tv(columns, limit=5000, filters=None):
    p = {"markets": ["korea"], "symbols": {"query": {"types": []}, "tickers": []}, "options": {"lang": "ko"},
         "columns": columns, "filter": filters or [{"left": "type", "operation": "equal", "right": "stock"}],
         "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}, "range": [0, limit]}
    r = requests.post(URL, json=p, headers=H, timeout=40)
    r.raise_for_status()
    return r.json()


# 1) 스크리너: 종목 수, 거래소 이름, 쓸 수 있는 항목
try:
    base = ["name", "description", "close", "change", "volume", "average_volume_10d_calc", "relative_volume_10d_calc",
            "market_cap_basic", "exchange"]
    d = tv(base)
    rows = [dict(zip(base, x["d"])) for x in d["data"]]
    res["tv"] = {"total": d.get("totalCount"), "got": len(rows),
                 "exchanges": sorted({r["exchange"] for r in rows}), "sample": rows[:5] + rows[1500:1503],
                 "symbols_sample": [x["s"] for x in d["data"][:5]]}
    ok = []
    for f in ["sector", "industry", "float_shares_outstanding", "total_shares_outstanding", "average_volume_60d_calc", "Perf.1M",
              "Perf.W", "Perf.3M", "Perf.Y", "is_primary", "return_on_equity", "operating_margin", "price_book_fq",
              "price_earnings_ttm", "total_revenue_yoy_growth_ttm", "debt_to_equity", "net_margin", "currency"]:
        try:
            tv(["name", f], limit=1); ok.append(f)
        except Exception:
            pass
        time.sleep(0.15)
    res["tv"]["fields_ok"] = ok
    small = [r for r in rows if r["market_cap_basic"] and r["market_cap_basic"] < 1e12 and (r["average_volume_10d_calc"] or 0) * (r["close"] or 0) > 5e8]
    res["tv"]["small_liquid"] = len(small)
    res["tv"]["limit_up_today"] = [(r["name"], r["description"], round(r["change"], 1)) for r in rows if (r["change"] or 0) >= 29][:15]
    res["tv"]["chg_ge15_today"] = sum(1 for r in rows if (r["change"] or 0) >= 15)
except Exception:
    res["tv_err"] = traceback.format_exc()[-800:]
    rows = []

# 2) 일봉 (야후): 코스피 .KS / 코스닥 .KQ
try:
    import yfinance as yf
    suffix = {"KRX": ".KS", "KOSDAQ": ".KQ"}
    pick = [r for r in rows if r["exchange"] in suffix]
    sample = pick[:3] + pick[600:603] + pick[1500:1504]
    syms = [r["name"] + suffix[r["exchange"]] for r in sample]
    df = yf.download(syms, period="1y", interval="1d", group_by="ticker", auto_adjust=False, threads=True, progress=False)
    out = {}
    for s in syms:
        try:
            x = df[s].dropna()
            out[s] = {"bars": int(len(x)), "last": str(x.index[-1].date()), "close": float(x["Close"].iloc[-1]), "vol": float(x["Volume"].iloc[-1])}
        except Exception as e:
            out[s] = {"err": str(e)[:80]}
    res["yahoo"] = {"syms": syms, "result": out, "tv_close": {r["name"]: r["close"] for r in sample}}
except Exception:
    res["yahoo_err"] = traceback.format_exc()[-800:]

# 3) 외국인·기관 수급 (pykrx → 네이버 금융 순으로 시도)
try:
    from pykrx import stock
    to = datetime.now().strftime("%Y%m%d"); fr = (datetime.now() - timedelta(days=20)).strftime("%Y%m%d")
    t = stock.get_market_trading_value_by_date(fr, to, "005930")
    res["pykrx"] = {"rows": int(len(t)), "cols": [str(c) for c in t.columns], "tail": json.loads(t.tail(2).to_json(force_ascii=False, date_format="iso"))}
except Exception:
    res["pykrx_err"] = traceback.format_exc()[-500:]
try:
    r = requests.get("https://finance.naver.com/item/frgn.naver?code=005930", headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    txt = r.content.decode("euc-kr", "ignore")
    res["naver"] = {"status": r.status_code, "len": len(txt), "has_table": "외국인" in txt and "기관" in txt}
except Exception:
    res["naver_err"] = traceback.format_exc()[-300:]

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:3000])
