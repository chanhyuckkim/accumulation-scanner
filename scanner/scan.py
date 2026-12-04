"""
미국 소형주 '매집 흔적' 스캐너
================================
뉴스/공시가 나오기 전, 여러 날에 걸쳐 조용히 물량이 모이는 흔적을 점수화합니다.

흐름
  1단계  TradingView 스크리너로 미국 전 종목 중 소형주 + 최근 거래량이 늘어난 종목을 넓게 추림
  2단계  후보별 일봉(약 6개월)을 받아 6개 지표로 매집 점수(0~100) 계산
  3단계  점수 상위 종목은 SEC 공시 확인 (증자 위험 = 감점/경고, 내부자 장내매수 = 가점)
  4단계  docs/data/latest.json, history.json 저장 -> 휴대폰 웹앱이 읽음

실행
  python scanner/scan.py                  일일 정밀 스캔 (장 마감 후)
  python scanner/scan.py --mode live      장중 실시간 스캔 (가볍게, 10분마다)
  python scanner/scan.py --mode backtest  과거 검증: 점수대별로 이후 10일간 실제 어떻게 됐는지 집계
  python scanner/scan.py --demo           네트워크 없이 가짜 데이터로 화면 확인용 파일 생성

주의: 투자 권유가 아니라 '살펴볼 후보'를 추리는 도구입니다.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------
# 설정 (여기 숫자만 바꾸면 기준이 바뀝니다)
# --------------------------------------------------------------------------
CONFIG = {
    # 1단계: 후보군
    "min_market_cap": 5_000_000,        # 시가총액 하한 ($)
    "max_market_cap": 2_000_000_000,    # 시가총액 상한 ($) - 소형주만
    "min_price": 0.5,                   # 주가 하한 ($)
    "min_dollar_volume": 150_000,       # 10일 평균 거래대금 하한 ($) - 너무 안 거래되는 종목 제외
    "min_daily_range": 1.2,             # 최근 60일 평균 일중 변동폭(%) 하한 - 가격이 묶여 있는 종목 제외
    "min_volume_ramp": 1.15,            # 10일 평균 거래량 / 60일 평균 거래량 하한
    "perf_1m_range": (-20.0, 30.0),     # 최근 1개월 등락률 범위 (%) - 이미 급등/급락한 종목 제외
    "max_candidates": 250,              # 2단계로 넘길 최대 종목 수

    # 2단계: 점수 가중치 (합 100)
    "weights": {
        "absorb": 25,    # 거래량 증가 + 변동폭은 안 커짐 (물량 흡수)
        "obv": 25,       # OBV 상승 + 주가 횡보 (다이버전스)
        "cmf": 15,       # Chaikin Money Flow
        "clv": 15,       # 대량 거래일의 종가 위치
        "support": 10,   # 저점 유지
        "updown": 10,    # 상승일 거래량 / 하락일 거래량
    },

    # 3단계: 공시
    "sec_check_top": 40,         # SEC 공시를 확인할 상위 종목 수
    "offering_penalty": 25,      # 최근 증자 공시가 있으면 감점
    "shelf_penalty": 8,          # 선반등록(S-3 등)만 있으면 소폭 감점
    "insider_bonus": 10,         # 내부자 장내매수 가점

    # 장외(다크풀 포함) 거래 비중 - FINRA 일별 자료
    "offex_bonus": 5,            # 장외 체결 비중이 늘면서 주가가 조용할 때 최대 가점
    "offex_days": 30,            # 일일 스캔에서 받아올 거래일 수

    # 출력
    "min_score": 30,             # 이 점수 미만은 버림
    "max_results": 60,
    "history_top": 15,           # 매일 성과 추적에 기록할 상위 종목 수
    "history_min_score": 50,
    "history_track_days": 60,    # 기록 후 이 기간(달력일) 동안 수익률 갱신

    # 급등 전조 점수 (연구 모드에서 만든 통계 모델)
    "pre_show_pct": 90,          # 전체 소형주 중 상위 몇 % 이상을 목록에 올릴지 (90 = 상위 10%)
    "pre_max_results": 40,
    "pre_history_pct": 95,       # 성과 추적에 기록할 기준

    # 장기투자 후보 (재무 지표)
    "lt_cap_range": (300_000_000, 10_000_000_000),   # 시가총액: 너무 작지도, 누구나 아는 대형주도 아닌 구간
    "lt_min_dollar_volume": 2_000_000,               # 하루 거래대금 하한 ($)
    "lt_min_price": 3.0,
    "lt_weights": {"quality": 35, "growth": 25, "value": 25, "safety": 15},
    "lt_max_results": 40,
    "lt_history_top": 30,                            # 과거 실적/주가 추이를 받아올 상위 종목 수

    # 장중 실시간
    "live_hot_rvol": 3.0,            # '지금 터지는 중' 기준: 시간대 보정 거래량 배수
    "live_hot_change": (-3.0, 5.0),  # 그런데 등락률은 이 범위 (%)
    "live_min_dollar": 300_000,      # 오늘 지금까지 거래대금 하한 ($)
    "live_ignite_rvol": 2.0,         # 매집 후보의 '점화' 기준 배수
    "live_gainer_change": 10.0,      # '지금 오르는 종목' 기준: 오늘 등락률 (%)
    "live_detail_max": 12,           # 실시간 목록에서 상세 분석(차트·신호)을 붙일 종목 수

    # 과거 검증
    "backtest_sample": 350,          # 무작위로 뽑을 소형주 수
    "backtest_horizon": 10,          # 신호 후 며칠을 볼지 (거래일)
}

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "data"
TV_URL = "https://scanner.tradingview.com/america/scan"

# --------------------------------------------------------------------------
# 시장별 설정: --market us (기본) / --market kr
#   같은 계산을 쓰되 거래소, 통화 단위, 장 시간, 저장 위치가 다르다.
#   국내장은 SEC 공시·장외 거래 비중(FINRA)·IWM 비교가 없다.
# --------------------------------------------------------------------------
MARKETS = {
    "us": {
        "key": "us", "us": True, "tv": "america", "lang": "en", "dir": "", "tz": "America/New_York",
        "exchanges": ["NASDAQ", "NYSE", "AMEX"], "open": (9, 30), "close_buf": (16, 20),
        "live_win": (935, 1605), "due_after": 1615, "open_hm": 930,
        "penny": 1.0, "penny_text": "1달러 미만 (상장폐지 위험 구간)", "low_dv": 500_000,
        "p2": 2, "p2_label": "2달러", "p5": 5, "p5_label": "5달러", "dv1m": 1_000_000, "sector_min_cap": 300_000_000,
        "spac": r"acquisition|\bSPAC\b|blank.?check|capital corp(oration)?\.? [IVX]+$", "exclude": None,
        "config": {},
    },
    "kr": {
        "key": "kr", "us": False, "tv": "korea", "lang": "ko", "dir": "kr", "tz": "Asia/Seoul",
        "exchanges": None, "open": (9, 0), "close_buf": (15, 50),
        "live_win": (905, 1535), "due_after": 1600, "open_hm": 900,
        "penny": 1000, "penny_text": "1,000원 미만 (동전주)", "low_dv": 500_000_000,
        "p2": 2000, "p2_label": "2,000원", "p5": 5000, "p5_label": "5,000원", "dv1m": 1_000_000_000, "sector_min_cap": 100_000_000_000,
        "spac": r"스팩|기업인수목적", "exclude": r"우선주|\d우$|우B$|우\(|\(전환\)|리츠$|투자회사$",
        "config": {
            "min_market_cap": 20_000_000_000, "max_market_cap": 3_000_000_000_000,   # 200억 ~ 3조
            "min_price": 500, "min_dollar_volume": 300_000_000,                       # 하루 거래대금 3억 이상
            "live_min_dollar": 500_000_000,
            "lt_cap_range": (200_000_000_000, 10_000_000_000_000),                    # 2천억 ~ 10조
            "lt_min_dollar_volume": 1_000_000_000, "lt_min_price": 1000,
        },
    },
}
MK = MARKETS["us"]
SUFFIX = {}        # 국내 종목의 야후 주소 꼬리표 (.KS 코스피 / .KQ 코스닥)


def set_market(name):
    global MK, DATA_DIR, TV_URL, ET, SUFFIX, SPAC_NAME, EXCL_NAME
    MK = MARKETS[name]
    CONFIG.update(MK["config"])
    DATA_DIR = ROOT / "docs" / "data" / MK["dir"] if MK["dir"] else ROOT / "docs" / "data"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TV_URL = f"https://scanner.tradingview.com/{MK['tv']}/scan"
    ET = ZoneInfo(MK["tz"])
    SPAC_NAME = re.compile(MK["spac"], re.I)
    EXCL_NAME = re.compile(MK["exclude"]) if MK["exclude"] else None
    SUFFIX = (read_json("suffix.json") or {}) if not MK["us"] else {}


def ex_filter():
    return [{"left": "exchange", "operation": "in_range", "right": MK["exchanges"]}] if MK["exchanges"] else []


def money(v):
    """금액 표시: 미국 $1,234 / 국내 12억 3,000만 식"""
    if v is None:
        return "-"
    if MK["us"]:
        return f"${v:,.2f}" if v < 100 else f"${v:,.0f}"
    if v >= 1e12:
        return f"{v / 1e12:.1f}조"
    if v >= 1e8:
        return f"{v / 1e8:,.0f}억"
    if v >= 1e4:
        return f"{v / 1e4:,.0f}만"
    return f"{v:,.0f}원"


def clean_rows(rows):
    """국내: 이름 끝의 '보통주'를 떼고, 우선주 등은 뺀다."""
    if MK["us"]:
        return rows
    out = []
    for r in rows:
        d = r.get("description") or ""
        if EXCL_NAME and EXCL_NAME.search(d):
            continue
        r["description"] = re.sub(r"\s*보통주$", "", d)
        out.append(r)
    return out
SEC_UA = f"accumulation-scanner ({os.environ.get('SEC_CONTACT') or 'contact-not-set@example.com'})"


def log(*a):
    print(*a, flush=True)


def lin(x, lo, hi):
    """x가 lo일 때 0, hi일 때 1 (lo > hi면 반대 방향). 범위 밖은 0~1로 자름."""
    if x is None or not np.isfinite(x):
        return 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


# --------------------------------------------------------------------------
# 1단계: TradingView 스크리너
# --------------------------------------------------------------------------
TV_CORE = ["name", "description", "close", "change", "volume",
           "average_volume_10d_calc", "relative_volume_10d_calc",
           "market_cap_basic", "exchange"]
TV_OPTIONAL = ["average_volume_60d_calc", "average_volume_90d_calc", "Perf.1M",
               "float_shares_outstanding", "sector"]


def _tv_request(columns, extra_filters):
    payload = {
        "markets": [MK["tv"]],
        "symbols": {"query": {"types": []}, "tickers": []},
        "options": {"lang": MK["lang"]},
        "columns": columns,
        "filter": [
            {"left": "type", "operation": "equal", "right": "stock"},
            *ex_filter(),
            {"left": "market_cap_basic", "operation": "in_range",
             "right": [CONFIG["min_market_cap"], CONFIG["max_market_cap"]]},
            {"left": "close", "operation": "egreater", "right": CONFIG["min_price"]},
            {"left": "average_volume_10d_calc", "operation": "egreater", "right": 20_000},
        ] + extra_filters,
        "sort": {"sortBy": "relative_volume_10d_calc", "sortOrder": "desc"},
        "range": [0, 6000],
    }
    r = requests.post(TV_URL, json=payload, timeout=40,
                      headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
    r.raise_for_status()
    return clean_rows([dict(zip(columns, it["d"])) for it in r.json().get("data", [])])


def stage1_universe():
    """소형주 전체를 받아온다. 선택 항목 때문에 거절되면 단계적으로 단순화해서 재시도."""
    attempts = [
        (TV_CORE + TV_OPTIONAL, [{"left": "is_primary", "operation": "equal", "right": True}]),
        (TV_CORE + TV_OPTIONAL, []),
        (TV_CORE, []),
    ]
    last_err = None
    for cols, extra in attempts:
        try:
            rows = _tv_request(cols, extra)
            log(f"[1단계] 소형주 {len(rows)}개 수신 (항목 {len(cols)}개)")
            return rows
        except requests.HTTPError as e:
            last_err = e
            log(f"[1단계] 요청 거절({e.response.status_code}) - 단순화해서 재시도")
    raise RuntimeError(f"TradingView 스크리너 요청 실패: {last_err}")


SPAC_NAME = re.compile(MARKETS["us"]["spac"], re.I)
EXCL_NAME = None


def is_spac(row):
    return bool(SPAC_NAME.search(row.get("description") or ""))


def stage1_prefilter(rows):
    out = []
    lo, hi = CONFIG["perf_1m_range"]
    for r in rows:
        t = r.get("name") or ""
        if not t or "/" in t or is_spac(r):
            continue
        v10 = r.get("average_volume_10d_calc") or 0
        base = r.get("average_volume_60d_calc") or r.get("average_volume_90d_calc")
        price = r.get("close") or 0
        if v10 * price < CONFIG["min_dollar_volume"]:
            continue
        if base:
            ramp = v10 / base
        else:                       # 장기 평균을 못 받았으면 오늘의 상대 거래량으로 대신
            ramp = r.get("relative_volume_10d_calc") or 0
        if ramp < CONFIG["min_volume_ramp"]:
            continue
        p1m = r.get("Perf.1M")
        if p1m is not None and not (lo <= p1m <= hi):
            continue
        r["_ramp"] = ramp
        out.append(r)
    out.sort(key=lambda r: r["_ramp"], reverse=True)
    out = out[: CONFIG["max_candidates"]]
    log(f"[1단계] 거래량이 늘어난 후보 {len(out)}개")
    return out


# --------------------------------------------------------------------------
# 2단계: 일봉 + 매집 점수
# --------------------------------------------------------------------------
def yahoo_symbol(t):
    if MK["us"]:
        return t.replace(".", "-")
    return t + SUFFIX.get(t, ".KS")


def kr_resolve(tickers):
    """국내 종목이 코스피(.KS)인지 코스닥(.KQ)인지 알아내 기억해 둔다. 스크리너가 구분해 주지 않아서 직접 확인."""
    import yfinance as yf
    todo = [t for t in tickers if t not in SUFFIX]
    for suf in (".KS", ".KQ"):
        left = [t for t in todo if t not in SUFFIX]
        for i in range(0, len(left), 100):
            chunk = left[i:i + 100]
            try:
                df = yf.download([t + suf for t in chunk], period="5d", interval="1d", group_by="ticker",
                                 auto_adjust=False, threads=True, progress=False)
            except Exception:
                continue
            for t in chunk:
                try:
                    x = (df[t + suf] if isinstance(df.columns, pd.MultiIndex) else df)["Close"].dropna()
                    if len(x):
                        SUFFIX[t] = suf
                except Exception:
                    pass
            time.sleep(0.5)
    if todo:
        (DATA_DIR / "suffix.json").write_text(json.dumps(SUFFIX), encoding="utf-8")
        log(f"[국내] 거래소 구분 확인 {sum(1 for t in todo if t in SUFFIX)}/{len(todo)}개")


def fetch_bars(tickers, period="1y", keep_today=False):
    """{티커: DataFrame(Open, High, Low, Close, Volume)}"""
    import yfinance as yf
    bars = {}
    if not MK["us"]:
        kr_resolve(tickers)
        tickers = [t for t in tickers if t in SUFFIX]
    syms = {yahoo_symbol(t): t for t in tickers}
    names = list(syms)
    for i in range(0, len(names), 50):
        chunk = names[i:i + 50]
        for attempt in range(3):
            try:
                df = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                                 auto_adjust=False, threads=True, progress=False)
                break
            except Exception as e:  # 일시적 차단 등
                log(f"[2단계] 일봉 다운로드 오류({e}) - 재시도 {attempt + 1}")
                time.sleep(5 * (attempt + 1))
                df = None
        if df is None or df.empty:
            continue
        for s in chunk:
            try:
                d = df[s] if isinstance(df.columns, pd.MultiIndex) else df
                d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
                d = d[d["Volume"] > 0]
                now_et = datetime.now(ZoneInfo(MK["tz"]))
                if (not keep_today and len(d) and d.index[-1].date() == now_et.date()
                        and MK["open"] <= (now_et.hour, now_et.minute) < MK["close_buf"]):
                    d = d.iloc[:-1]
                if len(d) >= 75:
                    bars[syms[s]] = d
            except Exception:
                continue
        time.sleep(1)
    log(f"[2단계] 일봉 확보 {len(bars)}/{len(tickers)}개")
    return bars


def accumulation_score(d: pd.DataFrame):
    """일봉으로 매집 점수 계산. 반환: dict(score, parts, metrics, reasons, flags)"""
    o, h, l, c, v = (d[k].to_numpy(dtype=float) for k in ["Open", "High", "Low", "Close", "Volume"])
    W = CONFIG["weights"]
    reasons, cautions, flags = [], [], []

    # ---- 1) 물량 흡수: 거래량은 늘었는데 변동폭/주가는 그만큼 안 움직임
    vol10 = v[-10:].mean()
    vol_base = v[-60:-10].mean()
    vr = vol10 / vol_base if vol_base > 0 else 0
    rng = (h - l) / c                                  # 일중 변동폭(%)
    rng_ratio = rng[-10:].mean() / max(rng[-60:-10].mean(), 1e-9)
    ret10 = c[-1] / c[-11] - 1
    tight = lin(rng_ratio, 1.7, 0.9)                   # 변동폭이 안 커질수록 1
    flat = lin(abs(ret10), 0.25, 0.07)                 # 10일간 주가가 덜 움직일수록 1
    s_absorb = lin(vr, 1.2, 3.0) * (0.5 * tight + 0.5 * flat)
    busy_days = int((v[-10:] > vol_base * 1.2).sum())  # 최근 10일 중 거래량이 많았던 날 수
    if s_absorb >= 0.45:
        reasons.append(f"거래 {vr:.1f}배 늘었는데 주가는 {ret10 * 100:+.0f}%")

    # ---- 2) OBV 다이버전스: 오른 날에 거래가 몰리는데 주가는 횡보
    sign = np.sign(np.diff(c))
    sv = sign * v[1:]
    obv_norm = sv[-20:].sum() / max(v[-20:].sum(), 1e-9)   # -1 ~ +1
    ret20 = c[-1] / c[-21] - 1
    s_obv = lin(obv_norm, 0.05, 0.45) * lin(abs(ret20), 0.28, 0.08)
    if s_obv >= 0.45:
        reasons.append("오른 날에 거래가 몰림")

    # ---- 3) Chaikin Money Flow (20일)
    hl = np.where(h > l, h - l, np.nan)
    mfm = np.nan_to_num(((c - l) - (h - c)) / hl)
    cmf = (mfm[-20:] * v[-20:]).sum() / max(v[-20:].sum(), 1e-9)
    s_cmf = lin(cmf, 0.0, 0.25)
    if s_cmf >= 0.5:
        reasons.append("종가가 주로 고가 쪽에서 끝남")

    # ---- 4) 대량 거래일의 종가 위치
    base50 = v[-70:-20].mean()
    clv = np.nan_to_num((c - l) / hl, nan=0.5)
    big = v[-20:] > base50 * 1.5
    n_big = int(big.sum())
    clv_big = float(clv[-20:][big].mean()) if n_big else 0.5
    s_clv = lin(clv_big, 0.5, 0.8) * min(n_big, 3) / 3
    if s_clv >= 0.45:
        reasons.append(f"거래 터진 {n_big}일, 종가가 높게 마감")

    # ---- 5) 저점 유지
    low_recent, low_prev = l[-10:].min(), l[-30:-10].min()
    s_support = lin(low_recent / low_prev, 0.95, 1.02)
    if s_support >= 0.7 and vr >= 1.3:
        reasons.append("거래가 늘어도 저점을 안 깸")

    # ---- 6) 상승일/하락일 거래량 비율
    up = v[1:][-20:][sign[-20:] > 0].sum()
    dn = v[1:][-20:][sign[-20:] < 0].sum()
    ud = up / dn if dn > 0 else 3.0
    s_updown = lin(ud, 1.0, 2.2)
    if s_updown >= 0.6:
        reasons.append(f"오른 날 거래가 내린 날의 {ud:.1f}배")

    parts = {"absorb": s_absorb, "obv": s_obv, "cmf": s_cmf,
             "clv": s_clv, "support": s_support, "updown": s_updown}
    score = sum(parts[k] * W[k] for k in W)

    # ---- 감점: 이미 움직인 종목
    day_chg = c[-1] / c[-2] - 1
    if ret20 > 0.35 or day_chg > 0.12:
        score *= 0.6
        flags.append("already_moved")
        cautions.append(f"이미 많이 오름 (20일 {ret20 * 100:+.0f}%)" if ret20 > 0.35 else f"오늘 크게 오름 ({day_chg * 100:+.0f}%)")
    # 20일 고점까지 남은 거리 (돌파 직전인지 참고용)
    high20 = h[-20:].max()
    to_high = high20 / c[-1] - 1

    # ---- 반대 근거: 이 신호가 틀릴 수 있는 이유
    dollar10 = float((c[-10:] * v[-10:]).mean())
    if vr >= 1.5 and busy_days <= 3:
        cautions.append(f"거래 증가가 {busy_days}일에만 몰림")
    if ud < 1.0:
        cautions.append("내린 날 거래가 더 많음")
    if cmf < -0.05:
        cautions.append("종가가 주로 저가 쪽에서 끝남")
    if to_high > 0.15:
        cautions.append(f"20일 고점까지 {to_high * 100:.0f}% 남음")
    if dollar10 < MK["low_dv"]:
        cautions.append(f"거래대금 적음 (하루 {money(dollar10)})")
    if c[-1] < MK["penny"]:
        cautions.append(MK["penny_text"])

    metrics = {
        "dollar10": round(dollar10), "range60": round(float(rng[-60:].mean() * 100), 2),
        "vol_ratio": round(vr, 2), "busy_days": busy_days,
        "ret10": round(ret10 * 100, 1), "ret20": round(ret20 * 100, 1),
        "obv_norm": round(obv_norm, 2), "cmf": round(float(cmf), 2),
        "updown": round(float(ud), 2), "to_high20": round(to_high * 100, 1),
        "day_chg": round(day_chg * 100, 2),
    }
    return {"score": score, "parts": {k: round(x, 2) for k, x in parts.items()},
            "metrics": metrics, "reasons": reasons, "cautions": cautions, "flags": flags}


# --------------------------------------------------------------------------
# 기술적 분석: 이동평균선, RSI, MACD, 볼린저 밴드, 매물대, 매집 구간 평균단가
# --------------------------------------------------------------------------
def _ema(x, k):
    a, out = 2.0 / (k + 1), np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def _sma_series(c, k, last):
    """최근 last일 각각의 k일 이동평균 (데이터가 모자라면 None)"""
    if len(c) < k + last - 1:
        return None
    return np.lib.stride_tricks.sliding_window_view(c[-(k + last - 1):], k).mean(axis=1)


def technicals(d: pd.DataFrame):
    h, l, c, v = (d[k].to_numpy(dtype=float) for k in ["High", "Low", "Close", "Volume"])
    n, price = len(c), float(c[-1])
    vals, checks, cautions = {}, [], []

    def add(key, label, ok, detail):
        checks.append({"key": key, "label": label, "ok": bool(ok), "detail": detail})

    # ---- 이동평균선
    ma = {k: (float(c[-k:].mean()) if n >= k else None) for k in (5, 20, 60, 120)}
    for k, x in ma.items():
        vals[f"ma{k}"] = round(x, 4) if x else None
        vals[f"vs_ma{k}"] = round((price / x - 1) * 100, 1) if x else None
    s5, s20, s60 = _sma_series(c, 5, 12), _sma_series(c, 20, 12), _sma_series(c, 60, 12)
    slope20 = (s20[-1] / s20[-6] - 1) * 100 if s20 is not None else 0.0
    vals["ma20_slope"] = round(float(slope20), 2)
    if ma[60] and ma[5] > ma[20] > ma[60]:
        align = "정배열" if (not ma[120] or ma[60] > ma[120]) else "단기 정배열"
    elif ma[60] and ma[5] < ma[20] < ma[60]:
        align = "역배열"
    else:
        align = "혼조"
    vals["alignment"] = align

    def cross(a, b, days):          # 최근 days일 안에 a가 b를 위(+1)/아래(-1)로 교차
        if a is None or b is None:
            return 0
        diff = np.sign(a - b)[-(days + 1):]
        for i in range(len(diff) - 1, 0, -1):
            if diff[i] != diff[i - 1] and diff[i] != 0:
                return int(diff[i])
        return 0
    x520, x2060 = cross(s5, s20, 5), cross(s20, s60, 10)
    vals["cross_5_20"], vals["cross_20_60"] = x520, x2060

    add("above20", "20일선 위", price > ma[20], f"{vals['vs_ma20']:+.1f}%")
    add("ma20up", "20일선 상승", slope20 > 0.3, f"5일간 {slope20:+.1f}%")
    add("align", "정배열", align in ("정배열", "단기 정배열"),
        align + (" · 골든크로스" if x520 > 0 else " · 데드크로스" if x520 < 0 else ""))

    # ---- 매집 구간 평균단가: 최근 20일 거래량 가중 평균가 (이 구간에서 산 물량의 평균 매입가 추정)
    typ = (h + l + c) / 3
    avwap = float((typ[-20:] * v[-20:]).sum() / max(v[-20:].sum(), 1e-9))
    vals["avwap20"], vals["vs_avwap20"] = round(avwap, 4), round((price / avwap - 1) * 100, 1)
    add("avwap", "평균단가 위", price >= avwap, f"{vals['vs_avwap20']:+.1f}%")

    # ---- 볼린저 밴드 (20일, 2σ)
    win = np.lib.stride_tricks.sliding_window_view(c[-min(n, 139):], 20)
    widths = 4 * win.std(axis=1) / win.mean(axis=1)
    bb_pct = float((widths <= widths[-1]).mean() * 100)          # 지금 폭이 최근 기간 중 하위 몇 %인지
    sd = float(c[-20:].std())
    pb = (price - (ma[20] - 2 * sd)) / (4 * sd) if sd > 0 else 0.5
    vals.update({"bb_width": round(float(widths[-1]) * 100, 1), "bb_width_pct": round(bb_pct), "bb_b": round(float(pb), 2)})
    add("squeeze", "변동폭 줄어듦", bb_pct <= 25, f"하위 {bb_pct:.0f}%")

    # ---- RSI(14, Wilder)
    diff = np.diff(c[-121:])
    up, dn = np.maximum(diff, 0), np.maximum(-diff, 0)
    au, ad = up[:14].mean(), dn[:14].mean()
    for i in range(14, len(diff)):
        au, ad = (au * 13 + up[i]) / 14, (ad * 13 + dn[i]) / 14
    rsi = 100.0 if ad == 0 else 100 - 100 / (1 + au / ad)
    vals["rsi"] = round(float(rsi), 1)
    add("rsi", "RSI 적당", 45 <= rsi <= 70, f"{rsi:.0f}")
    if rsi > 75:
        cautions.append(f"RSI {rsi:.0f} (단기 과열)")

    # ---- MACD (12, 26, 9)
    seg = c[-200:]
    macd = _ema(seg, 12) - _ema(seg, 26)
    sig = _ema(macd, 9)
    hist = macd - sig
    vals.update({"macd": round(float(macd[-1]), 4), "macd_signal": round(float(sig[-1]), 4), "macd_hist": round(float(hist[-1]), 4)})
    rising = hist[-1] > hist[-2] > hist[-3]
    add("macd", "MACD 상승", macd[-1] > sig[-1] or rising, "시그널 위" if macd[-1] > sig[-1] else "시그널 아래")

    # ---- 고점까지 거리
    high20 = float(h[-20:].max())
    to_high = (high20 / price - 1) * 100
    hi_all, lo_all = float(h.max()), float(l.min())
    vals.update({"high20": round(high20, 4), "to_high20": round(to_high, 1),
                 "period_days": n, "from_period_high": round((price / hi_all - 1) * 100, 1),
                 "range_pos": round((price - lo_all) / max(hi_all - lo_all, 1e-9) * 100)})
    add("nearhigh", "고점 근처", to_high <= 3.0, f"{to_high:.1f}% 남음")

    # ---- 매물대 (최근 60일 가격대별 거래량)
    k = min(n, 60)
    edges = np.linspace(l[-k:].min(), h[-k:].max(), 25)
    prof, _ = np.histogram(typ[-k:], bins=edges, weights=v[-k:])
    centers = (edges[:-1] + edges[1:]) / 2
    poc = float(centers[prof.argmax()])
    overhead = float(prof[centers > price].sum() / max(prof.sum(), 1e-9) * 100)
    vals.update({"poc": round(poc, 4), "overhead": round(overhead)})
    add("overhead", "위 매물 적음", overhead <= 35, f"위에 {overhead:.0f}%")

    # ---- ATR(14)
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    vals["atr_pct"] = round(float(tr[-14:].mean() / price * 100), 1)

    if align == "역배열":
        cautions.append("하락 추세 (역배열)")
    if vals["vs_ma20"] > 15:
        cautions.append(f"20일선과 {vals['vs_ma20']:+.0f}% 벌어짐")
    if x520 < 0:
        cautions.append("최근 데드크로스")

    return {"vals": vals, "checks": checks, "timing": sum(x["ok"] for x in checks),
            "timing_max": len(checks), "cautions": cautions}


# --------------------------------------------------------------------------
# 장외 거래 비중 (FINRA Reg SHO 일별 자료)
#   거래소 밖(다크풀 + 증권사 내부 체결)에서 체결돼 FINRA에 보고된 거래량과 그중 공매도 표시 물량.
#   하루 거래량에는 이미 포함돼 있고, 여기서는 '그중 몇 %가 장외였나'만 따로 본다.
#   주의: 소형주의 장외 거래는 개인 주문이 큰 비중이라, 비중이 높다고 기관 매집이라는 뜻은 아니다.
# --------------------------------------------------------------------------
FINRA_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d}.txt"


def finra_load(dates, symbols):
    """dates: 'YYYYMMDD' 목록 -> {날짜: {심볼: (공매도 표시 거래량, 장외 거래량)}}. 실패한 날은 빠진다."""
    out, want = {}, set(symbols)
    if not MK["us"]:
        return out
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    for d in dates:
        try:
            r = sess.get(FINRA_URL.format(d=d), timeout=30)
            if r.status_code != 200:
                continue
            lines = r.text.splitlines()
            head = [h.strip().lower().replace(" ", "") for h in lines[0].split("|")]
            i_sym, i_short, i_tot = head.index("symbol"), head.index("shortvolume"), head.index("totalvolume")
            day = {}
            for ln in lines[1:]:
                f = ln.split("|")
                if len(f) <= max(i_sym, i_short, i_tot) or f[i_sym] not in want:
                    continue
                day[f[i_sym]] = (float(f[i_short]), float(f[i_tot]))
            if day:
                out[d] = day
        except Exception as e:
            log(f"  FINRA {d}: 건너뜀 ({e})")
        time.sleep(0.2)
    log(f"[장외] FINRA 일별 자료 {len(out)}/{len(dates)}일 확보")
    return out


def offex_metrics(d, i, sym, finra):
    """d의 i번째 봉 시점 기준, 최근 10일 장외 비중과 그 전 20일 장외 비중. 자료가 부족하면 None"""
    if not finra or i < 30:
        return None
    vol = d["Volume"].to_numpy(dtype=float)
    keys = [x.strftime("%Y%m%d") for x in d.index[i - 29:i + 1]]

    def window(ks, vs):
        ft = sh = tv = 0.0
        n = 0
        for k, v in zip(ks, vs):
            rec = finra.get(k, {}).get(sym)
            if rec and v > 0:
                sh, ft, tv, n = sh + rec[0], ft + rec[1], tv + v, n + 1
        return ft, sh, tv, n
    ft_r, sh_r, tv_r, n_r = window(keys[-10:], vol[i - 9:i + 1])
    ft_b, _, tv_b, n_b = window(keys[:-10], vol[i - 29:i - 9])
    if n_r < 7 or n_b < 12 or tv_r <= 0 or tv_b <= 0 or ft_r <= 0:
        return None
    recent, base = min(ft_r / tv_r, 1.0), min(ft_b / tv_b, 1.0)
    return {"recent": round(float(recent) * 100, 1), "base": round(float(base) * 100, 1),
            "rise": round(float(recent - base) * 100, 1), "short_ratio": round(float(sh_r / ft_r) * 100, 1)}


def apply_offex(item, ox):
    if not ox:
        return
    item["offex"] = ox
    quiet = lin(abs(item["metrics"]["ret10"]) / 100, 0.25, 0.07)
    bonus = CONFIG["offex_bonus"] * lin(ox["rise"], 2.0, 10.0) * quiet
    if bonus >= 1:
        item["score"] += bonus
        item["flags"].append("offex")
        item["reasons"].append(f"장외 거래 비중 {ox['base']:.0f}% → {ox['recent']:.0f}%")
    elif ox["rise"] <= -8:
        item["cautions"].append(f"장외 거래 비중 {ox['base']:.0f}% → {ox['recent']:.0f}%로 감소")


# --------------------------------------------------------------------------
# 3단계: SEC 공시
# --------------------------------------------------------------------------
OFFERING_FORMS = re.compile(r"^(424B\d|S-1(/A)?|F-1(/A)?|FWP)$")
SHELF_FORMS = re.compile(r"^(S-3(/A|ASR)?|F-3(/A|ASR)?)$")


class Sec:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"})
        self.cik = {}
        self.ok = True
        if not MK["us"]:            # 국내 공시(DART)는 아직 연결 전
            self.ok = False
            return
        try:
            r = self._get("https://www.sec.gov/files/company_tickers.json")
            self.cik = {v["ticker"].upper(): int(v["cik_str"]) for v in r.json().values()}
        except Exception as e:
            log(f"[3단계] SEC 종목 목록을 못 받음({e}) - 공시 확인 건너뜀")
            self.ok = False

    def _get(self, url):
        time.sleep(0.15)                     # SEC 요청 제한(초당 10회) 준수
        r = self.s.get(url, timeout=20)
        r.raise_for_status()
        return r

    def check(self, ticker, today):
        """반환: dict(offering, shelf, insider_buy, insider_usd, filings_url) 또는 None"""
        cik = self.cik.get(ticker.upper()) or self.cik.get(ticker.upper().replace(".", "-"))
        if not self.ok or not cik:
            return None
        try:
            rec = self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
        except Exception:
            return None
        out = {"offering": None, "shelf": None, "insider_buy": 0, "insider_usd": 0,
               "filings_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=&dateb=&owner=include&count=40"}
        form4_seen = 0
        for form, date, acc, doc in zip(rec["form"], rec["filingDate"], rec["accessionNumber"], rec["primaryDocument"]):
            age = (today - datetime.strptime(date, "%Y-%m-%d").date()).days
            if age > 180:
                break
            if OFFERING_FORMS.match(form) and age <= 45 and not out["offering"]:
                out["offering"] = {"form": form, "date": date}
            elif SHELF_FORMS.match(form) and not out["shelf"]:
                out["shelf"] = {"form": form, "date": date}
            elif form == "4" and age <= 45 and form4_seen < 6:
                form4_seen += 1
                usd = self._form4_purchase(cik, acc, doc)
                if usd > 0:
                    out["insider_buy"] += 1
                    out["insider_usd"] += usd
        out["insider_usd"] = round(out["insider_usd"])
        return out

    def _form4_purchase(self, cik, acc, doc):
        """Form 4 원본 XML에서 장내매수(코드 P) 금액 합계를 구한다."""
        try:
            xml_name = doc.split("/")[-1]                # 'xslF345X05/abc.xml' -> 'abc.xml'
            if not xml_name.endswith(".xml"):
                return 0
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{xml_name}"
            x = self._get(url).text
        except Exception:
            return 0
        total = 0.0
        for blk in re.findall(r"<nonDerivativeTransaction>.*?</nonDerivativeTransaction>", x, flags=re.S):
            if not re.search(r"<transactionCode>\s*P\s*</transactionCode>", blk):
                continue
            sh = re.search(r"<transactionShares>\s*<value>([\d.]+)", blk)
            px = re.search(r"<transactionPricePerShare>\s*<value>([\d.]+)", blk)
            if sh and px:
                total += float(sh.group(1)) * float(px.group(1))
        return total


def apply_sec(item, info):
    if not info:
        return
    item["sec"] = info
    if info["offering"]:
        item["score"] -= CONFIG["offering_penalty"]
        item["flags"].append("offering")
        item["cautions"].insert(0, f"최근 증자 공시 ({info['offering']['date']})")
    elif info["shelf"]:
        item["score"] -= CONFIG["shelf_penalty"]
        item["flags"].append("shelf")
        item["cautions"].insert(0, "언제든 증자 가능 (선반등록)")
    if info["insider_buy"]:
        item["score"] += CONFIG["insider_bonus"]
        item["flags"].append("insider")
        item["reasons"].insert(0, f"내부자가 직접 매수 {info['insider_buy']}건 (${info['insider_usd']:,})")


# --------------------------------------------------------------------------
# 4단계: 저장 + 성과 기록
# --------------------------------------------------------------------------
def build_item(row, d, sc):
    c = d["Close"].to_numpy(dtype=float)
    v = d["Volume"].to_numpy(dtype=float)
    flt = row.get("float_shares_outstanding")
    turnover = round(float(v[-10:].sum() / flt), 2) if flt else None   # 10일간 유통주식 회전 횟수
    tech = technicals(d)
    cautions = sc["cautions"] + tech.pop("cautions")
    return {
        "ticker": row["name"], "name": row.get("description") or "", "ysym": yahoo_symbol(row["name"]),
        "exchange": row.get("exchange"), "sector": row.get("sector"),
        "price": round(float(c[-1]), 4), "market_cap": row.get("market_cap_basic"),
        "float": flt, "turnover10": turnover,
        "score": sc["score"], "parts": sc["parts"], "metrics": sc["metrics"],
        "reasons": sc["reasons"], "cautions": cautions, "flags": sc["flags"], "tech": tech,
        "raw_score": round(sc["score"], 1), "streak": 1,
        # 앱의 상세 차트용: 최근 240거래일 봉 데이터 (120일선 계산을 위해 넉넉히)
        "bars": {
            "t": [x.strftime("%Y-%m-%d") for x in d.index[-240:]],
            "o": [round(float(x), 4) for x in d["Open"].to_numpy()[-240:]],
            "h": [round(float(x), 4) for x in d["High"].to_numpy()[-240:]],
            "l": [round(float(x), 4) for x in d["Low"].to_numpy()[-240:]],
            "c": [round(float(x), 4) for x in c[-240:]],
            "v": [int(x) for x in v[-240:]],
        },
    }


def update_history(results, bars, scan_date):
    path = DATA_DIR / "history.json"
    hist = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    hist = [e for e in hist if not e.get("demo")]
    today = datetime.strptime(scan_date, "%Y-%m-%d").date()

    # 새로 기록: 최근 15일 안에 이미 기록된 종목은 다시 넣지 않음(첫 신호일 유지)
    recent = {e["ticker"] for e in hist
              if (today - datetime.strptime(e["date"], "%Y-%m-%d").date()).days <= 15}
    recent = {(e["ticker"], e.get("kind", "accum")) for e in hist
              if (today - datetime.strptime(e["date"], "%Y-%m-%d").date()).days <= 15}
    added = 0
    picks = [(it, "accum", it["score"]) for it in sorted(results, key=lambda x: -x["score"])
             if "accum" in it.get("lists", ["accum"]) and it["score"] >= CONFIG["history_min_score"]][: CONFIG["history_top"]]
    picks += [(it, "pre", it["pre"]["pct"]) for it in sorted([x for x in results if x.get("pre") and "pre" in x.get("lists", [])],
                                                             key=lambda x: -x["pre"]["prob"])
              if it["pre"]["pct"] >= CONFIG["pre_history_pct"]][: CONFIG["history_top"]]
    for it, kind, val in picks:
        if (it["ticker"], kind) in recent or "offering" in it["flags"]:
            continue
        hist.append({"date": scan_date, "ticker": it["ticker"], "name": it["name"], "kind": kind,
                     "score": val, "entry": it["price"],
                     "last": it["price"], "ret": 0.0, "max_ret": 0.0, "min_ret": 0.0, "days": 0})
        added += 1

    # 수익률 갱신
    for e in hist:
        d0 = datetime.strptime(e["date"], "%Y-%m-%d").date()
        if (today - d0).days > CONFIG["history_track_days"] or e["ticker"] not in bars:
            continue
        d = bars[e["ticker"]]
        after = d[d.index.date > d0]
        if after.empty:
            continue
        e["last"] = round(float(after["Close"].iloc[-1]), 4)
        e["ret"] = round((e["last"] / e["entry"] - 1) * 100, 1)
        e["max_ret"] = round((float(after["High"].max()) / e["entry"] - 1) * 100, 1)
        e["min_ret"] = round((float(after["Low"].min()) / e["entry"] - 1) * 100, 1)
        e["days"] = int(len(after))

    hist = hist[-1500:]
    path.write_text(json.dumps(hist, ensure_ascii=False), encoding="utf-8")
    log(f"[4단계] 성과 기록 {added}개 추가 (총 {len(hist)}개)")


def history_tickers(today):
    path = DATA_DIR / "history.json"
    if not path.exists():
        return []
    out = set()
    for e in json.loads(path.read_text(encoding="utf-8")):
        if e.get("demo"):
            continue
        if (today - datetime.strptime(e["date"], "%Y-%m-%d").date()).days <= CONFIG["history_track_days"]:
            out.add(e["ticker"])
    return sorted(out)


def add_ownership(results, stats):
    """주식 구조: 전체 주식 수(스크리너), 내부자·기관 보유 비율(야후). 못 받은 항목은 비워 둔다."""
    try:
        field = next(iter(tv_probe(["total_shares_outstanding", "total_shares_outstanding_current",
                                    "total_shares_outstanding_fundamental"])), None)
        stats["shares_field"] = field
        if field:
            rows = tv_scan(["name", field], [{"left": "type", "operation": "equal", "right": "stock"},
                                             *ex_filter(),
                                             {"left": "market_cap_basic", "operation": "in_range",
                                              "right": [CONFIG["min_market_cap"], CONFIG["max_market_cap"]]}])
            sh = {r["name"]: r[field] for r in rows if r.get(field)}
            for it in results:
                if sh.get(it["ticker"]):
                    it["shares"] = float(sh[it["ticker"]])
    except Exception as e:
        stats["shares_err"] = str(e)[:150]
    ok = 0
    try:
        import yfinance as yf
        for it in results:
            try:
                mh = yf.Ticker(yahoo_symbol(it["ticker"])).major_holders
                vals = {}
                if mh is not None and len(mh):
                    if "Value" in mh.columns:                       # 새 형식: 항목 이름이 색인, 값은 0~1
                        for k, v in mh["Value"].items():
                            vals[str(k)] = float(v) * 100
                    else:                                           # 옛 형식: ['12.3%', '% of Shares Held by All Insider']
                        for a, b in mh.itertuples(index=False):
                            key = "insidersPercentHeld" if "Insider" in str(b) else \
                                  "institutionsPercentHeld" if "Institutions" in str(b) and "Float" not in str(b) else None
                            if key:
                                vals[key] = float(str(a).replace("%", ""))
                h = {"insider": vals.get("insidersPercentHeld"), "inst": vals.get("institutionsPercentHeld")}
                if h["insider"] is not None or h["inst"] is not None:
                    it["holders"] = {k: (round(v, 1) if v is not None else None) for k, v in h.items()}
                    ok += 1
            except Exception as e:
                stats.setdefault("holders_err", str(e)[:150])
            time.sleep(0.2)
    except Exception as e:
        stats["holders_err"] = str(e)[:150]
    stats["holders_ok"] = ok
    log(f"[주식 구조] 전체 주식 수 {sum(1 for it in results if it.get('shares'))}개, 보유 비율 {ok}개")


def read_json(name):
    p = DATA_DIR / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def save_latest(results, scan_date, stats, demo=False, model=None):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scan_date": scan_date, "demo": demo, "stats": stats,
        "weights": CONFIG["weights"], "results": results,
        "model": ({k: model[k] for k in ("definition", "horizon", "base", "grades", "generated_at", "exit_rules") if k in model} if model else None),
    }
    (DATA_DIR / "latest.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def run():
    load_tuned_weights()
    universe = stage1_universe()
    rows = stage1_prefilter(universe)
    if not rows:
        raise RuntimeError("후보가 0개입니다 (스크리너 응답 확인 필요)")
    by_ticker = {r["name"]: r for r in rows}
    today = datetime.now(timezone.utc).date()
    model = read_json("model.json")
    all_rows = {}
    if model:        # 급등 전조 점수는 거래량 증가 여부와 상관없이 소형주 전체에 매긴다
        all_rows = {r["name"]: r for r in universe
                    if r.get("name") and "/" not in r["name"] and not is_spac(r)
                    and (r.get("average_volume_10d_calc") or 0) * (r.get("close") or 0) >= CONFIG["min_dollar_volume"]}
    extra = [t for t in list(all_rows) + history_tickers(today) if t not in by_ticker]
    bars = fetch_bars(list(by_ticker) + list(dict.fromkeys(extra)))
    if len([t for t in by_ticker if t in bars]) < max(5, len(by_ticker) // 10):
        raise RuntimeError("일봉 데이터를 거의 받지 못했습니다 (Yahoo 일시 차단 가능) - 이전 결과를 유지합니다")

    scan_date = max(bars[t].index[-1] for t in bars).strftime("%Y-%m-%d")
    items = []
    for t, row in by_ticker.items():
        if t not in bars:
            continue
        d = bars[t]
        if d.index[-1].strftime("%Y-%m-%d") != scan_date:   # 거래정지 등으로 최신 봉이 없는 종목 제외
            continue
        try:
            sc = accumulation_score(d)
            if sc["metrics"]["range60"] < CONFIG["min_daily_range"]:
                continue
            items.append(build_item(row, d, sc))
        except Exception as e:
            log(f"  {t}: 점수 계산 실패 ({e})")
    # 소형주 지수(IWM) 대비 강도: 시장이 빠질 때 버티는 종목인지
    try:
        iwm = fetch_bars(["IWM"]).get("IWM") if MK["us"] else None
        iwm20 = (float(iwm["Close"].iloc[-1]) / float(iwm["Close"].iloc[-21]) - 1) * 100 if iwm is not None else None
    except Exception:
        iwm20 = None
    # 장외 거래 비중 (FINRA)
    last_days = sorted({x.strftime("%Y%m%d") for t in by_ticker if t in bars for x in bars[t].index[-CONFIG["offex_days"]:]})
    finra = finra_load(last_days[-CONFIG["offex_days"]:], [it["ticker"] for it in items])
    for it in items:
        if iwm20 is not None:
            rel = round(it["metrics"]["ret20"] - iwm20, 1)
            it["metrics"]["rel20"] = rel
            if rel >= 8:
                it["reasons"].append(f"시장보다 {rel:+.0f}%p 강함")
            elif rel <= -10:
                it["cautions"].append(f"시장보다 {rel:+.0f}%p 약함")
        d = bars[it["ticker"]]
        apply_offex(it, offex_metrics(d, len(d) - 1, it["ticker"], finra))
    items.sort(key=lambda x: x["score"], reverse=True)
    log(f"[2단계] 점수 계산 {len(items)}개")

    # ---- 급등 전조 점수: 소형주 전체에 매기고 상위만 목록에 추가
    pre_items = []
    if model:
        have = {it["ticker"]: it for it in items}
        scored = []
        for t, row in {**all_rows, **by_ticker}.items():
            d = bars.get(t)
            if d is None or len(d) < 135 or d.index[-1].strftime("%Y-%m-%d") != scan_date:
                continue
            pr = precursor(model, d)
            if pr:
                scored.append((t, row, pr))
        log(f"[전조] 소형주 {len(scored)}개에 급등 전조 점수 계산")
        # 검색용 색인: 목록에 안 뜬 종목도 앱에서 찾아볼 수 있게, 전 종목의 요약을 가볍게 저장 (차트 봉은 빼고 종가 60개만)
        index = []
        for t, row, pr in scored:
            try:
                d = bars[t]
                sc_ = accumulation_score(d)
                te_ = technicals(d)
                c_ = d["Close"].to_numpy(dtype=float)
                index.append({
                    "t": t, "n": row.get("description") or "", "y": yahoo_symbol(t), "x": row.get("exchange"),
                    "p": round(float(c_[-1]), 4), "c": sc_["metrics"]["day_chg"], "cap": row.get("market_cap_basic"),
                    "pct": pr["pct"], "g": pr["grade"], "rj": pr["recent_jump"], "dr": pr["drivers"][:3],
                    "tm": te_["timing"], "al": te_["vals"]["alignment"], "rsi": te_["vals"]["rsi"], "v20": te_["vals"]["vs_ma20"],
                    "hi": te_["vals"]["to_high20"], "vr": sc_["metrics"]["vol_ratio"], "r20": sc_["metrics"]["ret20"],
                    "atr": te_["vals"]["atr_pct"], "dv": sc_["metrics"]["dollar10"], "ok": [x["key"] for x in te_["checks"] if x["ok"]],
                    "good": sc_["reasons"][:3], "bad": (sc_["cautions"] + te_["cautions"])[:3],
                    "cl": [float(f"{x:.4g}") for x in c_[-60:]],
                })
            except Exception:
                continue
        (DATA_DIR / "index.json").write_text(json.dumps({"scan_date": scan_date, "items": index}, ensure_ascii=False,
                                                        separators=(",", ":")), encoding="utf-8")
        log(f"[검색] 색인 {len(index)}개 저장")
        for t, row, pr in scored:
            if t in have:
                have[t]["pre"] = pr
        # 최근 5일 안에 이미 급등한 종목은 '뉴스 전'이 아니므로 목록에서 뺀다 (모델도 그런 날은 빼고 만들었다)
        top = sorted([x for x in scored if x[2]["pct"] >= CONFIG["pre_show_pct"] and not x[2]["recent_jump"]],
                     key=lambda x: -x[2]["prob"])
        for t, row, pr in top[: CONFIG["pre_max_results"]]:
            if t in have:
                pre_items.append(have[t])
                continue
            try:
                it = build_item(row, bars[t], accumulation_score(bars[t]))
            except Exception:
                continue
            it["pre"] = pr
            if iwm20 is not None:
                it["metrics"]["rel20"] = round(it["metrics"]["ret20"] - iwm20, 1)
            pre_items.append(it)
        extra_new = [it for it in pre_items if it["ticker"] not in have]
        if extra_new:
            fin2 = finra_load(last_days[-CONFIG["offex_days"]:], [it["ticker"] for it in extra_new])
            for it in extra_new:
                d = bars[it["ticker"]]
                ox = offex_metrics(d, len(d) - 1, it["ticker"], fin2)
                if ox:
                    it["offex"] = ox

    sec = Sec()
    scan_day = datetime.strptime(scan_date, "%Y-%m-%d").date()
    sec_targets = items[: CONFIG["sec_check_top"]]
    sec_targets += [it for it in pre_items[:25] if it not in sec_targets]
    for it in sec_targets:
        apply_sec(it, sec.check(it["ticker"], scan_day))
    for it in items + [x for x in pre_items if x not in items]:
        it["score"] = int(round(float(np.clip(it["score"], 0, 100))))
    items.sort(key=lambda x: x["score"], reverse=True)
    results = [it for it in items if it["score"] >= CONFIG["min_score"]][: CONFIG["max_results"]]
    for it in results:
        it["lists"] = ["accum"]
    for it in pre_items:                      # 전조 상위 종목을 합침 (양쪽에 다 있으면 표시만 추가)
        if it in results:
            it["lists"].append("pre")
        else:
            it["lists"] = ["pre"]
            results.append(it)

    # 연속 포착 일수: 어제도 목록에 있었으면 +1 (며칠째 같은 신호가 유지되는지)
    prev = read_json("latest.json") or {}
    if not prev.get("demo"):
        prev_streak = {x["ticker"]: x.get("streak", 1) for x in prev.get("results", [])}
        same_day = prev.get("scan_date") == scan_date
        for it in results:
            if it["ticker"] in prev_streak:
                it["streak"] = prev_streak[it["ticker"]] + (0 if same_day else 1)
    for f in ("live.json", "backtest.json"):          # 샘플 파일이 남아 있으면 제거
        if (read_json(f) or {}).get("demo"):
            (DATA_DIR / f).unlink()

    stats = {"universe": len(universe), "candidates": len(rows), "scored": len(items), "shown": len(results)}
    add_ownership(results, stats)
    save_latest(results, scan_date, stats, model=model)
    try:
        run_short()
    except Exception as e:
        log(f"공매도 자료 실패: {e}")
    update_history(results, bars, scan_date)
    log(f"완료: {scan_date} 기준 {len(results)}개 저장")
    for it in results[:10]:
        log(f"  {it['ticker']:<6} {it['score']:>3}점  {'; '.join(it['reasons'][:1])}")


# --------------------------------------------------------------------------
# 장중 실시간 스캔 (가벼움: 스크리너 요청 1번)
# --------------------------------------------------------------------------
ET = ZoneInfo("America/New_York")      # set_market()이 시장의 시간대로 바꾼다
# 미국 정규장에서 시간이 지남에 따라 하루 거래량의 몇 %가 체결되는지 (장 초반·막판에 몰리는 U자형, 근사치)
VOLUME_CURVE = [(0, 0.0), (15, 0.07), (30, 0.12), (60, 0.20), (120, 0.33), (180, 0.43),
                (240, 0.52), (300, 0.62), (360, 0.78), (390, 1.0)]


def session_fraction(minutes):
    xs, ys = zip(*VOLUME_CURVE)
    return float(np.interp(minutes, xs, ys))


def live_snapshot(rows, minutes, now_et, demo=False):
    """스크리너 행들 + 장 시작 후 경과 분 -> live.json 내용"""
    frac = max(session_fraction(minutes), 0.01)
    latest = read_json("latest.json") or {}
    accum = {x["ticker"]: x["score"] for x in latest.get("results", [])}
    lo, hi = CONFIG["live_hot_change"]
    quotes, hot, gainers, volsum = {}, [], [], 0
    for r in rows:
        t, price, vol = r.get("name"), r.get("close"), r.get("volume") or 0
        avg, chg = r.get("average_volume_10d_calc") or 0, r.get("change")
        if not t or not price or not avg or chg is None or is_spac(r):
            continue
        volsum += int(vol)
        pace = vol / (avg * frac)          # 시간대 보정 거래량 배수: 이 속도면 평소 하루의 몇 배
        q = {"price": round(price, 4), "chg": round(chg, 2), "vol": int(vol), "pace": round(pace, 1)}
        if t in accum:
            q["ignite"] = bool(pace >= CONFIG["live_ignite_rvol"])
            quotes[t] = q
        if chg >= CONFIG["live_gainer_change"] and vol * price >= CONFIG["live_min_dollar"]:
            gainers.append({"ticker": t, "name": r.get("description") or "", "exchange": r.get("exchange"),
                            "market_cap": r.get("market_cap_basic"), "float": r.get("float_shares_outstanding"),
                            "accum_score": accum.get(t), **q})
        pegged = MK["us"] and 9.5 <= price <= 12 and abs(chg) < 0.5      # 10달러 근처에 묶여 거의 안 움직임: SPAC일 가능성이 높음
        if (pace >= CONFIG["live_hot_rvol"] and lo <= chg <= hi and not pegged
                and vol * price >= CONFIG["live_min_dollar"]):
            hot.append({"ticker": t, "name": r.get("description") or "", "exchange": r.get("exchange"),
                        "market_cap": r.get("market_cap_basic"), "float": r.get("float_shares_outstanding"),
                        "accum_score": accum.get(t), **q})
    # 매집 후보에 이미 올라 있는 종목을 맨 위로, 그다음 거래량 배수 순
    hot.sort(key=lambda x: (x["accum_score"] is None, -x["pace"]))
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "et_time": now_et.strftime("%H:%M"), "minutes": minutes, "session_pct": round(frac * 100),
            "early": minutes < 30, "demo": demo, "volsum": volsum, "quotes": quotes, "hot": hot[:50],
            "gainers": sorted(gainers, key=lambda x: -x["chg"])[:25]}


def live_details(snap, minutes, now_et, dbg=None):
    """실시간 목록 상위 종목을 급등 탭과 같은 방식으로 분석한다.
    오늘 봉은 아직 끝나지 않았으므로, 거래량을 '이 속도로 장 끝까지 가면'으로 늘려서 계산한다(추정)."""
    model = read_json("model.json")
    latest = {x["ticker"] for x in (read_json("latest.json") or {}).get("results", [])}
    targets = [h for h in snap["hot"] if h["ticker"] not in latest][: CONFIG["live_detail_max"]]
    seen = {h["ticker"] for h in targets}
    targets += [g for g in snap.get("gainers", []) if g["ticker"] not in latest and g["ticker"] not in seen][:10]
    dbg = dbg if dbg is not None else {}
    dbg.update({"model": bool(model), "targets": len(targets), "skips": []})
    if not model or not targets:
        return {}
    frac = max(session_fraction(minutes), 0.05)
    bars = fetch_bars([h["ticker"] for h in targets], keep_today=True)
    dbg["bars"] = len(bars)
    sec = Sec()
    out = {}
    for h in targets:
        d = bars.get(h["ticker"])
        if d is None or len(d) < 135:
            dbg["skips"].append(f"{h['ticker']}: 일봉 {0 if d is None else len(d)}개")
            continue
        d = d.copy()
        d["Volume"] = d["Volume"].astype(float)
        if d.index[-1].date() == now_et.date():
            d.iloc[-1, d.columns.get_loc("Volume")] = float(d["Volume"].iloc[-1]) / frac
        try:
            row = {"name": h["ticker"], "description": h["name"], "exchange": h.get("exchange"),
                   "market_cap_basic": h.get("market_cap"), "float_shares_outstanding": h.get("float")}
            it = build_item(row, d, accumulation_score(d))
            pr = precursor(model, d)
        except Exception as e:
            dbg["skips"].append(f"{h['ticker']}: {type(e).__name__} {e}"[:120])
            continue
        if not pr:
            dbg["skips"].append(f"{h['ticker']}: 변동폭 기준 미달")
            continue
        pr["drivers"] = [x.replace("어제 거래", "오늘 거래") for x in pr["drivers"]]   # 장중에는 마지막 봉이 오늘
        it["pre"], it["est"], it["lists"] = pr, True, ["live"]
        apply_sec(it, sec.check(h["ticker"], now_et.date()))
        it["score"] = int(round(float(np.clip(it["score"], 0, 100))))
        for k in it["bars"]:
            it["bars"][k] = it["bars"][k][-130:]
        out[h["ticker"]] = it
    log(f"실시간 상세 분석 {len(out)}개")
    return out


def run_live(force=False):
    now = datetime.now(ET)
    minutes = (now.hour * 60 + now.minute) - (MK["open"][0] * 60 + MK["open"][1])
    if not force and (now.weekday() >= 5 or minutes < 10 or minutes > 400):
        log(f"미국 정규장 시간이 아님 (뉴욕 {now:%a %H:%M}) - 건너뜀")
        return
    minutes = int(np.clip(minutes, 1, 390))
    rows = stage1_universe()
    snap = live_snapshot(rows, minutes, now)
    prev = read_json("live.json") or {}
    if not force and not prev.get("demo") and prev.get("volsum") == snap["volsum"]:
        log("직전 갱신과 거래량이 똑같음 (휴장일이거나 데이터가 멈춤) - 저장하지 않음")
        return
    dbg = {}
    try:
        snap["details"] = live_details(snap, minutes, now, dbg)
    except Exception:
        import traceback
        dbg["error"] = traceback.format_exc()[-800:]
        log(f"실시간 상세 분석 실패: {dbg['error']}")
        snap["details"] = {}
    snap["details_debug"] = dbg
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "live.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    try:
        last = (read_json("short.json") or {}).get("generated_at") or ""
        if MK["us"] and last < (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat(timespec="seconds"):
            run_short()
    except Exception as e:
        log(f"공매도 자료 실패: {e}")
    ign = [t for t, q in snap["quotes"].items() if q.get("ignite")]
    log(f"실시간: 뉴욕 {snap['et_time']} · 지금 터지는 종목 {len(snap['hot'])}개 · 매집 후보 중 점화 {len(ign)}개 {ign[:8]}")


# --------------------------------------------------------------------------
# 과거 검증: 같은 점수 공식을 과거 날짜에 적용하고, 그 뒤 실제 주가를 집계
# --------------------------------------------------------------------------
BUCKETS = [("70점 이상", 70, 101), ("50~69점", 50, 70), ("30~49점", 30, 50), ("30점 미만", 0, 30)]


def backtest_stats(bars, step=2, finra=None):
    """과거 매일에 점수 공식을 적용 -> (1) 가중치 자동 조정 (2) 점수대별 실제 결과 집계"""
    H = CONFIG["backtest_horizon"]
    lo, hi = CONFIG["perf_1m_range"]
    keys = list(CONFIG["weights"])
    rec = []        # 지표 6개, 감점 배수, 10일 뒤 수익률, 10일 내 최고, 최저, 후보 여부, 기술적 위치, 날짜
    for t, d in bars.items():
        c, h, l = (d[k].to_numpy(dtype=float) for k in ["Close", "High", "Low"])
        for i in range(130, len(d) - H, step):
            try:
                sc = accumulation_score(d.iloc[i - 79:i + 1])
                timing = technicals(d.iloc[max(0, i - 249):i + 1])["timing"]
            except Exception:
                continue
            m, e = sc["metrics"], c[i]
            if m["range60"] < CONFIG["min_daily_range"]:
                continue
            is_cand = m["vol_ratio"] >= CONFIG["min_volume_ramp"] and lo <= m["ret20"] <= hi
            rec.append([sc["parts"][k] for k in keys]
                       + [0.6 if "already_moved" in sc["flags"] else 1.0,
                          c[i + H] / e - 1, h[i + 1:i + H + 1].max() / e - 1, l[i + 1:i + H + 1].min() / e - 1,
                          is_cand, timing, d.index[i].toordinal(),
                          (offex_metrics(d, i, t, finra) or {}).get("rise", np.nan)])
    if not rec:
        return None
    a = np.array(rec, dtype=float)
    P, PEN, RET, MAX, MIN, CAND, TIM, DAY = a[:, :6], a[:, 6], a[:, 7], a[:, 8], a[:, 9], a[:, 10], a[:, 11], a[:, 12]
    OFX = a[:, 13]

    def summarize(mask):
        if mask.sum() == 0:
            return None
        return {"n": int(mask.sum()), "avg": round(float(RET[mask].mean() * 100), 1),
                "median": round(float(np.median(RET[mask]) * 100), 1),
                "win": round(float((RET[mask] > 0).mean() * 100)),
                "spike20": round(float((MAX[mask] >= 0.20).mean() * 100), 1),
                "drop15": round(float((MIN[mask] <= -0.15).mean() * 100), 1)}

    # ---- 가중치 자동 조정
    # 앞쪽 65% 기간에서 가장 잘 맞는 가중치를 찾고, 그 가중치가 '보지 않은' 뒤쪽 35% 기간에서도
    # 기본값보다 나을 때만 채택한다 (과거에만 우연히 맞는 숫자를 고르는 것을 막기 위함).
    cand = CAND == 1
    cut = np.quantile(DAY[cand], 0.65) if cand.sum() else 0
    train, test = cand & (DAY <= cut), cand & (DAY > cut)
    w_default = np.array([CONFIG["weights"][k] for k in keys], dtype=float)

    def top_quality(w, mask):
        """이 가중치로 점수를 매겼을 때 상위 10% 신호의 품질: 급등 비율 + 평균 수익률 − 급락 비율"""
        sc_ = (P[mask] @ w) * PEN[mask]
        top = sc_ >= np.quantile(sc_, 0.90)
        if top.sum() < 20:
            return None, 0
        q = (MAX[mask][top] >= 0.20).mean() + 0.5 * RET[mask][top].mean() - 0.5 * (MIN[mask][top] <= -0.15).mean()
        return float(q), int(top.sum())

    tune = {"adopted": False, "weights": dict(zip(keys, map(int, w_default))), "default": dict(zip(keys, map(int, w_default)))}
    q_def_train, _ = top_quality(w_default, train) if train.sum() > 200 else (None, 0)
    q_def_test, n_test = top_quality(w_default, test) if test.sum() > 200 else (None, 0)
    if q_def_train is None or q_def_test is None:
        tune["reason"] = "신호 수가 부족해 조정하지 않고 기본 가중치를 유지합니다."
    else:
        rng = np.random.default_rng(0)
        best_w, best_q = w_default, q_def_train
        for _ in range(3000):
            w = np.clip(rng.dirichlet(np.ones(6) * 2) * 100, 5, 40)
            w = np.round(w / w.sum() * 100)
            q, _n = top_quality(w, train)
            if q is not None and q > best_q:
                best_w, best_q = w, q
        q_new_test, _ = top_quality(best_w, test)
        better = q_new_test is not None and q_new_test > q_def_test + 0.01
        tune.update({"adopted": bool(better), "tested": dict(zip(keys, map(int, best_w))),
                     "train": {"default": round(q_def_train * 100, 1), "tuned": round(best_q * 100, 1)},
                     "test": {"default": round(q_def_test * 100, 1), "tuned": round((q_new_test or 0) * 100, 1), "n": n_test}})
        if better:
            best_w[np.argmax(best_w)] += 100 - best_w.sum()        # 반올림 오차 보정: 합 100
            tune["weights"] = dict(zip(keys, map(int, best_w)))
            tune["reason"] = "새 가중치가 검증 기간(조정에 쓰지 않은 최근 구간)에서도 기본값보다 좋아서 채택했습니다."
        else:
            tune["reason"] = "더 나아 보이는 가중치를 찾았지만 검증 기간에서는 기본값보다 낫지 않아, 기본 가중치를 유지합니다."

    w_final = np.array([tune["weights"][k] for k in keys], dtype=float)
    SCORE = (P @ w_final) * PEN
    rows = [{"label": lab, **s} for lab, lo_s, hi_s in BUCKETS
            if (s := summarize(cand & (SCORE >= lo_s) & (SCORE < hi_s)))]
    strong = cand & (SCORE >= 50)
    split = [{"label": lab, **s_} for lab, m_ in (("50점 이상 · 기술적 위치 6개 이상", strong & (TIM >= 6)),
                                                 ("50점 이상 · 기술적 위치 5개 이하", strong & (TIM < 6)))
             if (s_ := summarize(m_))]
    has = cand & (SCORE >= 30) & ~np.isnan(OFX)
    ofx_split = [{"label": lab, **s_} for lab, m_ in (("30점 이상 · 장외 비중 3%p 이상 증가", has & (OFX >= 3)),
                                                     ("30점 이상 · 장외 비중 그대로거나 감소", has & (OFX < 3)))
                 if (s_ := summarize(m_))]
    return {"horizon": H, "tickers": len(bars), "baseline": summarize(np.ones(len(a), dtype=bool)),
            "buckets": rows, "timing_split": split, "offex_split": ofx_split, "tune": tune}


def load_tuned_weights():
    """과거 검증에서 채택된 가중치가 있으면 그것을 사용"""
    t = read_json("tuned.json")
    if t and t.get("adopted") and set(t.get("weights", {})) == set(CONFIG["weights"]):
        CONFIG["weights"] = {k: t["weights"][k] for k in CONFIG["weights"]}
        log(f"자동 조정된 가중치 사용: {CONFIG['weights']}")


def run_backtest():
    rows = [r for r in stage1_universe()
            if r.get("name") and "/" not in r["name"] and not is_spac(r)
            and (r.get("average_volume_10d_calc") or 0) * (r.get("close") or 0) >= CONFIG["min_dollar_volume"]]
    random.Random(datetime.now(timezone.utc).strftime("%G-%V")).shuffle(rows)   # 주마다 다른 표본
    tickers = [r["name"] for r in rows[: CONFIG["backtest_sample"]]]
    bars = fetch_bars(tickers, period="2y")
    # 장외 비중은 최근 100거래일만 받아서(파일이 커서) 그 구간의 신호에 대해서만 따로 비교
    days = sorted({x.strftime("%Y%m%d") for d in bars.values() for x in d.index[-100:]})[-100:]
    st = backtest_stats(bars, finra=finra_load(days, list(bars)))
    if not st or st["tickers"] < 30:
        raise RuntimeError("검증에 쓸 일봉이 부족합니다")
    first = min(d.index[130] for d in bars.values() if len(d) > 130).strftime("%Y-%m-%d")
    last = max(d.index[-1] for d in bars.values()).strftime("%Y-%m-%d")
    st.update({"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "from": first, "to": last, "demo": False})
    (DATA_DIR / "backtest.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    (DATA_DIR / "tuned.json").write_text(json.dumps(st["tune"], ensure_ascii=False), encoding="utf-8")
    log(f"가중치 자동 조정: {st['tune']['reason']} -> {st['tune']['weights']}")
    log(f"과거 검증 완료: {st['tickers']}종목, {first}~{last}")
    log(f"  전체(비교 기준): {st['baseline']}")
    for b in st["buckets"]:
        log(f"  {b['label']}: {b}")


# --------------------------------------------------------------------------
# 연구: '뉴스/공시성 급등일' 직전에 실제로 어떤 특징이 있었나
#   급등일 = 하루에 종가 +15% 이상 오르고 거래량이 20일 평균의 3배 이상인 날 (뉴스·공시가 터진 날로 간주)
#   목표   = 오늘 종가에 사면, 앞으로 10거래일 안에 그런 날이 오는가
#   매매 가정 = 급등일 종가에 팔고, 10일 안에 급등일이 없으면 10일째 종가에 판다
# --------------------------------------------------------------------------
JUMP_RET, JUMP_VOL, R_H = 0.15, 3.0, 10


def research_features(d, i):
    """i번째 봉까지의 정보만으로 만든 특징들"""
    w = d.iloc[max(0, i - 249):i + 1]
    sc = accumulation_score(w.iloc[-80:])
    tv = technicals(w)["vals"]
    m, p = sc["metrics"], sc["parts"]
    c, v, h = (w[k].to_numpy(dtype=float) for k in ["Close", "Volume", "High"])
    dr = c[1:] / c[:-1] - 1
    base = v[-60:-10].mean()
    return {
        "매집점수(현재 공식)": sc["score"],
        "10일 거래량/평소": m["vol_ratio"], "5일 거래량/평소": v[-5:].mean() / base,
        "10일 중 최대 하루 거래량 배수": v[-10:].max() / base, "거래량 많은 날 수(10일)": m["busy_days"],
        "5일 등락%": (c[-1] / c[-6] - 1) * 100, "10일 등락%": m["ret10"], "20일 등락%": m["ret20"],
        "60일 등락%": (c[-1] / c[-61] - 1) * 100,
        "OBV 순매수 비중": m["obv_norm"], "CMF": m["cmf"], "상승/하락 거래량": min(m["updown"], 6),
        "대량일 종가 위치": p["clv"], "저점 유지": p["support"],
        "RSI": tv["rsi"], "20일선 대비%": tv["vs_ma20"], "60일선 대비%": tv["vs_ma60"] or 0.0,
        "20일선 기울기%": tv["ma20_slope"], "볼린저 폭 순위%": tv["bb_width_pct"],
        "20일 고점까지%": tv["to_high20"], "120일 고점 대비%": (c[-1] / h[-120:].max() - 1) * 100,
        "위쪽 매물%": tv["overhead"], "매집단가 대비%": tv["vs_avwap20"],
        "하루 변동폭 ATR%": tv["atr_pct"], "60일 평균 변동폭%": m["range60"],
        "주가(로그)": float(np.log10(c[-1])), "거래대금(로그)": float(np.log10(max(m["dollar10"], 1))),
        "최근 120일 급등일 횟수": int((dr[-120:] >= JUMP_RET).sum()),
        "전날 거래량/평소": float(min(v[-1] / max(v[-21:-1].mean(), 1), 20)), "전날 등락%": float(dr[-1] * 100),
        "최근 3일 조용한 대량거래일": float(((v[-3:] / max(v[-23:-3].mean(), 1) >= 2) & (abs(dr[-3:]) <= 0.05)).any()),
        "기술적 위치 개수": 0,   # 아래에서 채움
    }


def run_research():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rows = [r for r in stage1_universe()
            if r.get("name") and "/" not in r["name"] and not is_spac(r)
            and (r.get("average_volume_10d_calc") or 0) * (r.get("close") or 0) >= CONFIG["min_dollar_volume"]]
    random.Random(42).shuffle(rows)
    bars = fetch_bars([r["name"] for r in rows[:700]], period="2y")

    X, Y, RET, DD, DAY, names = [], [], [], [], [], None
    PATH, JK = [], []                       # 매도 규칙 검증용: 이후 10일의 시/고/저/종(매수가 대비), 급등일 위치
    for t, d in bars.items():
        o, hh, c, l, v = (d[k].to_numpy(dtype=float) for k in ["Open", "High", "Close", "Low", "Volume"])
        drt = np.zeros(len(c)); drt[1:] = c[1:] / c[:-1] - 1
        for i in range(130, len(d) - R_H, 3):
            if (drt[i - 4:i + 1] >= JUMP_RET).any():
                continue
            try:
                f = research_features(d, i)
            except Exception:
                continue
            if f["60일 평균 변동폭%"] < CONFIG["min_daily_range"] or c[i] < CONFIG["min_price"] or f["거래대금(로그)"] < np.log10(CONFIG["min_dollar_volume"]):
                continue
            vavg = v[i - 19:i + 1].mean()
            jump = next((j for j in range(i + 1, i + R_H + 1)
                         if c[j] / c[j - 1] - 1 >= JUMP_RET and v[j] >= JUMP_VOL * vavg), None)
            exit_j = jump or i + R_H
            names = names or list(f)
            X.append([f[k] for k in names]); Y.append(1 if jump else 0)
            RET.append(c[exit_j] / c[i] - 1); DD.append(l[i + 1:exit_j + 1].min() / c[i] - 1); DAY.append(d.index[i].toordinal())
            sl = slice(i + 1, i + R_H + 1)
            PATH.append(np.stack([o[sl], hh[sl], l[sl], c[sl]]) / c[i]); JK.append((jump - i - 1) if jump else -1)
    X, Y, RET, DD, DAY = np.array(X, float), np.array(Y), np.array(RET), np.array(DD), np.array(DAY)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    keep = [k for k in names if k != "기술적 위치 개수"]
    X = X[:, [names.index(k) for k in keep]]; names = keep
    cut = np.quantile(DAY, 0.65)
    tr, te = DAY <= cut, DAY > cut

    def stat(mask):
        return {"n": int(mask.sum()), "event": round(float(Y[mask].mean() * 100), 1),
                "avg": round(float(RET[mask].mean() * 100), 2), "median": round(float(np.median(RET[mask]) * 100), 2),
                "win": round(float((RET[mask] > 0).mean() * 100)), "dd15": round(float((DD[mask] <= -0.15).mean() * 100), 1)}

    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tickers": len(bars),
           "samples": int(len(Y)), "definition": f"급등일=하루 +{JUMP_RET:.0%} 이상 & 거래량 {JUMP_VOL:.0f}배 이상, {R_H}거래일 내",
           "all": stat(np.ones(len(Y), bool)), "train": stat(tr), "test": stat(te)}

    # 1) 특징별 5분위: 전체, 그리고 변동성(ATR) 3등분 안에서 본 평균 (변동성이 큰 종목이 원래 잘 튀는 효과를 걷어냄)
    atr = X[:, names.index("하루 변동폭 ATR%")]
    terc = np.digitize(atr, np.quantile(atr, [1 / 3, 2 / 3]))
    feats = []
    for j, k in enumerate(names):
        q = np.quantile(X[:, j], [0.2, 0.4, 0.6, 0.8])
        b = np.digitize(X[:, j], q)
        ev = [round(float(Y[b == g].mean() * 100), 1) if (b == g).sum() else None for g in range(5)]
        rt = [round(float(RET[b == g].mean() * 100), 2) if (b == g).sum() else None for g in range(5)]
        adj = []
        for g in range(5):
            xs = [Y[(b == g) & (terc == z)].mean() for z in range(3) if ((b == g) & (terc == z)).sum() > 50]
            adj.append(round(float(np.mean(xs) * 100), 1) if xs else None)
        feats.append({"name": k, "cuts": [round(float(x), 2) for x in q], "event": ev, "event_vol_adj": adj, "ret": rt})
    out["features"] = feats

    # 2) 모델: 앞 65% 기간으로 학습, 뒤 35% 기간으로 검증
    lo_, hi_ = np.quantile(X[tr], 0.01, axis=0), np.quantile(X[tr], 0.99, axis=0)
    Z = np.clip(X, lo_, hi_)
    mu, sd = Z[tr].mean(axis=0), Z[tr].std(axis=0) + 1e-9
    Z = (Z - mu) / sd

    def evaluate(score, label):
        res = {"label": label, "auc": round(float(roc_auc_score(Y[te], score[te])), 3)}
        for name_, q_ in (("top10", 0.90), ("top5", 0.95), ("top2", 0.98)):
            m_ = te & (score >= np.quantile(score[te], q_))
            res[name_] = stat(m_)
        return res

    models = []
    ja = names.index("하루 변동폭 ATR%")
    models.append(evaluate(Z[:, ja], "변동성(ATR)만"))
    models.append(evaluate(X[:, names.index("매집점수(현재 공식)")], "현재 매집 점수"))
    use = [j for j, k in enumerate(names) if k != "매집점수(현재 공식)"]
    lr = LogisticRegression(C=0.3, max_iter=2000).fit(Z[tr][:, use], Y[tr])
    p_lr = lr.predict_proba(Z[:, use])[:, 1]
    models.append(evaluate(p_lr, "로지스틱 회귀(전체 특징)"))
    gb = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0,
                                        random_state=0).fit(X[tr][:, use], Y[tr])
    p_gb = gb.predict_proba(X[:, use])[:, 1]
    models.append(evaluate(p_gb, "그래디언트 부스팅(전체 특징)"))
    out["models"] = models
    out["logistic_coef"] = sorted([{"name": names[j], "coef": round(float(cf), 3)} for j, cf in zip(use, lr.coef_[0])],
                                  key=lambda x: -abs(x["coef"]))
    # 변동성이 비슷한 종목끼리 비교했을 때도 모델 상위가 나은가 (검증 기간, ATR 3등분별 상위 10%)
    out["within_vol"] = []
    for z, lab in enumerate(["변동성 낮음", "변동성 중간", "변동성 높음"]):
        m0 = te & (terc == z)
        if m0.sum() > 500:
            m1 = m0 & (p_gb >= np.quantile(p_gb[m0], 0.90))
            out["within_vol"].append({"group": lab, "all": stat(m0), "model_top10": stat(m1)})

    # 3) 앱에서 쓸 '급등 전조 점수' 모델 저장 (로지스틱 회귀: 학습 구간으로 만들고, 등급별 성적은 검증 구간 기준)
    grades = [("상위 2%", 0.98, 1.01), ("상위 2~5%", 0.95, 0.98), ("상위 5~10%", 0.90, 0.95),
              ("상위 10~20%", 0.80, 0.90), ("상위 20~50%", 0.50, 0.80), ("하위 50%", 0.0, 0.50)]
    qs = np.quantile(p_lr[te], [g[1] for g in grades])
    model = {"generated_at": out["generated_at"], "definition": out["definition"], "horizon": R_H,
             "features": [names[j] for j in use], "lo": lo_[use].tolist(), "hi": hi_[use].tolist(),
             "mu": mu[use].tolist(), "sd": sd[use].tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
             "pct_grid": np.quantile(p_lr[te], np.linspace(0, 1, 101)).tolist(), "base": stat(te), "grades": []}
    for (lab, a_, b_), q_ in zip(grades, qs):
        hi_q = np.quantile(p_lr[te], min(b_, 1.0))
        m_ = te & (p_lr >= q_) & ((p_lr < hi_q) if b_ <= 1.0 else True)
        model["grades"].append({"label": lab, "min_pct": round(a_ * 100), **stat(m_)})
    # 4) 매도 규칙별 과거 결과 (검증 기간, 전조 점수 등급별)
    PATH_, JK_ = np.array(PATH), np.array(JK)
    model["exit_rules"] = []
    for lab, m_ in (("전조 98점 이상", te & (p_lr >= qs[0])), ("전조 90점 이상", te & (p_lr >= qs[2]))):
        idx = np.where(m_)[0]
        rows_ = []
        for name_, kw in EXIT_RULES:
            r_ = np.array([simulate_exit(PATH_[k], JK_[k], **kw) for k in idx])
            rows_.append({"rule": name_, "avg": round(float(r_.mean() * 100), 1), "median": round(float(np.median(r_) * 100), 1),
                          "win": round(float((r_ > 0).mean() * 100)), "p5": round(float(np.quantile(r_, 0.05) * 100), 1),
                          "p95": round(float(np.quantile(r_, 0.95) * 100), 1)})
        model["exit_rules"].append({"group": lab, "n": int(len(idx)), "rules": rows_})
    (DATA_DIR / "model.json").write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")

    out["events"] = event_study(bars)
    (DATA_DIR / "research.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps({k: out[k] for k in ("samples", "all", "test", "models", "within_vol")}, ensure_ascii=False, indent=1))
    log(json.dumps(model["grades"], ensure_ascii=False, indent=1))
    log(json.dumps(out["events"], ensure_ascii=False, indent=1))


EXIT_RULES = [
    ("급등일 종가에 전량 매도 (없으면 10일째 매도)", {}),
    ("위 규칙 + −10% 손절", {"stop": -0.10}),
    ("위 규칙 + −15% 손절", {"stop": -0.15}),
    ("+15% 도달 시 전량 매도", {"target": 0.15}),
    ("+15%에 절반 매도, 나머지는 급등일/10일째", {"target": 0.15, "frac": 0.5}),
    ("+15% 전량 매도 + −10% 손절", {"target": 0.15, "stop": -0.10}),
    ("+30% 전량 매도 + −10% 손절", {"target": 0.30, "stop": -0.10}),
    ("물타기: −10%에서 같은 금액 추가 매수", {"add": ("down", -0.10)}),
    ("불타기: +10%에서 같은 금액 추가 매수", {"add": ("up", 0.10)}),
    ("10일 동안 그냥 보유", {"hold": True}),
]


def simulate_exit(path, jump_k, stop=None, target=None, frac=1.0, add=None, hold=False):
    """path: (시,고,저,종) x 10일, 매수가=1.0 기준. 반환: 투입한 돈 대비 수익률.
    같은 날 손절가와 목표가에 모두 닿았으면 손절이 먼저 체결됐다고 본다(보수적 가정).
    시가가 손절가/목표가를 뛰어넘어 시작하면 시가에 체결된 것으로 본다."""
    o, h, l, c = path
    shares, invested, proceeds = 1.0, 1.0, 0.0
    target_done = added = False
    for k in range(len(c)):
        if stop is not None and l[k] <= 1 + stop:
            return (proceeds + shares * min(o[k], 1 + stop) - invested) / invested
        if target is not None and not target_done and h[k] >= 1 + target:
            px_ = max(o[k], 1 + target)
            proceeds += shares * frac * px_
            shares *= (1 - frac)
            target_done = True
            if shares <= 1e-9:
                return (proceeds - invested) / invested
        if add and not added:
            kind, lv = add
            if kind == "down" and l[k] <= 1 + lv:
                shares += 1.0 / min(o[k], 1 + lv); invested += 1.0; added = True
            elif kind == "up" and h[k] >= 1 + lv:
                shares += 1.0 / max(o[k], 1 + lv); invested += 1.0; added = True
        if k == jump_k and not hold:
            return (proceeds + shares * c[k] - invested) / invested
    return (proceeds + shares * c[-1] - invested) / invested


def event_study(bars):
    """실제 급등일 하나하나의 '전날까지 차트'를 모아, 같은 종목의 아무 날과 비교해 공통점을 찾는다."""
    rng_ = np.random.default_rng(1)
    CONDS = [
        ("어제 거래 2배 이상", lambda f, e: e["prev_rv"] >= 2),
        ("최근 3일 내 거래만 터진 날", lambda f, e: e["quiet_hv3"]),
        ("5일 거래 1.5배 이상", lambda f, e: f["5일 거래량/평소"] >= 1.5),
        ("거래가 마른 상태", lambda f, e: f["5일 거래량/평소"] < 0.7),
        ("10일간 거래 늘고 주가 그대로", lambda f, e: f["10일 거래량/평소"] >= 1.5 and abs(f["10일 등락%"]) <= 7),
        ("변동폭이 줄어든 상태", lambda f, e: f["볼린저 폭 순위%"] <= 20),
        ("고점 근처 (5% 이내)", lambda f, e: f["20일 고점까지%"] <= 5),
        ("고점에서 −40% 이상", lambda f, e: f["120일 고점 대비%"] <= -40),
        ("20일선 위", lambda f, e: f["20일선 대비%"] > 0),
        ("20일선보다 −10% 아래", lambda f, e: f["20일선 대비%"] <= -10),
        ("RSI 35 미만", lambda f, e: f["RSI"] < 35),
        ("RSI 65 초과", lambda f, e: f["RSI"] > 65),
        ("5일간 −10% 이하", lambda f, e: f["5일 등락%"] <= -10),
        ("5일간 +10% 이상", lambda f, e: f["5일 등락%"] >= 10),
        ("3일 연속 상승", lambda f, e: e["up3"]),
        ("오른 날 거래 몰림 (OBV)", lambda f, e: f["OBV 순매수 비중"] >= 0.25),
        ("종가가 고가 쪽 (CMF)", lambda f, e: f["CMF"] >= 0.1),
        ("최근 급등 1번 이상", lambda f, e: f["최근 120일 급등일 횟수"] >= 1),
        ("최근 급등 3번 이상", lambda f, e: f["최근 120일 급등일 횟수"] >= 3),
        (f"주가 {MK['p2_label']} 미만", lambda f, e: f["주가(로그)"] < np.log10(MK["p2"])),
        (f"주가 {MK['p5_label']} 미만", lambda f, e: f["주가(로그)"] < np.log10(MK["p5"])),
        ("거래대금 적음", lambda f, e: f["거래대금(로그)"] < np.log10(MK["dv1m"])),
        ("하루 6% 이상 움직임", lambda f, e: f["60일 평균 변동폭%"] >= 6),
    ]

    def extras(c, v, i):
        base = v[i - 20:i].mean()
        dr = c[i - 2:i + 1] / c[i - 3:i] - 1
        rv3 = v[i - 2:i + 1] / max(v[i - 22:i - 2].mean(), 1)
        return {"prev_rv": v[i] / max(base, 1), "quiet_hv3": bool(((rv3 >= 2) & (abs(dr) <= 0.05)).any()),
                "up3": bool((dr > 0).all())}

    ev, ct = [], []                 # 조건 충족 여부 행렬
    prof_e, prof_c, drift_e, drift_c = [], [], [], []
    anat = {k: [] for k in ("gap", "fade", "day", "next1", "next5", "peak5")}
    n_tick = 0
    for t, d in bars.items():
        o, h, c, v = (d[k].to_numpy(dtype=float) for k in ["Open", "High", "Close", "Volume"])
        n = len(c)
        if n < 200:
            continue
        dr = np.zeros(n); dr[1:] = c[1:] / c[:-1] - 1
        vavg = np.array([v[max(0, j - 20):j].mean() if j else v[0] for j in range(n)])
        jump = (dr >= JUMP_RET) & (v >= JUMP_VOL * vavg)
        had = False
        for J in np.where(jump)[0]:
            if J < 132 or jump[J - 10:J].any():          # 연속 급등의 둘째 날 이후는 제외: '첫 급등일'만
                continue
            try:
                f = research_features(d, J - 1)
            except Exception:
                continue
            if f["60일 평균 변동폭%"] < CONFIG["min_daily_range"] or f["거래대금(로그)"] < np.log10(CONFIG["min_dollar_volume"]):
                continue
            e = extras(c, v, J - 1)
            ev.append([bool(fn(f, e)) for _, fn in CONDS])
            base = v[J - 60:J - 10].mean()
            prof_e.append(v[J - 10:J] / max(base, 1)); drift_e.append(c[J - 1] / c[J - 21] - 1)
            anat["gap"].append(o[J] / c[J - 1] - 1); anat["fade"].append(c[J] / h[J] - 1); anat["day"].append(dr[J])
            if J + 5 < n:
                anat["next1"].append(c[J + 1] / c[J] - 1); anat["next5"].append(c[J + 5] / c[J] - 1)
                anat["peak5"].append(h[J + 1:J + 6].max() / c[J] - 1)
            had = True
        if had:
            n_tick += 1
        for i in rng_.integers(132, n - 1, size=6):         # 비교 대상: 같은 종목의 아무 날
            try:
                f = research_features(d, int(i))
            except Exception:
                continue
            if f["60일 평균 변동폭%"] < CONFIG["min_daily_range"] or f["거래대금(로그)"] < np.log10(CONFIG["min_dollar_volume"]):
                continue
            ct.append([bool(fn(f, extras(c, v, int(i)))) for _, fn in CONDS])
            base = v[i - 59:i - 9].mean()
            prof_c.append(v[i - 9:i + 1] / max(base, 1)); drift_c.append(c[i] / c[i - 20] - 1)
    ev, ct = np.array(ev), np.array(ct)
    if len(ev) < 50:
        return {"n_events": int(len(ev))}
    conds = []
    for j, (lab, _) in enumerate(CONDS):
        a, b = ev[:, j].mean() * 100, ct[:, j].mean() * 100
        conds.append({"cond": lab, "event_pct": round(float(a), 1), "control_pct": round(float(b), 1),
                      "lift": round(float(a / b), 2) if b > 0 else None})
    conds.sort(key=lambda x: -(x["lift"] or 0))
    med = lambda x: round(float(np.median(x)) * 100, 1)
    share = lambda x, f_: round(float(np.mean([f_(y) for y in x])) * 100, 1)
    return {
        "n_events": int(len(ev)), "n_control": int(len(ct)), "tickers_with_event": n_tick, "tickers": len(bars),
        "conditions": conds,
        "volume_profile": {"days": list(range(-10, 0)),
                           "event_median": [round(float(x), 2) for x in np.median(np.array(prof_e), axis=0)],
                           "control_median": [round(float(x), 2) for x in np.median(np.array(prof_c), axis=0)]},
        "drift20": {"event_median": med(drift_e), "control_median": med(drift_c),
                    "event_up_share": share(drift_e, lambda y: y > 0), "control_up_share": share(drift_c, lambda y: y > 0)},
        "anatomy": {
            "day_median": med(anat["day"]), "gap_median": med(anat["gap"]),
            "gap_ge10_share": share(anat["gap"], lambda y: y >= 0.10), "gap_lt3_share": share(anat["gap"], lambda y: y < 0.03),
            "close_vs_high_median": med(anat["fade"]),
            "next1_median": med(anat["next1"]), "next1_up_share": share(anat["next1"], lambda y: y > 0),
            "next5_median": med(anat["next5"]), "next5_up_share": share(anat["next5"], lambda y: y > 0),
            "peak5_median": med(anat["peak5"]), "peak5_ge10_share": share(anat["peak5"], lambda y: y >= 0.10),
        },
    }


# --------------------------------------------------------------------------
# 급등 전조 점수: 연구 모드가 저장한 모델(model.json)을 오늘 데이터에 적용
# --------------------------------------------------------------------------
DRIVER_TEXT = {
    "60일 평균 변동폭%": "하루 {v:.0f}%씩 움직임", "하루 변동폭 ATR%": "요즘 하루 {v:.0f}%씩 움직임",
    "볼린저 폭 순위%": "변동폭이 줄어든 상태", "5일 거래량/평소": "5일 거래 {v:.1f}배",
    "10일 거래량/평소": "10일 거래 {v:.1f}배", "10일 중 최대 하루 거래량 배수": "하루 최대 거래 {v:.1f}배",
    "거래량 많은 날 수(10일)": "10일 중 거래량 많은 날 {v:.0f}일", "최근 120일 급등일 횟수": "최근 급등 {v:.0f}번",
    "20일선 대비%": "20일선 대비 {v:+.1f}%", "60일선 대비%": "60일선 대비 {v:+.1f}%", "20일선 기울기%": "20일선 기울기 {v:+.1f}%",
    "120일 고점 대비%": "고점에서 {v:+.0f}%", "20일 고점까지%": "20일 고점까지 {v:.1f}%",
    "5일 등락%": "5일 등락 {v:+.1f}%", "10일 등락%": "10일 등락 {v:+.1f}%", "20일 등락%": "20일 등락 {v:+.1f}%", "60일 등락%": "60일 등락 {v:+.0f}%",
    "RSI": "RSI {v:.0f}", "CMF": "CMF {v:+.2f}", "OBV 순매수 비중": "OBV 순매수 비중 {v:+.2f}", "상승/하락 거래량": "상승/하락 거래량 {v:.1f}배",
    "위쪽 매물%": "위쪽 매물 {v:.0f}%", "매집단가 대비%": "매집 평균단가 대비 {v:+.1f}%",
    "대량일 종가 위치": "대량일 종가 위치 {v:.2f}", "저점 유지": "저점 유지 {v:.2f}",
    "전날 거래량/평소": "어제 거래 {v:.1f}배", "전날 등락%": "전날 등락 {v:+.1f}%",
    "최근 3일 조용한 대량거래일": "거래만 터진 날 있음",
}


def precursor(model, d):
    """반환: dict(prob, pct, grade, grade_stats, drivers) 또는 None"""
    try:
        f = research_features(d, len(d) - 1)
    except Exception:
        return None
    if f["60일 평균 변동폭%"] < CONFIG["min_daily_range"]:
        return None
    x = np.nan_to_num(np.array([f[k] for k in model["features"]], dtype=float))
    z = (np.clip(x, model["lo"], model["hi"]) - np.array(model["mu"])) / np.array(model["sd"])
    contrib = z * np.array(model["coef"])
    prob = 1 / (1 + np.exp(-(contrib.sum() + model["intercept"])))
    pct = float(np.clip(np.searchsorted(model["pct_grid"], prob), 0, 100))
    grade = next((g for g in model["grades"] if pct >= g["min_pct"]), model["grades"][-1])
    drivers = []
    for j in np.argsort(-contrib)[:4]:
        k = model["features"][j]
        if contrib[j] > 0.05 and k in DRIVER_TEXT:
            v = math_pow10(x[j]) if k.endswith("(로그)") else x[j]
            drivers.append(DRIVER_TEXT[k].format(v=v))
    px_, dv_ = 10 ** f["주가(로그)"], 10 ** f["거래대금(로그)"]
    ji, jd = model["features"].index("주가(로그)"), model["features"].index("거래대금(로그)")
    if contrib[ji] > 0.05:
        drivers.append(f"싼 주가 {money(px_)}")
    if contrib[jd] > 0.05:
        drivers.append("거래대금 적음")
    c_ = d["Close"].to_numpy(dtype=float)
    recent_jump = bool((c_[-5:] / c_[-6:-1] - 1 >= JUMP_RET).any())
    return {"prob": round(float(prob) * 100, 1), "pct": round(pct), "grade": grade["label"], "drivers": drivers[:4],
            "recent_jump": recent_jump}


def math_pow10(v):
    return 10 ** v


# --------------------------------------------------------------------------
# 장기투자 후보 + 업종 흐름 (--mode market)
#   재무 지표는 TradingView 스크리너에서 받는다. 필드 이름이 바뀔 수 있어 매번 쓸 수 있는 필드를 먼저 확인한다.
#   점수 = 같은 업종(sector) 안에서의 순위 백분위를 묶은 것. 과거 시점의 재무 자료가 없어 과거 검증은 하지 못한다.
# --------------------------------------------------------------------------
# (키, 이름, 후보 필드들, 높을수록 좋은가, 묶음, 표시 형식)
LT_FACTORS = [
    ("roe", "ROE", ["return_on_equity", "return_on_equity_fq"], True, "quality", "{:.1f}%"),
    ("roic", "ROIC", ["return_on_invested_capital", "return_on_invested_capital_fq"], True, "quality", "{:.1f}%"),
    ("opm", "영업이익률", ["operating_margin", "operating_margin_ttm"], True, "quality", "{:.1f}%"),
    ("gpm", "매출총이익률", ["gross_margin", "gross_margin_ttm"], True, "quality", "{:.1f}%"),
    ("npm", "순이익률", ["net_margin", "net_margin_ttm", "after_tax_margin"], True, "quality", "{:.1f}%"),
    ("rev_g", "매출 성장(1년)", ["total_revenue_yoy_growth_ttm", "revenue_growth_ttm_yoy"], True, "growth", "{:+.1f}%"),
    ("eps_g", "EPS 성장(1년)", ["earnings_per_share_diluted_yoy_growth_ttm", "eps_diluted_growth_ttm_yoy"], True, "growth", "{:+.1f}%"),
    ("rev_g3", "매출 성장(3년 연평균)", ["total_revenue_cagr_3y", "revenue_growth_3y_cagr", "total_revenue_3y_cagr"], True, "growth", "{:+.1f}%"),
    ("pb", "PBR", ["price_book_fq", "price_book_ratio"], False, "value", "{:.2f}"),
    ("pe", "PER", ["price_earnings_ttm"], False, "value", "{:.1f}"),
    ("ev_ebitda", "EV/EBITDA", ["enterprise_value_ebitda_ttm"], False, "value", "{:.1f}"),
    ("pfcf", "P/FCF", ["price_free_cash_flow_ttm"], False, "value", "{:.1f}"),
    ("ps", "PSR", ["price_sales_current", "price_revenue_ttm", "price_sales_ratio"], False, "value", "{:.2f}"),
    ("de", "부채비율(D/E)", ["debt_to_equity", "debt_to_equity_fq"], False, "safety", "{:.2f}"),
    ("cr", "유동비율", ["current_ratio", "current_ratio_fq"], True, "safety", "{:.2f}"),
]
LT_EXTRA = ["description", "sector", "industry", "close", "market_cap_basic", "exchange", "average_volume_30d_calc",
            "average_volume_10d_calc", "Perf.W", "Perf.1M", "Perf.3M", "Perf.Y", "Perf.5Y", "change",
            "relative_volume_10d_calc", "dividends_yield_current", "dividend_yield_recent", "is_primary"]
GROUP_KO = {"quality": "수익성", "growth": "성장", "value": "가격 매력", "safety": "재무 안전"}


def tv_scan(columns, filters, limit=6000, sort=("market_cap_basic", "desc")):
    payload = {"markets": [MK["tv"]], "symbols": {"query": {"types": []}, "tickers": []}, "options": {"lang": MK["lang"]},
               "columns": columns, "filter": filters, "sort": {"sortBy": sort[0], "sortOrder": sort[1]}, "range": [0, limit]}
    r = requests.post(TV_URL, json=payload, timeout=40, headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
    r.raise_for_status()
    return clean_rows([dict(zip(columns, it["d"])) for it in r.json().get("data", [])]) if "description" in columns else [dict(zip(columns, it["d"])) for it in r.json().get("data", [])]


def tv_probe(fields):
    """필드를 하나씩 요청해 보고 쓸 수 있는 것만 돌려준다."""
    ok = []
    for f in fields:
        try:
            tv_scan(["name", f], [{"left": "type", "operation": "equal", "right": "stock"}], limit=1)
            ok.append(f)
        except Exception:
            pass
        time.sleep(0.15)
    return ok


def run_longterm(debug):
    cand = [f for fac in LT_FACTORS for f in fac[2]]
    valid = set(tv_probe(cand + LT_EXTRA))
    debug["fields_ok"] = sorted(valid)
    debug["fields_missing"] = sorted(set(cand + LT_EXTRA) - valid)
    use = {}                                   # 키 -> 실제 필드
    for key, _, cands, *_ in LT_FACTORS:
        f = next((x for x in cands if x in valid), None)
        if f:
            use[key] = f
    extra = [f for f in LT_EXTRA if f in valid]
    lo_cap, hi_cap = CONFIG["lt_cap_range"]
    filters = [{"left": "type", "operation": "equal", "right": "stock"},
               *ex_filter(),
               {"left": "market_cap_basic", "operation": "in_range", "right": [lo_cap, hi_cap]},
               {"left": "close", "operation": "egreater", "right": CONFIG["lt_min_price"]}]
    if "is_primary" in valid:
        filters.append({"left": "is_primary", "operation": "equal", "right": True})
    rows = tv_scan(["name"] + extra + list(use.values()), filters)
    vol_f = "average_volume_30d_calc" if "average_volume_30d_calc" in valid else "average_volume_10d_calc"
    rows = [r for r in rows if r.get("name") and "/" not in r["name"] and not is_spac(r)
            and (r.get(vol_f) or 0) * (r.get("close") or 0) >= CONFIG["lt_min_dollar_volume"]]
    debug["lt_universe"] = len(rows)

    # 값 정리: 적자라서 의미 없는 배수(PER 등 0 이하)는 '없음'으로
    vals = {k: np.array([np.nan if r.get(f) is None else float(r[f]) for r in rows]) for k, f in use.items()}
    for k in ("pb", "pe", "ev_ebitda", "pfcf", "ps"):
        if k in vals:
            vals[k][vals[k] <= 0] = np.nan
    sectors = np.array([r.get("sector") or "기타" for r in rows])
    hb = {f[0]: f[3] for f in LT_FACTORS}
    pct, med = {}, {}
    for k, v in vals.items():
        out_p, out_m = np.full(len(v), np.nan), np.full(len(v), np.nan)
        for sname in set(sectors):
            m = (sectors == sname) & ~np.isnan(v)
            if m.sum() < 15:                         # 업종에 종목이 적으면 전체와 비교
                m = ~np.isnan(v)
                tgt = (sectors == sname) & ~np.isnan(v)
            else:
                tgt = m
            ref = np.sort(v[m])
            rank = np.searchsorted(ref, v[tgt], side="right") / len(ref) * 100
            out_p[tgt] = rank if hb[k] else 100 - rank + 100 / len(ref)
            out_m[tgt] = np.median(ref)
        pct[k], med[k] = np.clip(out_p, 0, 100), out_m

    groups = {g: [f[0] for f in LT_FACTORS if f[4] == g and f[0] in use] for g in GROUP_KO}
    need = {"quality": 2, "growth": 1, "value": 2, "safety": 1}
    W = CONFIG["lt_weights"]
    items = []
    for i, r in enumerate(rows):
        g_score, ok = {}, True
        for g, keys in groups.items():
            xs = [pct[k][i] for k in keys if not np.isnan(pct[k][i])]
            if len(xs) < min(need[g], len(keys)) or not xs:
                ok = False
                break
            g_score[g] = float(np.mean(xs))
        if not ok:
            continue
        v = {k: (None if np.isnan(vals[k][i]) else float(vals[k][i])) for k in use}
        fin = (r.get("sector") or "") == "Finance"
        # 최소 조건: 흑자, 매출이 줄지 않음, 빚이 과하지 않음(금융업 제외)
        if (v.get("roe") is not None and v["roe"] <= 0) or (v.get("npm") is not None and v["npm"] <= 0):
            continue
        if v.get("rev_g") is not None and v["rev_g"] < -5:
            continue
        if not fin and v.get("de") is not None and v["de"] > 3:
            continue
        total = sum(g_score[g] * W[g] for g in W) / 100
        factors = []
        for key, label, _, higher, grp, fmt in LT_FACTORS:
            if key in use and v[key] is not None:
                factors.append({"key": key, "label": label, "group": grp, "value": round(v[key], 2), "text": fmt.format(v[key]),
                                "pct": round(float(pct[key][i])), "sector_median": fmt.format(float(med[key][i]))})
        oneoff = (v.get("eps_g") or 0) > 200 or (v.get("pe") is not None and v["pe"] < 5) or (v.get("npm") or 0) > 50
        strong = sorted([f for f in factors if f["pct"] >= 75], key=lambda f: -f["pct"])
        weak = sorted([f for f in factors if f["pct"] <= 25], key=lambda f: f["pct"])
        items.append({
            "ticker": r["name"], "name": r.get("description") or "", "exchange": r.get("exchange"),
            "sector": r.get("sector"), "industry": r.get("industry"), "price": r.get("close"),
            "market_cap": r.get("market_cap_basic"), "score": round(total),
            "groups": {g: round(x) for g, x in g_score.items()}, "factors": factors,
            "reasons": [f"{f['label']} {f['text']} · 업종 상위 {max(1, 100 - f['pct'])}%" for f in strong[:4]],
            "cautions": (["이익이 일시적으로 커 보일 수 있음"] if oneoff else [])
                         + [f"{f['label']} {f['text']} · 업종 하위 {max(1, f['pct'])}%" for f in weak[:3]],
            "perf": {k: r.get(f) for k, f in (("1m", "Perf.1M"), ("3m", "Perf.3M"), ("1y", "Perf.Y"), ("5y", "Perf.5Y"))},
            "dividend_yield": r.get("dividends_yield_current", r.get("dividend_yield_recent")),
        })
    items.sort(key=lambda x: -x["score"])
    items = items[: CONFIG["lt_max_results"]]
    debug["lt_passed"] = len(items)

    # 과거 실적(연간 4년)과 5년 주가: 상위 종목만
    try:
        import yfinance as yf
        top = items[: CONFIG["lt_history_top"]]
        if not MK["us"]:
            kr_resolve([it["ticker"] for it in top])
        for it in top:
            it["ysym"] = yahoo_symbol(it["ticker"])
        px = yf.download([yahoo_symbol(it["ticker"]) for it in top], period="5y", interval="1wk",
                         group_by="ticker", auto_adjust=True, threads=True, progress=False)
        for it in top:
            sym = yahoo_symbol(it["ticker"])
            try:
                cl = (px[sym] if isinstance(px.columns, pd.MultiIndex) else px)["Close"].dropna()
                if len(cl) > 30:
                    arr = cl.to_numpy(dtype=float)
                    peak = np.maximum.accumulate(arr)
                    it["price_hist"] = {"t": [x.strftime("%Y-%m-%d") for x in cl.index], "c": [round(float(x), 3) for x in arr],
                                        "max_drawdown": round(float((arr / peak - 1).min() * 100), 1),
                                        "weeks": int(len(arr)), "total_return": round(float((arr[-1] / arr[0] - 1) * 100), 1)}
            except Exception as e:
                debug.setdefault("lt_price_err", []).append(f"{sym}: {e}"[:120])
            try:
                inc = yf.Ticker(sym).income_stmt
                yrs = []
                for col in sorted(inc.columns):
                    g = lambda name: (float(inc.loc[name, col]) if name in inc.index and pd.notna(inc.loc[name, col]) else None)
                    yrs.append({"y": str(col.year), "rev": g("Total Revenue"), "op": g("Operating Income"), "ni": g("Net Income")})
                yrs = [y for y in yrs if y["rev"]]
                if len(yrs) >= 2:
                    it["annual"] = yrs
                    n_ = len(yrs) - 1
                    it["annual_summary"] = {
                        "rev_cagr": round(((yrs[-1]["rev"] / yrs[0]["rev"]) ** (1 / n_) - 1) * 100, 1) if yrs[0]["rev"] > 0 else None,
                        "rev_up_years": sum(1 for a, b in zip(yrs, yrs[1:]) if b["rev"] > a["rev"]), "spans": n_,
                        "profit_years": sum(1 for y in yrs if (y["ni"] or 0) > 0), "years": len(yrs)}
                    s_ = it["annual_summary"]
                    it["oneoff"] = bool(it["cautions"] and "일시적" in it["cautions"][0])
            except Exception as e:
                debug.setdefault("lt_annual_err", []).append(f"{sym}: {e}"[:120])
            time.sleep(0.3)
    except Exception as e:
        debug["lt_history_err"] = str(e)[:300]

    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "universe": len(rows),
           "weights": W, "group_names": GROUP_KO, "cap_range": list(CONFIG["lt_cap_range"]),
           "factors_used": [f[1] for f in LT_FACTORS if f[0] in use], "results": items}
    (DATA_DIR / "longterm.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    log(f"장기투자 후보 {len(items)}개 저장 (대상 {len(rows)}종목, 지표 {len(use)}개)")


def _news(sym, limit=3):
    """야후 뉴스 제목 몇 개 (형식이 두 가지라 둘 다 처리)"""
    import yfinance as yf
    out = []
    for n in (yf.Ticker(sym).news or [])[:8]:
        c = n.get("content") or n
        title = c.get("title")
        url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or n.get("link"))
        pub = (c.get("provider") or {}).get("displayName") or n.get("publisher")
        date = c.get("pubDate") or (datetime.fromtimestamp(n["providerPublishTime"], timezone.utc).isoformat() if n.get("providerPublishTime") else None)
        if title and url and str(url).startswith("http"):
            out.append({"title": title, "url": url, "publisher": pub, "date": (date or "")[:10]})
        if len(out) >= limit:
            break
    return out


def run_sectors(debug):
    cols = ["name", "description", "sector", "industry", "close", "change", "Perf.W", "Perf.1M", "Perf.3M",
            "relative_volume_10d_calc", "market_cap_basic"]
    valid = set(tv_probe(cols[2:]))
    cols = ["name", "description"] + [c for c in cols[2:] if c in valid]
    rows = tv_scan(cols, [{"left": "type", "operation": "equal", "right": "stock"},
                          *ex_filter(),
                          {"left": "market_cap_basic", "operation": "egreater", "right": MK["sector_min_cap"]}])
    rows = [r for r in rows if r.get("industry") and not is_spac(r) and r.get("Perf.1M") is not None]
    debug["sector_universe"] = len(rows)
    by = {}
    for r in rows:
        by.setdefault(r["industry"], []).append(r)
    inds = []
    for name, rs in by.items():
        if len(rs) < 6:
            continue
        g = lambda f: [x[f] for x in rs if x.get(f) is not None]
        m1 = g("Perf.1M")
        inds.append({"industry": name, "sector": rs[0].get("sector"), "n": len(rs),
                     "w": round(float(np.median(g("Perf.W") or [0])), 1), "m1": round(float(np.median(m1)), 1),
                     "m3": round(float(np.median(g("Perf.3M") or [0])), 1), "d": round(float(np.median(g("change") or [0])), 2),
                     "up_share": round(float(np.mean([x > 0 for x in m1])) * 100),
                     "rvol": round(float(np.median(g("relative_volume_10d_calc") or [1])), 2),
                     "leaders": [{"ticker": x["name"], "name": x.get("description"), "m1": round(x["Perf.1M"], 1),
                                  "cap": x.get("market_cap_basic")}
                                 for x in sorted(rs, key=lambda x: -x["Perf.1M"])[:4]]})
    # 열기 = 1주·1달 중간 등락과 거래량 쏠림의 순위를 합친 것
    def ranks(key):
        order = sorted(range(len(inds)), key=lambda i: inds[i][key])
        rk = [0] * len(inds)
        for pos, i in enumerate(order):
            rk[i] = pos / max(len(inds) - 1, 1) * 100
        return rk
    rw, rm, rv = ranks("w"), ranks("m1"), ranks("rvol")
    for i, x in enumerate(inds):
        x["heat"] = round(0.35 * rw[i] + 0.45 * rm[i] + 0.20 * rv[i])
    inds.sort(key=lambda x: -x["heat"])
    for x in inds[:8]:                       # 가장 뜨거운 업종의 주도 종목 뉴스 제목
        x["news"] = []
        for ld in x["leaders"][:2]:
            try:
                for n in _news(yahoo_symbol(ld["ticker"]), 2):
                    x["news"].append({**n, "ticker": ld["ticker"]})
            except Exception as e:
                debug.setdefault("news_err", []).append(f"{ld['ticker']}: {e}"[:120])
            time.sleep(0.3)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stocks": len(rows),
           "hot": inds[:12], "cold": inds[-6:][::-1], "count": len(inds)}
    (DATA_DIR / "sectors.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    log(f"업종 흐름 저장: 업종 {len(inds)}개, 가장 뜨거운 곳 {[x['industry'] for x in inds[:5]]}")


def run_market():
    import traceback
    debug = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for name, fn in (("longterm", run_longterm), ("sectors", run_sectors)):
        try:
            fn(debug)
            debug[name] = "ok"
        except Exception:
            debug[name] = traceback.format_exc()[-1500:]
            log(f"{name} 실패:\n{debug[name]}")
    (DATA_DIR / "market_debug.json").write_text(json.dumps(debug, ensure_ascii=False, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------
# 추세선(슈퍼트렌드) 매수/매도 신호의 전체 성적 (--mode trend)
#   앱 차트의 '매수/매도' 표시와 같은 계산을 무작위 종목 2년치에 적용해, 신호대로 매매했을 때와
#   그냥 들고 있었을 때를 비교한다. 광고에 나오는 '잘 맞은 장면'이 아니라 전체 평균을 보기 위함.
# --------------------------------------------------------------------------
def supertrend(h, l, c, P=10, MX=3.0):
    n = len(c); st = [None] * n; sd = [0] * n; atr = fu = fl = 0.0; d = 1
    for i in range(1, n):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        if i <= P:
            atr += tr / P
            if i < P:
                continue
        else:
            atr = (atr * (P - 1) + tr) / P
        mid = (h[i] + l[i]) / 2; bu, bl = mid + MX * atr, mid - MX * atr
        if i == P:
            fu, fl, d = bu, bl, (1 if c[i] >= mid else -1)
        else:
            fu = bu if (bu < fu or c[i - 1] > fu) else fu
            fl = bl if (bl > fl or c[i - 1] < fl) else fl
            if d == -1 and c[i] > fu: d = 1
            elif d == 1 and c[i] < fl: d = -1
        st[i] = fl if d == 1 else fu; sd[i] = d
    return st, sd


def run_trend():
    rows = [r for r in stage1_universe()
            if r.get("name") and "/" not in r["name"] and not is_spac(r)
            and (r.get("average_volume_10d_calc") or 0) * (r.get("close") or 0) >= CONFIG["min_dollar_volume"]]
    random.Random(7).shuffle(rows)
    bars = fetch_bars([r["name"] for r in rows[:500]], period="2y")
    FEE = 0.002 if MK["us"] else 0.0025           # 한 번 사고팔 때 드는 비용 가정 (수수료+세금+호가 차이 일부)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tickers": len(bars), "fee": FEE, "variants": []}
    for P, MX, label in ((10, 3.0, "기본 (앱 차트와 같음)"), (10, 2.0, "더 민감하게"), (20, 4.0, "더 둔하게")):
        trades, strat, hold, beat = [], [], [], 0
        for t, d in bars.items():
            h, l, c = (d[k].to_numpy(dtype=float) for k in ["High", "Low", "Close"])
            if len(c) < 120:
                continue
            _, sd = supertrend(h, l, c, P, MX)
            eq, opn, mine = 1.0, None, []
            first = next((i for i in range(1, len(c)) if sd[i] == 1 and sd[i - 1] == -1), None)
            for i in range(1, len(c)):
                if not sd[i] or not sd[i - 1] or sd[i] == sd[i - 1]:
                    continue
                if sd[i] == 1:
                    opn = i
                elif opn is not None:
                    r = c[i] / c[opn] - 1 - FEE
                    mine.append(r); eq *= 1 + r; opn = None
            if opn is not None:
                r = c[-1] / c[opn] - 1 - FEE
                mine.append(r); eq *= 1 + r
            if first is None:
                continue
            trades += mine
            strat.append(eq - 1); hold.append(c[-1] / c[first] - 1)
            beat += (eq - 1) > (c[-1] / c[first] - 1)
        if not trades:
            continue
        tr_ = np.array(trades)
        out["variants"].append({
            "label": label, "period": P, "mult": MX, "stocks": len(strat), "trades": int(len(tr_)),
            "win": round(float((tr_ > 0).mean() * 100)), "avg": round(float(tr_.mean() * 100), 1),
            "median": round(float(np.median(tr_) * 100), 1), "big_win": round(float((tr_ >= 0.3).mean() * 100), 1),
            "big_loss": round(float((tr_ <= -0.15).mean() * 100), 1),
            "strat_median": round(float(np.median(strat) * 100), 1), "hold_median": round(float(np.median(hold) * 100), 1),
            "beat_hold": round(beat / len(strat) * 100)})
    (DATA_DIR / "trend.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps(out, ensure_ascii=False, indent=1))


# --------------------------------------------------------------------------
# 분봉 단타 신호 검증 (--mode intraday)
#   광고에 나오는 '1분봉 매수/매도 신호'와 같은 종류(추세선)를 나스닥 선물·QQQ 최근 분봉에 적용한다.
#   광고 방식 = 신호 뒤 가장 좋았던 가격까지의 차이(최대 수익구간)를 수익으로 셈
#   실제 방식 = 다음 반대 신호가 나온 봉의 종가에 정리, 비용 포함. 매수 신호는 사고, 매도 신호는 공매도(선물 매도)로 본다.
# --------------------------------------------------------------------------
INTRA = [
    {"sym": "NQ=F", "name": "나스닥100 선물", "unit": "pt", "usd_per_pt": 20.0, "cost": 0.75},   # 1계약: 1pt=20달러, 비용 약 0.75pt(수수료+틱 미끄러짐)
    {"sym": "QQQ", "name": "QQQ (나스닥100 ETF)", "unit": "%", "usd_per_pt": None, "cost": 0.03},  # 비용 0.03%
]


def intraday_bars(sym, interval, days):
    import yfinance as yf
    frames, end = [], datetime.now(timezone.utc)
    step = 7 if interval == "1m" else 55
    start = end - timedelta(days=days)
    t0 = start
    while t0 < end:
        t1 = min(t0 + timedelta(days=step), end)
        try:
            df = yf.download(sym, start=t0, end=t1, interval=interval, auto_adjust=False, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if len(df):
                frames.append(df[["Open", "High", "Low", "Close"]])
        except Exception as e:
            log(f"  {sym} {interval} {t0:%m-%d}: {e}")
        t0 = t1
        time.sleep(0.5)
    if not frames:
        return None
    d = pd.concat(frames)
    d = d[~d.index.duplicated()].dropna().sort_index()
    return d


def intraday_eval(d, inst, P=10, MX=3.0):
    """세션(날짜)마다 따로 계산: 날이 바뀌면 열린 포지션은 그날 마지막 봉에서 정리"""
    ny = d.tz_convert("America/New_York") if d.index.tz is not None else d.tz_localize("UTC").tz_convert("America/New_York")
    if inst["unit"] == "%":     # ETF는 정규장만
        ny = ny.between_time("09:30", "15:59")
    out, days = [], {}
    for day, g in ny.groupby(ny.index.date):
        if len(g) < 60:
            continue
        h, l, c = (g[k].to_numpy(dtype=float) for k in ["High", "Low", "Close"])
        _, sd = supertrend(h, l, c, P, MX)
        sig = [i for i in range(1, len(c)) if sd[i] and sd[i - 1] and sd[i] != sd[i - 1]]
        rows = []
        for k, i in enumerate(sig):
            j = sig[k + 1] if k + 1 < len(sig) else len(c) - 1
            if j <= i:
                continue
            side = sd[i]                        # 1 매수(롱), -1 매도(숏)
            seg_h, seg_l = h[i + 1:j + 1], l[i + 1:j + 1]
            if inst["unit"] == "pt":
                mfe = (seg_h.max() - c[i]) if side == 1 else (c[i] - seg_l.min())
                real = (c[j] - c[i]) * side - inst["cost"]
            else:
                mfe = ((seg_h.max() / c[i] - 1) if side == 1 else (1 - seg_l.min() / c[i])) * 100
                real = (c[j] / c[i] - 1) * 100 * side - inst["cost"]
            rows.append({"side": side, "mfe": float(mfe), "real": float(real), "bars": int(j - i)})
        if rows:
            days[str(day)] = rows
            out += rows
    return out, days


def run_intraday():
    import yfinance as yf
    try:
        fx = float(yf.download("KRW=X", period="5d", interval="1d", progress=False)["Close"].dropna().iloc[-1].squeeze())
    except Exception:
        fx = None
    res = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fx": fx, "items": []}
    for inst in INTRA:
        for interval, days_back in (("1m", 29), ("5m", 58)):
            d = intraday_bars(inst["sym"], interval, days_back)
            if d is None or len(d) < 500:
                log(f"{inst['sym']} {interval}: 데이터 부족")
                continue
            trades, by_day = intraday_eval(d, inst)
            if not trades:
                continue
            real = np.array([t["real"] for t in trades]); mfe = np.array([t["mfe"] for t in trades])
            day_real = {k: sum(t["real"] for t in v) for k, v in by_day.items()}
            day_mfe = {k: sum(t["mfe"] for t in v) for k, v in by_day.items()}
            won = lambda x: (round(x * inst["usd_per_pt"] * fx) if (inst["usd_per_pt"] and fx) else None)
            streak = cur = 0
            for r in real:
                cur = cur + 1 if r <= 0 else 0
                streak = max(streak, cur)
            best = max(day_real, key=day_real.get); worst = min(day_real, key=day_real.get)
            item = {
                "sym": inst["sym"], "name": inst["name"], "interval": interval, "unit": inst["unit"], "cost": inst["cost"],
                "from": min(by_day), "to": max(by_day), "days": len(by_day), "signals": int(len(trades)),
                "per_day": round(len(trades) / len(by_day), 1),
                "ad_success": round(float((mfe > 0).mean() * 100)), "ad_total": round(float(mfe.sum()), 1),
                "win": round(float((real > 0).mean() * 100)), "avg": round(float(real.mean()), 3), "median": round(float(np.median(real)), 3),
                "total": round(float(real.sum()), 1), "best": round(float(real.max()), 2), "worst": round(float(real.min()), 2),
                "lose_streak": int(streak), "days_up": sum(1 for v in day_real.values() if v > 0),
                "ad_total_won": won(float(mfe.sum())), "total_won": won(float(real.sum())),
                "best_day": {"day": best, "n": len(by_day[best]), "real": round(day_real[best], 1), "ad": round(day_mfe[best], 1),
                             "real_won": won(day_real[best]), "ad_won": won(day_mfe[best])},
                "worst_day": {"day": worst, "n": len(by_day[worst]), "real": round(day_real[worst], 1), "ad": round(day_mfe[worst], 1),
                              "real_won": won(day_real[worst]), "ad_won": won(day_mfe[worst])},
                "daily": [{"day": k, "n": len(by_day[k]), "real": round(day_real[k], 1), "ad": round(day_mfe[k], 1)} for k in sorted(by_day)],
            }
            res["items"].append(item)
            log(json.dumps({k: v for k, v in item.items() if k != "daily"}, ensure_ascii=False))
    (DATA_DIR / "intraday.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------
# 공매도 자료 (--mode short, 정밀 스캔·실시간에서도 갱신)
#   미국: 빌릴 수 있는 수량·대여 이자 = Interactive Brokers가 공개하는 대여 가능 목록(15분마다 갱신)
#         공매도 잔고·숏 비율·상환 일수 = 거래소 보고 자료(한 달에 두 번), 야후에서 가져옴
#   국내: 공매도 잔고를 KRX에서 시도 (안 되면 비워 둠)
#   결과는 short.json 에 종목별로 저장하고 앱이 합쳐서 보여준다.
# --------------------------------------------------------------------------
def ib_borrow():
    """{티커: {"avail": 수량, "fee": 연이자%, "rebate": %}} 와 자료 시각"""
    import ftplib, io
    buf, last = io.BytesIO(), None
    for host in ("ftp3.interactivebrokers.com", "ftp2.interactivebrokers.com", "ftp.interactivebrokers.com"):
        try:
            buf = io.BytesIO()
            ftp = ftplib.FTP(host, timeout=25)
            ftp.login("shortstock", "")
            ftp.set_pasv(True)
            ftp.retrbinary("RETR usa.txt", buf.write)
            ftp.quit()
            if buf.getbuffer().nbytes > 1000:
                break
        except Exception as e:
            last = f"{host}: {type(e).__name__} {e}"
            buf = io.BytesIO()
    if buf.getbuffer().nbytes <= 1000:
        raise RuntimeError(last or "빈 파일")
    out, stamp = {}, None
    for ln in buf.getvalue().decode("utf-8", "ignore").splitlines():
        if ln.startswith("#BOF"):
            stamp = " ".join(ln.split("|")[1:3]).strip()
            continue
        if ln.startswith("#"):
            continue
        f = ln.split("|")
        if len(f) < 8:
            continue
        sym, fee, avail = f[0].strip(), f[6].strip(), f[7].strip()
        try:
            a = int(avail.replace(">", "").replace(",", "")) if avail not in ("", "NA") else None
            out[sym] = {"avail": a, "avail_more": avail.startswith(">"), "fee": float(fee) if fee not in ("", "NA") else None,
                        "rebate": float(f[5]) if f[5].strip() not in ("", "NA") else None}
        except ValueError:
            continue
    return out, stamp


def borrow_web(tickers, dbg):
    """FTP가 막혔을 때: 같은 IB 자료를 보여주는 iborrowdesk의 종목별 자료"""
    out, s_ = {}, requests.Session()
    s_.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    for t in tickers:
        try:
            r = s_.get(f"https://iborrowdesk.com/api/ticker/{t}", timeout=15)
            if r.status_code != 200:
                dbg.setdefault("web_status", {})[str(r.status_code)] = dbg.get("web_status", {}).get(str(r.status_code), 0) + 1
                if r.status_code in (403, 429) and len(out) == 0 and dbg["web_status"].get(str(r.status_code), 0) >= 3:
                    break
                continue
            j = r.json()
            rows = (j.get("real_time") or []) or (j.get("daily") or [])
            if rows:
                x = rows[-1] if (rows[-1].get("time") or rows[-1].get("date") or "") >= (rows[0].get("time") or rows[0].get("date") or "") else rows[0]
                out[t] = {"avail": x.get("available"), "avail_more": False, "fee": x.get("fee"), "rebate": x.get("rebate"),
                          "time": x.get("time") or x.get("date")}
        except Exception as e:
            dbg["web_err"] = f"{type(e).__name__} {e}"[:200]
        time.sleep(0.4)
    return out


def short_interest(tickers):
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            info = yf.Ticker(yahoo_symbol(t)).info or {}
        except Exception:
            continue
        si = {"shares": info.get("sharesShort"), "prior": info.get("sharesShortPriorMonth"),
              "pct_float": info.get("shortPercentOfFloat"), "days": info.get("shortRatio"),
              "date": (datetime.fromtimestamp(info["dateShortInterest"], timezone.utc).strftime("%Y-%m-%d")
                       if info.get("dateShortInterest") else None)}
        if si["pct_float"] is not None:
            si["pct_float"] = round(si["pct_float"] * 100, 2)
        if any(v is not None for v in si.values()):
            out[t] = si
        time.sleep(0.15)
    return out


def kr_short(tickers, dbg):
    try:
        from pykrx import stock
    except Exception as e:
        dbg["kr_err"] = f"pykrx 없음: {e}"
        return {}
    out = {}
    for back in range(1, 8):
        day = (datetime.now(ZoneInfo("Asia/Seoul")) - timedelta(days=back)).strftime("%Y%m%d")
        try:
            df = stock.get_shorting_balance_by_ticker(day)
        except Exception as e:
            dbg["kr_err"] = str(e)[:200]
            continue
        if df is not None and len(df):
            cols = [str(c) for c in df.columns]
            dbg["kr_cols"], dbg["kr_day"] = cols, day
            for t in tickers:
                if t in df.index:
                    r = df.loc[t]
                    out[t] = {"shares": int(r.iloc[0]) if len(r) else None,
                              "pct_float": float(r.iloc[-1]) if len(r) else None, "date": day}
            break
    return out


def run_short(tickers=None):
    import traceback
    dbg = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if tickers is None:
        tickers = [x["ticker"] for x in (read_json("latest.json") or {}).get("results", [])]
        tickers += list((read_json("live.json") or {}).get("details", {}))
        tickers = list(dict.fromkeys(tickers))
    old = read_json("short.json") or {}
    data = old.get("items", {})
    if MK["us"]:
        try:
            bor, stamp = ib_borrow()
            dbg["ib_rows"], dbg["ib_time"] = len(bor), stamp
        except Exception as e:
            bor, stamp = {}, None
            dbg["ib_err"] = str(e)[:300]
            bor = borrow_web(tickers, dbg)
            dbg["web_rows"] = len(bor)
            stamp = next((v.get("time") for v in bor.values() if v.get("time")), None)
        need_si = [t for t in tickers if (data.get(t, {}).get("si_at") or "") < datetime.now(timezone.utc).strftime("%Y-%m-%d")]
        si = short_interest(need_si) if need_si else {}
        dbg["si_ok"] = len(si)
        for t in tickers:
            e = data.get(t, {})
            if t in bor:
                e["borrow"] = bor[t]
                e["borrow_time"] = stamp
            if t in si:
                e["si"], e["si_at"] = si[t], datetime.now(timezone.utc).strftime("%Y-%m-%d")
            elif t in need_si:
                e["si_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if e:
                data[t] = e
    else:
        ks = kr_short(tickers, dbg)
        dbg["kr_ok"] = len(ks)
        for t, v in ks.items():
            data.setdefault(t, {})["si"] = v
    keep = set(tickers) | set(list(data)[-400:])
    data = {k: v for k, v in data.items() if k in keep}
    (DATA_DIR / "short.json").write_text(json.dumps({"generated_at": dbg["at"], "debug": dbg, "items": data},
                                                    ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"[공매도] {json.dumps(dbg, ensure_ascii=False)[:600]}")


# --------------------------------------------------------------------------
# 자체 일정 관리 (--mode tick)
#   GitHub 예약 실행이 돌지 않아서, 계속 켜져 있는 실행 하나가 몇 분마다 이 함수를 불러
#   '지금 할 일'을 스스로 판단한다. 다음에 몇 초 쉴지는 /tmp/keeper_sleep 에 적는다.
#     · 미국 장중(평일 9:35~16:05 뉴욕)  : 실시간 스캔, 9분 간격
#     · 장 마감 후(평일 16:15 뉴욕 ~ 다음 개장 전): 그날의 정밀 스캔 + 장기투자·업종, 하루 1번
#     · 토요일                            : 급등 연구(모델 재학습) + 매집 점수 검증, 주 1번
# --------------------------------------------------------------------------
def run_tick(now=None):
    import traceback
    now = now or datetime.now(ET)
    st = read_json("keeper_state.json") or {}
    hm, wd, today = now.hour * 100 + now.minute, now.weekday(), now.strftime("%Y-%m-%d")
    week = now.strftime("%G-%V")
    sleep_s, did = 300, None
    # 정밀 스캔 대상일: 장 마감 후면 오늘, 다음 날 개장 전이면 어제 (놓친 날을 따라잡기 위함). 주말 장은 없음.
    due = now if hm >= MK["due_after"] else (now - timedelta(days=1) if hm < MK["open_hm"] else None)
    due_day = due.strftime("%Y-%m-%d") if due is not None and due.weekday() < 5 else None

    def attempt(key, mark, jobs):
        """실패하면 3번까지만 다시 시도하고, 그래도 안 되면 그 회차는 넘긴다."""
        tries = st.get(key + "_tries", {})
        n = tries.get(mark, 0) if isinstance(tries, dict) else 0
        ok = True
        for name, fn in jobs:
            try:
                fn()
            except Exception:
                ok = False
                log(f"{name} 실패:\n{traceback.format_exc()[-600:]}")
        if ok or n + 1 >= 3:
            st[key] = mark
            st[key + "_ok"] = ok
        st[key + "_tries"] = {mark: n + 1}
        st[key + "_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if wd < 5 and MK["live_win"][0] <= hm < MK["live_win"][1]:
        mark = Path(f"/tmp/keeper_last_live_{MK['key']}")      # 두 시장을 번갈아 확인하므로, 실시간은 최소 8분 간격 유지
        last = float(mark.read_text()) if mark.exists() else 0
        if time.time() - last >= 480:
            try:
                run_live()
            except Exception:
                log(f"실시간 실패:\n{traceback.format_exc()[-600:]}")
            mark.write_text(str(time.time()))
            did, sleep_s = "live", 540
        else:
            sleep_s = max(30, int(540 - (time.time() - last)))
    elif due_day and st.get("daily") != due_day:
        tries = st.get("daily_tries", {}).get(due_day, 0) if isinstance(st.get("daily_tries"), dict) else 0
        if tries == 0 or time.time() - float(st.get("daily_try_ts", 0)) >= 1800:
            ok = True
            for name, fn in (("정밀 스캔", run), ("장기투자·업종", run_market)):
                try:
                    fn()
                except Exception:
                    ok = False
                    log(f"{name} 실패:\n{traceback.format_exc()[-600:]}")
            fresh = (read_json("latest.json") or {}).get("scan_date") == due_day
            tries += 1
            st["daily_tries"], st["daily_try_ts"] = {due_day: tries}, time.time()
            if (ok and fresh) or tries >= 8:
                st["daily"], st["daily_ok"] = due_day, bool(ok and fresh)
            if not fresh:
                log(f"정밀 스캔 날짜가 아직 {due_day}가 아님 (시세 반영 전) - 30분 뒤 다시 시도 ({tries}/8)")
            did, sleep_s = "daily", 60
    elif wd == 5 and st.get("weekly") != week:
        attempt("weekly", week, [("급등 연구", run_research), ("매집 점수 검증", run_backtest), ("추세선 성적", run_trend)])
        did, sleep_s = "weekly", 60
    if did and did != "live":
        (DATA_DIR / "keeper_state.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    Path(f"/tmp/keeper_sleep_{MK['key']}").write_text(str(sleep_s))
    log(f"tick[{MK['key']}]: 현지 {now:%a %H:%M} · 한 일: {did or '없음'} · {sleep_s}초 쉼")
    return did, sleep_s


# --------------------------------------------------------------------------
# 데모/테스트용 가짜 데이터
# --------------------------------------------------------------------------
def synth(kind, seed, n=250):
    """kind: 'accum'(매집형) | 'noise'(무작위) | 'distrib'(분산형) | 'pumped'(이미 급등)"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp("2026-12-02"), periods=n)
    price, rows = 4.0 + rng.random() * 6, []
    for i in range(n):
        late = i >= n - 15
        vol = 300_000 * np.exp(rng.normal(0, 0.35))
        drift, pos = 0.0, rng.random()          # pos: 종가의 일중 위치(0=저가, 1=고가)
        width = 0.035 * np.exp(rng.normal(0, 0.3))
        if late and kind == "accum":
            vol *= 2.6; width *= 1.05; pos = 0.55 + rng.random() * 0.45; drift = 0.002
        elif late and kind == "distrib":
            vol *= 2.6; pos = rng.random() * 0.4; drift = -0.004
        elif late and kind == "pumped":
            vol *= 4; width *= 2; pos = 0.7 + rng.random() * 0.3; drift = 0.04
        op = price
        cl = op * (1 + drift + rng.normal(0, 0.012) + (pos - 0.5) * 0.02)
        lo = min(op, cl) - width * op * (pos if pos > 0 else 0.1) * 0.6
        hi = max(op, cl) + width * op * (1 - pos) * 0.6
        rows.append((op, hi, lo, cl, vol)); price = cl
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"])


def run_demo():
    kinds = ["accum"] * 6 + ["noise"] * 5 + ["distrib"] * 3 + ["pumped"] * 2
    items = []
    for i, k in enumerate(kinds):
        d = synth(k, 100 + i)
        row = {"name": f"DEMO{i + 1}", "description": f"샘플 종목 {i + 1} ({k})", "exchange": "NASDAQ",
               "sector": "Sample", "market_cap_basic": 4e7 * (i + 1), "float_shares_outstanding": 8e6 * (i + 1)}
        it = build_item(row, d, accumulation_score(d))
        if i == 1:
            apply_sec(it, {"offering": {"form": "424B5", "date": "2026-11-20"}, "shelf": None,
                           "insider_buy": 0, "insider_usd": 0, "filings_url": "https://www.sec.gov/"})
        if i == 0:
            apply_sec(it, {"offering": None, "shelf": None, "insider_buy": 2, "insider_usd": 184000,
                           "filings_url": "https://www.sec.gov/"})
        it["score"] = int(round(float(np.clip(it["score"], 0, 100))))
        it["_kind"] = k
        items.append(it)
    items.sort(key=lambda x: x["score"], reverse=True)
    for it in items:
        log(f"  {it['ticker']:<7}{it['_kind']:<8}{it['score']:>4}점  {it['parts']}")
    for it in items:
        it.pop("_kind")
    save_latest([it for it in items if it["score"] >= CONFIG["min_score"]], "2026-12-02",
                {"universe": 0, "scored": len(items), "shown": 0}, demo=True)
    demo_hist = [{"date": "2026-11-18", "ticker": "DEMO1", "name": "샘플 종목 1", "score": 82, "entry": 5.1,
                  "last": 6.4, "ret": 25.5, "max_ret": 41.0, "min_ret": -4.2, "days": 10, "demo": True},
                 {"date": "2026-11-20", "ticker": "DEMO4", "name": "샘플 종목 4", "score": 71, "entry": 8.0,
                  "last": 7.5, "ret": -6.3, "max_ret": 5.0, "min_ret": -11.0, "days": 8, "demo": True}]
    (DATA_DIR / "history.json").write_text(json.dumps(demo_hist, ensure_ascii=False), encoding="utf-8")

    # 실시간 샘플: 장 시작 2시간 뒤라고 가정
    rng = np.random.default_rng(7)
    live_rows = []
    for j, it in enumerate(items):
        avg = float(np.mean(it["bars"]["v"][-10:]))
        mult = [3.4, 0.9, 2.3, 1.1, 5.2, 0.7][j % 6]
        live_rows.append({"name": it["ticker"], "description": it["name"], "exchange": "NASDAQ",
                          "close": it["price"] * (1 + rng.normal(0.01, 0.015)), "change": float(rng.normal(1.2, 1.8)),
                          "volume": avg * 0.33 * mult, "average_volume_10d_calc": avg,
                          "market_cap_basic": it["market_cap"], "float_shares_outstanding": it["float"]})
    snap = live_snapshot(live_rows, 120, datetime.now(ET).replace(hour=11, minute=30), demo=True)
    (DATA_DIR / "live.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")

    # 과거 검증 샘플: 가짜 종목으로 계산 경로만 확인
    bt_bars = {f"S{i}": synth(k, 500 + i, n=260) for i, k in enumerate(kinds * 3)}
    st = backtest_stats(bt_bars)
    st.update({"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "from": "2026-06-01", "to": "2026-12-02", "demo": True})
    (DATA_DIR / "backtest.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    log("  실시간 샘플:", len(snap["hot"]), "개 /", "검증 샘플:", [(b["label"], b["n"], b["spike20"]) for b in st["buckets"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="가짜 데이터로 화면 확인용 파일 생성")
    ap.add_argument("--mode", choices=["daily", "live", "backtest", "research", "market", "tick", "trend", "intraday", "short"], default="daily")
    ap.add_argument("--force", action="store_true", help="live 모드를 장 시간이 아니어도 실행")
    ap.add_argument("--market", choices=["us", "kr"], default="us", help="us 미국(기본) / kr 국내")
    a = ap.parse_args()
    set_market(a.market)
    try:
        if a.demo:
            run_demo()
        elif a.mode == "live":
            run_live(a.force)
        elif a.mode == "backtest":
            run_backtest()
        elif a.mode == "research":
            try:
                run_research()
                (DATA_DIR / "research_debug.json").write_text(json.dumps({"ok": True, "at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
            except Exception:
                import traceback
                (DATA_DIR / "research_debug.json").write_text(json.dumps({"ok": False, "at": datetime.now(timezone.utc).isoformat(),
                                                                         "error": traceback.format_exc()[-2500:]}, ensure_ascii=False), encoding="utf-8")
                log(traceback.format_exc())
        elif a.mode == "market":
            run_market()
        elif a.mode == "trend":
            run_trend()
        elif a.mode == "intraday":
            run_intraday()
        elif a.mode == "short":
            run_short()
        elif a.mode == "tick":
            run_tick()
            # 국내 일정이 생기기 전에 시작된 자동 운영 실행은 미국만 부른다. 그 경우 여기서 국내도 같이 돌린다.
            if a.market == "us" and not os.environ.get("KEEPER_V"):
                set_market("kr")
                run_tick()
        else:
            run()
    except Exception as e:
        log(f"실패: {e}")
        sys.exit(1)     # 실패하면 기존 결과 파일을 건드리지 않고 종료
