#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""予測モデル v2 の共通部品（データ取得・カレンダー・時刻）。

  python -c "from fclib import fetch_all; fetch_all()"

Yahoo chart API から日足（6年）・5分足（1日/5日）・1時間足（730日）を取得し、
data/yahoo_cache/ に JSON で保存する。オフライン再計算は Yahoo(offline=True) で行う。
"""
import datetime as dt, json, pathlib, time, urllib.parse
import numpy as np, pandas as pd, requests

JST, NY, LON, UTC = "Asia/Tokyo", "America/New_York", "Europe/London", "UTC"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36")
DATA = pathlib.Path("data")
CACHE = DATA / "yahoo_cache"

# 表示名, Yahoo シンボル, 種別, 設定
#  profile: 時間帯別の分散按分に使う1時間足, ptz: その集計に使うタイムゾーン
#  iv: 区間に使うインプライド・ボラティリティ, settle: 先物の清算時刻(ET), fut: 米国指数の夜間先物
IND = [
    ("日経平均株価", "^N225", "jp", {"profile": "NIY=F", "ptz": JST, "iv": "^VIX"}),
    ("TOPIX", "1306.T", "jp", {"profile": "NIY=F", "ptz": JST, "iv": "^VIX"}),
    ("USD-JPY", "JPY=X", "fx", {"profile": "JPY=X", "ptz": UTC, "iv": None}),
    ("EUR-JPY", "EURJPY=X", "fx", {"profile": "EURJPY=X", "ptz": UTC, "iv": None}),
    ("CNY-JPY", "CNYJPY=X", "fx", {"profile": "JPY=X", "ptz": UTC, "iv": None}),
    ("BTC-JPY", "BTC-JPY", "btc", {"profile": "BTC-JPY", "ptz": UTC, "iv": None}),
    ("WTI原油先物", "CL=F", "fut", {"profile": "CL=F", "ptz": NY, "settle": (14, 30), "iv": "^OVX"}),
    ("金", "GC=F", "fut", {"profile": "GC=F", "ptz": NY, "settle": (13, 30), "iv": "^GVZ"}),
    ("ダウ平均株価", "^DJI", "us", {"profile": "YM=F", "ptz": NY, "fut": "YM=F", "iv": "^VIX"}),
    ("NASDAQ", "^IXIC", "us", {"profile": "NQ=F", "ptz": NY, "fut": "NQ=F", "iv": "^VXN"}),
]
SHORT = {"日経平均株価": "日経平均", "TOPIX": "TOPIX", "USD-JPY": "USD-JPY", "EUR-JPY": "EUR-JPY",
         "CNY-JPY": "CNY-JPY", "BTC-JPY": "BTC-JPY", "WTI原油先物": "WTI", "金": "金",
         "ダウ平均株価": "ダウ", "NASDAQ": "NASDAQ"}

# ARX の説明変数（米国の日次）と、引け後の変化を推定するための「夜間の代理」
US_X = {"dji": "^DJI", "ixic": "^IXIC", "sox": "^SOX", "dxy": "DX-Y.NYB", "tnx": "^TNX", "vix": "^VIX"}
US_PROXY = {"dji": "YM=F", "ixic": "NQ=F", "sox": "NQ=F", "dxy": "DX-Y.NYB", "tnx": "ZN=F", "vix": "ES=F"}

DAILY = ["^N225", "1306.T", "JPY=X", "EURJPY=X", "CNYJPY=X", "CNY=X", "BTC-JPY", "CL=F", "GC=F",
         "^DJI", "^IXIC", "^SOX", "DX-Y.NYB", "^TNX", "^VIX", "^VXN", "^GVZ", "^OVX",
         "NIY=F", "YM=F", "NQ=F", "ES=F", "ZN=F"]
FIVE = ["^N225", "1306.T", "JPY=X", "EURJPY=X", "CNYJPY=X", "CNY=X", "BTC-JPY", "CL=F", "GC=F",
        "^DJI", "^IXIC", "^SOX", "DX-Y.NYB", "^TNX", "^VIX", "NIY=F", "YM=F", "NQ=F", "ES=F", "ZN=F"]
HOURLY = ["JPY=X", "EURJPY=X", "BTC-JPY", "CL=F", "GC=F", "YM=F", "NQ=F", "NIY=F", "CNYJPY=X", "CNY=X"]


# ───────────────────────── データ取得 ─────────────────────────
class Yahoo:
    def __init__(self, cache=CACHE, offline=False, reuse=False):
        self.cache = pathlib.Path(cache); self.cache.mkdir(parents=True, exist_ok=True)
        self.offline, self.reuse, self.meta = offline, reuse, {}

    def _fn(self, s, iv, rg):
        return self.cache / f"{s.replace('^', '_').replace('=', '_')}__{iv}_{rg}.json"

    def raw(self, s, iv, rg, tries=6):
        fn = self._fn(s, iv, rg)
        if self.offline or (self.reuse and fn.exists()):
            return json.loads(fn.read_text())
        last = None
        for i in range(tries):                       # query1 / query2 を交互にリトライ
            host = "query1" if i % 2 == 0 else "query2"
            url = (f"https://{host}.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(s)}"
                   f"?interval={iv}&range={rg}&includePrePost=false")
            try:
                r = requests.get(url, headers={"User-Agent": UA}, timeout=25)
                if r.status_code == 200 and r.json().get("chart", {}).get("result"):
                    fn.write_text(r.text); time.sleep(0.2); return r.json()
                last = f"{host}: HTTP {r.status_code}"
            except Exception as e:  # noqa: BLE001
                last = f"{host}: {e!r}"
            time.sleep(1 + i)
        raise RuntimeError(f"Yahoo 取得失敗 {s} {iv}/{rg}: {last}")

    def get(self, s, iv, rg):
        res = self.raw(s, iv, rg)["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close")},
                          index=pd.to_datetime(res.get("timestamp", []), unit="s", utc=True)).dropna(subset=["close"])
        self.meta[(s, iv, rg)] = res["meta"]
        return df.astype(float)

    def daily(self, s, rg="6y"):
        """日足。index = 取引所ローカルの日付 (naive)。同じ日付が2本あるときは先頭（確定値）を使う。"""
        df = self.get(s, "1d", rg)
        tz = self.meta[(s, "1d", rg)]["exchangeTimezoneName"]
        df.index = df.index.tz_convert(tz).normalize().tz_localize(None)
        return df[~df.index.duplicated(keep="first")]

    def last(self, s):
        """現在値と時刻（5分足1日の meta）。"""
        m = self.meta.get((s, "5m", "1d")) or self.raw(s, "5m", "1d")["chart"]["result"][0]["meta"]
        return float(m["regularMarketPrice"]), pd.Timestamp(m["regularMarketTime"], unit="s", tz=UTC)


def contract_candidates(today):
    """WTI（直近3限月）と金（偶数月の直近3限月）の個別限月シンボル。"""
    codes = "FGHJKMNQUVXZ"; cl, gc = [], []
    for i in range(0, 6):
        m = (today.month - 1 + i) % 12 + 1; y = today.year + (today.month - 1 + i) // 12
        if 1 <= i <= 3: cl.append((f"CL{codes[m - 1]}{y % 100:02d}.NYM", y, m))
        if m % 2 == 0 and len(gc) < 3: gc.append((f"GC{codes[m - 1]}{y % 100:02d}.CMX", y, m))
    return cl, gc


def fetch_all(cache=CACHE, extra=()):
    """授業日に1回実行する。全シンボルを取り直して cache に保存し、取得時刻を記録する。"""
    Y = Yahoo(cache)
    now = pd.Timestamp.now(tz=JST).floor("s")
    ok, ng = [], []
    cl, gc = contract_candidates(now.tz_convert(NY))
    jobs = ([(s, "1d", "6y") for s in DAILY] + [(s, "5m", "1d") for s in FIVE] +
            [(s, "5m", "5d") for s in FIVE] + [(s, "60m", "730d") for s in HOURLY] +
            [(c[0], "1d", "3mo") for c in cl + gc] + [(s, "1d", "6y") for s in extra])
    for s, iv, rg in jobs:
        try:
            Y.raw(s, iv, rg); ok.append(f"{s} {iv}/{rg}")
        except Exception as e:  # noqa: BLE001
            ng.append(f"{s} {iv}/{rg}: {e}")
    (pathlib.Path(cache) / "_fetched_at.txt").write_text(str(now))
    print(f"取得時刻 {now:%Y-%m-%d %H:%M:%S} JST / 成功 {len(ok)} 件 / 失敗 {len(ng)} 件")
    for x in ng: print("  失敗:", x)
    return now


# ───────────────────────── 時刻・カレンダー ─────────────────────────
class Calendar:
    def __init__(self, jp_holidays=(), us_holidays=()):
        self.jp, self.us = set(jp_holidays), set(us_holidays)

    def is_bday(self, d, kind):
        if kind == "btc": return True
        if d.weekday() >= 5: return False
        s = d.strftime("%Y-%m-%d")
        if kind == "jp" and s in self.jp: return False
        if kind in ("us", "fut") and s in self.us: return False
        return True

    def shift(self, d, kind, n):
        step = 1 if n > 0 else -1
        for _ in range(abs(n)):
            d = d + pd.Timedelta(days=step)
            while not self.is_bday(d, kind): d = d + pd.Timedelta(days=step)
        return d


def ts(d, hh, mm, tz):
    return pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=hh, minute=mm, tz=tz)


def target_time(kind, d, opt):
    """日付 d の値が「いつの価格か」。"""
    if kind == "jp": return ts(d, 15, 30, JST)                    # 東証大引け
    if kind == "us": return ts(d, 16, 0, NY)                      # NY 大引け
    if kind == "fut": return ts(d, *opt["settle"], NY)            # 清算値 (CL 14:30 / GC 13:30 ET)
    if kind == "fx": return ts(d, 0, 0, LON)                      # Yahoo 為替日足の「終値」= その日のロンドン0時（JST 9時頃）
    if kind == "btc": return ts(d + pd.Timedelta(days=1), 0, 0, UTC)   # UTC 24時 (= 翌日 9:00 JST)
    raise ValueError(kind)


def session_end(kind, d):
    """日足バー d の高値・安値が確定する時刻。"""
    if kind == "jp": return ts(d, 15, 30, JST)
    if kind == "us": return ts(d, 16, 0, NY)
    if kind == "fut": return ts(d, 17, 0, NY)
    if kind == "fx": return ts(d + pd.Timedelta(days=1), 0, 0, LON)
    if kind == "btc": return ts(d + pd.Timedelta(days=1), 0, 0, UTC)
    raise ValueError(kind)


def market_state(kind, now, cal):
    n_j, n_n = now.tz_convert(JST), now.tz_convert(NY)
    if kind == "jp":
        d = n_j.normalize().tz_localize(None)
        if not cal.is_bday(d, "jp"): return "休場"
        hm = n_j.hour * 60 + n_j.minute
        if hm < 540: return "取引前"
        if hm < 930: return "取引中（昼休み）" if 690 <= hm < 750 else "取引中"
        return "当日の取引終了"
    if kind == "us":
        d = n_n.normalize().tz_localize(None)
        if not cal.is_bday(d, "us"): return "休場"
        hm = n_n.hour * 60 + n_n.minute
        if hm < 570: return "引け後（前日の立会終了、当日の立会前。先物は取引中）"
        return "取引中" if hm < 960 else "引け後"
    if kind == "btc": return "取引中（24時間365日）"
    wd, hm = n_n.weekday(), n_n.hour * 60 + n_n.minute
    closed = (wd == 5) or (wd == 4 and hm >= 1020) or (wd == 6 and hm < (1020 if kind == "fx" else 1080))
    if closed: return "休場（週末）"
    if kind == "fut" and 1020 <= hm < 1080: return "休止（日次メンテナンス）"
    return "取引中（24時間）" if kind == "fx" else "取引中（電子取引、当日の清算値は未確定）"


def fx_fix_live(d, hourly, now):
    """為替日足の取引中の足は close が現在値になっている。完了した足の close（= ロンドン0時の値）に合わせ、
    取引中の足の close をその日のロンドン0時の1時間足始値に置き換える。"""
    d = d.copy()
    for D in d.index:
        if session_end("fx", D) > now:
            t = ts(D, 0, 0, LON)
            d.loc[D, "close"] = float(hourly.open[t]) if t in hourly.index else float(d.open[D])
    return d


def price_at(df5, t):
    """時刻 t の価格 = t までに終わった最後の5分足の終値。"""
    x = df5[df5.index <= t - pd.Timedelta(minutes=5)]
    return float(x.close.iloc[-1]) if len(x) else float(df5.open.iloc[0])


def fix_1306(e):
    """1306.T の 1/10 異常値を移動中央値で補正する。補正した日付を返す。"""
    e = e.copy()
    med = e.close.rolling(21, center=True, min_periods=5).median()
    bad = list(e.index[e.close / med < 0.2])
    e.loc[bad, ["open", "high", "low", "close"]] *= 10
    for c in ("open", "high", "low"):                       # 個別の値だけ 1/10 のケース
        bb = e.index[e[c] / med < 0.2]; e.loc[bb, c] *= 10
        bad += [d for d in bb if d not in bad]
    return e, sorted(bad)


def cl_last_trade(y, m, cal):
    """WTI 限月 (y, m) の取引最終日 = 前月25日の3営業日前（25日が休日なら4営業日前）。"""
    pm = pd.Timestamp(year=y if m > 1 else y - 1, month=m - 1 if m > 1 else 12, day=25)
    n = 3 if cal.is_bday(pm, "fut") else 4
    return cal.shift(pm, "fut", -n)
