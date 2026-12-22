"""日経・TOPIXのARX：米国変数の入れ方と実行時刻を比べるバックテスト（直近250営業日をテスト期間、2026/12/15 追加）
使い方（このフォルダで、fetch_all() の後に）: python backtest_arx.py
  先物などの1時間足（約2年分）を data/hourly.json に取得してから計算する（取得済みなら再利用。取り直すときは消す）。
M1 = v2（修正前）：係数は米国の終値ベースの日次変化で推定、入力は「米国の引けからの先物の変化」
M2 = v2.1（12/8修正）：係数は M1 と同じ、入力は「東京の大引けからの先物の変化」（ZN・ES で金利・VIX を代用）
M3 = 新案：係数も「東京の大引け → 翌朝8:00」の先物の変化で推定し、入力も東京の大引けからの変化
実行時刻：夕方＝前日 19:00 JST（授業後の実行に相当）、翌朝＝当日 8:00 JST
"""
import json, os, sys, numpy as np, pandas as pd
from zoneinfo import ZoneInfo
from fclib import Data, lr, us_factors, ARX_X, get
NY = ZoneInfo("America/New_York")
HOURLY = ["NQ=F", "YM=F", "ES=F", "ZN=F", "DX-Y.NYB", "JPY=X", "NIY=F"]   # NIY=F は backtest_cme.py で使う
if not os.path.exists("data/hourly.json"):
    json.dump({t: get(t, "range=730d&interval=1h") for t in HOURLY}, open("data/hourly.json", "w"))
d = Data(json.load(open("data/yahoo.json"))); H = json.load(open("data/hourly.json"))

def hser(t):
    r = H[t]; q = r["indicators"]["quote"][0]
    s = pd.Series(q["close"], index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()
    return s[~s.index.duplicated(keep="last")]
HS = {t: hser(t) for t in H}
END = {t: (s.index + pd.Timedelta(hours=1)) for t, s in HS.items()}

def val(t, when):
    i = END[t].searchsorted(when, side="right") - 1
    return HS[t].iloc[i] if i >= 0 else np.nan
def lval(t, when): return np.log(val(t, when))
def us_close(U): return pd.Timestamp(U.year, U.month, U.day, 16, 0, tz=NY).tz_convert("UTC")

FUT = ["YM=F", "NQ=F", "ES=F", "ZN=F", "DX-Y.NYB", "JPY=X"]
fac = us_factors(d, None)
M = pd.DataFrame({"NASDAQ": lr(d.daily("^IXIC")["close"]), "SOX": lr(d.daily("^SOX")["close"])}).dropna().iloc[-250:]
beta_sox = float(np.polyfit(M["NASDAQ"], M["SOX"], 1)[0])
tnx = d.daily("^TNX")["close"].diff(); vix = d.daily("^VIX")["close"].diff()
def bfit(y, x):
    z = pd.DataFrame({"y": y, "x": x}).dropna().iloc[-500:]; return float((z.y * z.x).sum() / (z.x ** 2).sum())
b_zn = bfit(tnx, lr(d.daily("ZN=F")["close"])); b_es = bfit(vix, lr(d.daily("ES=F")["close"]))

def build(ticker):
    jp = lr(d.daily(ticker)["close"]).dropna(); rows = []
    start = HS["NQ=F"].index[0] + pd.Timedelta(days=3)
    for i in range(1, len(jp)):
        t0, t1 = jp.index[i - 1], jp.index[i]
        sel = fac[(fac.index >= t0) & (fac.index < t1)]
        if not len(sel): continue
        full = sel[ARX_X[1:]].sum()
        if pd.Timestamp(t0).tz_localize("UTC") < start: rows.append(dict(d=t1, y=jp.iloc[i], ar=jp.iloc[i - 1], **full)); continue
        tc = pd.Timestamp(t0.year, t0.month, t0.day, 6, 0, tz="UTC")
        eve = pd.Timestamp(t0.year, t0.month, t0.day, 10, 0, tz="UTC")                        # 19:00 JST
        mor = pd.Timestamp(t1.year, t1.month, t1.day, 0, 0, tz="UTC") - pd.Timedelta(hours=1)  # 8:00 JST
        Ulast_before = max(U for U in fac.index if U < t0) if (fac.index < t0).any() else None
        uc_prev = us_close(Ulast_before)               # 東京の t0 セッションより前の最後の米国引け
        uc_last = us_close(sel.index[-1])              # t0〜t1 の最後の米国引け
        r = dict(d=t1, y=jp.iloc[i], ar=jp.iloc[i - 1], **full)
        for f in FUT:
            c = 0.5 * (lval(f, tc) + lval(f, tc + pd.Timedelta(hours=1)))
            k = f.split("=")[0].replace("DX-Y.NYB", "DXY").lower()
            r[f"{k}_b"] = lval(f, mor) - c                    # 東京の大引け → 翌朝
            r[f"{k}_e"] = lval(f, eve) - c                    # 東京の大引け → 夕方19時
            r[f"{k}_a"] = c - lval(f, uc_prev)                # 前の米国引け → 東京の大引け（東京の終値に織り込み済み）
            r[f"{k}_m1"] = lval(f, eve) - lval(f, uc_prev)    # v2 の入力（米国引け → 夕方）
            r[f"{k}_post"] = lval(f, mor) - lval(f, uc_last)  # 米国引け → 翌朝
        r["sox_b"] = full["sox"] - beta_sox * r["nq_a"] + beta_sox * r["nq_post"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("d")

def ols(Z, ycol, xcols):
    A = np.column_stack([np.ones(len(Z)), Z[xcols].values]); return np.linalg.lstsq(A, Z[ycol].values, rcond=None)[0]
def pred(b, X): return b[0] + X @ b[1:]

def evaluate(ticker, label):
    Z = build(ticker); Zh = Z.dropna(subset=["nq_b"])
    test = Zh.index[-250:]; cut = test[0]
    tr_full = Z[(Z.index < cut) & (Z.index >= cut - pd.Timedelta(days=int(365.25 * 6)))]
    bF = ols(tr_full, "y", ARX_X)                                # v2 の係数（6年）
    T = Zh.loc[test]; y = T["y"].values; rw = np.sqrt(np.mean(y ** 2)); out = {}
    def rep(name, p): out[name] = (np.sqrt(np.mean((y - p) ** 2)) / rw, np.mean(np.sign(p) == np.sign(y)))
    ar = T["ar"].values
    # 夕方の実行
    X1 = np.column_stack([ar, T.ym_m1, T.nq_m1, beta_sox * T.nq_m1, T.dxy_m1, 0 * ar, 0 * ar]); rep("M1 v2（夕方）", pred(bF, X1))
    X2 = np.column_stack([ar, T.ym_e, T.nq_e, beta_sox * T.nq_e, T.dxy_e, b_zn * T.zn_e, b_es * T.es_e]); rep("M2 v2.1（夕方）", pred(bF, X2))
    tr = Zh[Zh.index < cut]
    sets = {"M3a 6変数": ["ym", "nq", "sox", "dxy", "zn", "es"], "M3b 半導体・ドル・金利・円": ["nq", "sox", "dxy", "zn", "jpy"],
            "M3c 半導体・円": ["nq", "sox", "jpy"]}
    for nm, ks in sets.items():
        cols = ["ar"] + [f"{k}_b" for k in ks]; b3 = ols(tr, "y", cols)
        Xe = np.column_stack([ar] + [(beta_sox * T.nq_e if k == "sox" else T[f"{k}_e"]) for k in ks]); rep(f"{nm}（夕方）", pred(b3, Xe))
        Xm = T[cols].values; rep(f"{nm}（翌朝）", pred(b3, Xm))
        if nm.startswith("M3b"): coef3 = dict(zip(["const"] + cols, b3))
    # 翌朝の実行：v2.1（実現した米国の日次変化 ＋ 米国引け後の先物）
    Xm2 = np.column_stack([ar, T.dji + T.ym_post, T.ixic + T.nq_post, T.sox + beta_sox * T.nq_post, T.dxy + T.dxy_post,
                           T.tnx + b_zn * T.zn_post, T.vix + b_es * T.es_post]); rep("M2 v2.1（翌朝）", pred(bF, Xm2))
    print(f"\n=== {label}  テスト {test[0].date()}〜{test[-1].date()}（{len(test)}日）、学習（M3）{len(tr)}日")
    for k, (rr, hh) in out.items(): print(f"  {k:30s} RMSE比 {rr:.3f}  的中率 {hh:.1%}")
    print("  M3b の係数", {k: round(v, 4) for k, v in coef3.items()})
    return out

HOURS = {"19:00": 10, "23:30(米国寄り)": 14.5, "02:00": 17, "06:30(米国引け後)": 21.5, "08:00(翌朝)": 23}
def by_time(ticker, label):
    Z = build(ticker); Zh = Z.dropna(subset=["nq_b"]); test = Zh.index[-250:]; cut = test[0]
    tr = Z[(Z.index < cut) & (Z.index >= cut - pd.Timedelta(days=int(365.25 * 6)))]; bF = ols(tr, "y", ARX_X)
    y = Zh.loc[test, "y"].values; rw = np.sqrt(np.mean(y ** 2)); print(f"\n=== {label}（v2.1、直近250日、RW比のRMSE・的中率）")
    jp = lr(d.daily(ticker)["close"]).dropna(); res = {}
    for nm, h in HOURS.items():
        P = []
        for t1 in test:
            t0 = jp.index[jp.index.get_loc(t1) - 1]
            base = pd.Timestamp(t0.year, t0.month, t0.day, tz="UTC") if h < 21 else pd.Timestamp(t1.year, t1.month, t1.day, tz="UTC") - pd.Timedelta(days=1)
            now = base + pd.Timedelta(hours=h)   # 翌朝の時刻は予測対象日の前日基準（週末・祝日をまたぐ場合）
            sel = fac[(fac.index >= t0) & (fac.index < t1)]
            done = [U for U in sel.index if us_close(U) <= now]
            last = max(us_close(U) for U in fac.index if us_close(U) <= now)
            tc = pd.Timestamp(t0.year, t0.month, t0.day, 6, 0, tz="UTC")
            ref = max(tc + pd.Timedelta(minutes=30), last)
            def ch(f):
                a = (0.5 * (lval(f, tc) + lval(f, tc + pd.Timedelta(hours=1)))) if ref == tc + pd.Timedelta(minutes=30) else lval(f, ref)
                return lval(f, now) - a
            real = sel.loc[done, ARX_X[1:]].sum() if done else pd.Series(0.0, index=ARX_X[1:])
            x = [Zh.loc[t1, "ar"], real.dji + ch("YM=F"), real.ixic + ch("NQ=F"), real.sox + beta_sox * ch("NQ=F"),
                 real.dxy + ch("DX-Y.NYB"), real.tnx + b_zn * ch("ZN=F"), real.vix + b_es * ch("ES=F")]
            P.append(bF[0] + np.dot(bF[1:], x))
        P = np.array(P); res[nm] = P
        print(f"  {nm:18s} RMSE比 {np.sqrt(np.mean((y - P) ** 2)) / rw:.3f}  的中率 {np.mean(np.sign(P) == np.sign(y)):.1%}")
    return res

if __name__ == "__main__":
    print("beta_sox", round(beta_sox, 3), "beta_zn", round(b_zn, 2), "beta_es", round(b_es, 1))
    for tk, lab in [("^N225", "日経平均"), ("1306.T", "TOPIX（1306.T）")]:
        evaluate(tk, lab); by_time(tk, lab)
