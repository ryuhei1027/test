"""終値予測モデル v2 の共通関数（データ取得・ARX・区間・シナリオ）
v1からの変更点（2026/11/18の答え合わせと過去2年の検証にもとづく）
  1. 区間：HAR（Parkinson）＋インプライド・ボラ（VIX/VXN/GVZ/OVX）の混合 → 直近250日の実現値で倍率を再較正 → t分布の分位点
  2. 日経・TOPIXのARXに ドル指数・米10年金利・VIX の変化を追加
  3. TOPIXはTOPIX単独のARXを採用（NT倍率一定の換算は検算のみ）
  4. 共通ショックのシナリオ：過去1年の相関（予測対象の時刻に合わせて整列）で、1つのショックから全指標の動きを同時に計算
"""
import json, time, urllib.request, urllib.parse, sys, datetime as dt
import numpy as np, pandas as pd
from scipy import stats
UTC = dt.timezone.utc; JST = dt.timezone(dt.timedelta(hours=9))
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
MAIN = {"日経平均": "^N225", "TOPIX": "1306.T", "USD-JPY": "JPY=X", "EUR-JPY": "EURJPY=X", "CNY-JPY": "CNYJPY=X",
        "BTC-JPY": "BTC-JPY", "WTI原油": "CL=F", "金": "GC=F", "ダウ平均": "^DJI", "NASDAQ": "^IXIC"}
AUX = ["NIY=F", "YM=F", "NQ=F", "^SOX", "^VIX", "^VXN", "^GVZ", "^OVX", "DX-Y.NYB", "^TNX",
       "ES=F", "ZN=F"]   # ES=F・ZN=F: 東京の大引け後の VIX・米10年金利の変化を推定する24時間の代理（2026/12/08 追加）
IVMAP = {"^DJI": "^VIX", "^IXIC": "^VXN", "GC=F": "^GVZ", "CL=F": "^OVX", "1306.T": "^VIX"}
FX = {"JPY=X", "EURJPY=X", "CNYJPY=X"}

def get(t, q):
    for i in range(6):
        host = ["query1", "query2"][i % 2]
        url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(t)}?{q}"
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25))["chart"]["result"][0]
        except Exception as e:
            print("  retry", t, host, e, file=sys.stderr); time.sleep(1 + i)
    return None

def fetch_all(path="data/yahoo.json", extra=()):
    out = {}
    for t in list(MAIN.values()) + AUX + list(extra):
        rng = "5d" if t == "NIY=F" else "2d"   # NIY=F は連休明けでも前回の東京の大引けまで遡れるように5日分（2026/12/22）
        out[t] = {"m5": get(t, f"range={rng}&interval=5m&includePrePost=true"), "d1": get(t, "range=6y&interval=1d")}
        print(t, "ok" if out[t]["d1"] else "FAIL")
    out["_fetched_utc"] = dt.datetime.now(UTC).isoformat()
    json.dump(out, open(path, "w")); return out

class Data:
    def __init__(self, D): self.D = D; self.now = dt.datetime.fromisoformat(D["_fetched_utc"])
    def daily(self, t, upto=None):
        d = self.D[t]["d1"]; q = d["indicators"]["quote"][0]
        idx = pd.to_datetime([dt.datetime.fromtimestamp(a, UTC).date() for a in d["timestamp"]])
        df = pd.DataFrame({k: q[k] for k in ["open", "high", "low", "close"]}, index=idx).astype(float)
        df = df[~df.index.duplicated(keep="first")].dropna()      # 同日2本（取引中の足）は先頭＝確定値を採用
        if t == "1306.T":                                           # 1/10で記録された異常値の補正
            med = df["close"].rolling(21, center=True, min_periods=5).median()
            df.loc[(df["close"] / med) < 0.3, ["open", "high", "low", "close"]] *= 10
        if upto is not None: df = df[df.index <= pd.Timestamp(upto)]
        return df
    def last(self, t):
        m = self.D[t]["m5"]; q = m["indicators"]["quote"][0]
        pts = [(a, c) for a, c in zip(m["timestamp"], q["close"]) if c is not None]
        return pts[-1][1], dt.datetime.fromtimestamp(pts[-1][0], UTC)
    def at(self, t, when):
        m = self.D[t]["m5"]; q = m["indicators"]["quote"][0]
        pts = [(a, c) for a, c in zip(m["timestamp"], q["close"]) if c is not None and a <= when.timestamp() + 60]
        return pts[-1][1] if pts else None

def lr(s): return np.log(s).diff()

# ---------------- 区間 ----------------
def interval_model(data, t, upto):
    """日次の分散予測器を作る。返り値 f(h_list) → 対数リターンの分散（h_listは各期の重み：端数日も可）"""
    df = data.daily(t, upto); r = lr(df["close"])
    pk = ((np.log(df["high"] / df["low"])) ** 2 / (4 * np.log(2))).replace(0, np.nan).dropna()
    X = pd.DataFrame({"d": pk, "w": pk.rolling(5).mean(), "m": pk.rolling(22).mean()}).dropna()
    y = pk.shift(-1).reindex(X.index).dropna(); Xf = X.loc[y.index]
    b = np.linalg.lstsq(np.column_stack([np.ones(len(Xf)), Xf.values]), y.values, rcond=None)[0]
    har_fit = pd.Series(np.column_stack([np.ones(len(X)), X.values]) @ b, index=X.index).clip(lower=1e-9)
    F = pd.DataFrame({"har": har_fit, "y": r.shift(-1)})
    iv_last = None
    if t in IVMAP:
        iv = data.daily(IVMAP[t], upto)["close"] / 100
        F["iv2"] = (iv.reindex(F.index, method="ffill") ** 2) / 252; iv_last = float(iv.iloc[-1])
    Fe = F.dropna()
    cut = Fe.index.max() - pd.Timedelta(days=365)
    tr = Fe[Fe.index <= cut]
    if "iv2" in F:
        w = np.clip(np.linalg.lstsq(np.column_stack([tr["har"], tr["iv2"]]), tr["y"] ** 2, rcond=None)[0], 0, None)
    else:
        w = np.array([float((tr["y"] ** 2).mean() / tr["har"].mean())])
    base = Fe["har"] * w[0] + (Fe["iv2"] * w[1] if "iv2" in Fe else 0)
    ratio = float((Fe["y"] ** 2 / base).iloc[-250:].mean())                    # 直近250日で再較正
    z = (Fe["y"] / np.sqrt(base * ratio)).iloc[-500:]
    kurt = max(stats.kurtosis(z, fisher=True, bias=False), 0.3)
    nu = float(np.clip(6 / kurt + 4, 3.5, 30)); q = float(stats.t.ppf(0.975, nu) * np.sqrt((nu - 2) / nu))
    hist = list(pk.values)
    def har_path(n):
        h = list(hist); out = []
        for _ in range(n):
            f = max(b[0] + b[1] * h[-1] + b[2] * np.mean(h[-5:]) + b[3] * np.mean(h[-22:]), 1e-9); out.append(f); h.append(f)
        return out
    def var(weights, intraday_first=False):
        hp = har_path(len(weights)); tot = 0.0
        for i, (wt, hv) in enumerate(zip(weights, hp)):
            if i == 0 and intraday_first:   # 東京の当日残り：日中分散（Parkinsonそのもの）を時間按分
                tot += wt * hv; continue
            v = hv * w[0] + ((iv_last ** 2 / 252) * w[1] if iv_last is not None else 0)
            tot += wt * v * ratio
        return tot
    info = dict(har_coef=b.tolist(), w=w.tolist(), ratio=ratio, nu=nu, q=q, iv_last=iv_last)
    return var, q, info

# ---------------- ARX（日経・TOPIX） ----------------
ARX_X = ["ar", "dji", "ixic", "sox", "dxy", "tnx", "vix"]
def us_factors(data, upto):
    return pd.DataFrame({"dji": lr(data.daily("^DJI", upto)["close"]), "ixic": lr(data.daily("^IXIC", upto)["close"]),
                         "sox": lr(data.daily("^SOX", upto)["close"]), "dxy": lr(data.daily("DX-Y.NYB", upto)["close"]),
                         "tnx": data.daily("^TNX", upto)["close"].diff(), "vix": data.daily("^VIX", upto)["close"].diff()}).dropna()
def arx_fit(data, t, upto):
    jp = lr(data.daily(t, upto)["close"]).dropna(); fac = us_factors(data, upto); rows = []
    for i in range(1, len(jp)):
        t0, t1 = jp.index[i - 1], jp.index[i]
        sel = fac[(fac.index >= t0) & (fac.index < t1)]
        if len(sel): rows.append([t1, jp.iloc[i], jp.iloc[i - 1], *sel[ARX_X[1:]].sum().values])
    Z = pd.DataFrame(rows, columns=["d", "y"] + ARX_X).set_index("d")
    Z = Z[Z.index >= Z.index.max() - pd.Timedelta(days=int(365.25 * 6))]
    A = np.column_stack([np.ones(len(Z)), Z[ARX_X].values]); b = np.linalg.lstsq(A, Z["y"].values, rcond=None)[0]
    cut = Z.index.max() - pd.Timedelta(days=365); tr, te = Z[Z.index <= cut], Z[Z.index > cut]
    bt = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), tr[ARX_X].values]), tr["y"].values, rcond=None)[0]
    pe = np.column_stack([np.ones(len(te)), te[ARX_X].values]) @ bt
    return dict(coef=dict(zip(["const"] + ARX_X, b.tolist())), n=len(Z),
                oos_rmse_ratio=float(np.sqrt(np.mean((te["y"] - pe) ** 2)) / np.sqrt(np.mean(te["y"] ** 2))),
                oos_hit=float(np.mean(np.sign(pe) == np.sign(te["y"]))))

# ---------------- 共通ショックのシナリオ ----------------
def aligned_returns(data, upto, days=365):
    al = {}
    for n, t in MAIN.items():
        if t in ("^N225", "1306.T"): continue
        r = lr(data.daily(t, upto)["close"]); al[n] = r.shift(-1) if t in FX else r   # 為替は d 9:00JST → 翌日の変化が米国d
    al["ドル指数"] = lr(data.daily("DX-Y.NYB", upto)["close"]); al["米10年金利(%pt)"] = data.daily("^TNX", upto)["close"].diff()
    al["SOX"] = lr(data.daily("^SOX", upto)["close"])
    M = pd.DataFrame(al).dropna(); return M[M.index >= M.index.max() - pd.Timedelta(days=days)]
def conditional(M, shocks):
    """多変量正規の条件付き期待値：E[x | 指定変数=値]（平均0として、ショックに対する同時の動きを返す）"""
    keys = list(shocks); S = M.cov()                     # 平常時（ベースライン予測）からの乖離として計算
    Syy = S.loc[keys, keys].values; Sxy = S.loc[:, keys].values
    d = np.array([shocks[k] for k in keys])
    return pd.Series(Sxy @ np.linalg.solve(Syy, d), index=M.columns)
