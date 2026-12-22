"""日経・TOPIXの点予測：CME日経平均先物（v2.3）とARX（v2.1）の比較（2026/12/22 追加）
使い方（このフォルダで、fetch_all() の後に）: python backtest_cme.py
  前提：data/hourly.json（1時間足、約2年分）。古い hourly.json に NIY=F が無ければ、消して取り直す。
  CME：先物の「東京の大引け → 実行時刻」の対数変化率 n をそのまま使う。日経 = n、TOPIX = β n（β は前日までの直近500日で毎日更新。model2.py と同じ）。
  ARX：係数は各期間の開始前の6年だけで推定する。
  前半・後半に分けて、両方で同じ結論になるかを見る。表の数字は、前日終値のままの予測を1としたRMSEの比（小さいほど良い）。
  1時間足のため、大引け（15:30）の値は 15:00 と 16:00 の平均で近似している。
"""
import numpy as np, pandas as pd, backtest_arx as B
from fclib import lr, ARX_X
X6 = ARX_X[1:]; fac = B.fac; closes = sorted((B.us_close(U), U) for U in fac.index[-700:])
HOURS = {"19:00": 10, "20:30": 11.5, "23:30(米国寄り)": 14.5, "02:00": 17, "06:30(米国引け後)": 21.5, "08:00(翌朝)": 23}

def compare(tk, label):
    jp = lr(B.d.daily(tk)["close"]).dropna(); rows = []
    for i in range(1, len(jp)):
        t0, t1 = jp.index[i - 1], jp.index[i]; s = fac[(fac.index >= t0) & (fac.index < t1)]
        if len(s): rows.append((t0, t1, jp.iloc[i], jp.iloc[i - 1], *s[X6].sum().values))
    Z = pd.DataFrame(rows, columns=["t0", "t1", "y", "ar"] + X6).set_index("t1")
    H = Z[Z["t0"] >= B.HS["NIY=F"].index[0].tz_localize(None).normalize() + pd.Timedelta(days=4)]
    test, val = H.index[-250:], H.index[:-250]
    def coef(cut):
        T = Z[(Z.index < cut) & (Z.index >= cut - pd.Timedelta(days=2192))]
        return np.linalg.lstsq(np.column_stack([np.ones(len(T)), T[ARX_X].values]), T.y.values, rcond=None)[0]
    b1, b2 = coef(val[0]), coef(test[0])
    if tk == "^N225": beta = pd.Series(1.0, index=H.index)
    else:
        r = np.log(pd.DataFrame({"y": B.d.daily(tk)["close"], "x": B.d.daily("^N225")["close"]}).dropna()).diff().dropna()
        roll = (r.x * r.y).rolling(500).sum() / (r.x ** 2).rolling(500).sum(); beta = roll.shift(1).reindex(H.index, method="ffill")
    print(f"\n=== {label}  前半 {val[0].date()}〜{val[-1].date()}（{len(val)}日）、後半 {test[0].date()}〜{test[-1].date()}（{len(test)}日）、β {beta.iloc[0]:.3f} → {beta.iloc[-1]:.3f}")
    for nm, h in HOURS.items():
        P, N = {}, {}
        for t1, r in H.iterrows():
            day = r.t0 if h < 21 else t1 - pd.Timedelta(days=1)          # 米国の引け後の実行は、予測対象日の朝
            now = pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=h); tc = pd.Timestamp(r.t0).tz_localize("UTC") + pd.Timedelta(hours=6)
            past = [(c, U) for c, U in closes if c <= now]; last = past[-1][0]; done = [U for c, U in past if r.t0 <= U < t1]
            mid = lambda f: 0.5 * (B.lval(f, tc) + B.lval(f, tc + pd.Timedelta(hours=1)))
            ch = lambda f: B.lval(f, now) - (mid(f) if last <= tc + pd.Timedelta(minutes=30) else B.lval(f, last))
            real = fac.loc[done, X6].sum() if done else pd.Series(0.0, index=X6); nq = ch("NQ=F")
            x = [1, r.ar, real.dji + ch("YM=F"), real.ixic + nq, real.sox + B.beta_sox * nq, real.dxy + ch("DX-Y.NYB"),
                 real.tnx + B.b_zn * ch("ZN=F"), real.vix + B.b_es * ch("ES=F")]
            P[t1] = np.dot(x, b1 if t1 < test[0] else b2); N[t1] = beta[t1] * (B.lval("NIY=F", now) - mid("NIY=F"))
        P, N = pd.Series(P), pd.Series(N); line = f"  {nm:16s}"
        for lab, ix in [("前半", val), ("後半", test)]:
            y = H.y[ix]; ratio = lambda p: np.sqrt(((y - p[ix]) ** 2).mean() / (y ** 2).mean())
            d = (y - P[ix]) ** 2 - (y - N[ix]) ** 2; t = d.mean() / (d.std() / np.sqrt(len(d)))
            line += f"｜{lab} ARX {ratio(P):.3f}（{np.mean(np.sign(P[ix]) == np.sign(y)):.0%}） CME {ratio(N):.3f}（{np.mean(np.sign(N[ix]) == np.sign(y)):.0%}） 差のt値 {t:+.2f} "
        print(line)

if __name__ == "__main__":
    for tk, lab in [("^N225", "日経平均"), ("1306.T", "TOPIX（1306.T）")]: compare(tk, lab)
