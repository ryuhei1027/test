#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""予測モデル v2 本体。

  python model2.py cfg.json        → data/results2.json（fetch_all() のキャッシュを使う）

cfg.json:
  {"target": "YYYY-MM-DD", "topix_value": 0, "topix_time": "YYYY-MM-DDTHH:MM", "topix_prev_close": 0,
   "tokyo_holidays": [], "us_holidays": []}
  任意: "now"（JST, 再現用）

点予測
  日経平均・TOPIX: ARX
    r_JP,t = c + φ r_JP,t-1 + βD rD + βN rN + βS rS + βX ΔlnDXY + βT ΔTNX + βV ΔVIX
    前夜の米国立会がまだ終わっていなければ、引け後の変化を夜間の代理（先物など）× β で推定して入れる。
  その他: ランダムウォーク（米国株は 引け後なら 終値 × 先物の引け後騰落^β）。
95%区間
  σ² = κ (w1 σ̂²_HAR + w2 IV²/252)、区間 = P e^{±q_ν σ}
  σ̂²_HAR は Parkinson 推定量の log-HAR 予測。w1, w2 は QLIKE 最小化、κ は直近250日で再較正、
  q_ν は分散1に直した t 分布の 97.5% 点（ν は直近500日の標準化残差から最尤推定）。
  残り時間（東京の当日残り・端数日・土日）に合わせて、1時間足の時間帯別分散で按分して足し合わせる。
共通ショック
  過去250営業日（米国日付に揃えた日次変化）の共分散から E[x | y = s] = Σxy Σyy^-1 s。
"""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy import stats
from fclib import (JST, NY, LON, UTC, IND, SHORT, US_X, US_PROXY, DAILY, FIVE, HOURLY, DATA, CACHE,
                   Yahoo, Calendar, ts, target_time, session_end, market_state, price_at, fix_1306,
                   cl_last_trade, contract_candidates, fx_fix_live)

ARX_COLS = ["lag", "dji", "ixic", "sox", "dxy", "tnx", "vix"]
ARX_LABEL = {"const": "c", "lag": "φ（自己ラグ）", "dji": "βD（ダウ）", "ixic": "βN（NASDAQ）", "sox": "βS（SOX）",
             "dxy": "βX（ΔlnDXY）", "tnx": "βT（ΔTNX）", "vix": "βV（ΔVIX）"}
LEVEL_IS_LOG = {"dji": True, "ixic": True, "sox": True, "dxy": True, "tnx": False, "vix": False}

# 共通ショックの定義（米国の1日の変化。tnx・vix はポイント、それ以外は対数変化）
SCEN_DEF = {
    "FRBタカ派": {"tnx": 0.10, "dxy": 0.005, "cl": 0.0},     # 原油発の金利上昇を除くため WTI=0 で条件付け
    "FRBハト派": {"tnx": -0.10, "dxy": -0.005, "cl": 0.0},
    "AI・半導体高": {"sox": 0.04},
    "AI・半導体安": {"sox": -0.04},
    "リスクオフ": {"vix": 4.0},
    "原油急騰": {"cl": 0.05},
}
SCEN_TEXT = {
    "FRBタカ派": "米10年金利 +10bp・ドル指数 +0.5%（WTI は不変で条件付け）",
    "FRBハト派": "米10年金利 −10bp・ドル指数 −0.5%（WTI は不変で条件付け）",
    "AI・半導体高": "SOX指数 +4%",
    "AI・半導体安": "SOX指数 −4%",
    "リスクオフ": "VIX +4ポイント",
    "原油急騰": "WTI +5%",
}


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = e @ e / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return b, b / se, 1 - e.var() / y.var()


def lag_level(series, idx, strict=True):
    """idx の各日付について、それより前（strict）または当日以前の最後の値。"""
    side = "left" if strict else "right"
    pos = np.searchsorted(series.index.values, pd.DatetimeIndex(idx).values, side=side) - 1
    return pd.Series(np.where(pos >= 0, series.values[np.clip(pos, 0, None)], np.nan), index=idx)


def hour_profile(h, tz):
    """時間帯ごとの平均2乗リターン（1時間足）。残り時間の分散按分に使う。"""
    r = np.log(h.close / h.close.shift(1))
    gap = pd.Series(h.index, index=h.index).diff() != pd.Timedelta(hours=1)
    r[gap] = np.log(h.close / h.open)[gap]
    r2 = (r ** 2).clip(upper=(r ** 2).quantile(0.999))
    return r2.groupby(h.index.tz_convert(tz).hour).mean().reindex(range(24)).fillna(0.0).values


def weight(w, tz, a, b):
    if b <= a: return 0.0
    t = pd.date_range(a.tz_convert(UTC), b.tz_convert(UTC), freq="5min", inclusive="left")
    return float(w[t.tz_convert(tz).hour].sum() / 12)


def t_q(z):
    """分散1の t 分布を最尤推定し、97.5% 点 q を返す。"""
    z = z[np.isfinite(z)]
    best = None
    for nu in np.r_[np.arange(2.5, 10, 0.25), np.arange(10, 31, 1), 40, 60, 100]:
        c = np.sqrt(nu / (nu - 2))
        ll = np.sum(stats.t.logpdf(z * c, nu) + np.log(c))
        if best is None or ll > best[0]: best = (ll, nu)
    nu = float(best[1]); q = float(stats.t.ppf(0.975, nu) / np.sqrt(nu / (nu - 2)))
    return nu, q


class Model:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cal = Calendar(cfg.get("tokyo_holidays", []), cfg.get("us_holidays", []))
        Y = self.Y = Yahoo(offline=True)
        stamp = CACHE / "_fetched_at.txt"
        self.now = (pd.Timestamp(cfg["now"], tz=JST) if cfg.get("now") else pd.Timestamp(stamp.read_text().strip()))
        self.D = pd.Timestamp(cfg["target"])
        self.day = {s: Y.daily(s) for s in DAILY}
        self.five = {s: Y.get(s, "5m", "1d") for s in FIVE}
        self.five5 = {s: Y.get(s, "5m", "5d") for s in FIVE}
        self.hourly = {s: Y.get(s, "60m", "730d") for s in HOURLY}
        self.day["1306.T"], self.fixed_1306 = fix_1306(self.day["1306.T"])
        for s in ("JPY=X", "EURJPY=X", "CNYJPY=X"):
            self.day[s] = fx_fix_live(self.day[s], self.hourly[s], self.now)
        self.checks = {"1306.T 補正日": [d.strftime("%Y-%m-%d") for d in self.fixed_1306]}
        self.prof = {s: hour_profile(self.hourly[s], tz) for s, tz in {(o["profile"], o["ptz"]) for *_, o in IND}}

    # ───────── 共通 ─────────
    def kind_of(self, s):
        if s in ("CL=F", "GC=F", "DX-Y.NYB", "YM=F", "NQ=F", "ES=F", "ZN=F", "NIY=F"): return "fut"
        if s in ("^N225", "1306.T"): return "jp"
        if s.endswith("=X"): return "fx"
        if s == "BTC-JPY": return "btc"
        return "us"

    def completed(self, s):
        d = self.day[s]; k = self.kind_of(s)
        return d[[session_end(k, x) <= self.now for x in d.index]]

    # ───────── データ照合 ─────────
    def run_checks(self):
        ch = self.checks
        ch["データ最終日"] = {s: self.day[s].index[-1].strftime("%Y-%m-%d") for s in DAILY}
        live = {}
        for s in DAILY:
            raw = self.Y.get(s, "1d", "6y")
            tz = self.Y.meta[(s, "1d", "6y")]["exchangeTimezoneName"]
            dd = raw.index.tz_convert(tz).normalize()
            if dd.duplicated().any():
                live[s] = f"同じ日付の足が2本（{dd[dd.duplicated()][0]:%m/%d}）→ 先頭（確定値）を採用"
        ch["取引中の足の日付ずれ"] = live or "なし（同じ日付の重複足は見つからない）"
        # WTI・金の限月
        cl, gc = contract_candidates(self.now.tz_convert(NY))
        today = self.now.tz_convert(NY).normalize().tz_localize(None)
        out = []
        for sym, ref, lst in (("CL=F", "WTI", cl), ("GC=F", "金", gc)):
            c0 = self.day[sym]
            for code, y, m in lst:
                try:
                    dd = self.Y.daily(code, "3mo")
                except Exception:  # noqa: BLE001
                    continue
                com = c0.close.reindex(dd.index).dropna().tail(5)
                diff = float((com - dd.close.reindex(com.index)).abs().max()) if len(com) else np.nan
                ltd = cl_last_trade(y, m, self.cal).strftime("%Y-%m-%d") if sym == "CL=F" else ""
                out.append({"指標": ref, "限月": code, "取引最終日": ltd, "直近5日の CL=F/GC=F との最大差": round(diff, 3),
                            "最新値": round(float(dd.close.iloc[-1]), 2), "最新日": dd.index[-1].strftime("%Y-%m-%d"),
                            "連続足と一致": bool(diff < 1e-6) if np.isfinite(diff) else False,
                            "取引最終日まで(営業日)": (int(np.busday_count(today.date(), pd.Timestamp(ltd).date())) if ltd else None)})
        ch["限月"] = out
        return ch

    # ───────── ARX（東京） ─────────
    def us_levels(self):
        lv = {}
        for k, s in US_X.items():
            c = self.completed(s).close
            lv[k] = np.log(c) if LEVEL_IS_LOG[k] else c
        return lv

    def arx_data(self, jp_close):
        lj = np.log(jp_close); y = lj.diff()
        lv = self.us_levels()
        cols = {"y": y, "lag": y.shift(1)}
        for k in US_X:
            cols[k] = lag_level(lv[k], jp_close.index).diff()
        return pd.DataFrame(cols).dropna()

    def fit_arx(self, jp_close, label):
        df = self.arx_data(jp_close)
        X = np.c_[np.ones(len(df)), df[ARX_COLS].values]
        b, t, R2 = ols(X, df.y.values)
        # ウォークフォワード（初期750日・21日ごとに再推定）: RW / v1-ARX / v2-ARX
        wf = {"RW": [], "v1 ARX（ダウ・NASDAQ・自己ラグ）": [], "v2 ARX": []}
        spec = {"v1 ARX（ダウ・NASDAQ・自己ラグ）": ["dji", "ixic", "lag"], "v2 ARX": ARX_COLS}
        coef = {}
        for i in range(750, len(df)):
            for k, cols in spec.items():
                if (i - 750) % 21 == 0:
                    tr = df.iloc[:i]; coef[k] = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr[cols].values], tr.y.values, rcond=None)[0]
            z = df.iloc[i]
            wf["RW"].append(z.y)
            for k, cols in spec.items():
                wf[k].append(z.y - coef[k] @ np.r_[1, z[cols].values.astype(float)])
        base = np.mean(np.square(wf["RW"]))
        wfr = {k: {"RMSE%": round(100 * float(np.sqrt(np.mean(np.square(v)))), 3),
                   "誤差分散のRW比%": round(100 * float(np.mean(np.square(v)) / base), 1)} for k, v in wf.items()}
        return {"label": label, "coef": dict(zip(["const"] + ARX_COLS, map(float, b))),
                "t": dict(zip(["const"] + ARX_COLS, map(float, t))), "R2": float(R2), "n": int(len(df)),
                "start": df.index[0].strftime("%Y-%m-%d"), "end": df.index[-1].strftime("%Y-%m-%d"),
                "walk_forward": {"n": len(wf["RW"]), "前提": "米国立会の結果が出た後（翌朝）の予測として評価", **wfr}}

    def proxy_betas(self):
        """米国の説明変数 x_k を夜間の代理 p の対数変化で説明する β（直近500日、定数なし）。"""
        lv = self.us_levels(); out = {}
        for k, p in US_PROXY.items():
            if p == US_X[k]:
                out[k] = {"proxy": p, "beta": 1.0, "R2": 1.0}; continue
            x = lv[k].diff()
            pr = np.log(self.completed(p).close).diff()
            df = pd.DataFrame({"x": x, "p": pr.reindex(x.index)}).dropna().tail(500)
            b = float((df.x * df.p).sum() / (df.p ** 2).sum())
            out[k] = {"proxy": p, "beta": b, "R2": float(1 - ((df.x - b * df.p) ** 2).sum() / ((df.x - df.x.mean()) ** 2).sum())}
        return out

    def us_regressors_now(self, Dc, D, betas):
        """東京の日付 Dc（最新の大引け）→ D の間に入る米国立会の変化。終わっていない立会は代理で推定。"""
        lv = self.us_levels(); res = {}
        for k, s in US_X.items():
            L = lv[k]
            U0 = L.index[L.index < Dc][-1]                       # Dc に対応する米国日（確定済み）
            Uc = L.index[L.index < D][-1]                        # D より前の最後の確定済み米国日
            known = float(L[Uc] - L[U0])
            # D より前に、まだ終わっていない米国立会があるか
            pend = [x for x in pd.date_range(Uc + pd.Timedelta(days=1), D - pd.Timedelta(days=1))
                    if self.cal.is_bday(x, "us")]
            part, how = 0.0, ""
            if pend and self.now < ts(pend[-1], 16, 0, NY) + pd.Timedelta(hours=1):
                p = betas[k]["proxy"]; b = betas[k]["beta"]
                pnow, pt = self.Y.last(p)
                # 基準は「米国の引け」と「東京の大引け」の遅い方。東京の大引けまでの動きは東京の終値に織り込み済みなので入れない
                t_us = ts(Uc, 16, 0, NY) if p != s else session_end(self.kind_of(s), Uc)
                t_ref = max(t_us, ts(Dc, 15, 30, JST))
                pref = price_at(self.five5[p], t_ref)
                part = b * float(np.log(pnow / pref))
                how = (f"{p} {pref:,.6g}（{t_ref.tz_convert(JST):%m/%d %H:%M}）→{pnow:,.6g}（{pt.tz_convert(JST):%m/%d %H:%M}）"
                       f"× β{b:.3g}")
            res[k] = {"value": known + part, "known": known, "partial": part, "U0": U0.strftime("%Y-%m-%d"),
                      "Uc": Uc.strftime("%Y-%m-%d"), "pending": [x.strftime("%Y-%m-%d") for x in pend], "how": how}
        return res

    # ───────── 分散モデル ─────────
    def var_model(self, sym, kind, iv_sym):
        d = self.completed(sym)
        d = d[(d.high > d.low) & (d.low > 0)]
        pk = np.log(d.high / d.low) ** 2 / (4 * np.log(2))
        pk = pk.clip(lower=1e-8, upper=pk.quantile(0.999))
        lc = np.log(d.close)
        if kind == "fx":                                   # 為替の close はその日のロンドン0時 → バー内の変化は次の値との差
            nxt = self.day[sym].close
            r = np.log(nxt).shift(-1).reindex(d.index) - lc
            r = r.where(r.index != self.day[sym].index[-1])
        else:
            r = lc.diff()
        x1, x5, x22 = np.log(pk.shift(1)), np.log(pk.rolling(5).mean().shift(1)), np.log(pk.rolling(22).mean().shift(1))
        df = pd.DataFrame({"lpk": np.log(pk), "x1": x1, "x5": x5, "x22": x22, "r": r})
        if iv_sym:
            ivc = self.completed(iv_sym).close
            if kind == "jp":                               # 東京: 前営業日より前の米国日の IV
                prev = pd.Series(d.index, index=d.index).shift(1)
                v = lag_level(ivc, pd.DatetimeIndex(prev.fillna(d.index[0])))
                v.index = d.index
            else:                                          # その他: 前営業日（当日より前）の IV
                v = lag_level(ivc, d.index)
            df["iv"] = (v / 100) ** 2 / 252
        fit = df.dropna(subset=["lpk", "x1", "x5", "x22"])
        X = np.c_[np.ones(len(fit)), fit[["x1", "x5", "x22"]].values]
        b, t, R2 = ols(X, fit.lpk.values)
        fit = fit.assign(h=np.exp(X @ b)).dropna(subset=["r"] + (["iv"] if iv_sym else []))
        r2 = fit.r.values ** 2
        k_h = float(r2.mean() / fit.h.mean())
        if iv_sym:
            k_iv = float(r2.mean() / fit.iv.mean()); best = None
            for w in np.round(np.arange(0, 1.0001, 0.05), 2):
                s2 = w * k_h * fit.h.values + (1 - w) * k_iv * fit.iv.values
                c = np.mean(r2 / s2); L = np.mean(r2 / (c * s2) + np.log(c * s2))
                if best is None or L < best[0]: best = (L, w)
            w = float(best[1])
        else:
            k_iv, w = np.nan, 1.0
        comb = w * k_h * fit.h.values + ((1 - w) * k_iv * fit.iv.values if iv_sym else 0.0)
        kappa = float(np.mean(r2[-250:] / comb[-250:]))
        z = fit.r.values / np.sqrt(kappa * comb)
        nu, q = t_q(z[-500:])
        cover = float(np.mean(np.abs(z[-250:]) <= q))
        # 多期先の HAR 予測（log-HAR を反復）
        hist = list(pk.values)
        def h_path(n):
            hh, out = list(hist), []
            for _ in range(n):
                f = float(np.exp(b @ [1, np.log(hh[-1]), np.log(np.mean(hh[-5:])), np.log(np.mean(hh[-22:]))]))
                out.append(f); hh.append(f)
            return out
        iv_now = None
        if iv_sym:
            ivc = self.completed(iv_sym).close
            iv_now = (float(ivc.iloc[-1]), ivc.index[-1].strftime("%Y-%m-%d"))
        def var_path(n):
            hp = h_path(n)
            return [kappa * (w * k_h * h + ((1 - w) * k_iv * (iv_now[0] / 100) ** 2 / 252 if iv_sym else 0.0)) for h in hp], hp
        info = {"b": list(map(float, b)), "R2": float(R2), "n": int(len(fit)), "k_h": k_h, "k_iv": None if not iv_sym else k_iv,
                "w_HAR": w, "w_IV": 1 - w if iv_sym else 0.0, "w1": w * k_h, "w2": (1 - w) * k_iv if iv_sym else 0.0,
                "kappa": kappa, "nu": nu, "q": q, "cover250": cover, "iv": iv_sym, "iv_now": iv_now,
                "sd_uncond": float(np.sqrt(r2.mean())), "last_bar": d.index[-1].strftime("%Y-%m-%d")}
        return var_path, info, d

    def sigma_remaining(self, sym, kind, opt, D):
        var_path, info, d = self.var_model(sym, kind, opt.get("iv"))
        cal, now = self.cal, self.now
        vb = cal.shift(D, kind, -1) if kind == "fx" else D          # 対象日の値の変動に対応するバー
        bars, x = [], d.index[-1]
        while x < vb:
            x = cal.shift(x, kind, 1); bars.append(x)
        if not bars: return 0.0, info, []
        v, hp = var_path(len(bars))
        w = self.prof[opt["profile"]]; parts, tot = [], 0.0
        for B, vj in zip(bars, v):
            end = target_time(kind, cal.shift(B, kind, 1) if kind == "fx" else B, opt)
            Bp = cal.shift(B, kind, -1)
            start = target_time(kind, cal.shift(Bp, kind, 1) if kind == "fx" else Bp, opt)
            f = weight(w, opt["ptz"], max(now, start), end) / weight(w, opt["ptz"], start, end) if now < end else 0.0
            f = min(max(f, 0.0), 1.0)
            parts.append({"bar": B.strftime("%Y-%m-%d"), "sd_day": float(np.sqrt(vj)), "frac": f,
                          "start": start.tz_convert(JST).strftime("%m/%d %H:%M"), "end": end.tz_convert(JST).strftime("%m/%d %H:%M")})
            tot += f * vj
        return float(np.sqrt(tot)), info, parts

    # ───────── 共通ショック ─────────
    def scenario_panel(self, n=250):
        """米国日付 U に揃えた日次変化（米国の材料に対する各指標の反応）。"""
        dji = self.completed("^DJI").close
        U = dji.index[-n - 1:]
        lv = self.us_levels(); out = {}
        for name, sym, kind, opt in IND:
            c = self.completed(sym).close if kind != "fx" else self.day[sym].close
            lc = np.log(c)
            if kind == "jp":                                  # U の後の最初の東京営業日の騰落
                nxt = np.searchsorted(c.index.values, U.values, side="right")
                ok = nxt < len(c)
                v = np.full(len(U), np.nan)
                v[ok] = lc.values[nxt[ok]] - lc.values[nxt[ok] - 1]
                out[SHORT[name]] = pd.Series(v, index=U)
            elif kind == "fx":                                # ロンドン0時(U) → ロンドン0時(U の翌営業日)
                pos = np.searchsorted(c.index.values, U.values, side="left")
                v = np.full(len(U), np.nan)
                ok = (pos + 1 < len(c)) & (pos < len(c))
                ok &= c.index.values[np.clip(pos, 0, len(c) - 1)] == U.values
                v[ok] = lc.values[pos[ok] + 1] - lc.values[pos[ok]]
                out[SHORT[name]] = pd.Series(v, index=U)
            else:                                             # 米国・先物・BTC: 日付 U の騰落
                out[SHORT[name]] = lc.diff().reindex(U)
        for k in ("sox", "dxy", "tnx", "vix"):
            out[k] = lv[k].diff().reindex(U)
        out["cl"] = out["WTI"]
        P = pd.DataFrame(out).dropna()
        return P

    def scenarios(self):
        P = self.scenario_panel()
        S = P.cov()
        res = {}
        names = [SHORT[n] for n, *_ in IND]
        for sc, shock in SCEN_DEF.items():
            ys = list(shock); s = np.array([shock[k] for k in ys])
            Syy = S.loc[ys, ys].values; Sxy = S.loc[names, ys].values
            e = Sxy @ np.linalg.solve(Syy, s)
            res[sc] = {"条件": SCEN_TEXT[sc], "shock": shock,
                       "期待変化%": {n: round(100 * float(v), 3) for n, v in zip(names, e)}}
        sd = {k: float(P[k].std()) for k in ("sox", "dxy", "tnx", "vix", "cl")}
        corr = P[names + ["sox", "dxy", "tnx", "vix"]].corr().round(3)
        meta = {"n": int(len(P)), "期間": f"{P.index[0]:%Y-%m-%d}〜{P.index[-1]:%Y-%m-%d}",
                "揃え方": "米国日付Uに揃える。東京はUの翌営業日の騰落、為替はロンドン0時(U)→翌営業日0時、その他は日付Uの騰落",
                "条件変数の日次SD": {k: (round(100 * v, 3) if k in ("sox", "dxy", "cl") else round(v, 3)) for k, v in sd.items()},
                "単位": "期待変化は%（対数変化×100）。tnx・vix の条件はポイント"}
        return res, meta, {"columns": list(corr.columns), "values": corr.values.tolist()}

    # ───────── 予測 ─────────
    def run(self):
        cfg, cal, now, D = self.cfg, self.cal, self.now, self.D
        checks = self.run_checks()
        betas = self.proxy_betas()
        nk = self.completed("^N225").close
        tp = self.completed("1306.T").close
        arx_n = self.fit_arx(nk, "日経平均")
        arx_t = self.fit_arx(tp, "TOPIX（1306.T で推定）")
        Dc = nk.index[-1]
        usx = self.us_regressors_now(Dc, D, betas) if Dc < D else None
        res = {}
        for name, sym, kind, opt in IND:
            tt = target_time(kind, D, opt)
            r = {"name": name, "symbol": sym, "kind": kind, "state": market_state(kind, now, cal),
                 "target_time": tt.tz_convert(JST).strftime("%Y-%m-%d %H:%M"), "realized": False}
            if kind == "jp":
                self._jp(r, name, sym, opt, tt, Dc, usx, arx_n, arx_t)
            elif kind == "fx" and tt <= now:
                t0 = tt.tz_convert(UTC)
                h = self.hourly[sym]; v = float(h.open[t0]) if t0 in h.index else float(self.day[sym].close[D])
                r.update(realized=True, base=v, point=v, base_time=tt, sigma=0.0,
                         base_how="対象時刻（ロンドン0時）を過ぎているため、その時刻の1時間足始値（確定値）",
                         method="確定値（対象時刻を過ぎている）")
            else:
                if kind == "us":
                    u = self._us_now(sym, opt)
                    r.update(base=u["base"], base_time=u["time"], base_how=u["how"], beta_fut=u["beta"])
                    r["method"] = "ランダムウォーク（予測値 = 基準値。引け後は終値×先物の引け後騰落^β）"
                else:
                    px, pt = self.Y.last(sym)
                    r.update(base=px, base_time=pt, base_how="現在値")
                    r["method"] = "ランダムウォーク（予測値 = 現在値）"
                r["point"] = r["base"]
            if not r["realized"]:
                if "sigma" not in r:
                    r["sigma"], r["var"], r["parts"] = self.sigma_remaining(sym, kind, opt, D)
            q = r.get("var", {}).get("q", 1.96)
            r["q"] = q
            r["lo"] = r["point"] * np.exp(-q * r["sigma"]); r["hi"] = r["point"] * np.exp(q * r["sigma"])
            if r.get("var"):
                v = r["var"]
                iv = f"{v['iv']}={v['iv_now'][0]:.2f}（{v['iv_now'][1]}）" if v["iv"] else "IVなし"
                r["method"] += (f"／95%区間: σ²=κ(w1·HAR+w2·IV²/252)、w_HAR={v['w_HAR']:.2f}・w_IV={v['w_IV']:.2f}、"
                                f"κ={v['kappa']:.2f}、{iv}、q={q:.3f}（ν={v['nu']:.2f}）、残り期間σ={100 * r['sigma']:.2f}%")
            r["base_time"] = pd.Timestamp(r["base_time"]).tz_convert(JST).strftime("%Y-%m-%d %H:%M")
            res[name] = r
        sc, sc_meta, corr = self.scenarios()
        out = {"version": "v2", "created": now.strftime("%Y-%m-%d %H:%M:%S"), "target": D.strftime("%Y-%m-%d"),
               "cfg": cfg, "market_state": {k: market_state(k, now, cal) for k in ("jp", "us", "fx", "btc", "fut")},
               "indicators": res, "arx": {"日経平均": arx_n, "TOPIX": arx_t}, "us_regressors": usx,
               "proxy_betas": betas, "checks": checks, "scenarios": sc, "scenario_meta": sc_meta, "corr": corr}
        return out

    def _us_now(self, sym, opt):
        c = self.completed(sym).close; f = self.completed(opt["fut"]).close
        rr = pd.DataFrame({"c": np.log(c).diff(), "f": np.log(f).diff()}).dropna().tail(500)
        beta = float((rr.c * rr.f).sum() / (rr.f ** 2).sum())
        px, pt = self.Y.last(sym); fpx, fpt = self.Y.last(opt["fut"])
        st = market_state("us", self.now, self.cal)
        d_last = c.index[-1]
        if st == "取引中":
            return {"base": px, "time": pt, "how": "現物の現在値", "beta": beta}
        f_ref = price_at(self.five5[opt["fut"]], ts(d_last, 16, 0, NY))
        base = float(c.iloc[-1] * np.exp(beta * np.log(fpx / f_ref)))
        how = (f"終値 {c.iloc[-1]:,.2f}（{d_last:%m/%d}）× {opt['fut']} の引け後騰落 {100 * (fpx / f_ref - 1):+.2f}%"
               f"（{f_ref:,.2f}→{fpx:,.2f}）× β{beta:.2f}")
        return {"base": base, "time": fpt, "how": how, "beta": beta}

    def _jp(self, r, name, sym, opt, tt, Dc, usx, arx_n, arx_t):
        cfg, now, D = self.cfg, self.now, self.D
        nk = self.completed("^N225").close
        is_n = name == "日経平均株価"
        m = arx_n if is_n else arx_t
        if tt <= now:                                         # 対象日の大引け済み
            r.update(realized=True, sigma=0.0, base_time=tt, method="確定値（東証大引け済み）")
            if is_n:
                r["base"] = r["point"] = float(nk[D]); r["base_how"] = "Yahoo 日足終値（確定値）"
            else:
                r["base"] = r["point"] = float(cfg["topix_value"]); r["base_how"] = "Web で確認した終値（cfg.topix_value）"
            return
        in_session = market_state("jp", now, self.cal).startswith("取引中") and now.tz_convert(JST).date() == D.date()
        if is_n:
            if in_session:
                px, pt = self.Y.last("^N225"); base, bt, how = px, pt, "東京市場の現在値"
            else:
                base, bt, how = float(nk.iloc[-1]), ts(Dc, 15, 30, JST), f"{Dc:%m/%d} の大引け（Yahoo 日足終値）"
            own = float(np.log(nk.iloc[-1] / nk.iloc[-2]))
        else:
            base = float(cfg["topix_value"]); bt = pd.Timestamp(cfg["topix_time"], tz=JST)
            how = f"Web で確認した TOPIX（{bt:%m/%d %H:%M}）"
            own = float(np.log(cfg["topix_value"] / cfg["topix_prev_close"]))
            in_session = in_session or bt.date() == D.date()
        r.update(base=base, base_time=bt, base_how=how)
        if in_session or usx is None:
            r["point"] = base
            r["method"] = "ランダムウォーク（対象日の東京市場が取引中のため、予測値 = 現在値）"
        else:
            cf = m["coef"]; x = {k: usx[k]["value"] for k in US_X}; x["lag"] = own
            contrib = {k: cf[k] * x[k] for k in ARX_COLS}
            ret = cf["const"] + sum(contrib.values())
            r["point"] = base * float(np.exp(ret))
            r["arx"] = {"x": x, "contrib%": {k: 100 * v for k, v in contrib.items()}, "const%": 100 * cf["const"], "ret%": 100 * ret}
            pend = any(usx[k]["pending"] for k in US_X)
            r["method"] = ("ARX（前夜の米国: ダウ・NASDAQ・SOX・ΔlnDXY・ΔTNX・ΔVIX、自己ラグ）"
                           + ("。前夜の米国立会はまだ終わっていないため、米国変数は東京の大引け後の先物・ドル指数・米国債先物の変化から推定" if pend else "")
                           + f"。予測リターン {100 * ret:+.2f}%")
        # 検算用の参考値
        if is_n:
            f5 = self.five5["NIY=F"]; fpx, fpt = self.Y.last("NIY=F"); tc = ts(Dc, 15, 30, JST)
            ref = f5[(f5.index >= tc) & (f5.index < tc + pd.Timedelta(minutes=15))].close
            f_ref = float(ref.median()) if len(ref) else price_at(f5, tc)
            r["check_cme"] = {"value": float(nk.iloc[-1] * fpx / f_ref), "text":
                              f"CME日経先物 {f_ref:,.0f}→{fpx:,.0f}（{100 * (fpx / f_ref - 1):+.2f}%、{fpt.tz_convert(JST):%m/%d %H:%M}）で終値を延長"}
            self._nk_point = r["point"]
        else:
            nt = float(nk.iloc[-1]) / float(cfg["topix_value"]) if not in_session else np.nan
            if np.isfinite(nt) and hasattr(self, "_nk_point"):
                via = self._nk_point / nt
                r["check_nt"] = {"value": via, "nt": nt,
                                 "text": f"日経平均の予測を NT倍率 {nt:.3f} 一定で換算 {via:,.2f}（TOPIX ARX との差 {100 * (via / r['point'] - 1):+.2f}%）"}


def main():
    cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
    M = Model(cfg)
    out = M.run()
    DATA.mkdir(exist_ok=True)
    (DATA / "results2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"現在時刻 {M.now:%Y-%m-%d %H:%M} JST / 予測対象日 {M.D:%Y-%m-%d}")
    print("市場状態:", out["market_state"])
    for n, r in out["indicators"].items():
        print(f"{n:8s} 対象 {r['target_time'][5:]} | 基準 {r['base_time'][5:]} {r['base']:,.4f} | 予測 {r['point']:,.4f} | "
              f"95% [{r['lo']:,.4f}, {r['hi']:,.4f}] σ={100 * r['sigma']:.3f}% q={r['q']:.3f}")
        if r.get("arx"): print("           ARX 寄与%:", {k: round(v, 3) for k, v in r["arx"]["contrib%"].items()}, "const", round(r["arx"]["const%"], 3))
        for k in ("check_cme", "check_nt"):
            if r.get(k): print("           検算:", r[k]["text"])
    for k, m in out["arx"].items():
        print(f"[ARX {k}] R2={m['R2']:.3f} n={m['n']} " + " ".join(f"{a}={b:.4f}(t={m['t'][a]:.1f})" for a, b in m["coef"].items()))
        print("          WF:", m["walk_forward"])
    print("[米国変数]", {k: (round(v["value"], 5), v["how"]) for k, v in (out["us_regressors"] or {}).items()})
    print("[シナリオ]")
    for k, v in out["scenarios"].items(): print(f"  {k}: {v['期待変化%']}")
    print("[照合]", json.dumps(out["checks"]["限月"], ensure_ascii=False))
    print("[1306.T 補正日]", out["checks"]["1306.T 補正日"])


if __name__ == "__main__":
    main()
