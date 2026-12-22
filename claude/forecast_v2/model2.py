"""終値予測モデル v2（実行用）
使い方: python model2.py config.json   → data/results2.json と画面表示
config.json の例:
{"target": "2026-11-25",                     # 予測対象日（各市場の『その日付の終値』）
 "topix_value": 3824.00, "topix_time": "2026-11-18T15:30",   # Webで確認した最新TOPIXと、その時刻(JST)
 "tokyo_holidays": ["2026-11-23"],           # 東京の休場日（祝日）
 "us_holidays": ["2026-11-26"],              # 米国の休場日
 "topix_prev_close": 3901.37}                # 前日のTOPIX終値（任意。未指定なら1306.Tの騰落率で代用）
2026/12/08 修正: 日経平均・TOPIXのARXに入れる米国変数を tokyo_us_inputs() で作る。
  引けた米国立会は実現した日次変化、引けていない分は「東京の大引け（取引中は現在）と最後の米国引けの遅い方」からの
  先物・ドル指数・金利・VIXの変化（金利は ZN=F、VIX は ES=F の変化 × β で推定）。東京の閉場中の基準値は公式の終値。修正前は米国の引けからの先物の変化だけを使っていたため、
  (a) 東京の取引時間中の動き（東京の終値に織り込み済み）を二重に数える、(b) 米国の取引中は米国変数が0になる、
  (c) 翌朝の実行で前夜の米国の実現リターンが入らない、という問題があった。
2026/12/22 修正（v2.3）: 日経平均・TOPIXの点予測を、CME日経平均先物（NIY=F、円建て）の「東京の基準時刻→現在」の変化率 n で作る。
  日経平均 = 基準値×exp(n)、TOPIX = 基準値×exp(β n)（β = TOPIXの日経平均に対する感応度、直近500日の日次データ）。
  従来のARXは検算（spec の arx_point）、シナリオ、NIY=F が取れないときの代替に使う。比較は backtest_cme.py。
  config に "tokyo_model": "arx" と書くと従来のARXの予測に戻る。
"""
import json, sys, datetime as dt, numpy as np, pandas as pd
from zoneinfo import ZoneInfo
from fclib import *

def bdays(a, b, hol):   # a<d<=b の営業日数（土日・休場日を除く）
    d = pd.bdate_range(a + pd.Timedelta(days=1), b); return [x for x in d if x.strftime("%Y-%m-%d") not in hol]

NYZ = ZoneInfo("America/New_York")
def us_close_utc(d):    # 米国日付 d の現物引け（16:00 ET）
    return dt.datetime(d.year, d.month, d.day, 16, 0, tzinfo=NYZ).astimezone(UTC)

def tokyo_us_inputs(data, now, t0, t1, t_ref_jp, beta_sox):
    """東京のセッション t1 に効く米国変数（ARXの推定と同じく、t0 <= U < t1 の米国日 U の変化の合計）。
    引けた立会は実現値、引けていない分は t_ref（東京の基準時刻と最後の米国引けの遅い方）からの変化で推定する。"""
    fac = us_factors(data, None)
    done = [U for U in fac.index if t0 <= U < t1 and us_close_utc(U) <= now]
    realized = fac.loc[done, ARX_X[1:]].sum() if done else pd.Series(0.0, index=ARX_X[1:])
    last_us_close = max(us_close_utc(U) for U in fac.index if us_close_utc(U) <= now)
    t_ref = max(t_ref_jp, last_us_close)
    def rel(t):
        if t not in data.D: return 0.0
        a = data.at(t, t_ref); return float(np.log(data.last(t)[0] / a)) if a else 0.0
    # ^TNX は米国の時間帯、^VIX は 17:15 JST 以降しか値が出ず、東京の大引け時点の値は前日の米国の引け値のまま。
    # そのため、24時間取引の米10年国債先物（ZN=F）と S&P500 先物（ES=F）の変化に β を掛けて推定する。
    def beta(y, x):
        if x not in data.D: return 0.0
        d = pd.DataFrame({"y": y, "x": lr(data.daily(x)["close"])}).dropna().tail(500)
        return float((d.y * d.x).sum() / (d.x ** 2).sum())
    b_tnx = beta(data.daily("^TNX")["close"].diff(), "ZN=F"); b_vix = beta(data.daily("^VIX")["close"].diff(), "ES=F")
    live = {"dji": rel("YM=F"), "ixic": rel("NQ=F"), "sox": beta_sox * rel("NQ=F"),
            "dxy": rel("DX-Y.NYB"), "tnx": b_tnx * rel("ZN=F"), "vix": b_vix * rel("ES=F")}
    x = {k: float(realized[k]) + live[k] for k in live}
    info = dict(t0=t0.strftime("%Y-%m-%d"), t1=t1.strftime("%Y-%m-%d"), us_done=[U.strftime("%Y-%m-%d") for U in done],
                t_ref_jst=t_ref.astimezone(JST).strftime("%m/%d %H:%M"), beta_tnx_zn=b_tnx, beta_vix_es=b_vix,
                realized={k: float(realized[k]) for k in live}, live=live, x=x)
    return x, info

def sq_friday(y, m):      # 先物の限月（3・6・9・12月）の第2金曜（SQ日）
    d = pd.Timestamp(y, m, 1); return d + pd.Timedelta(days=(4 - d.weekday()) % 7 + 7)

def cme_nikkei(data, now, t_ref, upto):
    """CME日経平均先物（NIY=F）の t_ref → 現在 の対数変化率と、TOPIXの日経平均に対する感応度β。使えないときは None と理由を返す"""
    if not data.D.get("NIY=F") or not data.D["NIY=F"].get("m5"): return None, "NIY=F のデータがない"
    m = data.D["NIY=F"]["m5"]; pts = [(a, c) for a, c in zip(m["timestamp"], m["indicators"]["quote"][0]["close"]) if c is not None]
    ref = [p for p in pts if p[0] <= t_ref.timestamp() + 60]
    if not ref or t_ref.timestamp() - ref[-1][0] > 3600: return None, "東京の基準時刻の前後1時間に NIY=F の値がない"
    nq = data.last("NQ=F")[1].timestamp()
    if nq - pts[-1][0] > 3 * 3600: return None, "NIY=F の最新値が3時間以上古い"
    px = pd.DataFrame({"y": data.daily("1306.T", upto)["close"], "x": data.daily("^N225", upto)["close"]}).dropna()   # 両方ある日だけで変化率を作る
    d = np.log(px).diff().dropna().tail(500)
    f = lambda a: dt.datetime.fromtimestamp(a, UTC).astimezone(JST); td = pd.Timestamp(f(pts[-1][0]).date())
    roll = td.month % 3 == 0 and abs((td - sq_friday(td.year, td.month)).days) <= 4
    return dict(n=float(np.log(pts[-1][1] / ref[-1][1])), ref=ref[-1][1], last=pts[-1][1], ref_jst=f(ref[-1][0]).strftime("%m/%d %H:%M"),
                last_jst=f(pts[-1][0]).strftime("%m/%d %H:%M"), beta_topix=float((d.y * d.x).sum() / (d.x ** 2).sum()), near_roll=bool(roll)), None

def run(cfg, data):
    now = data.now; nowj = now.astimezone(JST); D = pd.Timestamp(cfg["target"])
    thol, uhol = set(cfg.get("tokyo_holidays", [])), set(cfg.get("us_holidays", []))
    today = pd.Timestamp(nowj.date()); out = {"now_jst": nowj.isoformat(), "target": cfg["target"], "spec": {}}
    # ---------- 東京 ----------
    mins = nowj.hour * 60 + nowj.minute
    tokyo_open_today = today.weekday() < 5 and today.strftime("%Y-%m-%d") not in thol
    rem_h = (max(0, 690 - max(mins, 540)) + max(0, 930 - max(mins, 750))) / 60 if tokyo_open_today else 0
    status_tokyo = "取引中" if (tokyo_open_today and 0 < rem_h < 5.5) else ("取引前" if tokyo_open_today and rem_h == 5.5 else "当日の取引終了/休場")
    if status_tokyo == "取引前": rem_h = 0      # 寄り付き前は今日を丸1日（夜間の窓を含む）として扱う
    nk_now, nk_t = data.last("^N225"); etf_now, _ = data.last("1306.T")
    tt = dt.datetime.fromisoformat(cfg["topix_time"]).replace(tzinfo=JST).astimezone(UTC)
    etf_anchor = data.at("1306.T", tt)
    if etf_anchor is None or (now - tt).total_seconds() > 86400 * 1.5:   # 5分足の範囲外なら、その日の日足終値で換算
        dl = data.daily("1306.T")["close"]; etf_anchor = dl[dl.index <= pd.Timestamp(tt.astimezone(JST).date())].iloc[-1]
    topix_now = cfg["topix_value"] * etf_now / etf_anchor
    upto = (today if status_tokyo == "当日の取引終了/休場" else today - pd.Timedelta(days=1))
    # 今日の東京終値が確定していれば、その日までを学習に使う
    last_close_day = data.daily("^N225").index[data.daily("^N225").index <= upto].max()
    sessions = bdays(today if status_tokyo != "取引前" else today - pd.Timedelta(days=1), D, thol)   # 今日より後の東京営業日
    if status_tokyo != "取引中" and nk_t.astimezone(JST).date() <= last_close_day.date():
        nk_now = float(data.daily("^N225")["close"][last_close_day])   # 閉場中は公式の終値（前日分の5分足は15:25の足で終わることがある）
    # 米国の引け後に分かっている情報（先物・ドル指数・金利の変化）
    # 直近の米国現物引け時刻（16:00ET＝21:00Z、夏時間は20:00Z）を5分足から推定
    dj = data.D["^DJI"]["m5"]; ts = [a for a, c in zip(dj["timestamp"], dj["indicators"]["quote"][0]["close"]) if c]
    us_last_bar = dt.datetime.fromtimestamp(ts[-1], UTC)
    us_trading = (now - us_last_bar).total_seconds() < 900
    us_close = us_last_bar + dt.timedelta(minutes=5)
    move = lambda t: (data.last(t)[0] / data.at(t, us_close) - 1) if not us_trading else 0.0
    fut = {"YM=F": move("YM=F"), "NQ=F": move("NQ=F"), "NIY=F": move("NIY=F") if (data.D.get("NIY=F") or {}).get("m5") else None,
           "DXY": move("DX-Y.NYB"), "TNX": (data.last("^TNX")[0] - data.at("^TNX", us_close)) if not us_trading else 0.0}
    M = aligned_returns(data, upto)
    beta_sox = float(np.polyfit(M["NASDAQ"], M["SOX"], 1)[0])
    # 東京のARXに入れる米国変数（2026/12/08 修正）
    #   t0 = 直近の東京セッション（取引中なら今日）、t1 = 次の東京セッション
    #   (1) t0 <= U < t1 の米国立会のうち引けたもの → 実現した日次変化（ARXの推定と同じ定義）
    #   (2) まだ引けていない分 → 基準時刻から現在までの先物・ドル指数・金利・VIXの変化
    #       基準時刻 = 東京の基準価格の時刻（大引け、取引中なら現在）と、最後の米国引けの遅い方
    #       （東京の大引けまでの動きは東京の終値に織り込み済みなので入れない）
    t0 = today if status_tokyo == "取引中" else last_close_day
    t_ref_jp = now if status_tokyo == "取引中" else dt.datetime(t0.year, t0.month, t0.day, 15, 30, tzinfo=JST).astimezone(UTC)
    x_known, x_info = tokyo_us_inputs(data, now, t0, sessions[0] if sessions else t0, t_ref_jp, beta_sox)
    out["known_overnight"] = {**fut, "beta_sox": beta_sox, "us_trading": us_trading, "tokyo_inputs": x_info}
    cme, why = cme_nikkei(data, now, t_ref_jp, upto) if cfg.get("tokyo_model", "cme") == "cme" else (None, "config で arx を指定")
    out["known_overnight"]["cme_nikkei"] = cme or {"used": False, "reason": why}
    def ar_input(tk, base, prev_close_cfg=None):
        """ARの入力＝直近の東京セッションのリターン（取引中なら途中までの実現分）"""
        cl = data.daily(tk)["close"]
        if tokyo_open_today and status_tokyo != "取引前":        # 今日取引あり：前日終値→現在値
            prev = prev_close_cfg if prev_close_cfg else None
            if prev is None:
                p = cl[cl.index < today]; prev = p.iloc[-1]
                if tk == "1306.T": return float(np.log(etf_now / prev))
            return float(np.log(base / prev))
        p = cl[cl.index < (today if status_tokyo == "取引前" else today + pd.Timedelta(days=1))]
        return float(np.log(p.iloc[-1] / p.iloc[-2]))           # 今日取引なし/寄り前：直近セッションの確定リターン
    for name, tk, base, pc in [("日経平均", "^N225", nk_now, None), ("TOPIX", "1306.T", topix_now, cfg.get("topix_prev_close"))]:
        m = arx_fit(data, tk, upto); c = m["coef"]
        r_today = ar_input(tk, base, pc)
        mu, ar_in, parts = 0.0, r_today, []
        for i, s in enumerate(sessions):
            x = x_known if i == 0 else {k: 0.0 for k in x_known}
            step = c["const"] + c["ar"] * ar_in + sum(c[k] * x[k] for k in x_known)
            parts.append(step); mu += step; ar_in = step
        var, q, info = interval_model(data, tk, upto)
        w = ([rem_h / 5.5] if rem_h > 0 else []) + [1.0] * len(sessions)
        v = var(w, intraday_first=rem_h > 0)
        bt = (nk_t if status_tokyo == "取引中" else t_ref_jp) if name == "日経平均" else (now if status_tokyo == "取引中" else tt)
        mu_p = mu if cme is None else cme["n"] * (1.0 if name == "日経平均" else cme["beta_topix"])
        out["spec"][name] = dict(ticker=tk, base=float(base), point=float(base * np.exp(mu_p)), arx_point=float(base * np.exp(mu)),
                                 method="arx" if cme is None else "cme", sd=float(np.sqrt(v)), q=q,
                                 base_time=bt.astimezone(JST).strftime("%m/%d %H:%M"), status=status_tokyo, sessions=[s.strftime("%m/%d") for s in sessions], r_today=float(r_today),
                                 mu_steps=parts, arx=m, interval=info)
    nt = out["spec"]["日経平均"]["base"] / out["spec"]["TOPIX"]["base"]
    out["topix_check_nt"] = dict(nt=nt, topix_via_nt=out["spec"]["日経平均"]["point"] / nt)
    # ---------- 24時間・CME・米国 ----------
    hrs = lambda t: max((t - now).total_seconds() / 3600, 0)
    tg = {"fx": dt.datetime(D.year, D.month, D.day, 0, 0, tzinfo=UTC),
          "btc": dt.datetime(D.year, D.month, D.day, 0, 0, tzinfo=UTC) + dt.timedelta(days=1),
          "cme": dt.datetime(D.year, D.month, D.day, 19, 30, tzinfo=UTC),
          "us": dt.datetime(D.year, D.month, D.day, 21, 0, tzinfo=UTC)}
    def frac_weights(H):
        n = int(np.floor(H)); w = [1.0] * n + ([H - n] if H - n > 1e-6 else []); return w or [1e-6]
    for name, kind in [("USD-JPY", "fx"), ("EUR-JPY", "fx"), ("CNY-JPY", "fx"), ("BTC-JPY", "btc"), ("WTI原油", "cme"), ("金", "cme")]:
        tk = MAIN[name]; p, pt = data.last(tk)
        H = hrs(tg[kind]) / (23 if kind == "cme" else 24)
        if kind == "cme":   # CMEは土日の時間を除く
            H -= 2 * sum(1 for d in pd.date_range(nowj.date(), D) if d.weekday() >= 5) * (24 / 23) / 2
        var, q, info = interval_model(data, tk, upto)
        v = var(frac_weights(max(H, 0.05)))
        out["spec"][name] = dict(ticker=tk, base=float(p), base_time=pt.astimezone(JST).strftime("%m/%d %H:%M"), point=float(p),
                                 sd=float(np.sqrt(v)), q=q, horizon_days=float(H), interval=info)
    for name, ft in [("ダウ平均", "YM=F"), ("NASDAQ", "NQ=F")]:
        tk = MAIN[name]
        if us_trading:
            base = data.last(tk)[0]
        else:
            base = data.daily(tk)["close"].iloc[-1] * (1 + fut[ft])
        sess = bdays(pd.Timestamp(us_close.astimezone(JST).date()) - pd.Timedelta(days=1), D, uhol)
        n_full = len([s for s in sess if s > pd.Timestamp((us_close - dt.timedelta(hours=10)).date())])
        if us_trading:      # 取引中：当日の残り時間（現物は6.5時間）
            close_today = dt.datetime(now.year, now.month, now.day, 21, 0, tzinfo=UTC)
            first = max((close_today - now).total_seconds() / 3600 / 6.5, 0.05)
        else:               # 引け後：経過時間ぶん（時間外の先物で既に反映）を差し引く
            first = max(1 - (now - us_close).total_seconds() / 86400, 0.05)
        var, q, info = interval_model(data, tk, upto)
        w = [first] + [1.0] * max(n_full - 1, 0)
        v = var(w)
        bt = data.last(tk)[1] if us_trading else data.last(ft)[1]
        out["spec"][name] = dict(ticker=tk, base=float(base), point=float(base), sd=float(np.sqrt(v)), q=q,
                                 base_time=bt.astimezone(JST).strftime("%m/%d %H:%M"), sessions_left=float(sum(w)), interval=info)
    for k, s in out["spec"].items():
        s["lo"] = s["point"] * np.exp(-s["q"] * s["sd"]); s["hi"] = s["point"] * np.exp(s["q"] * s["sd"])
    # ---------- 共通ショックのシナリオ（1営業日分の目安） ----------
    SC = {"FRBタカ派（ドル指数+0.5%・米10年+8bp）": {"ドル指数": 0.005, "米10年金利(%pt)": 0.08},
          "FRBハト派（ドル指数−0.5%・米10年−8bp）": {"ドル指数": -0.005, "米10年金利(%pt)": -0.08},
          "AI・半導体高（SOX+4%）": {"SOX": 0.04}, "AI・半導体安（SOX−4%）": {"SOX": -0.04},
          "リスクオフ（NASDAQ−2.5%）": {"NASDAQ": -0.025}, "原油急騰（WTI+5%）": {"WTI原油": 0.05}}
    scen = {}
    for lab, sh in SC.items():
        e = conditional(M, sh)
        row = {k: float(e[k]) for k in ["USD-JPY", "EUR-JPY", "CNY-JPY", "BTC-JPY", "WTI原油", "金", "ダウ平均", "NASDAQ"]}
        xus = {"dji": e["ダウ平均"], "ixic": e["NASDAQ"], "sox": e["SOX"], "dxy": e["ドル指数"], "tnx": e["米10年金利(%pt)"], "vix": 0.0}
        for nm in ["日経平均", "TOPIX"]:
            c = out["spec"][nm]["arx"]["coef"]; row[nm] = float(sum(c[k] * xus[k] for k in xus))
        scen[lab] = row
    out["scenarios"] = scen; out["corr"] = M.corr().round(3).to_dict()
    return out

if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1])); data = Data(json.load(open(cfg.get("data", "data/yahoo.json"))))
    out = run(cfg, data); json.dump(out, open("data/results2.json", "w"), ensure_ascii=False, indent=1, default=float)
    print("基準時刻", out["now_jst"], "予測対象", out["target"])
    for k, s in out["spec"].items():
        print(f"{k:8s} 基準 {s['base']:.4f} 予測 {s['point']:.4f} σ {s['sd']*100:.2f}% q {s['q']:.2f} 区間 [{s['lo']:.4f}, {s['hi']:.4f}]")
    c = out["known_overnight"]["cme_nikkei"]; A = {k: round(out["spec"][k]["arx_point"], 2) for k in ["日経平均", "TOPIX"]}
    if "n" in c: print(f"CME日経先物 {c['ref']:.0f}（{c['ref_jst']}）→ {c['last']:.0f}（{c['last_jst']}） {c['n']*100:+.2f}%、TOPIXのβ {c['beta_topix']:.3f}｜検算 ARX {A}")
    else: print("WARNING 日経・TOPIXはARXで予測（CME先物を使わない理由:", c["reason"] + "）")
    if c.get("near_roll"): print("WARNING 日経先物の限月交代の前後。NIY=F の変化率に限月間の値差が混ざっていないか確認する")
    print("TOPIX検算（NT一定）", out["topix_check_nt"])
    for lab, row in out["scenarios"].items(): print(lab, {k: f"{v*100:+.2f}%" for k, v in row.items()})
