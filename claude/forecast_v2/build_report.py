#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""notes.json と data/results2.json から提出用 Excel を作る。

  python build_report.py notes.json 終値予測_YYYY-MM-DD.xlsx [--results data/results2.json]

notes.json
  basis        {指標: 根拠（ファンダメンタル、1〜2文）}  ← 全10指標必須。統計手法の語は書かない
  reasons      {指標: 詳しい予想理由（2〜4文）}
  events       [{"時刻": "12/09 04:00", "イベント": ..., "市場予想": ..., "対象時刻より前の指標": ..., "備考": ...}]
  checks       [文字列]（データ確認の結果）
  sources      [{"用途": ..., "出典": ..., "URL": ...}]
  fund_adjust  {指標: [ファンダ予想, 理由]}  ← 補正した指標だけ
  scenario_table [{"event": ..., "case": "予想より強い", "shock": "FRBタカ派", "scale": 1.0,
                   "why": ..., "affected": [指標, ...]}]   ← shock=null は「変化なし」
  risk_bias    文字列（リスクの偏りの判断）
  memo         文字列（予測対象日の決め方など）
提出値 = 0.25 × ファンダ予想 + 0.75 × 統計予測（ファンダ予想が無い指標は統計予測のまま）。
build 後、results2.json に submitted / fund_adjust / basis を書き戻す（次週の答え合わせ用）。
"""
import argparse, json, pathlib, sys
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from fclib import SHORT

W_FUND = 0.25
STAT_WORDS = ["ランダムウォーク", "RW", "ARX", "HAR", "σ", "シグマ", "分散", "回帰", "係数", "Parkinson",
              "t分布", "統計予測", "統計手法", "統計モデル", "モデル", "κ", "標準偏差", "インプライド", "95%区間"]
FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1F3864")
THIN = Side(style="thin", color="BFBFBF")
BLUE = "0000FF"


def head(ws, row, cols, widths=None):
    for j, c in enumerate(cols, 1):
        x = ws.cell(row, j, c); x.font = Font(name=FONT, bold=True, color="FFFFFF"); x.fill = HEAD
        x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    if widths:
        for j, w in enumerate(widths, 1): ws.column_dimensions[get_column_letter(j)].width = w


def style(ws, first_row=1):
    for row in ws.iter_rows(min_row=first_row):
        for c in row:
            if c.value is None: continue
            if not c.font.bold: c.font = Font(name=FONT, color=c.font.color)
            c.border = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)
            if not c.alignment.horizontal or c.alignment.wrap_text is None:
                c.alignment = Alignment(vertical="top", wrap_text=True, horizontal=c.alignment.horizontal)


def numfmt(v):
    v = abs(float(v))
    return "#,##0.000" if v < 1000 else ("#,##0.00" if v < 1e6 else "#,##0")


def check_basis(names, basis):
    warns = []
    for n in names:
        b = (basis.get(n) or basis.get(SHORT[n]) or "").strip()
        if not b:
            warns.append(f"WARNING: {n} の根拠が空です"); continue
        hit = [w for w in STAT_WORDS if w in b]
        if hit: warns.append(f"WARNING: {n} の根拠に統計手法の語 {hit} が入っています（統計手法列に任せる）")
    return warns


def get(d, n, default=None):
    return d.get(n, d.get(SHORT[n], default))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notes"); ap.add_argument("out"); ap.add_argument("--results", default="data/results2.json")
    a = ap.parse_args()
    notes = json.loads(pathlib.Path(a.notes).read_text(encoding="utf-8"))
    R = json.loads(pathlib.Path(a.results).read_text(encoding="utf-8"))
    ind = R["indicators"]; names = list(ind)
    basis, reasons = notes.get("basis", {}), notes.get("reasons", {})
    fadj = notes.get("fund_adjust", {})
    warns = check_basis(names, basis)

    wb = openpyxl.Workbook()
    # ───────── 1. 予測一覧 ─────────
    ws = wb.active; ws.title = "予測一覧"
    ws["A1"] = f"翌営業日（{R['target']}）終値の予測（モデル v2）"; ws["A1"].font = Font(name=FONT, bold=True, size=12)
    ws["A2"] = (f"作成: {R['created']} JST ／ 予測対象日: {R['target']} ／ 市場状態: 東京 {R['market_state']['jp']}・"
                f"米国株 {R['market_state']['us']}・為替 {R['market_state']['fx']}")
    ws["A3"] = "ファンダ補正の重み"; ws["B3"] = W_FUND; ws["B3"].font = Font(name=FONT, color=BLUE)
    ws["C3"] = "提出値 = 重み × ファンダ予想 + (1 − 重み) × 統計予測（ファンダ予想が空なら統計予測）。95%区間 = 提出値 × exp(±q × σ)。青字は入力値。"
    cols = ["指標", "状態", "対象時刻 (JST)", "基準時刻 (JST)", "基準値", "統計予測", "ファンダ予想", "提出値",
            "σ（残り期間）", "q", "95%下限", "95%上限", "提出値の基準値比", "根拠（ファンダメンタル）", "統計手法", "補足（基準値の取り方・検算）"]
    head(ws, 5, cols, [13, 16, 15, 15, 14, 14, 13, 14, 10, 7, 14, 14, 10, 60, 60, 55])
    rows = {}
    for i, n in enumerate(names, 6):
        r = ind[n]; rows[n] = i
        ws.cell(i, 1, n); ws.cell(i, 2, "確定済み" if r["realized"] else r["state"])
        ws.cell(i, 3, r["target_time"][5:]); ws.cell(i, 4, r["base_time"][5:])
        for j, v in ((5, r["base"]), (6, r["point"])):
            c = ws.cell(i, j, round(float(v), 4)); c.number_format = numfmt(v); c.font = Font(name=FONT, color=BLUE)
        fa = get(fadj, n)
        if fa:
            c = ws.cell(i, 7, float(fa[0])); c.number_format = numfmt(fa[0]); c.font = Font(name=FONT, color=BLUE)
        ws.cell(i, 8, f'=IF(G{i}="",F{i},$B$3*G{i}+(1-$B$3)*F{i})').number_format = numfmt(r["point"])
        c = ws.cell(i, 9, round(float(r["sigma"]), 6)); c.number_format = "0.000%"; c.font = Font(name=FONT, color=BLUE)
        c = ws.cell(i, 10, round(float(r["q"]), 3)); c.number_format = "0.000"; c.font = Font(name=FONT, color=BLUE)
        ws.cell(i, 11, f"=H{i}*EXP(-J{i}*I{i})").number_format = numfmt(r["point"])
        ws.cell(i, 12, f"=H{i}*EXP(J{i}*I{i})").number_format = numfmt(r["point"])
        ws.cell(i, 13, f"=H{i}/E{i}-1").number_format = "+0.00%;-0.00%;0.00%"
        b = get(basis, n, "")
        if fa: b = b + f"（ファンダ補正: {fa[1]}）" if fa[1] not in b else b
        ws.cell(i, 14, b); ws.cell(i, 15, r.get("method", ""))
        extra = [r.get("base_how", "")]
        for k in ("check_cme", "check_nt"):
            if r.get(k): extra.append("検算: " + r[k]["text"])
        ws.cell(i, 16, "。".join(x for x in extra if x))
    last = 5 + len(names)
    ws.cell(last + 2, 1, notes.get("memo", ""))
    ws.cell(last + 3, 1, "※ 為替の対象時刻: Yahoo 為替日足の「終値」はその日の 00:00 GMT（日本時間 9:00）頃の価格。シートの D 日の為替 = D 日 9:00 頃の価格。")
    ws.cell(last + 4, 1, "※ BTC-JPY の対象時刻は UTC 24 時（翌日 9:00 JST）、WTI・金は NY の清算値（WTI 14:30 ET・金 13:30 ET）。")
    ws.freeze_panes = "B6"; style(ws, 5)

    # ───────── 2. 予想理由 ─────────
    ws2 = wb.create_sheet("予想理由")
    head(ws2, 1, ["指標", "根拠（1〜2文）", "詳しい予想理由（ファンダメンタル）", "ファンダ補正"], [14, 60, 90, 40])
    for i, n in enumerate(names, 2):
        fa = get(fadj, n)
        ws2.cell(i, 1, n); ws2.cell(i, 2, get(basis, n, "")); ws2.cell(i, 3, get(reasons, n, ""))
        ws2.cell(i, 4, f"ファンダ予想 {fa[0]:,}: {fa[1]}" if fa else "なし")
    style(ws2)

    # ───────── 3. イベント ─────────
    ws3 = wb.create_sheet("イベント")
    ecols = ["時刻 (JST)", "イベント", "市場予想・前回", "影響を受ける指標（イベントが対象時刻より前）", "備考"]
    head(ws3, 1, ecols, [16, 50, 45, 45, 45])
    for i, ev in enumerate(notes.get("events", []), 2):
        vals = [ev.get(k, "") for k in ("時刻", "イベント", "市場予想", "対象時刻より前の指標", "備考")] if isinstance(ev, dict) else list(ev)
        for j, v in enumerate(vals, 1): ws3.cell(i, j, v)
    style(ws3)

    # ───────── 4. シナリオ ─────────
    ws4 = wb.create_sheet("シナリオ")
    sh = [SHORT[n] for n in names]
    ws4["A1"] = "共通ショック: 過去1年の共分散からの条件付き期待値 E[x | y = s] = Σxy Σyy⁻¹ s（%）"; ws4["A1"].font = Font(name=FONT, bold=True)
    head(ws4, 2, ["共通ショック", "条件 (y = s)"] + sh, [26, 40] + [11] * 10)
    r0 = 3
    for i, (k, v) in enumerate(R["scenarios"].items(), r0):
        ws4.cell(i, 1, k); ws4.cell(i, 2, v["条件"])
        for j, n in enumerate(sh, 3):
            c = ws4.cell(i, j, v["期待変化%"][n] / 100); c.number_format = "+0.00%;-0.00%;0.00%"
    m = R.get("scenario_meta", {})
    r1 = r0 + len(R["scenarios"]) + 1
    ws4.cell(r1, 1, f"推定期間 {m.get('期間', '')}（n={m.get('n', '')}）。{m.get('揃え方', '')}")
    r2 = r1 + 2
    ws4.cell(r2, 1, "主要イベントごとの3シナリオ（全指標を同時に動かす。値は提出値からの想定変化、対象外 = 対象時刻がイベントより前）").font = Font(name=FONT, bold=True)
    head(ws4, r2 + 1, ["イベント", "シナリオ", "使った共通ショック × 倍率", "想定される反応"] + sh)
    ws4.column_dimensions["C"].width = 22; ws4.column_dimensions["D"].width = 40
    for c_ in range(5, 15): ws4.column_dimensions[get_column_letter(c_)].width = 11
    for i, s in enumerate(notes.get("scenario_table", []), r2 + 2):
        ws4.cell(i, 1, s["event"]); ws4.cell(i, 2, s["case"])
        shock = s.get("shock"); sc = float(s.get("scale", 1.0))
        ws4.cell(i, 3, f"{shock} × {sc:g}" if shock else "変化なし"); ws4.cell(i, 4, s.get("why", ""))
        aff = s.get("affected", sh)
        for j, (n, nm) in enumerate(zip(sh, names), 5):
            if n not in aff and nm not in aff:
                ws4.cell(i, j, "対象外").alignment = Alignment(horizontal="center")
            else:
                v = sc * R["scenarios"][shock]["期待変化%"][n] / 100 if shock else 0.0
                c = ws4.cell(i, j, v); c.number_format = "+0.00%;-0.00%;0.00%"
    rb = r2 + 3 + len(notes.get("scenario_table", []))
    ws4.cell(rb, 1, "リスクの偏り: " + notes.get("risk_bias", "")).alignment = Alignment(wrap_text=True)
    style(ws4, 2)

    # ───────── 5. データ確認 ─────────
    ws5 = wb.create_sheet("データ確認")
    head(ws5, 1, ["項目", "結果"], [36, 120])
    ck = R.get("checks", {}); i = 2
    for s in notes.get("checks", []):
        ws5.cell(i, 1, "確認"); ws5.cell(i, 2, s); i += 1
    ws5.cell(i, 1, "1306.T の 1/10 異常値の補正日"); ws5.cell(i, 2, ", ".join(ck.get("1306.T 補正日", [])) or "なし"); i += 1
    lv = ck.get("取引中の足の日付ずれ")
    ws5.cell(i, 1, "取引中の足の日付ずれ"); ws5.cell(i, 2, json.dumps(lv, ensure_ascii=False) if isinstance(lv, dict) else lv); i += 1
    for c in ck.get("限月", []):
        ws5.cell(i, 1, f"限月 {c['指標']} {c['限月']}")
        ws5.cell(i, 2, f"取引最終日 {c['取引最終日'] or '-'}／直近5日の連続足との最大差 {c['直近5日の CL=F/GC=F との最大差']}／"
                       f"最新値 {c['最新値']}（{c['最新日']}）"); i += 1
    ws5.cell(i, 1, "データ最終日"); ws5.cell(i, 2, ", ".join(f"{k}: {v}" for k, v in ck.get("データ最終日", {}).items()))
    style(ws5)

    # ───────── 6. モデル ─────────
    ws6 = wb.create_sheet("モデル")
    ws6["A1"] = "ARX: r_JP,t = c + φ r_JP,t-1 + βD rD + βN rN + βS rS + βX ΔlnDXY + βT ΔTNX + βV ΔVIX（日次・約6年）"
    ws6["A1"].font = Font(name=FONT, bold=True)
    keys = list(next(iter(R["arx"].values()))["coef"])
    head(ws6, 2, ["対象"] + [f"{k}" for k in keys] + ["R2", "n", "推定期間"], [24] + [11] * (len(keys) + 2) + [24])
    i = 3
    for nm, mm in R["arx"].items():
        ws6.cell(i, 1, nm + "（係数）")
        for j, k in enumerate(keys, 2): ws6.cell(i, j, round(mm["coef"][k], 5))
        ws6.cell(i, len(keys) + 2, round(mm["R2"], 3)); ws6.cell(i, len(keys) + 3, mm["n"]); ws6.cell(i, len(keys) + 4, f"{mm['start']}〜{mm['end']}")
        ws6.cell(i + 1, 1, nm + "（t値）")
        for j, k in enumerate(keys, 2): ws6.cell(i + 1, j, round(mm["t"][k], 2))
        i += 2
    ws6.cell(i, 1, "ウォークフォワード検証（初期750日・21日ごとに再推定、米国立会の結果が出た後の予測として評価）").font = Font(name=FONT, bold=True); i += 1
    head(ws6, i, ["対象", "手法", "RMSE%", "誤差分散のRW比%", "n"]); i += 1
    for nm, mm in R["arx"].items():
        wf = mm["walk_forward"]
        for k, v in wf.items():
            if isinstance(v, dict):
                ws6.cell(i, 1, nm); ws6.cell(i, 2, k); ws6.cell(i, 3, v["RMSE%"]); ws6.cell(i, 4, v["誤差分散のRW比%"]); ws6.cell(i, 5, wf["n"]); i += 1
    i += 1
    ws6.cell(i, 1, "米国の説明変数（予測に使った値）").font = Font(name=FONT, bold=True); i += 1
    head(ws6, i, ["変数", "値", "確定分", "東京大引け後の推定分", "推定の根拠"]); i += 1
    for k, v in (R.get("us_regressors") or {}).items():
        ws6.cell(i, 1, k); ws6.cell(i, 2, round(v["value"], 6)); ws6.cell(i, 3, round(v["known"], 6)); ws6.cell(i, 4, round(v["partial"], 6)); ws6.cell(i, 5, v["how"]); i += 1
    i += 1
    ws6.cell(i, 1, "95%区間: σ² = κ (w1 σ̂²_HAR + w2 IV²/252)、区間 = P e^{±q_ν σ}（w1 = w_HAR·k_h, w2 = w_IV·k_IV）").font = Font(name=FONT, bold=True); i += 1
    head(ws6, i, ["指標", "IV", "IV値（日付）", "w_HAR", "w_IV", "k_h", "k_IV", "κ（直近250日）", "ν", "q", "直近250日カバー率", "無条件日次SD", "残り期間σ", "バーごとの内訳（日次SD × 残り分散比）"]); i += 1
    ws6.column_dimensions["N"].width = 70
    for n in names:
        r = ind[n]; v = r.get("var")
        if not v: continue
        parts = " + ".join(f"{p['bar'][5:]}: {100 * p['sd_day']:.2f}%×{p['frac']:.3f}（{p['start']}〜{p['end']}）" for p in r.get("parts", []))
        vals = [n, v["iv"] or "なし", f"{v['iv_now'][0]:.2f}（{v['iv_now'][1]}）" if v["iv_now"] else "-", v["w_HAR"], v["w_IV"],
                v["k_h"], v["k_iv"] if v["k_iv"] is not None else "-", v["kappa"], v["nu"], v["q"], v["cover250"], v["sd_uncond"], r["sigma"], parts]
        for j, x in enumerate(vals, 1):
            c = ws6.cell(i, j, round(x, 4) if isinstance(x, float) else x)
            if j in (11,): c.number_format = "0.0%"
            if j in (12, 13): c.number_format = "0.00%"
        i += 1
    style(ws6, 2)

    # ───────── 7. 出典 ─────────
    ws7 = wb.create_sheet("出典")
    head(ws7, 1, ["用途", "出典", "URL"], [34, 60, 90])
    for i, s in enumerate(notes.get("sources", []), 2):
        vals = [s.get("用途", ""), s.get("出典", ""), s.get("URL", "")] if isinstance(s, dict) else list(s)
        for j, v in enumerate(vals, 1): ws7.cell(i, j, v)
    ws7.cell(len(notes.get("sources", [])) + 3, 1, "価格データ: Yahoo Finance chart API（query1/query2.finance.yahoo.com/v8/finance/chart）")
    style(ws7)
    wb.save(a.out)

    # results2.json に提出値などを書き戻す
    for n in names:
        fa = get(fadj, n); r = ind[n]
        r["submitted"] = float(W_FUND * fa[0] + (1 - W_FUND) * r["point"]) if fa else float(r["point"])
        r["fund_adjust"] = fa; r["basis"] = get(basis, n, "")
        r["submitted_lo"] = r["submitted"] * float(np.exp(-r["q"] * r["sigma"]))
        r["submitted_hi"] = r["submitted"] * float(np.exp(r["q"] * r["sigma"]))
    pathlib.Path(a.results).write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    for w in warns: print(w)
    print(f"作成: {a.out} ／ WARNING {len(warns)} 件")
    return 1 if warns else 0


if __name__ == "__main__":
    sys.exit(main())
