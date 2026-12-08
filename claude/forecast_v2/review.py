#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""先週の予測の答え合わせ。

  python review.py 前回のresults2.json actual.json 答え合わせ.xlsx

actual.json: {"日経平均株価": 59000.0, "TOPIX": 3900.0, ...}（略称「日経平均」「WTI」「ダウ」なども可）
  任意で {"values": {...}, "source": {指標: 出典}} の形でもよい。
出力: 各指標の誤差(%)、z = ln(実際/予測)/σ、区間に入ったか（|z| ≤ q）、z の平均と z² の平均。
予測値は results2.json の submitted（提出値）を使い、無ければ統計予測 point を使う。
"""
import json, pathlib, sys
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from fclib import SHORT


def main():
    prev, act, out = sys.argv[1:4]
    R = json.loads(pathlib.Path(prev).read_text(encoding="utf-8"))
    A = json.loads(pathlib.Path(act).read_text(encoding="utf-8"))
    vals, src = (A["values"], A.get("source", {})) if "values" in A else (A, {})
    rows = []
    for n, r in R["indicators"].items():
        a = vals.get(n, vals.get(SHORT.get(n, n)))
        P = float(r.get("submitted", r["point"])); s = float(r["sigma"]); q = float(r.get("q", 1.96))
        if a is None:
            rows.append([n, P, None, None, None, s, q, None, ""]); continue
        a = float(a); err = 100 * (a / P - 1)
        z = float(np.log(a / P) / s) if s > 0 else float("nan")
        inside = bool(abs(z) <= q) if np.isfinite(z) else None
        rows.append([n, P, a, err, z, s, q, inside, src.get(n, src.get(SHORT.get(n, n), ""))])
    zs = np.array([r[4] for r in rows if r[4] is not None and np.isfinite(r[4])])
    zbar, z2 = float(zs.mean()), float(np.mean(zs ** 2))
    cover = sum(1 for r in rows if r[7]); nobs = sum(1 for r in rows if r[7] is not None)

    print(f"答え合わせ: 予測対象日 {R['target']}（作成 {R['created']}）")
    print(f"{'指標':10s} {'提出値':>14s} {'実際':>14s} {'誤差%':>8s} {'z':>7s} {'区間':>4s}")
    for n, P, a, err, z, s, q, ins, _ in rows:
        if a is None: print(f"{n:10s} {P:14,.3f} {'(未入力)':>14s}"); continue
        print(f"{n:10s} {P:14,.3f} {a:14,.3f} {err:+8.3f} {z:+7.2f} {'○' if ins else '×'}{'  ← |z|>1.5' if abs(z) > 1.5 else ''}")
    print(f"z̄ = {zbar:+.3f}  mean(z²) = {z2:.3f}  区間内 {cover}/{nobs}")
    if abs(zbar) > 0.3: print("→ |z̄| > 0.3: 共通ショック（1つの材料で複数の指標がまとめて動いた）を疑う")

    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "答え合わせ"
    ws["A1"] = f"答え合わせ: 予測対象日 {R['target']}（予測作成 {R['created']} JST）"; ws["A1"].font = Font(name="Arial", bold=True, size=12)
    cols = ["指標", "提出値", "実際の値", "誤差 (%)", "σ", "q", "z = ln(実際/提出値)/σ", "区間内 (|z|≤q)", "|z|>1.5 の主因（ニュース）", "実際の値の出典"]
    hd = PatternFill("solid", fgColor="1F3864")
    for j, c in enumerate(cols, 1):
        x = ws.cell(3, j, c); x.font = Font(name="Arial", bold=True, color="FFFFFF"); x.fill = hd
        x.alignment = Alignment(horizontal="center", wrap_text=True)
    for i, (n, P, a, err, z, s, q, ins, sc) in enumerate(rows, 4):
        ws.cell(i, 1, n); ws.cell(i, 2, P).number_format = "#,##0.000"
        if a is not None:
            ws.cell(i, 3, a).number_format = "#,##0.000"
            ws.cell(i, 4, f"=(C{i}/B{i}-1)*100").number_format = "+0.000;-0.000"
            ws.cell(i, 7, f"=IF(E{i}>0,LN(C{i}/B{i})/E{i},\"\")").number_format = "+0.00;-0.00"
            ws.cell(i, 8, f"=IF(E{i}>0,IF(ABS(G{i})<=F{i},\"○\",\"×\"),\"\")")
        ws.cell(i, 5, s).number_format = "0.000%"; ws.cell(i, 6, q).number_format = "0.000"; ws.cell(i, 10, sc)
    k = 4 + len(rows)
    ws.cell(k + 1, 1, "z̄"); ws.cell(k + 1, 2, f"=AVERAGE(G4:G{k - 1})").number_format = "+0.000;-0.000"
    ws.cell(k + 2, 1, "mean(z²)"); ws.cell(k + 2, 2, f"=SUMSQ(G4:G{k - 1})/COUNT(G4:G{k - 1})").number_format = "0.000"
    ws.cell(k + 3, 1, "区間内の数"); ws.cell(k + 3, 2, f'=COUNTIF(H4:H{k - 1},"○")&"/"&COUNTA(C4:C{k - 1})')
    ws.cell(k + 4, 1, "目安: z̄ ≈ 0、mean(z²) ≈ 1（区間が適切なら）。|z̄| > 0.3 なら共通ショックを疑う。")
    for j, w in enumerate([14, 14, 14, 10, 9, 7, 14, 10, 60, 40], 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = w
    wb.save(out)
    print("作成:", out)


if __name__ == "__main__":
    main()
