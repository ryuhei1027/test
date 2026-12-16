"""前回の予測（results2.json）と実際の終値の答え合わせ
使い方: python review.py 前回のresults2.json actual.json 出力.xlsx [前回のnotes.json]
actual.json: {"日経平均": 59024.28, "TOPIX": 3824.00, …}  ※為替はシートの値（＝その日の9:00JST頃の価格）
notes.json を渡すと、ファンダメンタル補正（fund_adjust）をした指標は提出値の誤差も出す（2026/12/15 追加）。
"""
import json, sys, numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.formatting.rule import FormulaRule
R = json.load(open(sys.argv[1])); A = json.load(open(sys.argv[2])); S = R["spec"]
FA = (json.load(open(sys.argv[4])).get("fund_adjust") or {}) if len(sys.argv) > 4 else {}
def submitted(n): return 0.25 * FA[n][0] + 0.75 * S[n]["point"] if n in FA else S[n]["point"]
wb = Workbook(); ws = wb.active; ws.title = "答え合わせ"
cols = ["指標", "基準値", "予測", "実際", "予測誤差", "RW誤差", "σ", "q", "z", "区間内？", "提出値", "提出値の誤差"]
for j, c in enumerate(cols, 1):
    x = ws.cell(1, j, c); x.font = Font(name="Arial", bold=True, color="FFFFFF"); x.fill = PatternFill("solid", fgColor="1F4E78")
rows = [n for n in S if n in A]
for i, n in enumerate(rows):
    r = 2 + i; s = S[n]
    for j, v in enumerate([n, s["base"], s["point"], A[n], None, None, s["sd"], s["q"]], 1):
        if v is not None: ws.cell(r, j, v)
    ws.cell(r, 5, f"=C{r}/D{r}-1").number_format = "+0.00%;-0.00%"; ws.cell(r, 6, f"=B{r}/D{r}-1").number_format = "+0.00%;-0.00%"
    ws.cell(r, 7).number_format = "0.00%"; ws.cell(r, 9, f"=LN(D{r}/C{r})/G{r}").number_format = "+0.00;-0.00"
    ws.cell(r, 10, f'=IF(ABS(I{r})<=H{r},"○","×")')
    ws.cell(r, 11, submitted(n)); ws.cell(r, 12, f"=K{r}/D{r}-1").number_format = "+0.00%;-0.00%"
e = 2 + len(rows)
ws.cell(e + 1, 1, "平均絶対誤差"); ws.cell(e + 1, 5, f"=SUMPRODUCT(ABS(E2:E{e-1}))/{len(rows)}").number_format = "0.00%"; ws.cell(e + 1, 6, f"=SUMPRODUCT(ABS(F2:F{e-1}))/{len(rows)}").number_format = "0.00%"
ws.cell(e + 1, 12, f"=SUMPRODUCT(ABS(L2:L{e-1}))/{len(rows)}").number_format = "0.00%"
ws.cell(e + 2, 1, "zの平均（偏り・共通ショックの目安）"); ws.cell(e + 2, 9, f"=AVERAGE(I2:I{e-1})").number_format = "+0.00;-0.00"
ws.cell(e + 3, 1, "z²の平均（≒1なら区間幅は適正）"); ws.cell(e + 3, 9, f"=SUMPRODUCT(I2:I{e-1},I2:I{e-1})/{len(rows)}").number_format = "0.00"
ws.cell(e + 4, 1, "区間内の数"); ws.cell(e + 4, 10, f'=COUNTIF(J2:J{e-1},"○")&"/{len(rows)}"')
ws.conditional_formatting.add(f"I2:I{e-1}", FormulaRule(formula=["ABS(I2)>H2"], fill=PatternFill("solid", fgColor="FFC7CE")))
for j, w in enumerate([10, 14, 14, 14, 10, 10, 8, 6, 8, 8, 14, 12], 1): ws.column_dimensions[chr(64 + j)].width = w
wb.save(sys.argv[3])
z = [np.log(A[n] / S[n]["point"]) / S[n]["sd"] for n in rows]
for n, zz in zip(rows, z):
    extra = f"  提出値 {submitted(n):.3f} 誤差 {(submitted(n)/A[n]-1)*100:+.2f}%" if n in FA else ""
    print(f"{n:8s} 予測 {S[n]['point']:.3f} 実際 {A[n]:.3f} 誤差 {(S[n]['point']/A[n]-1)*100:+.2f}% z {zz:+.2f} {'○' if abs(zz)<=S[n]['q'] else '×'}{extra}")
print("zの平均", np.mean(z), "z²の平均", np.mean(np.square(z)))
