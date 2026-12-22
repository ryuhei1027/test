"""results2.json と notes.json（根拠・予想理由・イベント・出典・データ確認）から提出用Excelを作る
使い方: python build_report.py notes.json 出力.xlsx
notes.json の形式:
{"basis":   {"日経平均": "1文の根拠（ファンダメンタル）", …},      ← 一覧表の「根拠」列。全10指標必須
 "reasons": {"日経平均": "2〜4文の詳しい予想理由", …},
 "events":  [["日時JST","イベント","市場予想","影響する指標"], …],
 "checks":  [["項目","結果"], …], "sources": [["内容","URL"], …],
 "fund_adjust": {"日経平均": [ファンダ予想値, "理由"]}}
根拠は「材料 → 予想の方向（上げ/下げ/据え置き）→ 統計予測を動かすか」の形で書く。
「ランダムウォーク」「ARX」「HAR」「σ」など統計手法の語は入れない（統計手法は別の列に自動で出る）。
"""
import json, re, sys
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

R = json.load(open("data/results2.json")); N = json.load(open(sys.argv[1])); S = R["spec"]
F = "Arial"; HDR = Font(name=F, bold=True, color="FFFFFF"); FILL = PatternFill("solid", fgColor="1F4E78"); BODY = Font(name=F)
BLUE = Font(name=F, color="0000FF"); thin = Side(style="thin", color="BFBFBF"); BD = Border(left=thin, right=thin, top=thin, bottom=thin)
KEY = PatternFill("solid", fgColor="FFF2CC")
ORDER = ["日経平均", "TOPIX", "USD-JPY", "EUR-JPY", "CNY-JPY", "BTC-JPY", "WTI原油", "金", "ダウ平均", "NASDAQ"]
FMT = {"日経平均": "#,##0", "TOPIX": "#,##0.00", "USD-JPY": "0.000", "EUR-JPY": "0.000", "CNY-JPY": "0.000", "BTC-JPY": "#,##0",
       "WTI原油": "0.00", "金": "#,##0.0", "ダウ平均": "#,##0", "NASDAQ": "#,##0"}
STAT_WORDS = re.compile(r"ランダムウォーク|\bRW\b|ARX|HAR|σ|分散|Parkinson|最新価格のまま|統計予測")

# ── 根拠のチェック（足りない・統計手法の説明になっている場合は警告） ──
basis = N.get("basis") or {}
warn = []
for n in ORDER:
    b = (basis.get(n) or "").strip()
    if not b:
        warn.append(f"{n}: 根拠（basis）が空です")
    elif STAT_WORDS.search(b):
        warn.append(f"{n}: 根拠に統計手法の語があります → ファンダメンタルの理由に書き直してください：{b}")
for w in warn: print("WARNING", w)


def method_text(n, s):
    """統計手法の列（自動）。"""
    if s.get("method") == "cme":
        m = "CME日経先物の、東京の基準時刻からの変化率" + ("" if n == "日経平均" else "×β（TOPIXの日経平均に対する感応度）")
    elif "arx" in s:
        m = "ARX（前夜の米国株・ドル指数・米金利・VIXの変化を反映）"
    else:
        m = "ランダムウォーク（予測値＝基準値）"
    return f"{m}／基準：{s.get('base_time', '')}"


def hdr(ws, r, cols, widths):
    for j, c in enumerate(cols, 1):
        x = ws.cell(r, j, c); x.font = HDR; x.fill = FILL; x.border = BD; x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for j, w in enumerate(widths, 1): ws.column_dimensions[ws.cell(r, j).column_letter].width = w


def tidy(ws, r1, r2, c2):
    for row in ws.iter_rows(min_row=r1, max_row=r2, max_col=c2):
        for x in row:
            if x.font is None or x.font.color is None or x.font.color.rgb != "FF0000FF": x.font = BODY
            x.border = BD; x.alignment = Alignment(vertical="center", wrap_text=True)


wb = Workbook(); ws = wb.active; ws.title = "予測一覧"
ws["A1"] = f"10指標の終値予測（予測対象：{R['target']}）　作成時刻：{R['now_jst'][:16].replace('T', ' ')} JST"; ws["A1"].font = Font(name=F, bold=True, size=12)
ws["A2"] = "青字＝Python計算値。区間＝提出値×exp(±q·σ)。「根拠」はファンダメンタルの理由、統計の作り方は右端の「統計手法」列。"; ws["A2"].font = Font(name=F, size=9, color="595959")
cols = ["指標", "基準時刻", "基準値", "統計予測", "提出値（ファンダ補正後）", "基準値比", "σ", "q", "95%下限", "95%上限",
        "根拠（ファンダメンタル）", "予想理由（詳細）", "統計手法"]
hdr(ws, 4, cols, [10, 16, 14, 14, 16, 10, 8, 7, 14, 14, 48, 70, 36])
for i, n in enumerate(ORDER):
    r = 5 + i; s = S[n]; fa = N.get("fund_adjust", {}).get(n)
    ws.cell(r, 1, n); ws.cell(r, 2, s.get("base_time", ""))
    for j, v in [(3, s["base"]), (4, s["point"])]: c = ws.cell(r, j, v); c.number_format = FMT[n]; c.font = BLUE
    c = ws.cell(r, 5, f"=0.25*{fa[0]}+0.75*D{r}" if fa else f"=D{r}"); c.number_format = FMT[n]; c.fill = KEY
    ws.cell(r, 6, f"=E{r}/C{r}-1").number_format = "+0.00%;-0.00%;0.00%"
    c = ws.cell(r, 7, s["sd"]); c.number_format = "0.00%"; c.font = BLUE
    c = ws.cell(r, 8, s["q"]); c.number_format = "0.00"; c.font = BLUE
    ws.cell(r, 9, f"=E{r}*EXP(-H{r}*G{r})").number_format = FMT[n]; ws.cell(r, 10, f"=E{r}*EXP(H{r}*G{r})").number_format = FMT[n]
    b = (basis.get(n) or "（未記入）") + (f"［補正：{fa[1]}］" if fa else "")
    ws.cell(r, 11, b); ws.cell(r, 12, N.get("reasons", {}).get(n, "")); ws.cell(r, 13, method_text(n, s))
    ws.row_dimensions[r].height = 80
tidy(ws, 5, 14, 13); ws.freeze_panes = "B5"
for i, n in enumerate(ORDER):                       # 補正した指標は根拠セルにも色を付ける
    if N.get("fund_adjust", {}).get(n): ws.cell(5 + i, 11).fill = KEY
ws.cell(16, 1, f"TOPIX検算：NT倍率{R['topix_check_nt']['nt']:.3f}一定なら {R['topix_check_nt']['topix_via_nt']:,.2f}").font = Font(name=F, size=9)
ws.cell(17, 1, "ファンダメンタル補正：提出値 = 0.25 × ファンダ予想 + 0.75 × 統計予測（補正した指標は根拠セルを黄色で表示）").font = Font(name=F, size=9)

# シナリオ（共通ショック）
ws = wb.create_sheet("共通ショックのシナリオ")
ws["A1"] = "1つのショックが起きたとき、全指標が同時にどう動くか（過去1年の相関から計算した条件付き期待値、1営業日分の目安）"; ws["A1"].font = Font(name=F, bold=True)
hdr(ws, 3, ["シナリオ"] + ORDER, [36] + [12] * 10)
for i, (lab, row) in enumerate(R["scenarios"].items()):
    ws.cell(4 + i, 1, lab)
    for j, n in enumerate(ORDER): ws.cell(4 + i, 2 + j, row[n]).number_format = "+0.00%;-0.00%;0.00%"
tidy(ws, 4, 3 + len(R["scenarios"]), 11)
r0 = 6 + len(R["scenarios"]); ws.cell(r0, 1, "同じシナリオでの予測値（提出値×(1+変化率)）").font = Font(name=F, bold=True)
hdr(ws, r0 + 1, ["シナリオ"] + ORDER, [36] + [12] * 10)
for i, lab in enumerate(R["scenarios"]):
    ws.cell(r0 + 2 + i, 1, lab)
    for j, n in enumerate(ORDER):
        c = ws.cell(r0 + 2 + i, 2 + j, f"=予測一覧!E{5 + j}*(1+{ws.cell(4 + i, 2 + j).coordinate})"); c.number_format = FMT[n]
tidy(ws, r0 + 2, r0 + 1 + len(R["scenarios"]), 11)

# イベント
ws = wb.create_sheet("イベント")
hdr(ws, 1, ["日時（JST）", "イベント", "市場予想・事前情報", "予測対象時刻より前に入る指標"], [16, 40, 50, 50])
for i, e in enumerate(N.get("events", [])):
    for j, v in enumerate(e): ws.cell(2 + i, 1 + j, v)
tidy(ws, 2, 1 + len(N.get("events", [])), 4)

# モデル
ws = wb.create_sheet("モデル")
hdr(ws, 1, ["指標", "ARX/区間の情報"], [12, 150])
rr = 2
for n in ORDER:
    s = S[n]; info = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s["interval"].items() if k != "har_coef"}
    txt = f"区間: {info}"
    if "arx" in s:
        head = f"点予測: {method_text(n, s)}／ARXの予測（検算）{s['arx_point']:,.2f}\n" if "arx_point" in s else ""
        txt = head + (f"ARX係数: { {k: round(v, 4) for k, v in s['arx']['coef'].items()} }／直近1年RMSE比 {s['arx']['oos_rmse_ratio']:.3f}・"
               f"的中率 {s['arx']['oos_hit']:.1%}／入力: 当日 {s['r_today']:+.3%}、米国の既知情報 "
               f"{ {k: (round(v, 5) if isinstance(v, float) else v) for k, v in R.get('known_overnight', {}).items()} }\n" + txt)
    ws.cell(rr, 1, n); ws.cell(rr, 2, txt); rr += 1
tidy(ws, 2, rr - 1, 2)

# データ確認・出典
for title, key, cols, widths in [("データ確認", "checks", ["項目", "確認結果"], [26, 120]), ("出典", "sources", ["内容", "URL"], [50, 110])]:
    ws = wb.create_sheet(title); hdr(ws, 1, cols, widths)
    for i, e in enumerate(N.get(key, [])):
        for j, v in enumerate(e): ws.cell(2 + i, 1 + j, v)
    tidy(ws, 2, 1 + len(N.get(key, [])), 2)

wb.save(sys.argv[2]); print("saved", sys.argv[2], "| 警告", len(warn), "件")
