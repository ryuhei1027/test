# 予測モデルv2

投資意思決定特論の10指標の終値予測に使うスクリプト一式です。毎週の手順の全体は [終値予測プロンプト_v2.md](終値予測プロンプト_v2.md) にあります。過去の予測は `../forecast_runs/` に、予測対象日の日付で保存します。

## 2026/12/08 の修正

`model2.py`・`fclib.py` は zip の版から次の点を修正しています。

- 日経平均・TOPIXのARXに入れる米国変数を、東京の基準時刻（取引中は現在、閉場中は大引け）より後の変化だけにした（東京の取引時間中の先物の動きを二重に数えない）。引けた米国立会は実現した日次変化を使う。
- ^TNX・^VIX は東京時間に更新されないため、米10年国債先物（ZN=F）とS&P500先物（ES=F）の変化から推定する（`fclib.AUX` に追加）。
- 東京の閉場中は、日経平均の基準値を日足の公式終値にする。
- 全指標の結果に `base_time`（基準時刻）を記録する。

## 2026/12/22 の修正（v2.3）

- 日経平均・TOPIXの点予測を、CME日経平均先物（NIY=F）の「東京の基準時刻 → 現在」の変化率で作る（日経平均は係数1、TOPIXは日経平均に対する感応度 β を掛ける）。
- 従来のARXは、検算（`arx_point`）・シナリオ・NIY=F が取れないときの代替に使う。`config.json` に `"tokyo_model": "arx"` と書くとARXに戻る。
- NIY=F の5分足は5日分を取得する（連休明けでも前回の大引けまで遡るため）。

## 必要なもの

Python 3.10 以上と、次のパッケージ。

```
pip install numpy pandas scipy openpyxl
```

## ファイル

| ファイル | 役割 |
|---|---|
| `fclib.py` | 共通関数（Yahoo Finance からの取得、ARX、予測区間、共通ショックのシナリオ） |
| `model2.py` | 予測の実行。`data/results2.json` を出力 |
| `build_report.py` | `results2.json` と `notes.json` から提出用 Excel を作成 |
| `review.py` | 前回の予測と実際の値の答え合わせ（notes.json を渡すと提出値の誤差も出す） |
| `review_all.py` | 答え合わせの履歴（`forecast_runs/*_actual.json`）を全週まとめて集計 |
| `backtest_arx.py` | 日経・TOPIXの予測精度を、米国変数の入れ方と実行時刻ごとに比べるバックテスト |
| `backtest_cme.py` | 日経・TOPIXの点予測を、CME先物（v2.3）とARX（v2.1）で比べるバックテスト（約20秒） |
| `config_example.json` | `model2.py` の設定例 |
| `notes_example.json` | `build_report.py` に渡す根拠・イベント・出典の記入例 |
| `data/` | 取得データと結果の保存先（空のまま置いておく） |

## 使い方（このフォルダで実行）

```
python -c "from fclib import fetch_all; fetch_all()"     # データ取得 → data/yahoo.json
python model2.py config.json                              # 予測 → data/results2.json
python build_report.py notes.json 終値予測_YYYY-MM-DD.xlsx
python review.py 前回のresults2.json actual.json 答え合わせ.xlsx 前回のnotes.json
python review_all.py ../forecast_runs                     # 答え合わせの履歴
python backtest_cme.py                                    # 実行時刻ごとの精度（月1回程度）
```

- `config.json` は `config_example.json` をコピーして、予測対象日・最新のTOPIX（Webで確認）・祝日を書き換える。
- `notes.json` の `basis`（根拠）は全10指標に、ファンダメンタルの理由を1〜2文で書く。空欄や「ランダムウォーク」などの統計手法の語があると警告が出る。
- Yahoo Finance の非公式APIを使っているため、仕様変更や一時的な制限で取得に失敗することがある。
