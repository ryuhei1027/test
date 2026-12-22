"""答え合わせの履歴をまとめる（2026/12/15 追加）
使い方: python review_all.py ../forecast_runs
forecast_runs/ にある YYYY-MM-DD_results2.json と YYYY-MM-DD_actual.json の組を全部読み、
週ごとと全期間の z の平均・z² の平均・区間内の割合を出す。1週（10指標）だけでは区間幅の良し悪しは判断できないので、
z² の平均は週をまたいで見る（10指標×数週で、1から大きく外れていれば区間の倍率を見直す）。
"""
import json, sys, glob, os, numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "../forecast_runs"
allz, rows = [], []
for f in sorted(glob.glob(os.path.join(d, "*_results2.json"))):
    day = os.path.basename(f)[:10]; fa = os.path.join(d, f"{day}_actual.json")
    if not os.path.exists(fa): continue
    S = json.load(open(f))["spec"]; A = json.load(open(fa))
    z = {n: float(np.log(A[n] / S[n]["point"]) / S[n]["sd"]) for n in S if n in A}
    inside = sum(abs(v) <= S[n]["q"] for n, v in z.items())
    print(f"{day}: zの平均 {np.mean(list(z.values())):+.2f}  z²の平均 {np.mean(np.square(list(z.values()))):.2f}  区間内 {inside}/{len(z)}")
    allz += [(day, n, v) for n, v in z.items()]
if allz:
    v = np.array([x[2] for x in allz])
    print(f"全期間（{len(set(x[0] for x in allz))}週・{len(v)}件）: zの平均 {v.mean():+.2f}  z²の平均 {np.mean(v ** 2):.2f}")
    for n in dict.fromkeys(x[1] for x in allz):
        vn = np.array([x[2] for x in allz if x[1] == n]); print(f"  {n:8s} {len(vn)}件  zの平均 {vn.mean():+.2f}  z²の平均 {np.mean(vn ** 2):.2f}")
else:
    print("actual.json のある週がありません")
