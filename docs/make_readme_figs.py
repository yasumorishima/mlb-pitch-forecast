"""README figures (no number typed by hand).

1. docs/images/results_logloss.png  - the 2026 test table, parsed from RESULTS.md.
2. docs/images/example_prediction.png - one live prediction: GET the API's example
   request, POST it back, plot the nine probabilities. The request and the answer
   are saved next to the image (example_prediction.json).

Run from the repo root:  python docs/make_readme_figs.py
Needs network for figure 2 (the live API and statsapi.mlb.com for player names).
"""
import json
import re
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
API = "https://mlb-pitch-forecast.vercel.app/api/predict"
UA = {"User-Agent": "mlb-pitch-forecast-readme-figs", "Content-Type": "application/json"}

ARM_JA = {
    "M": "機械学習モデル（このリポジトリ）",
    "F3": "配球表：投手 × カウント × 前の球",
    "F2": "配球表：投手 × 打者の左右 × カウント",
    "F1": "その投手の球種割合だけ",
    "F0": "リーグ全体の球種割合だけ",
}
PITCH_JA = {
    "FF": "フォーシーム", "SI": "シンカー", "FC": "カッター", "SL": "スライダー", "ST": "スイーパー",
    "CU": "カーブ", "CH": "チェンジアップ", "FS": "スプリット", "OTHER": "その他",
}
MAIN, GREY, ACCENT = "#2a6fdb", "#9aa0a6", "#e8710a"


def results_table():
    text = (ROOT / "RESULTS.md").read_text()
    rows = {}
    for m in re.finditer(r"^\|\s*\**(F\d|M)\**\s[^|]*\|\s*\**([0-9.]+)\**\s*\|", text, re.M):
        rows[m.group(1)] = float(m.group(2))
    n = re.search(r"([\d,]+) scored pitches of the 2026 regular season \(([\d,]+) pitchers\)", text)
    acc = re.search(r"Accuracy ([\d.]+)%", text).group(1)
    assert set(rows) == set(ARM_JA), rows
    return rows, n.group(1), n.group(2), acc


def fig_results():
    rows, n_pitch, n_pitcher, acc = results_table()
    order = sorted(rows, key=rows.get, reverse=True)  # barh draws the first item at the bottom: best ends on top
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colors = [MAIN if k == "M" else GREY for k in order]
    ax.barh([ARM_JA[k] for k in order], [rows[k] for k in order], color=colors)
    for i, k in enumerate(order):
        ax.text(rows[k] + 0.02, i, f"{rows[k]:.4f}", va="center", fontsize=10,
                color=MAIN if k == "M" else "#444", fontweight="bold" if k == "M" else "normal")
    ax.set_xlim(0, max(rows.values()) * 1.15)
    ax.set_xlabel("予測の外れ度合い（1球あたりの対数損失・小さいほど良い）", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)
    best_table = min(rows["F2"], rows["F3"])
    fig.suptitle("次の球種の予測：モデルはスカウトの配球表より外れが小さい", fontsize=12.5, x=0.02, ha="left")
    fig.text(0.02, 0.875, f"2026年レギュラーシーズン {n_pitch} 球・{n_pitcher} 投手で一度だけ採点\n"
             f"配球表の最良 {best_table:.4f} → モデル {rows['M']:.4f}（球種を1つに絞ったときの的中率は {acc}%）",
             fontsize=9, color="#555", va="top")
    fig.text(0.02, 0.01, "出典: RESULTS.md（事前登録した検証を 2026-10-31 に一度だけ実行）", fontsize=7.5, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.85))
    fig.savefig(OUT / "results_logloss.png", dpi=150)


def http_json(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=UA, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def name(pid):
    try:
        return http_json(f"https://statsapi.mlb.com/api/v1/people/{pid}")["people"][0]["fullName"]
    except Exception:
        return f"id {pid}"


def fig_example():
    info = http_json(API)
    req = info["example_request"]
    ans = http_json(API, req)
    (OUT / "example_prediction.json").write_text(json.dumps(
        {"request": req, "response": ans, "model": info["model"], "data_through": info["data_through"]},
        ensure_ascii=False, indent=1) + "\n")
    probs = ans["probabilities"]
    assert abs(sum(probs.values()) - 1) < 1e-3, sum(probs.values())
    order = sorted(probs, key=probs.get)  # barh draws the first item at the bottom: largest ends on top
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    top = ans["most_likely"]
    ax.barh([PITCH_JA[k] for k in order], [probs[k] * 100 for k in order],
            color=[ACCENT if k == top else MAIN for k in order])
    for i, k in enumerate(order):
        ax.text(probs[k] * 100 + 0.8, i, f"{probs[k] * 100:.1f}%" if probs[k] >= 0.001 else "0.1%未満", va="center", fontsize=10)
    ax.set_xlim(0, max(probs.values()) * 100 * 1.2)
    ax.set_xlabel("次の1球がこの球種である確率（%）", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    half = "表" if req["top"] else "裏"
    runners = "".join(b for b, on in (("一", req["on_1b"]), ("二", req["on_2b"]), ("三", req["on_3b"])) if on)
    bases = f"走者{runners}塁" if runners else "走者なし"
    prev = " → ".join(PITCH_JA.get(p["type"], p["type"]) for p in req.get("game_pitches", []) if p["at_bat"] == req["at_bat"])
    fig.suptitle(f"API の予測例：いちばん可能性が高いのは {PITCH_JA[top]}（{probs[top] * 100:.0f}%）",
                 fontsize=12.5, x=0.02, ha="left")
    ax.set_title(f"投手 {name(req['pitcher'])}（{'左' if req['p_throws'] == 'L' else '右'}投）vs 打者 {name(req['batter'])}"
                 f"（{'右' if req['stand'] == 'R' else '左'}打）\n{req['inning']}回{half} {req['outs']}死{bases}・"
                 f"カウント {req['balls']}-{req['strikes']}・この打席の配球 {prev}",
                 fontsize=9, loc="left", color="#555")
    fig.text(0.02, 0.01, f"{API} の GET の例をそのまま POST した答え（モデル: {info['model']}、データ {info['data_through']} まで）",
             fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT / "example_prediction.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_results()
    fig_example()
