# CLAUDE.md — mlb-pitch-forecast

Working rules for Claude Code (cloud or local). This file is the source of truth for this project; the owner's local notes are not visible to cloud sessions.

## Session protocol (cloud)
This project is worked on in Claude Code cloud. The owner starts a session with just 「続き」/「つづきから」.
1. Start the session in the environment 「クラウド許可1」 (full network). Read this file first, then continue from the first unfinished item in **Next tasks**.
2. Before ending, record what you did and what comes next **in this file** (update "Next tasks" and add a dated line to "Progress log"). This file is the only memory that survives between cloud sessions.
3. Cloud can push only its session branch: open a PR to `main` and merge it yourself (own repo). Report the merged commit. Use a **merge commit (not squash)** if the PR contains a frozen pre-registration commit.
4. **A merge to `main` redeploys the live API** (Vercel is connected to this repo; see "API"). If the PR touches `serve/`, check the live API after the merge, or say it is unverified.
5. Cloud has no `gh` CLI: use the GitHub MCP tools. `workflow_dispatch` returns **403** from cloud, so cloud cannot start `dev` / `freeze` / `test` / `build-model` by hand. Anything that must run on GitHub Actions has to be triggered by a push or PR merge (no such trigger exists yet).
6. Write replies to the owner in Japanese (です/ます). Do not claim anything you did not run in this session. Say where every number was measured (cloud / GitHub Actions run id / Raspberry Pi). The numbers recorded up to 2026-11-01 come from GitHub Actions runs and the owner's Raspberry Pi.
7. The Raspberry Pi and the owner's PC are not reachable from cloud.

## Progress log
- 2026-10-31: PLAN v3; four full development runs (two unsaved because of a `bash -e` bug in the save step, grids widened twice; all in PLAN.md "Development log"). Frozen `9d2497a` (dev run 41198675420), scored 2026 once in run 41201400282: **H1 and H2 SUPPORTED** (RESULTS.md).
- 2026-10-31: serving build `build_serving.py` + `build-model.yml`; first build run 41205101259 adopted a model trained on 2026 before 2026-09-21 (hold-out log loss 1.2040 vs 1.2105 for the frozen test model). Release `model-latest` + `model-20261031`.
- 2026-11-01: API live at https://mlb-pitch-forecast.vercel.app/api/predict (README `dfe6db6`). The working copy on the owner's Raspberry Pi equals `main` (`dfe6db6`, clean) — nothing unpushed.
- 2026-11-01: this CLAUDE.md written for cloud.
- 2026-11-01 (cloud): reachability measured (section below): live API GET/POST 200 from cloud, Release asset `meta.json` 200, Kaggle REST via `www.kaggle.com` 200, `kaggle` CLI fails.
- 2026-11-06 (owner's PC session): lightgbm 4.5.0 → 4.6.0 and pyarrow 18.1.0 → 23.0.1 for two high Dependabot alerts (PLAN.md Development log has the checks). Serving builds from now on train with 4.6.0; the frozen test stays on 4.5.0 at its commit.
- 2026-11-23 (cloud): added "Evaluation practice (評価の作法, 2026-11 addition)" from Anthropic "Building strong safety evaluations" (owner: 「今後の評価の糧にしたい」); no other section changed. Same addition in mlb-win-probability, npb-foreign-statcast, baseball-bayes, npb-prediction, mlb-data-pipeline, jev-baseball.
- 2026-12-03 (cloud, owner: 「各レポジトリ、非エンジニアでも分かるように…」): README got a plain-Japanese 「ひと目でわかる」 section (the question, the 2026 result as in RESULTS.md, the API link) with `docs/images/results_logloss.png` (parsed from the RESULTS.md table by `docs/make_readme_figs.py`) and `docs/images/example_prediction.png` (same script: GET the live API's example request, POST it back, plot the nine probabilities; request + answer saved in `docs/images/example_prediction.json`, fetched 2026-12-03 from cloud: CH 0.377 / FF 0.369, model "2026 before 2026-09-21"), plus a Mermaid flow. README's `FREEZE.md` → `FREEZE.json` (Next task 1, first half). Nothing under `serve/`, `src/` or `.github/` changed.
- 2026-12-26 (cloud, owner: 「引き続き」): Next tasks 1 and 2 done. Comment in `build-model.yml` corrected (idle November to February). `tests/test_api.py` + `tests.yml` (PRs and pushes) call the API function over HTTP on `model-latest`. Writing it found two faults in the live API: `Infinity` in a whole-number field crashed the function (500), and impossible situations (3 or more outs, inning / pitch_number / tto below 1) got a prediction. Both now answer 400; valid requests and the features are untouched (the old code fails 6 of the 26 tests).
- 2027-01-01 (cloud, owner: 「バグ出し」): about 350 broken requests to the API function: no crash, but `1.7` and `true` were cut to 1 without a word, and earlier pitches with −1 or 3 strikes got a prediction. Both answer 400 now (`2.0` and `"2"` still pass); features, model and valid requests unchanged. 7 of the new test cases fail on the old code.
- 2027-01-02 (cloud, owner: 「githubリードミー更新あれば」): README says what the API refuses since 2027-01-01.

## Cloud reachability (measured 2026-11-01, cloud session)
| Check | Result | Proof |
|---|---|---|
| `curl --max-time 60 https://mlb-pitch-forecast.vercel.app/api/predict` | 200, 2.6 s, 1,268 B | `data_through` "2026-09-27", `model` "2026 before 2026-09-21", `serve_season` 2027 |
| `curl -X POST -H 'Content-Type: application/json' --data @<its example_request>` same URL | 200, 0.42 s, 292 B | 9 probabilities (FF 0.369, CH 0.377, SL 0.145, …), sum 1.000000 |
| `curl -L https://github.com/yasumorishima/mlb-pitch-forecast/releases/download/model-latest/meta.json` | 200, 0.32 s, 2,550 B (1 redirect) | `serve_season` 2027, `data_through` 2026-09-27 |
| `curl --max-time 60 "https://www.kaggle.com/api/v1/datasets/list?user=yasunorim"` (no key handled; the environment's network secret is attached by the proxy) | 200, 0.28 s | JSON list of 11 datasets, incl. `yasunorim/mlb-statcast-bat-tracking-2024-2025` |
| `pip install kaggle` (2.2.5, kagglesdk 0.1.38) → `kaggle datasets list --user yasunorim` | **fails** | "Authentication required to call the Kaggle API." (no `~/.kaggle`, no `KAGGLE_*` variable in the session) |
| Same with a dummy `KAGGLE_API_TOKEN` (not a real key) | **fails**, same message | CLI 2.x first checks the token by sending it in the request *body* to `api.kaggle.com` (`introspect_token`), so the proxy's header injection cannot help; its endpoint is fixed by `KAGGLE_API_ENVIRONMENT` (prod = `api.kaggle.com`), no way to point it at `www.kaggle.com` |

## What this is
Before a pitch is thrown, how well can the next pitch type (9 classes) be predicted, and does a model beat a scout's usage tables (F2 = pitcher × batter side × count; F3 = pitcher × count × previous pitch)? Pre-registered in `PLAN.md`, tested once on the 2026 season: M 1.2309 vs F3 1.2942 / F2 1.2955 nats per pitch (712,672 pitches, 832 pitchers), both hypotheses SUPPORTED; accuracy 46%. Then served as a free JSON API with daily in-season retraining. See `README.md` and `RESULTS.md`.

Layout: `src/pfc.py` (features, floors, gates), `src/dev.py` (development run), `src/freeze.py`, `src/test.py` (the one 2026 scoring), `src/build_serving.py` (serving artifacts + gates), `src/fetch_savant.py` (Savant day-by-day fetch), `serve/api/` (Vercel function, numpy only). Results JSON live on the **`results` branch** (`results/dev_*.json`, `results/test_*.json`).

## Non-negotiable discipline
1. **The 2026 test is done and is never re-run or re-scored.** `test.yml` refuses if a `results/test_*` file exists; do not work around it. No new 2026 scoring of any kind is presented as a test.
2. **Never edit frozen records:** `FREEZE.json`, the pre-registered sections of `PLAN.md` (only append to "Development log"), the verdict numbers in `RESULTS.md`, and anything on the `results` branch. The md5s of the three season files are in `FREEZE.json`.
3. **The served model must stay the tested one.** `build_serving.py` reads the frozen floors, parameters and rounds from `FREEZE.json` and imports `src/pfc.py` / `src/dev.py`. Changing features or settings there changes what the API serves — that needs a new pre-registration (in a new file) before any run, not an edit.
4. Gates are never loosened to pass (the build's parity gate, booster gate and publish gate; PLAN.md "Gates"). A failed gate is reported as it is.
5. Report nulls as facts. Code that produces a result gets an independent review before it runs; verify review claims against the code before accepting them.

## Evaluation practice (評価の作法, 2026-11 addition)
Lessons taken from Anthropic, "Building strong safety evaluations" (2026-11-13), kept only where they change what the next evaluation here does; rules above that already cover a point are not repeated.
- **Report every slice, changed or not** (any new pre-registration): count group, pitcher hand × batter side, pitcher volume band, pitch class — next to the headline log loss, including slices where the model did not beat F2 / F3. If more than one slice is read as a decision, declare the correction (e.g. Holm).
- **Keep the paired design:** compare arms on the same pitches with the interval on per-pitcher differences (as the 2026 test and the publish gate do), never two separate log losses.
- **Write the construct before data** and keep a do-nothing arm (league usage, F2 / F3) in every new test; check that it cannot score well on a new metric before adopting the metric.
- **Configuration:** a number carries data window, code commit, LightGBM / pyarrow versions and run id; numbers that differ in more than one of these (e.g. the frozen test on LightGBM 4.5.0 vs serving builds on 4.6.0) are not compared as a test.
- **A surprising number is a harness suspect first** (Savant label revisions, parity gates): re-check before any reading.

## Next tasks (in order)
None open. Nothing else is scheduled for this repo in the off-season. Do not start new modelling without a new pre-registration agreed with the owner.

## How it runs
### Pre-registration pipeline (finished)
`dev.yml` (2024 + 2025 only; `--quick` = first 40 days, code check, no numbers) → `freeze.yml` (writes `FREEZE.json` from a saved dev result, checks the dev run's md5s) → `test.yml` (scores 2026 once; refuses if code/settings/md5s differ from the freeze or a test result exists). All `workflow_dispatch` with a required `memo`; secrets `KAGGLE_USERNAME` / `KAGGLE_KEY`.

### Daily rebuild (`build-model.yml`)
- Schedule `23 11 * * *` UTC; a guard makes scheduled runs do nothing in November–February. From October the served season is next year (`serve_season = year + 1`).
- Data: Kaggle `statcast_2024/2025/2026.parquet`; seasons from 2027 on are fetched from Baseball Savant day by day (`fetch_savant.py`, re-fetching the last 3 days) and cached as Release `data-<year>`.
- Candidate = frozen settings trained on the latest season minus its last 7 days. **Publish gate:** it replaces the served model only if the 95% upper bound (bootstrap over pitchers) of candidate − served log loss on those 7 days is ≤ 0. Parity gates (compact evaluator = LightGBM; features rebuilt from a request = training features) must pass or nothing is uploaded. Per-player state is rebuilt every run.
- Uploads `model.json.gz`, `state.json.gz`, then `meta.json` (carries both sha256) to Release `model-latest`; an adopted model is also kept as Release `model-YYYYMMDD`.
- Live state now: `model-latest` = model trained on 2026 before 2026-09-21, data through 2026-09-27, serve season 2027. The early-season path ("season too young": state refreshed, model kept) and the Savant fetch for a season ≥ 2027 have not yet run on a live schedule.
- The repo will get no pushes over the off-season; GitHub disables scheduled workflows after 60 days without a push. The owner's account runs a weekly keep-alive (in another repo) that re-enables them — if `build-model` shows as disabled, report it rather than adding a dummy commit.

### API (Vercel)
- https://mlb-pitch-forecast.vercel.app/api/predict — `GET` = model info + example; `POST` = one pitch (fields in README) → nine probabilities. Vercel Hobby (non-commercial), Root Directory `serve`, preset Other, deploys automatically on every push to `main`. Model updates come from the Release, so they need no deploy; the function re-reads the assets after 6 h (`CACHE_SECONDS`), checks their sha256 against `meta.json`, and keeps the last good copy if a reload fails. `ARTIFACT_BASE` overrides the asset URL.
- Creating the Vercel project required the owner's 2-step verification; cloud cannot open the Vercel dashboard. Deploys need nothing from cloud beyond the merge.
- From cloud: `curl -s https://mlb-pitch-forecast.vercel.app/api/predict` — cloud **can** reach `*.vercel.app` (measured 2026-11-01: GET and POST both 200, see "Cloud reachability"), so after a merge that touches `serve/`, check the live API from cloud this way. Local check instead: `pip install numpy==2.1.3`, then in `serve/api` run `python -c "import predict, json; print(predict.predict(predict.EXAMPLE))"` (downloads the three assets from `github.com`; not yet run in cloud).

## Data access
- Kaggle `yasunorim/mlb-statcast-bat-tracking-2024-2025` (`statcast_2024/2025/2026.parquet`, 115 columns; the pipeline reads a whitelist `pfc.COLS`). The cloud environment 「クラウド許可1」 has a network secret for `www.kaggle.com` (authenticated `GET https://www.kaggle.com/api/v1/...` works); the `kaggle` CLI (2.2.5) does **not** work in cloud (measured 2026-11-01: "Authentication required"; it validates a token against `api.kaggle.com` itself) — use `curl https://www.kaggle.com/api/v1/...` in cloud. Full-data `dev.py` / `build_serving.py` runs are for GitHub Actions (secrets `KAGGLE_USERNAME` / `KAGGLE_KEY`); do not paste or create keys.
- Baseball Savant (`baseballsavant.mlb.com`, keyless) for seasons after 2026, via `fetch_savant.py`. Savant revises a few pitch-type labels after the fact (52 of 26,303 in the last week of 2026); the fetch check tolerates up to 1% of such revisions only.
- Release assets (`model-latest`, `model-YYYYMMDD`, later `data-<year>`) are public: `github.com/yasumorishima/mlb-pitch-forecast/releases/download/<tag>/<file>`.
- Do not commit data files (`data/`, `out/` are git-ignored).

## Credits (keep in README)
Pitch data from Baseball Savant via the Kaggle dataset above. Not affiliated with MLB.

## 一時ファイルの置き方（2026-12-20）

- 一時ファイル（確認用スクリプト・画面写真・ログ・PR の本文の下書き）はリポジトリに置かず、セッションの一時フォルダ（クラウドは scratchpad、ローカルは決めた作業用フォルダ）に置く。
- 一時フォルダの直下にはファイルを置かない。`tasks/<作業名>/` を作り、その中だけに置く。何度も使う道具は `bin/`、終わった作業は `archive/` に移す。
- 一時フォルダの `README.md` にこの決まりを書いておき、作業の前に読む。

## 確認の量とレビュー（2026-12-23）

- このリポジトリに別の決まりがあるときは、そちらを優先する。
- 変えた所のテストを 1 回、最後に全体を 1 回。通ったテストの走らせ直しや、頼まれていない新旧の速度比較はしない。再現しにくいバグ、DB の移行、本番・認証が絡む変更、研究の測定は、必要なだけ確かめる。
- レビュー（サブエージェント・ほかのセッション・CodeRabbit）の意見は、実コード・実データで確かめてから採るか決める。反対されただけで止まらない。
- 人に見せる図・ページ・動画は、作っていないサブエージェントに厳しく見てもらって直す（最大 2 回）。渡すときに、弱い所と確かめられなかった所を書く。

## 頼み方と確かめ方（2026-12-24）

- このリポジトリに別の決まりがあるときは、そちらを優先する。凍結した研究のコードや事前登録の手順は変えない。
- サブエージェントや定期実行に頼むときは、結果・範囲・根拠にするデータ・終わりの条件を書く。細かい手順は、外すと壊れるものだけ書く。
- 画面やアプリを変えたら、テストだけで済ませず、実際に動かして結果を見る。起動や確認に手間がかかるなら、動かして確かめた手順・操作の流れ・合格の条件・証拠の出し方を `.claude/skills/verify/SKILL.md` に残す（鍵や個人情報は書かない）。
- 速さや大きさを直すときは、先に数値の目標を決め、測って直すのを繰り返す。
- 判断を誤ったら、何を知っていれば正しくできたかを考え、このリポジトリの文書に足す。
