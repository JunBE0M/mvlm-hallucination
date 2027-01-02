# scripts/ — 분석 스크립트와 재현 명령

결과표(`docs/results_tables.md`)의 숫자를 내는 분석 스크립트와, 그 입력(원자료)을 만든 GPU 실행 명령을 적는다.

## 0. 규칙
- 모두 **레포 루트에서** 실행한다: `.venv/bin/python scripts/<이름>.py`.
- 분석 스크립트는 `results/**/raw/`의 원자료를 읽기만 한다. 원자료와 서버 실행 로그는 고치지 않는다.
- 출력 폴더는 아래 표의 기본값이고, 환경 변수 `OUT`으로 바꾼다 (그림은 `FIG`). 예전 스크립트(`calibrate.py` 등)는 `<out_dir>` 인자를 받는다.
- 재추출 난수는 스크립트 안에서 고정했다. 같은 입력이면 같은 출력이 나온다 (4절의 검증 기록).
- 실행 당시의 원본 스크립트는 `logs/run/` 아래에 그대로 있다 (git 대상 아님). 이 폴더의 사본은 출력 경로의 기본값만 바꿨다.

## 1. 의존성
| 용도 | 필요한 것 |
|---|---|
| 분석 (CPU) | Python 3.11.2, `requirements.txt`의 numpy 2.3.0, pandas 2.3.3, scipy 1.16.2, matplotlib 3.10.6 |
| 레포 모듈 | `src.agg_analysis`, `src.dab_eval`, `src.bench_mih`, `src.bench_common`, `src.bench_vhs`, `src.data` |
| 그림 | `mih_figs.py`, `vhs_figs.py`는 macOS 글꼴 AppleGothic을 쓴다 |
| 원자료 생성 (GPU) | torch 2.14.1 (2026-12-03 서버는 `+cu132`), torchvision, transformers 5.22.2, peft 0.22.0, accelerate 1.15.0. RTX 4090 48GB (b 계열 학습 VRAM 최대 46.9GB) |
| 데이터 | COCO 2017 사진과 주석(`annotations/instances_{train,val}2017.json`), 분할 `data/splits/coco2017_seed{1,2,3}/`, `data/mih/`, `data/vhs/`, `data/live/`, `data/swap/` |

모델 snapshot (2026-12-03 서버, `logs/run/all1203/server_env.txt`)

| 모델 | Hugging Face 저장소 | snapshot |
|---|---|---|
| qwen2.5-vl-3b | Qwen/Qwen2.5-VL-3B-Instruct | 66285546d2b821cf421d4f5eb2576359d3770cd3 |
| qwen2.5-vl-7b | Qwen/Qwen2.5-VL-7B-Instruct | cc594898137f460bfe9f0759e9844b3ce807cfb5 |
| qwen3-vl-8b | Qwen/Qwen3-VL-8B-Instruct | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b |
| internvl3-8b | OpenGVLab/InternVL3-8B-hf | 259a3b64a14623c0ec91a045cb43f7c5af5fa6af |
| llava-onevision-7b | llava-hf/llava-onevision-qwen2-7b-ov-hf | 0d50680527681998e456c7b78950205bedd8a068 |

## 2. 분석 스크립트
| 스크립트 | 결과표 절 | 입력 (원자료) | 명령 | 기본 출력 |
|---|---|---|---|---|
| `teacher_check.py` | 7 | `results/coco2017_custom/raw/{m1,m2,teacher}` | `python scripts/teacher_check.py [out_csv]` | `teacher_check_val.csv` |
| `judge_controls.py` | 8 | `raw/{vanilla,b,m1}` | `python scripts/judge_controls.py <out_dir> [nb]` | `<out_dir>/{auc,diff,beta,acc}.csv` |
| `delta_gamma_beta.py` | 8 (Δ·γ·β) | `raw/{vanilla,b,m1,m2}` | `python scripts/delta_gamma_beta.py <out_dir> [tag=qwen7b] [seed=1]` | `<out_dir>/{delta,gamma,beta_wide,beta_curve}_*.csv` |
| `calibrate.py`, `calibrate_all.py` | 6, 8 (임계값) | val·test 결과 | `python scripts/calibrate.py <out_dir>` | `<out_dir>/calib_*.csv` |
| `python -m src.bench_mih report --tag qwen7b` | 11 | `results/mihbench/raw` | 왼쪽 그대로 | `results/mihbench/analysis/*_qwen7b.*` |
| `mih_extra.py` | 11-1 | `results/mihbench/raw`, COCO val 결과 | `python scripts/mih_extra.py` | `results/mihbench/analysis/extra/` |
| `mih_figs.py` | 11-1 그림 | `mih_extra.py` 출력 | `python scripts/mih_figs.py` | `docs/figs/mihbench/*.png` |
| `ext_md.py` | 14, 15 (표 조각) | `results/{vhs,live}/analysis/*.csv` | `python scripts/ext_md.py` | 표준 출력 |
| `ext_pred.py` | 14-f, 15-e (P34–P40) | `results/{vhs,live}/raw` | `python scripts/ext_pred.py` | 표준 출력 |
| `task_diff.py` | 14-g | `results/{vhs,mihbench}/raw` | `python scripts/task_diff.py` | 표준 출력 |
| `vhs_extra.py` | 14-1 (C01–C10) | `results/vhs/raw`, COCO val 결과 | `python scripts/vhs_extra.py` | `results/vhs/analysis/extra/` |
| `vhs_figs.py` | 14-1 그림 | `vhs_extra.py` 출력 | `python scripts/vhs_figs.py` | `docs/figs/vhs/*.png` |
| `vhs_oracle_prep.py` | (준비만, GPU 미실행) | `data/vhs/quant.jsonl` | `python scripts/vhs_oracle_prep.py` | `data/vhs/oracle_{orig,ours}.jsonl` |
| `cross_table2.py` | 16 | COCO·MIHBench·VHs 원자료 | `python scripts/cross_table2.py forall` / `exists` | 표준 출력 |
| `mean_check.py` | 17-1 – 17-6 (P41–P47) | `raw/{vanilla,m1,m2,b}` seed 1–3 | `python scripts/mean_check.py` | `results/coco2017_custom/analysis/mean_check/report.txt` |
| `mean_check_t7.py` | 17-7 (P48·P49) | 같음 (`mean_check.py`의 정의부를 읽음) | `python scripts/mean_check_t7.py` | 같은 폴더의 `t7.csv`, `t7_report.txt` |
| `m2mean_analysis.py` | 18 (P57–P61) | `raw/{vanilla,b,m1}` test | `python scripts/m2mean_analysis.py` | `results/coco2017_custom/analysis/m2mean_repro/` |
| `attention_analysis.py` | 19 (P62–P67) | `results/attn/raw` | `python scripts/attention_analysis.py` | `results/attn/analysis/` |
| `make_swap.py` | 20 (자극 생성) | COCO 주석, 7B m1 점수 | `python scripts/make_swap.py build` / `check` | `data/swap/` |
| `swap_analysis.py` | 20 (P50–P56) | `results/swap/raw`, m1 점수 | `python scripts/swap_analysis.py` | `results/swap/analysis/` |
| `mih_bb_analysis.py` | 21 (P75–P79) | `results/mihbench/raw` | `python scripts/mih_bb_analysis.py` | `results/mihbench/analysis/backbones/` |
| `extn_analysis.py` | 22 (P68–P74) | `raw/{vanilla,b}`의 test·test_extN·test_unseen | `python scripts/extn_analysis.py` | `results/coco2017_custom/analysis/extn_repro/` |
| `rep_compare.py` | 서버 재현 확인 | 서버에서 다시 돌린 24문항 | `python scripts/rep_compare.py <rep 폴더>` | 표준 출력 |
| `make_polarity.py` | 23 (문항 생성·점검) | test 문항, COCO 주석, m1 점수 | `python scripts/make_polarity.py build --seed S` / `check --seed S` | `data/polarity/` |
| `polarity_analysis.py` | 23 (P80–P88) | `results/polarity/raw`, 기존 test 결과, m1 | `python scripts/polarity_analysis.py` | `results/polarity/analysis/` |
| `make_token_cells.py` | 24 (준비) | `configs/default.yaml`, test 문항 | `python scripts/make_token_cells.py` | `configs/tok_k*.yaml`, `data/tokctl/` |
| `token_control_analysis.py` | 24 (P89–P93·P103–P105) | `results/tokctl/raw`, 기존 test 결과, m1 | `python scripts/token_control_analysis.py` | `results/tokctl/analysis/` |
| `nonqwen_analysis.py` | 25 (P97–P100) | `raw/{vanilla,m1}`의 idefics3·gemma4 결과 | `python scripts/nonqwen_analysis.py` | `results/coco2017_custom/analysis/nonqwen/` |
| `pilot_ext.py` | 모델 점검 (서버, 단일 사진 질문) | 모델 가중치 | `python scripts/pilot_ext.py --model <모델> --out <json>` | 점검 결과 json |
| `cot_protocol_check.py` | (최종 검증, 사후) 생성 조건의 자연 완료·붙여 읽음 구분, 답 토큰, 반사실 주입, 외부 AND·OR | `results/cot/raw` | `python scripts/cot_protocol_check.py` | `results/cot/analysis/protocol_check.txt`, `protocol_*.csv` |
| `cot_prefix_check.py` | (같음) 써 넣은 글의 대화 형식·특수 토큰·답 토큰 (처리기만, 가중치 없음) | 로컬 HF 캐시의 처리기 | `python scripts/cot_prefix_check.py` | `results/cot/analysis/prefix_check.txt` |
| `margin_calibration.py` | (같음) 토큰 통제의 해상도별 요약, 바닐라의 점수·기준점 | `results/tokctl/analysis`, `raw/vanilla` | `python scripts/margin_calibration.py` | `results/coco2017_custom/analysis/margin_calibration.txt` |
| `cot_long_analysis.py` | (실험 B, 실행 전) 일반 단계별 추론 재실행의 지표와 P116–P120 판정 | `src.cot_long`의 결과, 기존 Z·바닐라·m1 | `python scripts/cot_long_analysis.py --long <csv>` | `results/cot_long/analysis/report.txt` |
| `cot_long_pick.py` | (실험 B, 실행 전) 개발 표본으로 생성 상한 고르기 (규칙은 실행 전 고정), 본 평가 비용 추정 | `src.cot_long`의 개발 표본 결과 | `python scripts/cot_long_pick.py --dev <csv> --out results/cot_long/cap.json` | `cap.json` |
| `fetch_openimages.py` | (실험 A, 승인 뒤) Open Images 사진 받기와 확인 | `data/openimages/images_all.txt` | `python scripts/fetch_openimages.py` | `openimages_v7/test/*.jpg`, `data/openimages/download_manifest.csv` |
| `openimages_analysis.py` | (실험 A, 실행 전) 지표, 기준 R1–R3, P106–P115 판정 | `results/openimages/raw` | `python scripts/openimages_analysis.py` (`--simulate <폴더>`는 로직 확인용) | `results/openimages/analysis/report.txt` |
| `make_openimages.py` | (Open Images V7 외부 재현, 실행 전) 풀·문항 생성·점검 | `data/openimages/meta/`의 주석 파일, `annotations/instances_{train,val}2017.json` | `python scripts/make_openimages.py pools`, `build`, `check` | `data/openimages/pools.json`, `oi_s{S}_{main,extreme}.jsonl`, `manifest_s{S}.json`, `images_all.txt` |
| `polarity_subset.py` | (같음) COCO 극성 2×2의 12개 클래스 재산출, 사진별 집계 비교 | `results/polarity/raw`, `raw/vanilla`, `raw/b`, `raw/m1` | `python scripts/polarity_subset.py` | `results/polarity/analysis_subset12/` |
| `cot_checks.py` | 27-1 – 27-5 (사후: 분모, 외부 집계, 반사실 주입, 줄의 위치) | `results/cot/raw`, `raw/vanilla`, `raw/m1`의 seed 1 결과 | `python scripts/cot_checks.py` | `results/cot/analysis/checks.txt`, `checks_*.csv` |
| `token_reg_check.py` | 24 끝 (사후: 회귀 신뢰구간 확인) | `results/tokctl/raw`, 표준 칸의 `raw/vanilla`·`raw/m1` | `python scripts/token_reg_check.py` | `results/tokctl/analysis/reg_check.txt`, `reg_check.csv` |
| `cot_analysis.py` | 27. 단계별 추론, P24–P28·P94–P96·P101–P102 | `results/cot/raw` (`python -m src.cot_eval`), 기존 test 결과 | `python scripts/cot_analysis.py` | `results/cot/analysis/` |
| `cot_long_text_check.py` | (실험 B, 사후) 글에 적은 반례를 결론이 무시하는 비율 (`final_verification.md` 7-4) | `results/cot_long/raw/cotlong_s1_test_Z_qwen7b.csv` (`cot_long_analysis.load`를 씀) | `python scripts/cot_long_text_check.py` | 표준 출력 (2026-12-05 출력은 `results/cot_long/analysis/text_check.txt`) |
| `gamma_fit_check.py` | (사후, 기준은 계산 전 고정) γ 적합도·통계 안정성 F1–F9, 예측구간 F3b, 대안 함수(멱함수·지수함수·GAVR 누출·평균 + 상수), 극성 칸별 ϱ (`gamma_fit_check.md`) | `raw/vanilla` test·test_extN (7개 모델 × seed 1–3), `raw/b` 학생, `results/polarity/raw` | `python scripts/gamma_fit_check.py` | `results/coco2017_custom/analysis/gamma_check/` |
| `d_shortcut_check.py` | (실험 D, 사후) 균일 무작위 한 장 선택 가설 시험 (`prior_work_detail.md` 4-3) | `results/evidence_cd/d_raw`, `raw/m1` seed 1 단일 사진 점수 | `python scripts/d_shortcut_check.py` | `results/evidence_cd/shortcut_check/` |
| `c_dependence_check.py` | (실험 C, 사후) L2 매칭 재현, N별 SMD, 매칭 표본 안의 사진 재사용 (`claims_evidence_map.md` S2) | `strength_match.py`의 공변량·매칭 함수 (공동 판단 점수는 읽지 않음) | `python scripts/c_dependence_check.py` | `results/evidence_cd/c_dependence/` |
| `ext_cot_oi_vhs.py` | (2027-01-02, 실행 전) 자유 형식 CoT 3개 모델, Open Images·Visual Haystacks 학생 2개 모델의 분석과 P269–P282 판정. `gate`는 7B의 기존 값 재현 관문 (`ext_cot_oi_vhs.md`, 결과표 48절) | `results/cot_long/raw`, `results/openimages/raw`, `results/vhs/raw`, `raw/vanilla`·`raw/m1` | `python scripts/ext_cot_oi_vhs.py {gate\|cot\|oi\|vhs}` | `results/ext0102/analysis/{cot,oi,vhs}.txt` |
| `cot_error_breakdown.py` | (사후) 자유 형식 CoT 네 모델의 N별 거짓 Yes·거짓 No, 거짓 No의 사진 줄 "없다" 진술, 줄 판정과 단일 사진 판정의 비교, 사진별 분해 기준선의 임계값 0 오류 (`ext_cot_oi_vhs.md` 8-6절, 결과표 48-3·48-4) | `results/cot_long/raw/cotlong_s1_test_Z_*.csv`, `raw/vanilla`, `raw/m1` 분할 1 | `python scripts/cot_error_breakdown.py` | `results/ext0102/analysis/cot_errors/` |
| `agg_intercepts.py` | (사후) 집계 규칙 회귀의 절편 α (분할 × N, 평균·min 집계, N별 기울기와 공통 기울기)와 직접 답의 임계값 0 거짓 Yes·거짓 No, 7개 모델 × N (`agg_robustness.md` 10절, 결과표 49절) | `raw/m1`, `raw/vanilla` 분할 3개 test | `python scripts/agg_intercepts.py` | `results/coco2017_custom/analysis/agg_robustness/intercept_*` |
| `mih_k_check.py` | (사후) MIHBench Existence의 반례 수 k별 Yes 비율·평균 점수 (`prior_work_detail.md` 3-3) | `data/mih/existence.jsonl`, `results/mihbench/raw/mih_e1_*.csv` | `python scripts/mih_k_check.py` | `results/mihbench/analysis/k_check/` |

- 23–27절의 스크립트는 2026-12-04 세션의 것이다. 실행 전에 모의 결과로 판정 로직을 확인했고, 실행 기록은 `python -m src.run_manifest`가 `results/session1204/run.json`으로 남겼다 (`docs/next_gpu_session.md` 9절). `cot_analysis.py`는 결과를 본 뒤 재추출 계산만 배열 방식으로 고쳤다 (통계의 정의는 같음).
- `attention_analysis.py`, `swap_analysis.py`, `mean_check.py`는 출력 폴더에 `res.pkl`(중간 계산 저장)도 쓴다. 다시 만들 수 있는 파일이다.
- `cross_table2.py forall`은 `results/mihbench/raw`에 있는 모든 학생을 읽는다. 2026-12-04부터 seed 2·3 학생 4줄이 더 나온다 (기존 줄의 숫자는 그대로).
- 결과표 2–5절(바닐라, 방법 비교, 격리·집계 분해, 강건성)의 집계는 `python -m src.dab_eval` (출력 기본값 `results/coco2017_custom/analysis/`의 `auc.csv`, `diff.csv`, `beta.csv`, `dab_alpha.csv`, `summary.txt`)과 `src.agg_analysis`에 있다.

## 3. 원자료를 만든 GPU 실행 명령
서버에서는 레포를 `/workspace/mvlm-hallucination`에 두고 `bash logs/queue_gen.sh <model> <tag> <단계…>`로 돌렸다. 단계의 정의는 `logs/queue_gen.sh`에 있다. 실행마다 걸린 시간과 VRAM은 `results/*/compute/runs*.csv`에 남는다.

| 결과표 절 | 명령 |
|---|---|
| 2–3 바닐라·DAB·m1·m2 | `bash logs/queue_gen.sh <model> <tag> coco_e1 coco_m1 coco_m2 coco_dabtune coco_dab` (`DSEEDS`, `SPLITS`로 seed와 세트 지정) |
| 7 선생님 점수 | `… coco_teacher` |
| 8 학생 8종 (7B seed 1) | 학습 `… coco_train_both`, `coco_ctrl_<m2mean\|m1min\|m1mean\|gt>`, `coco_train_ce`, `coco_single_<cnt\|exp>` (M1 목표와 단일 SFT는 먼저 `SPLITS=train … coco_m1`). 평가 `SPLITS='val test test_extN test_unseen' … coco_eval_<both\|both_m2mean\|both_m1min\|both_m1mean\|both_gt\|ce\|single_cnt\|single_exp>`, 단일 사진 판독 `coco_m1s_single_<cnt\|exp>` |
| 11 MIHBench (7B seed 1) | `… mih_e1 mih_m1 mih_m2 mih_dab mih_eval_<이름>` |
| 14 VHs, 15 LIVE | `… vhs_e1 vhs_m1 vhs_dab vhs_eval_<이름>`, `… live_e1 live_m1 live_dab live_eval_<이름>` |
| 18 M2-Mean 학생 8개 | `DSEEDS='<S…>' bash logs/queue_gen.sh <model> <tag> coco_ctrl_m2mean` 다음 `DSEEDS='<S…>' SPLITS='val test' … coco_eval_both_m2mean` (7B seed 2·3, 3B·InternVL3 seed 1·2·3) |
| 19 attention | 모델마다 아래 세 줄 (`TQ=data/splits/coco2017_seed1/test.jsonl`) |
| 20 교체 실험 | `python scripts/make_swap.py build && python scripts/make_swap.py check` 다음 아래 한 줄을 모델·학생마다 |
| 21 MIHBench 3 × 3 | `… mih_e1`, `DSEEDS='1 2 3' … mih_eval_both`, `DSEEDS='1 2 3' … mih_eval_both_m2mean`, `… mih_m1` (3B, InternVL3. 7B는 seed 2·3의 두 평가만) |
| 22 큰 N·처음 보는 클래스 3 × 3 | `DSEEDS=<S> SPLITS='test_extN test_unseen' bash logs/queue_gen.sh <model> <tag> coco_e1 coco_eval_both coco_eval_both_m2mean` |

```bash
# 19절: attention 측정과 개입 (모델 $M, 태그 $T = qwen7b | qwen3b | internvl8b)
A="env COMPUTE_LOG=results/attn/compute/runs.csv python -m src.track"
$A src.attn_probe --model $M --questions $TQ --qtypes forall_yes forall_no --out results/attn/raw/attn_s1_test_$T.csv
$A src.intervene --model $M --questions $TQ --qtypes forall_no  --conditions none:1 absent:0 absent:2 absent:3 absent:4 --out_dir results/attn/raw/interv_no_s1_$T
$A src.intervene --model $M --questions $TQ --qtypes forall_yes --conditions none:1 present:2 present:3 present:4 --out_dir results/attn/raw/interv_yes_s1_$T

# 20절: 교체 실험 (바닐라 4개 모델, 7B 학생은 --adapter ckpt/coco2017_s1_B_qwen7b_<both|both_m1min|both_m1mean>/epoch1)
env COMPUTE_LOG=results/swap/compute/runs.csv python -m src.track src.run_eval --questions data/swap/swap_s1.jsonl \
    --model $M [--adapter <체크포인트>] --out results/swap/raw/swap_s1_<e1_$T | B_qwen7b_$L>.csv
```

- 2026-12-03 서버 묶음의 실제 실행 스크립트와 로그: `logs/run/all1203/{all_prep,all_check,all_run,mih_run}.sh`, `logs/run/extn1203/extn_run.sh`, `logs/run/all1203/server_logs/`, `logs/run/extn1203/extn_gpu*.log` (git 대상 아님).
- 서버 환경 전체(`pip freeze`)는 `logs/run/all1203/server_env.txt`.

## 4. 검증 기록 (2026-12-04, CPU)
이 폴더로 옮긴 스크립트를 레포 루트에서 다시 돌려, 실행 당시 저장한 출력과 비교했다.

| 스크립트 | 비교 대상 (실행 당시 출력) | 결과 |
|---|---|---|
| `mean_check.py` | `logs/run/mean_check/report.txt` | 같음 |
| `mean_check_t7.py` | `logs/run/mean_check/{t7_report.txt,t7.csv}` | 같음 |
| `m2mean_analysis.py` | `logs/run/all1203/out/{m2mean_report.txt,m2mean_cells.csv}` | 같음 |
| `attention_analysis.py` | `logs/run/all1203/out/attention_report.txt` | 같음 |
| `swap_analysis.py` | `logs/run/all1203/out/swap_report.txt` | 같음 |
| `mih_bb_analysis.py` | `logs/run/all1203/out/mih_bb_report.txt` | 같음 |
| `extn_analysis.py` | `logs/run/extn1203/extn_out/{report.txt,cells.csv}` | 같음 |
| `cross_table2.py exists` | `logs/run/ext_extra/ct_exists.txt` | 같음 |
| `cross_table2.py forall` | `logs/run/ext_extra/ct_forall.txt` | 기존 21줄 같음. seed 2·3 학생 4줄이 새로 나옴 |
| `task_diff.py`, `ext_pred.py` | `logs/run/ext_extra/{task_diff,ext_pred}.txt` | 같음 |
| `vhs_extra.py` | `logs/run/ext_extra/vhs_extra/` | `report.txt`와 요약 CSV 7개 같음. 문항별 점수·임계값 CSV 3개는 부동소수 끝자리(1e-15)만 다름 |
| `vhs_figs.py`, `mih_figs.py` | `docs/figs/{vhs,mihbench}/*.png` | 그림 7개 모두 바이트 단위로 같음 |
| `mih_extra.py` | 저장된 출력 없음. `docs/results_tables.md` 11-1절 | 임계값 표 15줄, 반례 재현율과 CI, 짝지은 차이 행렬을 대조해 같음 |

- `mih_extra.py`와 `mih_figs.py`는 원본 파일이 임시 폴더와 함께 지워져서, 2026-12-04에 작업 기록(작성 1회와 수정 이력)을 순서대로 다시 적용해 복원했다. 복원본은 `logs/run/mih_s1/recovered_1204/`에도 있다.
- 비교할 저장 출력이 없어 실행만 확인한 것: `ext_md.py` (종료 코드 0).
- 이번에 다시 돌리지 않은 것: `teacher_check.py`, `judge_controls.py`, `delta_gamma_beta.py`, `calibrate*.py`, `make_swap.py`, `vhs_oracle_prep.py`, `rep_compare.py`.

### 4-1. 2026-12-05 추가 스크립트의 검증 (CPU)
| 스크립트 | 비교 대상 | 결과 |
|---|---|---|
| `gamma_fit_check.py` | 임시 폴더에서 처음 돌린 출력 (1–3절)과 별도 계산(4절의 곡률 CI·seed 이질성) | 숫자 모두 같음 (절 제목 줄만 다름). 5–7절은 새 계산 |
| `cot_long_text_check.py` | `docs/final_verification.md` 7-4절 | 같음 (N=8에서 37/95 = 38.9% 등) |
| `mih_k_check.py` | 임시 폴더 계산 (`prior_work_detail.md` 3-3절 표) | 같음 |
| `c_dependence_check.py` | `docs/evidence_cd.md` 2절의 L2 매칭 쌍 수 | 5개 모델 모두 같음 |
| `d_shortcut_check.py` | 실험 D 출력의 k별 Yes 비율 (`results/evidence_cd/d_main/report.txt`) | 관측 Yes 비율 같음 |
| `ext_cot_oi_vhs.py` (`gate`) | 결과표 29·29-1·28·14절의 7B 값 | 모두 같음 |
| `cot_error_breakdown.py` | 임시 폴더에서 처음 돌린 출력, 결과표 29절의 7B 값 | 같음 |
| `agg_intercepts.py` | 결과표 35절 (2)의 표본 안 R², `followup_beta.csv`의 β_N | 같음 |
- 모두 원자료를 읽기만 하고 GPU를 쓰지 않는다. 새 출력은 위 표의 새 폴더에만 쓴다.
