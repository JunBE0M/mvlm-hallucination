# MIHBench Existence로 기존 7B 가중치 평가하기

- 상태: **실행 완료 (2026-12-01 22:08 한국시간), 결과와 예측 판정은 6-2절.** 부분집합과 평가 규칙은 21:02에 고정했다. 서버는 22:09에 삭제.
- 범위 (2026-12-01 사용자 결정): **Existence만, Qwen2.5-VL-7B, 데이터 seed 1의 기존 가중치.** 추가 학습, Count·Identity, 다른 모델·seed는 보류.
- 이전 계획: `docs/vanilla_baseline.md` (2026-11-28, 바닐라만, 코드는 작성되지 않았음).
- 코드: `src/bench_mih.py`(변환·점검·집계), `tests/test_bench_mih.py`(8개), `logs/queue_gen.sh`의 `mih_*` 단계, `logs/fetch_mih.sh`. CPU 테스트 127 passed. **아직 커밋하지 않았다.**

## 0. 왜 공식 라벨 정확도만 보면 안 되는가
1. random·popular의 정답 No 문항은 86–88%가 "세 장 모두 객체 없음"이다. 반례 한 장의 희석과 관계가 없다. 반례 한 장인 정답 No는 adversarial에 몰려 있다 (265 / 400).
2. 정답 Yes 문항의 약 40%는 COCO 2017 주석상 객체 없는 사진이 한 장 이상 들어 있다. 직접 본 사진 하나(random 1번 zebra 문항의 사진 127182, 주방)는 MIHBench 라벨이 틀렸다. 이런 문항에서는 반례를 잡는 방법이 오답으로 채점된다.
3. 그래서 세 부분집합으로 보고한다. 주 결과는 single_cx다.

## 1. 문항과 부분집합 (확정, `data/mih/manifest.json`)
- 원본: github.com/pgtrece/DAB 커밋 e834d469 의 `Questions/Existence/` 3개 파일 (로컬 `bench/mihbench/DAB`, 2026-12-01에 내려받은 최신 파일과 sha256 일치).
- 변환: 질문 원문 + " Please answer with Yes or No.", 사진은 같은 id의 COCO 2017 파일, 사진별 객체 유무는 COCO 2017 주석. 문항 파일 sha256 `0c5ba247…`.

| 부분집합 | 규칙 | 문항 (Yes / No) | 클래스 | 클래스 묶음: 학습 20 / 처음 보는 5 / 그 밖 |
|---|---|---|---|---|
| official | 공식 라벨 그대로 (같은 문항도 그대로) | 2,400 (1,200 / 1,200) | 68 | 590 / 180 / 1,630 |
| label_consistent | 공식 라벨 = COCO 주석, 문장 오류 제외, 같은 문항은 처음 하나만 (random → popular → adversarial) | 1,766 (641 / 1,125) | 65 | 439 / 132 / 1,195 |
| **single_cx** | adversarial, 공식 라벨 = COCO 주석, 문장 오류 제외, No는 정확히 한 장 없음, Yes는 모두 있음, adversarial 안의 같은 문항은 처음 하나만 | **465 (230 / 235)** | 62 | 118 / 39 / 308 |

- 원본의 정답 No에서 COCO상 객체 없는 사진 수 (0 / 1 / 2 / 3장): random 1 / 5 / 43 / 351, popular 2 / 3 / 50 / 345, adversarial 16 / 265 / 105 / 14.
- 문장 오류 86문항 (`Is there an elephant in the imange? in all 3 images?` 형태, elephant·umbrella·apple). 같은 문항 중복: 분할 사이 118, 분할 안 45.
- single_cx 반례 자리: 첫째 72 / 둘째 95 / 셋째 68. 가장 많은 클래스(spoon)가 3.9%다.
- label_consistent는 Yes가 36%라 정확도가 No 쪽으로 치우친 방법에 유리하다. **균형 정확도를 함께 본다.**
- COCO 주석도 틀릴 수 있다. label_consistent는 "라벨 잡음을 줄인 부분집합"으로 쓴다.

## 2. 중복 검사 (확정)
| 검사 | 결과 |
|---|---|
| MIHBench Existence 사진 (500장)과 우리 분할의 모든 사진·풀 (seed 1·2·3, 34,504장) | 0장 |
| 7B 학생이 학습에 쓴 사진 (seed 1 train) | 0장 |
| 클래스 | 겹친다 (학습 20개 클래스가 official의 25%). 누수는 아니지만 클래스 묶음별 결과를 따로 보고한다 |

## 3. 평가 규칙 (확정)
- 점수: m = logit("Yes") − logit("No"), 기존과 같은 코드. 판정 임계값 0. **외부 데이터로 학습하거나 임계값을 고르지 않는다.**
- 문항 전체(2,400)를 방법마다 한 번 돌리고, 부분집합 지표는 저장한 결과에서 계산한다.
- 지표: 정확도, 균형 정확도, 거짓 Yes(정답 No를 Yes로), 적중, Yes 비율, AUC.
- 신뢰구간: 같은 문항 재추출 2,000회(정답 Yes / No를 따로), 모든 방법에 같은 재추출. 짝지은 차이의 기준은 바닐라와 M1-Min 학생.
- 오류 분해: 바닐라 정오 × m1-min 정오 (A 둘 다 맞음, B 바닐라만 틀림, C 둘 다 틀림, D 바닐라만 맞음). B는 "사진별로 나눠 물으면 회복되는 오류"로 부른다. 공동 입력에서의 사진 간 간섭이 들어 있어 순수한 집계 오류라고 쓰지 않는다.
- 교정률: B 안에서 맞힌 비율(정답 No / Yes로도 나눔), C 안에서 맞힌 비율. 손상률: 바닐라가 맞힌 문항 가운데 틀린 비율.
- 묶음별: official은 MIHBench 분할별, label_consistent는 클래스 묶음별 (점추정).
- 실행: `python -m src.bench_mih report --tag qwen7b` → `results/mihbench/analysis/`.

## 4. 평가할 것 (7B, seed 1)
| 순서 | 방법 | 단계 | 파일 |
|---|---|---|---|
| 1 | 바닐라 | `mih_e1` | `mih_e1_qwen7b.csv` |
| 2 | m1 (사진 3,519쌍을 한 장씩). 평균·min은 같은 파일에서 | `mih_m1` | `mih_m1_{single,agg}_qwen7b.csv` |
| 3 | M1-Min 학생 | `mih_eval_both_m1min` | `mih_s1_B_qwen7b_both_m1min.csv` |
| 4 | CE SFT, GT 학생 | `mih_eval_ce`, `mih_eval_both_gt` | |
| 5 | M1-Mean, M2-Mean, M2-Min(b) 학생 | `mih_eval_both_m1mean`, `mih_eval_both_m2mean`, `mih_eval_both` | |
| 6 | 단일 SFT 2종, DAB (α = 0.1: 우리 val에서 고른 값, 0.5: 원 논문 기본값) | `mih_eval_single_exp`, `mih_eval_single_cnt`, `ALPHAS="0.1 0.5" mih_dab` | |
| 선택 | m2 (격리 판독, 평균·min) | `mih_m2` | `mih_m2_post_qwen7b.csv` |

## 5. 사전 예측 (실행 전 기록: 2026-12-01 21:02 한국시간, 사용자 확정 대기. 번호는 `cot_prompt_control.md`의 P24–P28 다음)
- **P29 (주 예측)**: single_cx에서 M1-Min 학생과 CE SFT의 ∀ AUC는 바닐라보다 높다 (짝지은 차이의 CI 하한 > 0). M2-Mean·M1-Mean 학생과 단일 SFT보다도 높다.
- **P30 (오류 분해)**: single_cx에서 7B 바닐라 오류의 절반 이상이 B(m1-min은 맞음)다.
- **P31 (교정의 선택성)**: single_cx에서 M1-Min 학생의 B 교정률은 M1-Mean 학생과 단일 SFT보다 높다 (CI 비중첩).
- **P32 (라벨 잡음)**: official의 정답 Yes 가운데 COCO와 어긋나는 문항에서 M1-Min 학생의 Yes 비율은 바닐라보다 낮다. 그래서 official 정확도의 개선 폭은 single_cx보다 작다.
- **P33 (무관한 문항)**: random·popular의 "세 장 모두 없음" No 문항에서 바닐라의 거짓 Yes는 5% 이하다.
- P33(Count 부작용, 초안)은 Count 보류로 판정하지 않는다.
- 틀렸을 때: P29가 틀리면 "교정이 외부 데이터로 옮겨 간다"고 쓰지 않는다. P30이 틀리면(바닐라 오류 대부분이 C) MIHBench의 실패는 우리 현상과 다른 종류로 보고한다.

### 결과별 다음 행동 (2026-12-01 사용자 제시)
| 결과 | 다음 행동 |
|---|---|
| m1이 바닐라보다 우수 | 외부 데이터에서도 분해형 판단의 이점 확인 |
| Min 학생이 Mean 학생보다 우수 | 집계 학습 가설의 외부 검증 |
| M1-Min이 GT와 근접 | 정답을 학습 목표로 쓰지 않는 증류의 가치 강화 |
| M1-Min이 GT보다 낮음 | 정답을 쓰지 않는 학습의 trade-off로 보고 |
| M1-Min이 바닐라보다 낮음 | 외부 일반화 실패 원인 분석, 추가 학습 확대 보류 |

## 6. 서버 실행 순서
모든 명령은 서버 레포 루트(`/workspace/mvlm-hallucination`)에서, 파이썬 환경을 켠 상태로.

**가. 준비** (2026-12-01 결정: 새 브랜치를 만들지 않고, 커밋 없이 새 파일만 rsync로 올린다)
```bash
git fetch origin && git checkout exp/coco2017-single-controls && git pull    # 8b5f95f
```
로컬에서 새·수정 파일 올리기:
```bash
rsync -avzR -e "ssh -p <포트>" src/bench_mih.py tests/test_bench_mih.py logs/queue_gen.sh logs/fetch_mih.sh data/mih/ root@<IP>:/workspace/mvlm-hallucination/
```
서버에서:
```bash
python -m pytest -m "not gpu" -q
python -m src.bench_mih check                               # OK
bash logs/fetch_mih.sh                                      # 500장, "없는 파일: 0장"
ls ckpt | grep s1_B_qwen7b                                  # 학생 8개
```
- 학생 가중치 8개(약 1.2GB)는 로컬에서 올린다: `rsync -avz -e "ssh -p <포트>" ckpt/coco2017_s1_B_qwen7b_{both,both_gt,both_m1mean,both_m1min,both_m2mean,ce,single_cnt,single_exp} root@<IP>:/workspace/mvlm-hallucination/ckpt/`
- 새 인스턴스면 먼저 `bash setup.sh`, 7B 모델 내려받기. 인증서 오류가 나면 `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` (`single_image_control.md` 12절).

**나. 10문항 확인**
```bash
CUDA_VISIBLE_DEVICES=0 python -m src.run_eval --model qwen2.5-vl-7b --questions data/mih/existence.jsonl --out /tmp/mih_smoke.csv --limit 10
```
- `top1_token`이 Yes / No인지, 사진이 3장 들어갔는지(`n_image_tokens`), 문장 오류 문항이 아닌지 본다.

**다. 본 실행 (GPU 4장 기준, GPU 한 장에 한 줄)**
```bash
Q="bash logs/queue_gen.sh qwen2.5-vl-7b qwen7b"; export DSEEDS=1
CUDA_VISIBLE_DEVICES=0 bash -c "$Q mih_e1 mih_eval_both_m1min mih_eval_single_exp mih_eval_single_cnt" > logs/run/mih_gpu0.log 2>&1
CUDA_VISIBLE_DEVICES=1 bash -c "$Q mih_m1 mih_eval_ce mih_eval_both_gt mih_eval_both" > logs/run/mih_gpu1.log 2>&1
CUDA_VISIBLE_DEVICES=2 bash -c "ALPHAS='0.1 0.5' $Q mih_eval_both_m1mean mih_eval_both_m2mean mih_dab" > logs/run/mih_gpu2.log 2>&1
CUDA_VISIBLE_DEVICES=3 bash -c "$Q mih_m2" > logs/run/mih_gpu3.log 2>&1
```
- 중요한 결과(바닐라, m1, M1-Min, CE, GT)가 먼저 나오도록 나눴다. 가장 긴 m2(약 1.5시간)는 한 장에 따로 둔다.
- 확인: `grep -h "END rc=" logs/run/mih_gpu*.log | sort | uniq -c` (전부 rc=0), 결과 파일 행 수 2,400 (`mih_m1_single`은 3,519).

**라. 받기와 분석 (로컬)**
```bash
rsync -avz -e "ssh -p <포트>" root@<IP>:/workspace/mvlm-hallucination/results/mihbench/ ./results/mihbench/
rsync -avz -e "ssh -p <포트>" root@<IP>:/workspace/mvlm-hallucination/logs/run/ ./logs/run/
python -m src.bench_mih report --tag qwen7b
```

## 6-1. 실행 기록 (2026-12-01, 서버 RTX 4090 24GB × 4, 새 인스턴스)
- 준비 21:13–21:31 (한국시간). 레포 8b5f95f(`exp/coco2017-single-controls`) + 새·수정 파일 5개와 학생 가중치 8개를 rsync로 올림. 모두 로컬과 sha256 일치.
- **환경 차이**: 이 서버의 드라이버(565.77)는 CUDA 12.7까지만 지원한다. 이미지의 torch는 `2.14.1+cu126`이다. `requirements.txt`대로 깐 torchvision 0.29.2(PyPI 빌드)가 이 torch와 맞지 않아 불러오기가 실패했고(`operator torchvision::nms does not exist`), cu126 빌드가 있는 **torchvision 0.29.1+cu126**으로 바꿨다. transformers 5.22.2, peft 0.22.0, 모델 snapshot cc594898은 이전과 같다.
- **재현 확인**: 우리 test(seed 1) 앞 24문항을 다시 돌려 기존 결과와 비교. 판정 일치 100%. 점수 차이는 바닐라 평균 0.083(최대 0.231), M1-Min 학생 평균 0.025(최대 0.055). 이전 서버의 재현 확인(소수 넷째 자리 일치)보다 크다. 원인은 torch·torchvision 빌드 차이로 본다(확인하지 않음). **MIHBench의 모든 방법은 이 환경 하나에서 돌렸으므로 방법끼리의 비교에는 영향이 없다.** 우리 COCO 결과와 MIHBench 결과의 숫자를 직접 짝지어 비교하지 않는다.
- CPU 테스트 111 passed, 16 skipped(서버에 COCO 주석 파일이 없어서). `bench_mih check` OK, 사진 500장, 10문항 확인 OK (0.26초/문항).
- 본 실행 시작 21:33. 실측 속도: 바닐라 0.18초/문항, 학생 0.22초/문항, m1 0.083초/사진, m2 0.71초/문항. 종료 예상 22:15쯤.

- 종료 22:08. 14단계 모두 rc=0. 결과 14개 + 실행 기록 1개 sha256 서버와 일치. 실제 2.15 GPU시간, VRAM 최대 18.2GB.
- 서버 로그·환경 목록(`pip freeze`)·재현 확인 파일: `logs/run/mih_s1/` (git 대상 아님).
- **인스턴스 63499754 삭제: 22:09** (서버 안의 `vastai destroy instance`, 사용자 지시). 접속 거부 확인.

## 6-2. 결과와 예측 판정 (2026-12-01 22:20 한국시간)
전체 표는 `docs/results_tables.md` 11절, 원자료는 `results/mihbench/`.

single_cx 요약 (AUC [95% CI], 정확도)
| 방법 | AUC | 바닐라 대비 | 정확도 % | 거짓 Yes % |
|---|---|---|---|---|
| 바닐라 | .824 [.788, .860] | — | 73.3 | 12.8 |
| DAB α=0.1 / 0.5 | .824 / .827 | −.000 / +.003 | 73.1 / 74.8 | 13.6 / 12.8 |
| m1-min | .987 [.980, .993] | +.163 | 88.2 | 0.4 |
| 단일 SFT (문항 수 / 노출) | .805 / .817 | −.019 / −.007 | 59.8 / 61.3 | 77.4 / 74.0 |
| M2-Mean / M1-Mean 학생 | .853 / .875 | +.029 / +.051 | 75.5 / 78.5 | 11.5 / 3.8 |
| b (M2-Min 학생) | .903 [.875, .929] | +.079 | 79.8 | 28.5 |
| CE SFT / GT 학생 | .890 / .894 | +.067 / +.070 | 73.5 / 74.0 | 48.5 / 46.4 |
| M1-Min 학생 | .917 [.891, .940] | +.093 [.061, .126] | 81.3 | 26.8 |

| 예측 | 결과 | 판정 |
|---|---|---|
| P29: single_cx에서 M1-Min 학생과 CE SFT의 AUC > 바닐라 (CI 하한 > 0), 그리고 M2-Mean·M1-Mean 학생과 단일 SFT보다 높다 | M1-Min: 바닐라 대비 +.093 [.061, .126], M2-Mean·M1-Mean·단일 SFT 대비 모두 CI가 0 밖. CE: 바닐라 대비 +.067 [.033, .102], M2-Mean·단일 SFT 대비 CI가 0 밖, **M1-Mean 대비 +.016 [−.009, +.041]** | 부분적으로 맞음 (CE와 M1-Mean 사이만 구별되지 않음) |
| P30: single_cx 바닐라 오류의 절반 이상이 B | B 81 / (B 81 + C 43) = 65% | 맞음 |
| P31: single_cx B 교정률 M1-Min > M1-Mean·단일 SFT (CI 비중첩) | M1-Min 76.5 [67.6, 85.7], M1-Mean 45.7 [35.4, 56.2], 단일 SFT 61.7 [51.9, 71.6] | 틀림 (M1-Mean과는 비중첩, 단일 SFT와 겹침) |
| P32: COCO와 어긋나는 정답 Yes에서 M1-Min의 Yes 비율 < 바닐라, official 정확도 개선 < single_cx | Yes 비율 41.7% 대 13.3%. 정확도 개선 official +.127, single_cx +.080 | 틀림 (두 부분 모두) |
| P33: random·popular "세 장 모두 없음" No에서 바닐라 거짓 Yes ≤ 5% | 0.0% (696문항) | 맞음 |

결과별 다음 행동 표(5절)에 대응하는 결과
- m1이 바닐라보다 우수: single_cx AUC .987 대 .824.
- Min 학생이 Mean 학생보다 우수: M1-Min − M1-Mean +.042 [.022, .064], b − M2-Mean +.050 [.030, .071] (single_cx AUC).
- M1-Min과 GT: single_cx에서 GT − M1-Min −.023 [−.039, −.008], CE − M1-Min −.026 [−.041, −.013]. official에서는 −.001 [−.005, +.004], −.004 [−.009, +.001].
- M1-Min이 바닐라보다 낮음: 해당 없음.

## 6-3. 추가 분석 (2026-12-01, CPU)
점수 분포, ROC, 같은 FPR에서 반례 재현율, COCO val 임계값 적용(규칙 A·B·C), 그 임계값으로 다시 잰 교정률, 방법 간 짝지은 차이. 표는 `docs/results_tables.md` 11-1절, 그림은 `docs/figs/mihbench/`, 스크립트는 `scripts/mih_extra.py`·`scripts/mih_figs.py` (2026-12-04에 작업 기록으로 복원해 정리, `scripts/README.md` 4절).

## 7. 비용 (추정, 7B 실측 기반)
| 작업 | 우리 test 실측 (1,600문항, 평균 N=5) | VRAM 최대 | MIHBench 추정 (2,400문항, N=3) |
|---|---|---|---|
| 바닐라 | 750초 | 19.1GB | 약 12분 |
| 학생 (가중치) | 620초 (큰 N 1,075초) | 20.5GB (큰 N 22.4GB) | 약 12분 × 8 |
| DAB | 1,040초 | 19.1GB | 약 20분 × 2 |
| m1 (5,551쌍) | 685초 | 17.9GB | 3,519쌍, 약 7분 |
| m2 (선택) | 5,260초 | 19.1GB | 약 1.5시간 |

- 합계: m2 없이 약 2.7 GPU시간, m2 포함 약 4.2 GPU시간.
- 학습이 없어 **24GB GPU로 충분하다** (이전의 48GB는 학습 46.9GB 때문). 디스크 60GB, 메모리 32GB 이상.
- GPU 4장: 벽시계 약 1.5시간(m2가 가장 김) + 준비 30분–1시간. 핵심 결과는 약 30분. 2장이면 2–2.5시간, 1장이면 4–4.5시간.

## 8. 보류한 것 (2026-12-01 결정)
- Count·Identity (부작용 확인), COVR (추가 외부 데이터), 3개 모델 × seed 3, 추가 학습.
- 점검 때 쓴 임시 파일: 세션 임시 폴더(scratchpad) 의 `mih_stats.py`, `mih_dl/`(질문 파일), `mih_img/`(확인한 사진).
