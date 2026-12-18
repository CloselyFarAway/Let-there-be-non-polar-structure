# Stage 1 Step 1·2·3 독립 검증 보고서 (RESEARCH_AUDIT_VERIFIED)

- 작성일: 2026-12-11
- 대상: CODEX_STAGE1_RESEARCH_HANDOFF.txt의 Phase 0–3 및 사용자 추가 요청 항목
- 근거 우선순위:
  1. 저장소 코드 (HEAD f73fcef4)
  2. 문서
  3. delta 배포·실행 기록
  4. 원본 데이터
- 이전 ChatGPT 수치는 비교 대상으로만 썼다.
- 모델 구조, loss, 학습 코드, 원본 데이터, checkpoint는 수정하지 않았다.
- 새로 만든 파일은 `audit_stage1_verified/` 폴더와 인수인계서 끝의 정정 절(9절)뿐이다.

검증 등급 표기:

| 등급 | 의미 |
|---|---|
| **VERIFIED** | 이번에 실제 명령으로 확인 |
| **LOCAL-ONLY** | PC 쪽만 확인 |
| **UNKNOWN** | 확인 불가 |
| **NOT RUN** | 이번 campaign에서 측정하지 않음 |

## 0. 요약

1. **무결성 (VERIFIED)**
   - delta에서 계산한 SHA-256과 PC 파일을 대조했다.
     - 압축 조각 16개와 전체 zip
     - 압축 해제된 결과 파일 602개
     - 코드 32개, 데이터 2개, checkpoint 81개
   - 모두 일치했다. 압축 CRC 전수 검사도 통과했다(1.3절).
2. **코드 출처 (VERIFIED)**
   - delta에서 실행된 코드는 git HEAD f73fcef4와 내용이 같다(줄바꿈만 다름).
   - tar로 배포했으므로 "서버 실행 commit"이라는 것은 없다.
3. **재계산 (VERIFIED)**
   - 99개 실행 전체, 22,078개 draw를 원본 상태·속도에서 다시 계산했다. (campaign 22,020개 + 벤치마크 58개)
   - 저장된 draw, 경로 평균, macro 값과의 최대 차이: 1.5×10⁻⁷ (float32 반올림 수준)
   - 누락, 실패, 비유한값은 0개다.
4. **이전 ChatGPT 수치 53개 항목: 전부 일치(4절)**
   - 다만 "conditional_cosine = checkpoint 기준 S_dir"처럼 해석하면 틀리다.
5. **재현성**
   - 스레드 수와 무관하게 원본 결과 파일이 바이트 단위로 동일하다.
   - A와 C의 동일 가중치 3쌍도 바이트 단위로 동일하다.
   - C의 1,200개 epoch-draw가 학습 중 체크포인트 선택 기록을 후보 단위로 재현한다(오차 ≤10⁻⁶).
6. **원인 판단 (해석, 6절)**
   - 수치 적분과 투영(projection)은 이번 데이터에서 최종 오차를 설명하지 못한다.
     - 수치 오차는 구조 오차의 중앙값 0.2%다.
     - base rollout에서 투영은 0회 작동했다.
   - 학습된 벡터장은 reference 상태 위에서 이미 목표 속도를 크게 밑돈다.
     - 이 결함은 validation에서 train보다 더 크다.
   - validation 22개 경로 중 11~13개에서 생성 결과가 "변위 0 예측"보다 나쁘다.
   - checkpoint 선택(total vs generation)이나 epoch 변화는 최종 RMSD를 거의 바꾸지 못한다.
   - 따라서 **학습된 벡터장 불일치와 일반화 한계가 주된 후보**다.
   - 다만 matched-state 실험, off-path oracle, tangent probe가 이번 campaign에 없어서 인과 판단은 미완이다.

## 1. Phase 0: 무결성

명령:
- `scripts/integrity_check.py` (결과 `INTEGRITY_REPORT.json`)
- delta 체크섬 수집 스크립트 (결과 `server_checksums/*.txt`)

### 1.1 delta와 PC 대조

| 대상 | 서버 SHA-256 파일 | 결과 |
|---|---|---|
| 분할 조각 `export/server_audit_campaign.z01~z15`, `.zip` | archive_sha256.txt | 16개 일치 |
| 전체 zip `server_audit_campaign_2026-12-11.zip` (8,103,806,455 B) | archive_sha256.txt | 일치 |
| `split/SHA256SUMS.txt` (사용자가 delta에서 만든 파일) | archive_sha256.txt | PC에 없음. 무결성과는 무관 |
| `outputs/stage1/server_audit/**` (602개) | server_audit_sha256.txt | 602개 일치. PC에만 있는 추가 파일 0개 |
| `models/`, `tests/` *.py (32개) | code_sha256.txt | 32개 일치 |
| trajectories.json, splits.json | data_sha256.txt | 2개 일치 |
| checkpoint (81개) | ckpt_sha256.txt | 81개 일치 (`generation_history_crosscheck.json`) |

### 1.2 protocol.json과 실제 해시

99개 실행의 `checkpoint_sha256`, `paths_sha256`, `split_sha256`가 모두 delta 파일과 같았다. 불일치는 0개다.

### 1.3 압축 CRC

2026-12-11 delta에서 다음을 실행했다.
- `zip -s 0`으로 분할 조각을 합침
- Python `zipfile.testzip()`으로 547개 전 항목을 압축 해제 검사

결과:
- 원본 zip과 이름·크기·CRC가 같다.
- 디스크의 544개 파일과 크기가 같다.
- CRC 오류 0개다.

참고로 이번 세션 대화 기록에 남은 결과다. 별도 로그 파일은 남기지 않았다.

### 1.4 압축 형식 경고

`zip`이 "Local Version Needed To Extract does not match CD" 경고를 냈다.
- 원인은 Python `zipfile`의 ZIP64 헤더 필드 차이다.
- 위 CRC 검사로 데이터에는 영향이 없음을 확인했다.

### 1.5 ChatGPT 쪽 크기 이상

이전 ChatGPT 환경에서 z03~z12가 500 MiB보다 작게 보였던 현상은 그쪽 업로드 상태의 문제다. 원본 조각은 모두 정확히 524,288,000 B이고 SHA-256도 서버와 일치한다.

## 2. Phase 1: 코드 출처와 실험 설계 대응

상세 내용은 `SOURCE_PROVENANCE.md`와 `metric_definitions.md`에 있다.

### 2.1 배포 경로

배포 기록:
- 2026-12-09 21:46에 `code_update.tar.gz`를 만들었다 (SHA-256 2c6580c5…).
- delta에서 압축을 풀고 `audit_flow.py` MD5 2c0dcf30…가 PC와 같음을 확인했다.
- 회귀 테스트 4개 파일, 21개 테스트가 모두 OK였다.

2026-12-11 재검증:
- delta 코드 32개를 SHA-256으로 확인했다.
- `git hash-object`로 비교한 결과 HEAD f73fcef4의 blob과 동일하다.

**한계**: job 내부에서 코드 해시를 기록하지 않았다. 그래서 "실행 시점의 코드"는 다음 두 사실로 추론한 것이다(VERIFIED 추론, 직접 기록은 아님).
- 배포 시점의 해시가 일치했다.
- 배포 이후 수정 흔적이 없다(mtime ≤ 12-09 18:04).

### 2.2 실행 목록과 실제 옵션

- `campaign_manifest.txt`는 delta 원본에서 가져왔다(SHA-256 55d34ae6…).
- 90줄의 모든 명령행 옵션이 해당 실행의 `protocol.json`과 같았다. 불일치는 0개다.

### 2.3 실험 설계와 실제 실행 대조

| arm | 원래 목적·가설 (STAGE1_FAILURE_ANALYSIS.md §5, SERVER_CAMPAIGN.md) | 독립변수 | 통제변수 | 지표 | 실제 |
|---|---|---|---|---|---|
| Step 1 | campaign 스레드 수 결정 (CPU allocation 절). 연구 질문이 아님 | 스레드 4/6/12/24 | V2-GS e65, 첫 validation 경로(H2O), K=2, Euler16, windows 4, refinement 2, ε=.05 | 실행 시간, 최대 메모리, 결과 동일성 | 4개 실행 PASS |
| Step 2 | Step 1이 약 5초로 너무 짧아서 campaign 설정으로 경로 1개 측정 | 스레드 2/4/6/12/24 | V2-GS e65, H2O, K=10, Euler64, windows 8, refinement 0, tangent 없음 | 위와 같음 | 5개 실행 PASS |
| A | 고정 checkpoint 6개의 population 진단: 속도 충실도, 후보 bias/spread, 수축, signed attribution | checkpoint (V1/V2/V3 × best_total/best_generation) | validation 22경로, K=10, seed 42, Euler64, 8 windows, cap 5, strain .30, ℓ=γ=1 | clean RMSD, 조건부 RMSD, teacher/on-policy 속도 지표, attribution, pair distance | 6개 PASS |
| C | checkpoint 진화: 학습 loss 감소가 생성 개선으로 이어지는지 | epoch 5~100 (5 간격) × V1/V2/V3 | A와 동일 | A와 동일 | 60개 PASS (A와 같은 가중치 3개 포함) |
| D | 학습 적합 vs 일반화: 같은 checkpoint를 train 59경로에서 평가 | partition (train) | A와 동일. common-support 층화 비교를 요구 | A와 동일 | 6개 PASS |
| seed43 | 독립 latent bank: 결과가 seed에 안정적인지 | sampling seed 43 (학습 seed 아님) | A와 동일. 경로 단위 paired 비교를 요구 | A와 동일 | 6개 PASS |
| E_projected | 수치 대조군: 같은 field와 같은 초기 상태에서 Euler64 vs 수렴 기준해, 같은 NFE의 solver sweep | `--numerical-refinement 2 --solver-sweep` | A와 동일 (cap 5, strain .30 유지) | numerical_rmsd, 수렴 여부, sweep RMSD | 6개 PASS |
| E_unprojected | 투영 없는 ODE의 수치 대조 | 위 옵션 + `--unprojected` (cap과 strain bound 모두 해제) | 위와 같음 | 위와 같음 | 6개 PASS |
| B | A 결과로 6~8경로 panel을 선언한 뒤 fine probe 실행 | 계획상 미실행 | | | **NOT RUN** (§2.4) |

- 판정 근거: `experiment_matrix.csv`에서 99행 모두 PASS다.
  - 옵션, 시도·생성·유한 결과 수, 결과 파일 4종, 종료 코드, SHA-256을 확인했다.
- 종료 상태: `job_exit_status.csv`에서 90개 모두 Exit 0이고 로그 마지막 줄이 "audit complete"다.
- 실패 기록: array 첫 wave의 subjob 4개(line 1/5/6/10)가 체크포인트를 잠시 찾지 못해 계산 전에 종료했다.
  - 출력 폴더를 만들지 않았으므로 같은 명령으로 재실행했다(job 1600~1603).
  - 첫 시도 stdout은 `logs/failed_first_try/`에 보존되어 있다.
  - 성공한 subjob의 PBS stdout은 delta에서 이미 정리되어 없다. 실행별 `.log`와 `.time`은 남아 있다.

### 2.4 A 결과로 B 경로를 고르는 원래 기준

STAGE1_FAILURE_ANALYSIS.md §5 B (144~171행)의 원문 요지는 다음과 같다.
- 6~8개 고유 경로를 고른다. 기존 anchor인 H2O를 포함한다.
- 포함할 범주:
  - reference 대비 endpoint 오차가 낮은/중간/높은 경로
  - 강한 수축 또는 팽창이 있는 경로
  - 다원소 예시
  - 고변형(high-strain) 예시
- 순위 정의는 fine probe 전에 고정한다. 예로 든 정의:
  - V2-GS를 anchor로 사용
  - identity 대비 endpoint 오차
  - 끝/시작 좌표 거리
  - reference strain
- 범주가 겹치면 다음 순위의 다른 경로를 쓰고, 동순위는 path-ID로 결정한다.
- 해당 regime이 없으면 보고한다.
- 실제 ID는 B 실행 전에 동결·저장한다.
- 실행 조건: Euler64, 64 windows, 고정 draw (fine probe는 첫 2개, coarse는 10개), 두 cap 정책, ε 0.025/0.05/0.1.
- 이 panel은 메커니즘 연구용이며 유병률 추정에 쓰지 않는다.

**검증 결과**: 순위 정의는 문서에 "예(e.g.)" 수준으로만 있다. 고정된 규칙과 동결된 ID 목록은 저장소와 출력 어디에도 없다(UNKNOWN). 이번 검증에서 panel을 임의로 고르지 않았다.

다만 기준 계산에 필요한 경로별 값은 `material_level_metrics.csv`에 모두 있다.
- clean_rmsd, ref_disp_rms(= identity 오차)
- pair distance 곡선 (summary.json)
- 원소 수

## 3. Phase 2·3: 재계산

### 3.1 방법 (`scripts/recompute.py`)

- 저장소의 metric 코드를 import하지 않았다.
- `trajectories.json`에서 numpy로 다음 reference 값을 독립 재구성했다.
  - 중심화된 endpoint offset
  - polar lattice
  - target log-strain (Cholesky와 eigh 사용)
- draw마다 다음을 다시 계산했다.
  - endpoint의 clean RMSD와 strain
  - 조건부 RMSD
  - path MSE (사다리꼴 적분)
  - 64개 시간점 각각의 teacher-forced joint cosine, longitudinal², transverse²
  - on-policy cosine
  - 생성 변위의 방향 cosine, 진폭비, signed projection
  - numerical RMSD
- 집계 방식은 draw → 경로 평균(유한 draw만) → macro(경로 평균의 평균)이다. audit_flow의 정의와 같다.
- 실패, 비유한값, 정의 불가 값은 개수로 따로 기록했다. 이번 데이터에서는 모두 0개였다.

### 3.2 결과 (`recompute_checks.json`, `campaign_macro_verified.csv`)

| 항목 | 최대 \|저장 − 재계산\| |
|---|---|
| clean RMSD (draw) | 1.7e-8 Å |
| clean strain (draw) | 1.5e-7 |
| conditional RMSD (draw) | 1.7e-8 |
| path MSE (draw) | 1.8e-9 |
| teacher cosine (시간점별) | 8.9e-16 |
| numerical RMSD (draw) | 2.1e-11 |
| macro 전체 키 | ≤ 1.9e-8 |

- 시도·생성·유한 결과 수는 99개 실행 모두 summary와 일치한다. draw 오류는 0개다.
- σ_min = 0이므로 conditional RMSD와 clean RMSD는 같다. 최대 차이는 2.6e-9로 확인했다.

### 3.3 학습 기록과의 독립 교차 검증 (`scripts/crosscheck_generation_history.py`)

학습 중 체크포인트 선택(`evaluate_generation`, 즉 `sample()`)과 audit(`integrate()`)는 코드 경로가 다르지만 같은 `draw_seed`와 같은 `flow_step`을 쓴다.

비교 대상:
- C 60개 실행의 각 draw
- `before audit/dmax_030_v*_gs/*_generation_history.jsonl`의 같은 epoch·경로·후보 기록

결과:

| | 최대 \|RMSD 차이\| | 최대 \|방향 cosine 차이\| | 누락 |
|---|---|---|---|
| V1 | 1.23e-7 | 3.0e-7 | 0 |
| V2 | 1.21e-7 | 9.6e-7 | 0 |
| V3 | 1.23e-7 | 2.5e-7 | 0 |

의미:
- campaign 결과가 학습 시점 평가를 재현한다.
- selected epoch 70/65/100이 `generation_selection.json`과 일치한다.

## 4. 이전 ChatGPT 수치 대조 (`derived_tables.json → previous_comparison`)

53개 항목 모두 허용오차 안에서 일치했다(표시 자릿수 기준 ±5e-7 또는 정수 일치).

| 항목 | 이전 | 재계산 |
|---|---|---|
| A v1 total e47 clean RMSD / cond. cosine | 0.262814 / 0.375389 | 0.2628140 / 0.3753889 |
| A v1 generation e70 | 0.259076 / 0.441590 | 0.2590756 / 0.4415905 |
| A v2 total e37 | 0.261068 / 0.329942 | 0.2610675 / 0.3299422 |
| A v2 generation e65 | 0.259538 / 0.329851 | 0.2595380 / 0.3298509 |
| A v3 total e22 | 0.266420 / 0.304735 | 0.2664202 / 0.3047352 |
| A v3 generation e100 | 0.260362 / 0.305868 | 0.2603618 / 0.3058685 |
| E_projected generation numerical RMSD v1/v2/v3 | 0.0002423 / 0.0004013 / 0.0005754 Å | 0.00024233 / 0.00040125 / 0.00057536 |
| D generation train clean RMSD | 0.058754 / 0.050489 / 0.046649 | 0.0587536 / 0.0504891 / 0.0466485 |
| D generation train cond. cosine | 0.681105 / 0.706233 / 0.756819 | 0.6811051 / 0.7062329 / 0.7568191 |
| C 최대 cond. cosine epoch | 100 / 90 / 30 | 100 / 90 / 30 |
| C 최소 clean RMSD epoch | 90 / 40 / 80 | 90 / 40 / 80 |
| longitudinal²/(l²+t²) (macro끼리의 비) | 97.19 / 94.89 / 92.78 % | 97.192 / 94.891 / 92.779 % |
| teacher 초기 joint projection ratio (macro_time t=0) | 0.2096 / 0.3558 / 0.4772 | 0.20958 / 0.35575 / 0.47721 |
| pair distance t0 → t=63/64 | v1 .04732→.04120, v2 .04921→.04307, v3 .06228→.04652 | .047318→.041200, .049206→.043071, .062278→.046520 |
| pair distance 증가 경로 수 | 8 / 8 / 7 (22개 중) | 8 / 8 / 7 |
| Step 1 / 2 clean RMSD | 0.437064 / 0.436491 | 0.4370640 / 0.4364911 |
| Step 1 / 2 cond. cosine | 0.072279 / 0.075070 | 0.0722790 / 0.0750698 |

해석상 정정:
- **conditional_cosine은 checkpoint 기준 S_dir가 아니다.**
  - conditional_cosine은 reference 상태에서 계산한 teacher-forced 속도 cosine의 시간 평균이다.
  - S_dir는 생성된 최종 변위의 방향 cosine이다. validation macro 값은 다음과 같다.

    | | total | generation |
    |---|---|---|
    | V1 | 0.2528 | 0.2946 |
    | V2 | 0.2708 | 0.3028 |
    | V3 | 0.2602 | 0.3264 |

  - 두 지표의 순위도 다르다. 예를 들어 V1-generation은 conditional_cosine이 0.44로 가장 높지만 S_dir는 0.29다.
- **pair distance 값의 시점.**
  - 이전 값은 t=63/64(step 63) 기준이다.
  - t=1(step 64) 기준 값은 다음과 같다. 수치는 다르지만 결론은 같다.

    | | V1 | V2 | V3 |
    |---|---|---|---|
    | step 64 | 0.04118 | 0.04316 | 0.04655 |

## 5. 요청 항목별 결과

### 5.1 Step 1·2: 스레드 벤치마크와 수치 재현성

실행 시간과 최대 메모리 (`thread_bench*/bench.tsv`):

| | 스레드 | 실행 시간 (s) | 최대 메모리 |
|---|---|---|---|
| Step 1 | 4 / 6 / 12 / 24 | 5.02 / 4.90 / 5.06 / 5.06 | 0.30~0.36 GB |
| Step 2 | 2 / 4 / 6 / 12 / 24 | 21.71 / 17.01 / **16.03** / 18.06 / 18.99 | 0.31~0.45 GB |

- 각 조건은 1회씩만 실행했다. 반복 측정이 없으므로 6과 4 스레드의 차이(1초)는 잡음과 구분되지 않는다(UNKNOWN). 24 스레드가 더 느린 경향은 두 실험에서 모두 보였다.
- campaign은 6 스레드로 실행했다.

수치 재현성:
- 서버 SHA-256 기준으로 스레드 수와 무관하게 `draws.jsonl`과 `contraction.jsonl`이 바이트 단위로 같다.
- `summary.json`의 차이는 `options.out`과 `options.threads`뿐이다.

실제 campaign 작업의 자원 사용 (`job_exit_status.csv`):

| arm | 작업당 실행 시간 (중앙값) |
|---|---|
| A, C, seed43 | 241~261 s |
| D | 853 s |
| E | 약 1,150 s |

- 최대 메모리는 E_projected에서 7.1 GB였다. 요청한 8 GB에 근접하므로, 이후 같은 설정으로 실행할 때는 메모리 요청을 늘려야 한다.

### 5.2 A, B, C, D, E의 목적, 가설, 변수, 지표

§2.3 표에 정리했다. 추가로 다음 문서 내용도 확인했다.

- **C 범위**
  - 문서 원안은 epoch 5/20/40/60/80/100에 A의 checkpoint를 더한 것이다.
  - SERVER_CAMPAIGN에서 모든 5 epoch snapshot으로 확장했다.
- **D 비교 방법**
  - 문서는 "common-support 층화 비교 없이 raw train-val gap을 일반화 추정으로 쓰지 말 것"을 요구한다.
  - 이번 검증에서는 그 요구에 따라 비교했다(§6.4).
- **E 범위**
  - 문서 원안은 B panel을 먼저 하고 근거가 있을 때 전체로 확장하는 것이다.
  - SERVER_CAMPAIGN에서 22경로 전체를 대상으로 coarse population 대조를 먼저 하도록 바꿨다.
  - 문서가 요구한 다음 항목은 이번에 실행되지 않았다(NOT RUN).
    - matched-state 실험
    - ε 스케일 비교
    - terminal bin 분석
    - 독립 개입 실험

### 5.3 A와 C의 같은 checkpoint 반복 결과 (VERIFIED)

대상: A_v1_generation과 C_v1_e0070, A_v2_generation과 C_v2_e0065, A_v3_generation과 C_v3_e0100.

결과:
- `draws.jsonl`과 `contraction.jsonl`의 서버 SHA-256이 동일하다.
- `summary.json`은 JSON 비교로 다음 4개 필드만 다르다. 계산값은 모두 같다.
  - `protocol.checkpoint_selection.criterion`
  - `checkpoint_sha256`
  - `options.checkpoint`
  - `options.out`
- checkpoint 파일의 해시가 다른 이유는 저장된 `selection.criterion`이 `generation_feasible`과 `generation_snapshot`으로 다르기 때문이다(train_flow.py:292-300). 가중치, 설정, epoch는 같다(배포 전 확인).

### 5.4 E: cap 고정 상태에서 refinement, solver sweep, projection의 실제 구현

**E_projected** (cap 5, strain .30):
- 기준해: 같은 field와 같은 actual initial state에서 Heun을 128 step과 256 step으로 실행했다. 두 해법 모두 같은 투영 규칙을 적용한다.
- 수렴 판정: ‖Heun128 − Heun256‖ ≤ .001 Å이고 ≤ .001 strain이면 converged다.
- numerical_rmsd: Euler64 endpoint와 Heun256의 차이다(audit_flow.py:157-179).
- 투영이 켜져 있으므로 이는 "투영 알고리즘 차이"(`projected_algorithm = True`)이며 ODE 절단오차가 아니다.

**solver sweep** (audit_flow.py:180-198):
- NFE 8, 16, 32, 64, 128, 256 각각에서 Euler(n=NFE), Heun(n=NFE/2), RK4(n=NFE/4)를 실행했다.
- 비교 대상: clean 목표, base Euler64 endpoint, 수렴한 기준해.

**E_unprojected**:
- `caps = None`, `strain_limit = None`이다(audit_flow.py:77-78). 초기 cap도 없다.
- 즉 "cap 고정"이 아니라 투영을 끈 비교다.

결과 (`projection_comparison.json`, `draw_level_metrics.csv`):
- **수렴**
  - E 2,640개 draw 모두 converged였다.
  - Heun128과 Heun256의 최대 차이는 9.4e-6 Å, strain 7.1e-8이다.
- **기준해와 구조 오차의 비교**
  - Euler64와 기준해의 차이(numerical_rmsd)를 clean RMSD로 나눈 값: draw 중앙값 0.195%, 최대 5.8%.
  - macro numerical RMSD: 2.0e-4 ~ 5.8e-4 Å. 같은 실행의 clean RMSD는 0.26 Å다.
- **solver sweep** (V2-generation 예시)
  - 최종 clean RMSD: Euler8 0.25976, Euler64 0.25954, Heun32 0.25951, RK4-16 0.25951, RK4-64 0.25951, Euler256 0.25952 Å.
  - 기준해와의 차이: Euler8 3.2e-3, Euler64 4.0e-4, RK4-64 3.1e-7 Å.
- **투영 작동 여부**
  - A, D, E, seed43의 base rollout 8,820개 draw에서 cap 작동, strain 작동, 초기 cap 작동이 모두 0회였다.
  - C에서는 13,200개 중 16개 draw(V1 e75/80/90, V2 e90/100)만 cap에 걸렸다.
- **투영 유무에 따른 생성 결과 차이**
  - E_projected와 E_unprojected의 생성 endpoint 차이는 최대 1.5e-7 Å다(부동소수점 수준).
  - 투영 여부에 따라 달라진 것은 **reference restart 기반 attribution**뿐이다.

    | unpropagated relative error macro | projected | unprojected |
    |---|---|---|
    | V2-generation | 0.643 | 0.385 |

  - closure는 두 경우 모두 약 1.2e-8이다.
  - 이 차이가 생긴 이유는 reference 상태에서 다시 출발하는 suffix rollout이 cap의 영향을 받기 때문이다. 이 restart cap hit 수는 raw 기록에 없어서 직접 세지 못했다(UNKNOWN).

### 5.5 delta 배포 기록과 실행 코드 출처

§2.1과 `SOURCE_PROVENANCE.md`에 정리했다.

### 5.6 이전 ChatGPT 정량 지표의 독립 재계산

§4에 정리했다. 53개 모두 일치한다.

## 6. 관측 사실과 해석

관측 사실은 위 산출물의 수치다. 해석에는 반례 가능성과 한계를 함께 적었다.

### 6.1 수치 적분은 주된 원인이 아니다 (5-1)

- z_h(T) − z_θ(T)는 수렴 검증된 Heun256 기준으로 구조 오차의 중앙값 0.2%다.
- 해법을 바꾸거나 NFE를 늘려도 clean RMSD는 거의 변하지 않는다. 변화량은 ≤3e-4 Å이고, 비교 대상인 clean RMSD는 0.26 Å다.
- 그러므로 Stage 1의 endpoint 오차는 거의 전부 z_θ(T) − r(T), 즉 **고정된 학습 벡터장 자체의 해와 reference의 차이**다.
- 한계:
  - 수렴 판정은 endpoint 기준만 쓴다.
  - 같은 field만 비교했으므로 field 자체의 오류는 이 실험으로 분리되지 않는다.

### 6.2 투영은 이번 population에서 생성 결과에 관여하지 않았다

- base rollout에서 투영이 0회 작동했으므로 projected와 unprojected는 같은 궤적이다.
- 따라서 "cap이 경로를 꺾는다"는 가설은 A, D, E, seed43에서 지지되지 않는다.
- attribution 지표는 투영에 민감하므로, 그 값을 해석할 때는 cap 정책을 함께 명시해야 한다.

### 6.3 학습된 벡터장의 불일치: teacher-forced 상태에서 이미 나타난다 (5-2, 5-4)

reference 상태 위에서 평가한 teacher-forced 지표 (validation, generation checkpoint):

| | V1 | V2 | V3 |
|---|---|---|---|
| speed ratio ‖v‖/‖u‖ (time-mean) | 0.56 | 0.76 | 0.88 |
| conditional cosine | 0.44 | 0.33 | 0.31 |
| longitudinal 비중 | 97% | 95% | 93% |
| t=0 projection ratio | 0.21 | 0.36 | 0.48 |

- 즉 rollout 오차가 누적되기 전, reference 위에서도 field가 목표 속도의 방향 성분을 크게 과소 예측한다.
- 생성 결과에서도 같은 현상이 보인다.

  | 생성 결과 (generation checkpoint) | V1 | V2 | V3 |
  |---|---|---|---|
  | 진폭비 ‖p‖/‖q‖ | 0.68 | 0.82 | 0.89 |
  | signed projection p·q/‖q‖² | 0.22 | 0.30 | 0.32 |

  - 생성 변위 중 reference 방향 성분은 reference 크기의 22~32%다.
- 주의할 점:
  - longitudinal² = (a−‖u‖)²는 목표에 노이즈 항(−ξ)이 포함된 조건부 속도에 대한 값이다.
  - MSE 최적해는 조건부 기대값이다. 따라서 이 결손의 일부는 marginal field가 특정 paired reference를 재현하지 못하는 정상적인 현상일 수 있다. 이 부분은 미분리다.

### 6.4 일반화: train보다 validation에서 더 나쁘다 (D와 A의 common support)

common support는 ref_disp_rms ∈ [0.0154, 0.297] Å이다. 이 범위에 train은 59개 경로 전부, validation은 22개 중 13개가 들어간다.

| generation checkpoint | V1 | V2 | V3 |
|---|---|---|---|
| 상대 RMSD (clean / identity) train | 0.74 | 0.68 | 0.71 |
| 상대 RMSD validation | 0.90 | 0.92 | 0.89 |
| conditional cosine train | 0.68 | 0.71 | 0.76 |
| conditional cosine validation | 0.44 | 0.39 | 0.42 |
| S_dir train | 0.68 | 0.76 | 0.86 |
| S_dir validation | 0.38 | 0.40 | 0.45 |

- 같은 범위 안에서도 validation이 일관되게 나쁘다. 일반화 한계와 부합한다.
- 그러나 train에서도 상대 RMSD가 약 0.7이다. identity 대비 30%만 개선된 것이므로 **적합 자체도 불완전**하다.
- 한계:
  - 조성, 원자 수, 구조 family 층화는 하지 않았다.
  - 13개 경로라 표본이 작다.
  - 이 결과는 일반화 가설을 지지할 뿐, 원인을 증명하지는 않는다.
- V3-total은 train 상대 RMSD 1.10, 진폭비 1.45로 과대 진폭을 보인다.

### 6.5 identity 기준선 (이번 검증에서 새로 계산)

- validation 전체 22개 경로의 상대 RMSD(clean / 변위 0 예측 오차): macro 1.10~1.28, median 1.00~1.03.
- **11~13개 경로에서 생성 결과가 "아무 변위도 예측하지 않음"보다 나쁘다.**
- train(D)에서는 6~26개 경로가 그렇다. generation checkpoint에서 6~11개다.
- 경로별 값: `material_level_metrics.csv`, `derived_tables.json → identity_relative`.

### 6.6 checkpoint 선택과 epoch의 효과는 작다

- **A, validation clean RMSD**

  | | V1 | V2 | V3 |
  |---|---|---|---|
  | best_total | 0.2628 | 0.2611 | 0.2664 |
  | best_generation | 0.2591 | 0.2595 | 0.2604 |

  - generation checkpoint는 S_dir 기준으로 같은 validation에서 골랐다. 그러므로 그 개선폭은 선택 편향을 포함한다.
- **C, epoch 5~100의 clean RMSD 범위**

  | | V1 | V2 | V3 |
  |---|---|---|---|
  | 범위 (Å) | 0.2588 ~ 0.2680 | 0.2546 ~ 0.2642 | 0.2598 ~ 0.2656 |

  - epoch에 따라 거의 평탄하다.
  - V1의 conditional cosine은 0.24에서 0.47로 오르지만 최종 RMSD는 그대로다. teacher-forced 방향 개선이 endpoint 개선으로 이어지지 않는다.
- **seed43** (`derived_tables.json → seed43_vs_seed42`)
  - seed 42 대비 경로 단위 paired 평균 차이: clean RMSD |Δ| ≤ 1.0e-3 Å, conditional cosine |Δ| ≤ 3e-3, S_dir |Δ| ≤ 7e-3.
  - 모든 차이에서 경로 bootstrap 95% 구간이 0을 포함한다. 결과는 latent bank에 대해 안정적이다.

### 6.7 후보 수축과 reference 추적 실패가 공존한다

- generation checkpoint에서 후보 사이 pair distance는 평균적으로 줄어든다(예: V1 0.0473 → 0.0412).
- 그런데도 endpoint 오차는 identity 수준이다. 즉 후보들이 같은 잘못된 지점으로 모인다.
- pair distance가 커지는 경로도 7~8개 있다.
- 이것은 관측이며, 안정성이나 분기에 대한 증명은 아니다.

### 6.8 연구 질문에 대한 현재 답

현재 근거로 답할 수 있는 범위는 다음과 같다.

| 원인 후보 | 판단 |
|---|---|
| 수치 적분 | 배제에 가깝다 (6.1) |
| 투영 | 이번 population의 생성 결과와 무관하다 (6.2) |
| checkpoint 선택, epoch | 효과가 작다 (6.6) |
| 학습된 벡터장 불일치 | 가장 강한 후보다 (6.3) |
| 일반화 한계 | 함께 작용하는 것으로 보인다 (6.4) |

벡터장 불일치는 teacher-forced 상태에서 이미 나타나며, 진폭과 방향의 결손이 크다. 다만 다음 세 가지를 이번 데이터로는 분리할 수 없다.
- representation·용량·목적함수의 문제인지
- 조건부 기대값(marginal field)이라는 구조적 한계인지
- 데이터 크기·분포의 문제인지

## 7. 미검증 항목과 후속 검증 (NOT RUN / UNKNOWN)

- **tangent probe, source transport, instantaneous transport**
  - 이번 campaign 99개 실행 모두 `tangent_eps = None`, `instantaneous_transport = False`였다.
  - 5-2의 Φ(T,s)b(s) 분해, JVP, signed transport는 이번 데이터로 측정되지 않았다.
  - 이전 H2O pilot(`outputs/stage1/audit_v2gs_instantaneous*`)은 이 검증의 범위 밖이며 재검증하지 않았다.
- **matched actual initial state 비교, off-path oracle defect, 독립 개입 실험**: 구현되어 있지 않다(문서에도 명시).
- **B panel**: 고정 규칙과 ID가 없다. 실행 전에 규칙을 동결해야 한다.
- **reference restart의 cap 작동 횟수**: raw 기록에 없어서 셀 수 없다(UNKNOWN).
- **D 층화**: 조성, 원자 수, 구조 family 층화와 그룹 bootstrap을 아직 하지 않았다.
- **CFM 수식 검토 (5-3)**: 코드에서 path, 목표, loss, 가중치를 추출하는 것까지만 했다(`metric_definitions.md`). 문헌과의 대조는 하지 않았다. 문헌 파일은 확인하지 못했다.
- **결정학적 검증**: 대칭과 group–subgroup 관계는 검증 범위 밖이다.
- **`RESEARCH_AUDIT.md`와 `stage1_campaign_macro.csv`**: 이전 ChatGPT 산출물로, 이 PC에서 찾을 수 없었다. 이전 수치는 인수인계서 6절의 값으로 대조했다.

## 8. 산출물과 재현 방법

모든 명령은 저장소 루트에서 실행한다.
- Python: `D:\venvs\data` (Python 3.14, numpy)
- 입력은 읽기만 한다.

```
python audit_stage1_verified/scripts/integrity_check.py <git.exe>   # INTEGRITY_REPORT.json, server_audit_sha256_local_vs_server.json
python audit_stage1_verified/scripts/recompute.py --workers 8        # draw_level_metrics.csv, material_level_metrics.csv, campaign_macro_verified.csv, recompute_checks.json
python audit_stage1_verified/scripts/crosscheck_generation_history.py  # generation_history_crosscheck.json
python audit_stage1_verified/scripts/compare_projection.py           # projection_comparison.json
python audit_stage1_verified/scripts/derived_tables.py               # derived_tables.json
python audit_stage1_verified/scripts/experiment_matrix.py            # experiment_matrix.csv
```

- `server_checksums/`: delta에서 계산한 SHA-256 목록과 campaign 스크립트 원본 사본.
- `job_exit_status.csv`: 실행별 종료 코드, 실행 시간, 최대 메모리.
- `metric_definitions.md`, `SOURCE_PROVENANCE.md`.
- `SHA256SUMS.txt`: 이 폴더 전체 파일의 해시.
- 원본 raw 데이터(`outputs/stage1/server_audit`, 27 GB)는 이동하거나 수정하지 않았다.
- 경로나 draw를 다시 조회할 때는 `run`, `path_id`, `candidate` 열로 `draws.jsonl`을 찾으면 된다.
