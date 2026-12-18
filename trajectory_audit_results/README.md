# Trajectory update 검증 결과 (commit 38fb0afa, 2026-12-11)

대상: `research/stage1-trajectory` 브랜치, commit `38fb0afaeef489ce2b4a7e2343812348873200f3`
("Audit trajectory target integrals and add opt-in stratified time sampling").

범위: 신규/기존 테스트, 200개 Smidt 경로 전체의 `trajectory_audit`, 기존 split의
distortion 구간별 구성과 평가 표본 검토. 데이터, split, checkpoint, model architecture,
loss function은 변경하지 않았다. 이 디렉터리의 결과를 만들기 위해 모델을 불러오거나
학습하지 않았다.

## 1. 실행 환경과 입력

| 항목 | 값 |
|---|---|
| 코드 | commit 38fb0afa (작업 트리에 이 디렉터리 외 변경 없음) |
| 실행 위치 | 로컬 PC (Windows 11), Python 3.14.7, torch 2.15.0+cpu, numpy 2.5.3 |
| 교차 확인 | delta 서버 (Rocky 9.5, torch 2.15.0+cpu)에서 같은 commit의 `trajectory_audit` 결과 |
| trajectories.json | sha256 `e8bb8e5d…54e1` (split provenance와 일치) |
| splits.json | sha256 `3e00ea5b…168d` |
| data/raw/manifest.json | sha256 `1eb79f4c…2e02` (split provenance와 일치) |

## 2. 실행 명령 (repository root)

```sh
python -m unittest discover -s tests -p test_trajectory_update.py -v      # logs/test_trajectory_update.txt
python -m unittest discover -s tests -p test_flow_specification.py -v     # logs/test_flow_specification.txt
python -m unittest discover -s tests -v                                   # logs/test_all.txt
python -m data_pipeline.trajectory_audit \
  --paths data/generated/stage1/smidt_full/trajectories.json \
  --split data/generated/stage1/cohorts/splits.json \
  --out trajectory_audit_results/target_consistency.json                  # logs/trajectory_audit.txt
python trajectory_audit_results/scripts/split_distortion_summary.py \
  --paths data/generated/stage1/smidt_full/trajectories.json \
  --split data/generated/stage1/cohorts/splits.json \
  --manifest data/raw/manifest.json \
  --audit trajectory_audit_results/target_consistency.json \
  --out trajectory_audit_results                                          # logs/split_distortion_summary.txt
```

## 3. 테스트

| 테스트 | 결과 |
|---|---|
| `test_trajectory_update.py` (신규) | 4 tests OK |
| `test_flow_specification.py` | 10 tests OK |
| 전체 `tests/` | 57 tests OK |

추가 확인 (이 디렉터리에 산출물 없음, 로컬 임시 폴더에서 수행):
- 기본값(`--time-sampling uniform --time-samples 1`)으로 학습한 결과가 이전 commit
  f73fcef4와 같은지 dmax_010 cohort에서 3 epoch 비교했다. `history.csv`는 바이트 단위로
  같았고 최종 가중치 차이는 0.0이었다. checkpoint provenance에만 `time_sampling`,
  `time_samples`, `evaluation_time_sampling`, `evaluation_time_samples` 4개 필드가 추가된다.
- `uniform 9`와 `stratified 9`가 dmax_010에서 1 epoch 정상 실행되는 것을 확인했다.
  학습 결과의 비교는 이 검증 범위가 아니다.

## 4. Target consistency (`target_consistency.json`)

200/200 경로가 허용치 1e-9 안에서 통과했다. 검사 항목별 최대 잔차는 다음과 같다.

| 검사 | 내부 변위 RMS (Å) | strain Frobenius |
|---|---|---|
| initial | 0 | 0 |
| terminal | 3.4e-23 | 3.3e-24 |
| derivative (구간 중점 속도 vs secant) | 2.6e-15 | 1.1e-15 |
| knot (중점 적분 누적 vs 각 knot) | 1.6e-16 | 1.4e-17 |
| integrated_endpoint | 1.6e-16 | 3.5e-18 |

- `Trajectory.at()`은 각 구간에서 offset과 strain을 선형 보간한다(`models/stage1/flow.py`).
  그래서 구간 중점 적분은 정확해야 하고, 위 잔차는 float64 반올림 수준이다.
- 이 결과는 target velocity 구현이 경로와 일치한다는 뜻이다. 학습된 vector field의
  정확도를 말하지는 않는다.
- delta에서 같은 commit으로 만든 결과와 비교했다. 통과 여부, 구간별 개수, partition은
  같다. `endpoint_dmax`/`endpoint_rms` 35개 값과 잔차 값들이 float64 1 ulp(2.2e-16)
  수준에서 다르다. CPU/BLAS 차이에 의한 반올림이며, 파일 해시가 다른 이유다.

## 5. Split 구성 (`split_distortion_summary.json`, `path_table.csv`)

### 5.1 정의
- 구간: 경로 endpoint dmax(중심화한 내부 변위, polar cell Cartesian 기준) `low < 0.1`,
  `medium 0.1–<0.3`, `high ≥ 0.3 Å` (`trajectory_audit.distortion_band`).
- polar ID: `mpid` (200개 모두 `source_polar_id`와 같음).
- composition: `canonical_formula`(원자 분율)로 정규화한 조성.
- split group: split 생성 코드(`data_pipeline/distortion_database.py::fixed_split`)와 같은
  규칙(같은 조성 또는 알려진 alias ID로 연결된 경로를 union-find로 묶음)으로 다시 만든 그룹.

### 5.2 일관성 검사 (모두 통과)
- `fixed_split`을 같은 입력과 seed 42로 다시 실행하면 `splits.json`의 train/validation/test와 정확히 같다.
- 여러 partition에 걸친 split group: 0개.
- `trajectory_audit`과 `distortion_database.metrics`가 각각 계산한 endpoint dmax의 최대 차이는 2.2e-16 Å이다.

### 5.3 구간별 개수 (경로 / 고유 polar ID / 고유 composition / split group)

| 집합 | low (<0.1) | medium (0.1–0.3) | high (≥0.3) | 전체 |
|---|---|---|---|---|
| train (156) | 15 / 15 / 15 / 15 | 44 / 40 / 35 / 35 | 97 / 88 / 70 / 70 | 156 / 140 / 111 / 111 |
| Model B train (dmax_030 cohort) | 15 / 15 / 15 / 15 | 44 / 40 / 35 / 35 | 0 | 59 / 55 / 50 / 50 |
| validation | 2 / 2 / 2 / 2 | 8 / 7 / 4 / 4 | 12 / 10 / 9 / 9 | 22 / 19 / 14 / 14 |
| test | 2 / 2 / 2 / 2 | 5 / 5 / 4 / 4 | 15 / 12 / 9 / 9 | 22 / 19 / 14 / 14 |

- 구간별 group 수의 합은 전체 group 수보다 클 수 있다. 한 group의 경로들이 여러 구간에 걸칠 수 있기 때문이다.
- 문서(`docs/STAGE1_TRAJECTORY_SPECIFICATION.md`)의 train 누적 개수 15/59/156과 구간별 개수 15/44/97은 위 결과와 같다.
- 전체 split group은 139개다. group 크기 분포는 1개 경로 105, 2개 21, 3개 7, 4개 2, 5개 3, 9개 1이다.
- 2개 이상의 경로를 가진 polar ID는 20개다(`polar_ids_with_multiple_paths`).

### 5.4 endpoint dmax 분포 (Å)

| 집합 | min | q25 | median | q75 | max | mean |
|---|---|---|---|---|---|---|
| train | 0.030 | 0.182 | 0.475 | 0.709 | 1.471 | 0.517 |
| Model B train | 0.030 | 0.099 | 0.134 | 0.206 | 0.297 | 0.149 |
| validation | 0.037 | 0.167 | 0.325 | 0.704 | 1.364 | 0.443 |
| test | 0.051 | 0.226 | 0.562 | 1.044 | 1.266 | 0.613 |

## 6. 발견 사항 (근거 포함)

1. **Model B의 validation 대부분이 학습 범위 밖이다.**
   - Model B(dmax_030)는 endpoint dmax < 0.3 Å 경로만으로 학습했다(최대 0.297 Å).
   - validation 22개 중 12개 경로(14개 group 중 9개)는 ≥ 0.3 Å이다.
   - 그래서 Model B의 validation 지표와 그것에 기반한 checkpoint 선택은 절반 이상이 외삽 성능을 반영한다.
   - 근거: 5.3, 5.4 표, `path_table.csv`의 `model_b_train`, `band` 열.
2. **구간별 평가 표본이 작다.**
   - validation과 test의 low 구간은 각 2개 경로(2개 group)이고, medium 구간은 4개 group이다.
   - 이 크기로는 구간별 성능 차이를 통계적으로 구분할 수 없다. 특히 low 구간은 group 2개라 사실상 사례 보고 수준이다.
   - 이 판단은 개수에 근거한 것이고, 고정된 합격선을 적용한 것은 아니다.
3. **독립 단위는 경로가 아니라 split group이다.**
   - validation은 22개 경로지만 14개 group이다. medium 구간은 8개 경로가 4개 group에 속한다.
   - 같은 group의 경로는 조성이 같아서 오차가 서로 상관될 수 있다.
   - 경로 단위 bootstrap(이전 감사 `audit_stage1_verified`의 seed 43 비교 포함)은 신뢰구간을 좁게 추정할 수 있다. group 단위 재표집이 더 보수적인 기준이다.
4. **이 데이터에서 alias 연결은 group을 더 합치지 않았다.**
   - 모든 집합과 구간에서 composition 수와 split group 수가 같다.
   - 즉, 실제 split 단위는 조성이다.
5. **split 층화 기준과 보고 구간이 다르다.**
   - `fixed_split`은 group의 최소 dmax로 층화한다.
   - 위 표는 경로 자신의 dmax로 센다. 그래서 개수가 다르다(예: validation medium은 group 기준 10개 경로, 경로 기준 8개).
   - 두 기준을 섞어 비교하면 안 된다. group 기준 개수는 `fixed_split_strata_by_group_min_dmax`에 있다.
6. **test 분포가 validation보다 큰 변위 쪽으로 치우쳐 있다** (median 0.562 vs 0.325 Å, high 구간 15 vs 12개 경로).
   - validation 기준으로 고른 설정의 test 성능을 해석할 때 고려해야 한다.
   - test는 선택에 쓰지 않는다는 기존 원칙은 그대로다.

## 7. 이 디렉터리에 포함하지 않은 것

- **학습 비교.** 같은 commit의 `--time-sampling` 옵션으로 Model B 설정(dmax_030, V1, generation selection)을 쓴 학습이 delta에서 별도로 진행 중이다. 구성은 uniform-1/uniform-9/stratified-9 (seed 42)와 uniform-9/stratified-9 (seed 43–48)이다. 이 디렉터리의 결과는 그 학습을 사용하지 않았다.
- **split 변경 제안.** 문서가 "split 변경 전 감사 결과 확인"으로 남겨 둔 단계이며, 변경은 하지 않았다.

## 8. 파일

| 파일 | 내용 |
|---|---|
| `target_consistency.json` | `trajectory_audit` 출력 (경로별 잔차, 구간, partition) |
| `split_distortion_summary.json` | 일관성 검사, 구간별 개수, dmax 분포, group 정보 |
| `path_table.csv` | 경로별 partition, Model B train 여부, 구간, dmax, polar ID, composition, group |
| `logs/` | 위 명령의 표준 출력과 오류 |
| `scripts/split_distortion_summary.py` | 5절 집계 스크립트 (읽기 전용) |
| `SHA256SUMS.txt` | 이 디렉터리 파일 해시 |
| `.gitattributes` | 바이트 그대로 저장해서 SHA256SUMS가 모든 OS에서 맞도록 설정 |
