# (User-supplied spec, verbatim, 2026-12-12) Stage 1 Final Validation and Grouped 3-Fold Campaign
# Plus the user's follow-up: folds are FROZEN in commit 7e39d788
#   trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json — use exact membership, never re-split.
#   It is a canonical membership manifest, not a legacy train_flow --split file.

## 0. Scope

본 지시사항은 이전 Job A, Job B 및 추가 지시사항을 통합하여 대체한다.
이번 campaign은 Stage 1 CFM의 마지막 기본 검증 및 비교 fitting이다.
연구 목적은 polar crystal structure로부터 nonpolar parent structure 후보를 생성하는 것이다.

- Job A: 기존 noise intervention의 crystallographic validity 검증
- Job B: Model A/B/C/D의 grouped 3-fold fitting
- Ratio-of-sums skill evaluation 추가
- 이후 GAN 연구에 필요한 leakage-controlled generation dataset 저장

현재 CFM architecture, trajectory formulation, V1 loss 및 기본 crystal representation은 유지한다.
Ricci 데이터 추가, ISODISTORT trajectory 구축, GAN 구현 및 새로운 hyperparameter search는 포함하지 않는다.

## 1. Provenance and integrity
실행 전 repository branch, commit, working tree 및 noise campaign source code 확인. 기록:
Source code SHA256 및 Git commit / Dataset 및 split SHA256 / 기존 checkpoint SHA256 / 실제 command와 configuration /
Python/PyTorch 및 주요 dependency version / Job별 seed, thread 수, 실행 환경 / 이전 noise campaign과 재생성 결과 일치 여부.
기존 source code, dataset, checkpoint 및 결과를 덮어쓰지 않는다. 기존 결과와 실제 설정이 다르면 명시.

## 2. Job A — Crystallographic validity audit
2.1 checkpoint 6개 (V1-GS, U9 seed42, S9 seed42 각 best.pt, best_generation.pt). 경로 178개
(실제 학습 59 / 학습 제외 high 97 / validation 22). test 22 미사용. 세 population과 low/medium/high 분리 분석.
2.2 N0 (0, 0.01) N1 (0.125, 0.01) N2 (0.25, 0.01) N3 (0.5, 0.01) N4 (0.25, 0.0). 기존 Gaussian draw, Euler 64-step,
cap factor 5.0, strain limit 0.30. floor 변경이 coordinate cap에 영향 없게. K=10, N0는 경로당 1개.
생성 구조가 서버에 있으면 재사용, 없으면 동일 protocol/seed로 재생성. 예상 rollout 6×178×41 = 43,788.
2.3 symprec = 0.001, 0.01, 0.05, 0.1 Å (primary 0.01). angle tolerance 및 library version 고정·기록. 각 tolerance:
space group 번호/기호, point group, polar/nonpolar, centrosymmetry, reference와 동일 SG 여부, reference와 실제 구조 일치 여부.
Nonpolar ≠ centrosymmetric. Reference symmetry도 같은 tolerance에서 재판정. 판정 실패/불일치 별도 기록.
2.4 최소 원자 간 거리 0.5 Å 유지. finite coords/lattice, positive volume, PBC min distance, composition/atom count 보존,
coordinate/strain cap hit, 비정상 lattice distortion. 0.5 Å는 최소 safeguard일 뿐 화학적 안정성 보장 아님 명시.
Geometry-invalid는 valid nonpolar success로 집계하지 않음.
2.5 pymatgen StructureMatcher; 모든 tolerance/scale/primitive/supercell 설정 명시. 중복 판정 = 동일 SG + matcher 일치.
scale=False 결과도 함께 기록. 분리 개념: Nonpolar validity / Space-group recovery / Full structure recovery /
Reference-distinct nonpolar candidate / Unique valid nonpolar candidate. Reference-distinct가 실제 group-supergroup 관계나
물리적 안정성까지 검증된 것으로 주장하지 않음.
2.6 기존 metric 유지 + ratio-of-sums skill: S_b = 1 − [Σ_m E_k(e_mk²)] / [Σ_m r_m²]
(e_mk candidate coordinate RMSD, r_m reference displacement RMS, E_k 동일 path candidate 평균).
Draw-level 1 − e²/r², path-level, band-level RoS, path-macro, composition-group macro, distortion-balanced.
Draw-level과 RoS는 다른 통계량임 명시. near-zero reference/분모 0 정책 명세. failed candidate 임의 제외 금지:
finite-only reconstruction과 전체 시도 기준 success rate 분리. RoS는 evaluation에만, loss에는 추가 안 함.
2.7 분석: noise scale vs mean recon / best-of-K / unique valid nonpolar; skill vs nonpolar validity;
longitudinal/transverse vs symmetry recovery; magnitude calibration vs valid generation. N0와 stochastic의 K 차이 고려
(stochastic끼리 동일 K 비교, deterministic 구분). success가 없거나 표본 작으면 correlation 억지 계산 금지.
기존 noise campaign scalar와 재생성 endpoint metric 교차 검증. frozen-checkpoint inference 연구이지 최적 training noise 증명 아님 명시.

## 3. Job B — Grouped 3-fold dataset
3.1 Smidt 200개. test 22 = historical stress test, fitting/설정 선택에 사용 안 함. 178 dev를 3 outer fold
(composition + alias group 유지, group별 low/med/high count로 균형). 기존 성능 참조 금지. 검증: 정확한 분할, path/group/alias 중복 없음,
test와 중복 없음, distortion별 수, group 수, polar ID 수, atom count/element coverage/strain 분포. split 고정·SHA256 기록.
(→ 사용자가 7e39d788에 확정함)
3.2 A: dmax<0.1, B: 0.1≤dmax<0.3, C: dmax≥0.3, D: 전체. 각 outer fold의 나머지 두 fold에서 조건 만족 path만 학습.
A/B/C 상호 배타, D는 합집합. dmax label은 연구용 reference 정보이며 inference에서 정답 dmax 사용 가정 안 함.
3.3 train_flow.py cohort 확장 승인: split provenance, cohort membership, lower/upper bound 검증, 기존 dmax_010/dmax_030/smooth_all
backward compatibility, held-out group leakage 방지. 새 architecture/framework 없음. Uniform-1 regression equivalence, 전체 unit test.
3.4 opt-in fixed-budget mode: outer fold 매 epoch 평가 안 함, outer 기반 best/aux selection 없음, generation-aware selection 없음,
early stopping 없음, historical test 자동 평가 없음, 종료 후 best.pt reload 없음, epoch 100 last.pt 최종, training history 기록.
기존 mode 동작 불변. 평가 비활성화 방식을 우선.
3.5 3 folds × 4 models = 12 fits. epochs 100, seed 42, Uniform-1, lr 0.001, AdamW 기존, noise 0.25, floor 0.01, V1 losses,
generation-aware selection off, evaluation checkpoint last.pt. run_config로 일치 확인. 모델별 training path 수, optimizer update 수,
wall time 기록. update budget 차이를 해석에 반영; specialist vs unified 실용 비교이지 인과적 ablation 아님.

## 4. Job B — Held-out generation
모든 학습 종료·checkpoint 고정 후 outer fold 평가. N0 (α=0), N1 (0.125), N2 (0.25), floor 0.01, Euler 64, 기존 safeguard.
K=10, N0 1회. 각 fold의 A/B/C/D는 같은 outer fold 전체 평가. 같은 path/candidate에서 Gaussian draw 공유.
Distortion별: absolute RMSD, RoS skill, relative RMSD, direction cosine, longitudinal/transverse squared error, strain error,
finite rate, geometry-valid rate, nonpolar success rate, unique valid nonpolar, reference structure recovery. Job A와 동일 crystal protocol.
A/B/C/D × Low/Medium/High cross-evaluation matrix. 초점: A vs D (low), B vs D (medium), C vs D (high), specialist cross-domain.
outer 결과 보고 checkpoint/epoch/noise/loss 사후 변경 금지; 새 설정 선택 필요하면 후속 가설로만 기록.

## 5. GAN-ready generation dataset (Codex 제안 leakage-controlled 방식 승인)
fold k CFM은 fold k 정답을 학습에 사용하지 않음. 각 checkpoint에 대해:
5.1 In-sample generation: 해당 CFM이 실제 학습한 path (A/B/C는 해당 cohort) → fold k GAN 기본 training dataset.
5.2 Held-out generation: outer fold 전체 → fold k GAN 평가 input.
5.3 필드: outer fold ID, model ID, source ckpt SHA256, CFM training path/group membership, path ID, polar ID, group ID,
in-sample/held-out role, candidate ID, Gaussian seed, noise config, species, polar frac coords, polar lattice, initial noise,
generated U, E, final lattice/coords, reference U*, E*, reference structure ID, geometry/symmetry evaluation, cap hit/status.
Reference state는 target/평가용으로 분리, GAN inference input에 포함 안 되게. 64-step history와 time grid 서버 보존
(compressed NumPy 등, 중복 저장 피함).
5.4 fold k GAN은 fold k를 학습하지 않은 CFM의 training generation과 그 target으로 학습. fold k 정답 및 그걸로 학습된 다른 CFM output은
fold k GAN training에 사용 안 함. 다른 fold OOF를 무조건 합치면 indirect leakage 가능함을 manifest에 명시. in-sample vs held-out
distribution shift 가능성 명시. Nested cross-fitting 이번엔 안 함. GAN 구현 안 함.

## 6. Statistical analysis
candidate, path, composition group, training seed, outer fold를 다른 통계 단위로 구분. outer fold training set 겹침 고려;
3-fold를 독립 반복으로 주장 안 함. 보고: fold별, 전체 OOF path-level, group macro, distortion-balanced, 동일 outer path paired comparison,
group cluster bootstrap, 표본 수와 CI. 단일 training seed → seed uncertainty 미검증 명시. low 작은 표본·near-zero 분모 보고.

## 7. Required tests
1 기존 전체 regression 2 cohort lower/upper-bound 3 grouped 3-fold partition 4 historical test exclusion
5 fixed-budget에서 held-out 평가 안 함 6 last.pt epoch/provenance 7 GAN dataset membership/leakage 8 N0 deterministic
9 동일 Gaussian draw 대응 10 RoS 수학적 일관성. 문제 발견 시 임의 변경 말고 원인/수정 기록.

## 8. GitHub publication
현재 연구 branch에 stage1_final_validation/: crystallographic_audit/, grouped_3fold/, gan_dataset_manifest/, scripts/, tests/, logs/,
RESEARCH_REPORT.md, EXPERIMENT_PROVENANCE.md, INTEGRITY_REPORT.json, STAGE1_NOISE_SPECIFICATION.md,
STAGE1_EVALUATION_SPECIFICATION.md, SHA256SUMS.txt.
필수 산출물: crystallographic draw-level metrics, noise-condition별 validity summary, skill/nonpolar relationship, unique-candidate summary,
grouped_3fold_splits.json, abcd_experiment_matrix.csv, fold별 run_config/training history, OOF material-level metrics,
A/B/C/D cross-domain comparison, GAN dataset manifest 및 leakage verification report.
대용량 checkpoint, full history, GAN dataset은 서버; GitHub에는 compact metrics, 재현 script, 서버 경로, file size, SHA256만.
작성·수정한 실행 source code는 repository에 포함.

## 9. Stop condition
Job A/B 종료 후 자동으로 새 fitting/sweep 추가 안 함. 다음 연구(GAN, Ricci 확장, ISODISTORT, Ricci trajectory)는 연구자가 결정.
Ricci source role: polar, relaxed nonpolar, unrelaxed nonpolar 구분; 반대편 polar가 포함됐다고 가정 안 함. 이번엔 Ricci training 추가 안 함.
최종 결과 명시: 1 실행 실험·완료 여부 2 source/data/ckpt integrity 3 noise와 crystal validity 관계 4 RoS 가치·한계
5 A/B/C/D held-out 성능 6 GAN leakage 검증 7 남은 불확실성 8 published branch·commit SHA.
