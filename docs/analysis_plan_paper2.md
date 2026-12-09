# Pre-defined analysis plan: Paper 2 (cross-view reliability + quality flag)

Version 0.1, 2026-11-10. Drafted before any outcome was computed. Items marked **[TBD-data]** are fixed only after the data-exploration check (sync, counts, data quality), which looks at data structure, not at outcome values. All changes go in the changelog.

## Working title
Do the cameras agree? Cross-view reliability of MediaPipe joint angles across 29 viewing angles, and camera disagreement as a reference-free quality flag for exercise-error detection.

## Positioning (what is new)
- **Not covered by the dataset authors (arXiv:2609.35726):** they are within-subject only and report no cross-camera agreement statistics, no classifier trained across participants, no confidence intervals, no quality flag and no orientation estimation.
- **Not covered by Paper 1,** which measures accuracy vs mocap per view. Paper 2 measures **agreement between simultaneous cameras** (reliability), and tests whether disagreement predicts error and detection failure.

## Datasets
- **D1: REHAB26-ViewAngles** (Jánošová et al. 2026; doi:10.5281/zenodo.23018128; CC BY-NC 4.0)
  - 5 participants; Ex1 arm abduction, Ex6 squat, Ex7 shoulder extension
  - 3 iPhones at 0°/45°/90°, synchronised visually by an on-screen timer
  - 29 viewing angles; physiotherapist correctness and error-type labels; no mocap
  - Uses the provided MediaPipe v0.10.20 Full skeletons (2D px + 3D world)
- **D2: REHAB24-6** (Černek et al. 2024; doi:10.5281/zenodo.13305826; CC BY-NC 4.0)
  - 9 participants for lower-limb exercises
  - 2 orthogonal cameras with hardware synchronisation to an OptiTrack reference
  - MediaPipe run by us (the Paper 1 pipeline, same version and model as Paper 1)
- **Independence:** we cannot verify whether any person appears in both datasets. Analyses are run **per dataset** and never pooled. Text says "5 and 9 participants in two independent datasets", never "14 participants".
- **Unit of analysis:** the participant. Repetitions and cameras add measurements, not participants.

## Research questions
- **RQ1 (cross-view reliability, D1 only, 3D world angles only):** for the same repetition seen simultaneously by different cameras, how well do MediaPipe 3D joint angles agree? How does agreement depend on each camera's viewing angle?
- **RQ2 (is disagreement meaningful?), on MoVi from v0.7 (REHAB24-6 is no longer used in Paper 2):** for the same action seen by two hardware-synchronised cameras (MoVi PG1/PG2), does cross-view disagreement rank actions by their mocap-referenced MediaPipe error? See the "RQ2 on MoVi" section.
- **RQ3 (quality flag for error detection, D1):** for a cross-subject detector of incorrect repetitions, does abstaining on repetitions with high cross-view disagreement improve accuracy on the retained repetitions? Is it better than random abstention and a single-view visibility flag?
- **RQ4 (secondary, if space allows; D1):** can body orientation relative to a camera be estimated from MediaPipe 3D world landmarks well enough to support a ±10° "reposition" prompt?

## Angles
Same definitions and code as Paper 1 (`src/angles.py`):
- **Lower limb:** knee flexion, hip flexion, hip abduction.
- **Upper limb** (D1 Ex1/Ex7, D2 Ex1): shoulder abduction = ∠(hip, shoulder, elbow); elbow flexion = 180° − ∠(shoulder, elbow, wrist).
- **Trunk lateral tilt (3D):** atan2(t·m̂, −t_y).
  - t is the mid-hip → mid-shoulder vector.
  - m̂ is the horizontal unit vector of the left→right hip line.
  - World −y is "up". MediaPipe world y is the *camera's* vertical, positive downward, not gravity.
  - The data check found a ~9–10° apparent lean toward the camera when standing. So world −y is **not** used for sagittal trunk flexion, and this bias is stated as a limitation.
- **Shoulder extension (D1 Ex7, primary):** ext = atan2(−e·ant, −e·up), computed in a body frame.
  - up = mid-hip → mid-shoulder (unit vector).
  - side = hip line made orthogonal to up.
  - ant = up × side, with its sign confirmed by the nose position.
  - e = right shoulder → right elbow.
  - Secondary: the unsigned ∠(hip, shoulder, elbow).
- **2D angles:** the provided D1 2D landmarks are **normalised** coordinates (0–1), not pixels, and the frame size is not available without the videos.
  - **Decision (v0.3): D1 uses 3D world-landmark angles only.**
  - **(v0.6)** No 2D-vs-3D contrast is reported in Paper 2 at all. That question belongs to Paper 1 (its RQ2b, on REHAB24-6).
- **Invalid frames:** frames with no detection are stored as all-zero rows in D1 and are converted to NaN when loaded.
- **Processing** (identical to Paper 1):
  - gaps of ≤ 5 frames interpolated
  - 4th-order zero-lag Butterworth filter, 6 Hz (fs = 30 Hz)
  - repetition valid if ≥ 80 % of frames are valid
- **Repetition-level scalars:**
  - peak angle per repetition
  - range of motion (max − min)
  - for squats: peak knee flexion, peak hip flexion, peak trunk lateral tilt

## Synchronisation check (D1)
- The authors synchronised the cameras visually. For every recording and camera pair, a 3D signal is cross-correlated over lags of ±10 frames.
  - Signal for Ex6: knee flexion, averaged over both legs.
  - Signal for Ex1: right shoulder abduction.
  - Signal for Ex7: right-wrist height relative to mid-hip. The arm angle fails as a sync signal for frontal cameras.
  - The data check found lags of −2 to +2 frames for whole recordings, |lag| ≤ 1 in 85 % of orientation segments, and three 6–7-frame outliers in low-correlation profile segments.
- **Primary analysis:** uses the provided frame numbering (lag 0).
- **Sensitivity analysis:** uses the per-recording optimal lag.
- Report the distribution of lags.

## RQ1: statistics
- **Repetitions:** for each repetition r and camera pair (i, j), the disagreement is d = θ_i − θ_j on the repetition scalar.
- **Agreement across the 3 cameras (D1 only):**
  - ICC(2,1), two-way random effects, absolute agreement, single measurement, with repetitions as targets and cameras as raters
  - SEM = SD of the camera differences / √2
  - MDC95 = 1.96 × √2 × SEM
  - Bland–Altman bias and 95 % LoA per camera pair
- **Dependence on viewing angle:** mean |d| as a function of the absolute viewing angle of each camera (0–90°, binned by 10°). Plot it as a heatmap of (view_i, view_j), separately for 3D world and 2D image angles.
- **Angle space:** 3D world angles only. The question is how far they fall short of view invariance. 2D vs 3D is out of scope (Paper 1).
- **Uncertainty:** 95 % CIs by participant-level cluster bootstrap (10,000 resamples; all repetitions of a resampled participant kept together). With 5 participants (D1), the CIs are expected to be wide and are reported as such. No p-value-based claims.

## RQ2 on MoVi (v0.7, supersedes the D2 version below)
- **Data:** MoVi round F (Ghorbani et al. 2021; licence accepted 2026-11-10).
  - Hardware-synchronised cameras **PG1 and PG2** (`F_PG{1,2}_Subject_n_L.avi`, 800×600).
  - Subjects 1, 2, 3, 4, 5, 8, 9 have both views (PG1 has no subject 6), giving **7 participants**.
  - Qualisys mocap at 120 Hz.
  - The unsynchronised cell-phone videos (CP1/CP2) are **not used** for RQ2.
- **Sync:**
  - The PG cameras are hardware-synchronised with the mocap per the dataset description. The PG frame ↔ mocap 30 Hz mapping (flags30, with flags120 = 4·flags30 − 3) is verified per subject by cross-correlating knee flexion over ±10 frames.
  - **Primary:** the documented mapping.
  - **Sensitivity:** the per-subject optimal lag.
  - If the documented mapping is off by more than 2 frames for any subject, that is reported and the optimal lag becomes primary for that subject (decision rule fixed now).
- **Calibration:** `Camera Parameters.tar` is used only to report each camera's viewing angle relative to the participant. It is not used to correct angles.
- **Reference angles:** from the Visual3D joint centres (`virtualMarkerLocation`, mm), with exactly the same `angle_at` definitions as MediaPipe:
  - knee flexion = 180 − ∠(HIP, KJC, AJC)
  - hip flexion = 180 − ∠(SJC, HIP, KJC)
  - shoulder abduction = ∠(HIP, SJC, EJC)
  - elbow flexion = 180 − ∠(SJC, EJC, WJC)

  Mocap samples coded (0,0,0) or −1e9, and segment-length outliers (> 20 % from the subject median), become NaN. The mocap is decimated to 30 Hz at indices 4·m.
- **MediaPipe:** full model, 3D world landmarks (the same angle space as RQ1), with the same gap filling (≤ 5 frames), 6 Hz filter and 80 % validity rule.
- **Units:**
  - Lower-limb actions (knee and hip flexion): sitting_down, cross_legged_sitting, vertical_jumping, jumping_jack, kicking, walking, jogging, running_in_spot, sideways, crawling.
  - Upper-limb actions (shoulder abduction, elbow flexion): secondary.
  - Each action is performed once per subject, so the unit is **subject × action**.
  - Scalars: peak angle and range of motion per action.
- **Variables:**
  - disagreement D = |θ_PG1 − θ_PG2| on the peak
  - error E_c = |θ_c − θ_mocap|
  - Ē = mean over the two cameras
- **Primary statistic:** within-participant Spearman ρ(D, Ē) across actions, averaged over participants (Fisher z), with a participant-bootstrap CI.
- **Secondary statistic:** AUC of D for Ē > 10°.
- **Confound control:** action type can drive both D and Ē. So we also report a **within-action** analysis: ρ across subjects for each action, pooled with Fisher z. With 7 subjects per action this is descriptive only.
- **Scope rule:** per-camera MediaPipe-vs-mocap error values on MoVi *may* be shown, because MoVi is not used in Paper 1. They are reported as descriptive context only.

## RQ2: statistics (D2 only; mocap available), superseded by v0.7, kept for the record
- **Per repetition:**
  - cross-view disagreement D = |θ_c17 − θ_c18| (3D world angles)
  - per-camera mocap error E_c = |θ_c − θ_mocap|
  - mean error Ē = (E_c17 + E_c18)/2
- **Primary:** within-participant Spearman ρ(D, Ē), averaged across participants (Fisher z), with a participant-bootstrap CI.
- **Secondary:** AUC of D for detecting repetitions with Ē > 10° (threshold fixed now, same as Paper 1 RQ3).

## RQ3: statistics (D1)
- **Task:** per exercise, binary detection of incorrect vs correct repetitions from a **single camera**, cross-subject.
- **Features (interpretable, per repetition, single camera):** repetition-level scalars of the exercise's angles (peak, ROM, mean), plus repetition duration.
- **Model:** L2-regularised logistic regression; standardisation fitted on the training fold only; C = 1 fixed (no tuning, to avoid nested CV with 4 training participants).
- **Evaluation:** leave-one-participant-out (LOPO) with fixed folds.
  - **Primary:** pooled out-of-fold AUC and balanced accuracy.
  - **Robustness:** per-fold values reported.
  - **Baselines:** majority class (training fold), and a single-feature threshold rule using the feature fitted on the training fold.
- **Quality flag:**
  - Flag = cross-view disagreement of the repetition (3D world, mean over the exercise's angles, other cameras vs the evaluated camera).
  - Risk–coverage curve: balanced accuracy on retained repetitions as flagged repetitions are removed (coverage 100 % → 50 %).
  - **Comparators:** random abstention at equal coverage (1,000 draws), and a single-view flag (mean MediaPipe visibility of the involved landmarks).
  - **Summary metric:** area under the risk–coverage curve (AURC), with participant-bootstrap CIs.
- **Units:** each repetition is evaluated per camera, but conclusions are about participants. Error-type-specific results are descriptive only (counts per participant are small).

## RQ4: statistics (D1, secondary)
- **Estimated viewing angle:** view = wrap(atan2(v_z, v_x) − 180°), where v is the left→right **hip** vector in that camera's 3D world landmarks.
  - The data check confirmed that world landmarks rotate with the camera: between-camera yaw differences are about 38–81° against nominal 45°/90°.
  - **The hip line is primary.** It was listed first in v0.1, before any feasibility numbers. The shoulder line is secondary.
  - Both were seen in a feasibility check (hip MAE ≈ 7°, shoulder ≈ 6.5°). The choice of primary was **not** changed after seeing them, and this is disclosed.
- **Reference:** nominal viewing angle from `person_orientation` and camera ID. The authors note small deliberate deviations, so label noise of a few degrees bounds achievable accuracy.
- **Metrics:** MAE, fraction within ±10°, and sensitivity/specificity of a "|true − 45°| > 10°" alert.

## Exclusions
- **D1:** repetitions with < 80 % valid frames in a camera are excluded for that camera and counted.
- **D2:** `mocap_erroneous = 1` is excluded, as in Paper 1.
- **Sensitivity analyses:**
  - D2: excluding `extra_person ≥ 2`
  - D1: using the lag-corrected synchronisation

## Planned figures and tables (6 pages)
- **Fig 1:** camera geometry and viewing-angle coverage.
- **Fig 2:** example repetition, 3 synchronised cameras, 3D angle traces.
- **Fig 3:** cross-view |d| heatmap by viewing-angle pair (3D and 2D).
- **Fig 4:** D2 disagreement vs mocap error.
- **Fig 5:** risk–coverage curves.
- **Table 1:** datasets and repetition counts.
- **Table 2:** ICC/SEM/MDC per exercise × angle × space.
- **Table 3:** LOPO detection results with baselines and AURC.

## Limitations to state
- 5 + 9 healthy participants, analysed separately.
- D1 synchronisation was visual.
- D1 has no mocap reference.
- Single MediaPipe version per dataset (v0.10.20 provided for D1 vs our version for D2). Version is stated, and if feasible D1 is re-run with our version as a check.
- Physiotherapist labels come from a single rater.

## Changelog
- v0.1 (2026-11-10): initial draft.
- v0.2 (2026-11-10): after a data-structure check (`notes/paper2_data_check.md`, scripts in `src/explore_paper2/`).
  - Changes:
    - trunk-tilt and Ex7 angle definitions fixed
    - D1 2D coordinates found to be normalised, so pixel conversion added
    - all-zero rows treated as missing
    - sync lag window widened to ±10 and the Ex7 sync signal changed
    - RQ4 estimator fixed, with the hip line primary
  - Facts confirmed:
    - 1,665 repetitions (832/833)
    - 10–12 repetitions per exercise × person × orientation
    - 11–12 per error type per person
    - all repetition spans lie inside every camera's skeleton
    - unequal camera lengths are at the end of recordings only
  - No exclusion criteria were changed.
  - **Disclosure:** one intermediate run of the data check printed pooled descriptive medians split by correctness and error type (Ex7 extension peak, Ex6 lateral-tilt peak). They were removed from the outputs and no analysis choice in this plan was based on them. No ICC, AUC, disagreement-vs-error or risk–coverage values were computed before this version.
- v0.3 (2026-11-10): D1 analyses use 3D world-landmark angles only, because the D1 frame size is unavailable (videos not downloaded). The 2D vs 3D contrast is moved to D2, and the RQ1 heatmap for D1 is 3D only. Decided before any outcome was computed.
- v0.4 (2026-11-10): implementation details fixed while writing `src/paper2/analyze_d1.py`, **before its first run**:
  - **(a) RQ1 scalar:** the repetition peak of each angle.
    - Primary angles: Ex6 knee flexion, Ex1 shoulder abduction, Ex7 body-frame shoulder extension.
    - Trunk tilt peak = max |tilt|.
    - SEM for 3 cameras = √(mean within-repetition variance across cameras), MDC95 = 1.96·√2·SEM. Pairwise bias, 95 % LoA half-width and mean |d| are also reported.
  - **(b) RQ1 view dependence:** for each camera, |θ_c − mean of the other two cameras| tabulated by that camera's viewing angle.
  - **(c) RQ3 model:** one logistic model per exercise. It is trained on single-camera rows from all 3 cameras of the training participants, and each prediction uses one camera's features only.
    - Features: peak, min, ROM and mean of each of the exercise's angles, plus duration.
    - Threshold-rule baseline: the feature with the best training AUC (either direction), using the training balanced-accuracy-optimal threshold.
  - **(d) RQ3 disagreement flag:** mean over the exercise's angles of |peak_c − mean(peak of the other two cameras)|.
    - AURC = mean balanced error over coverage 100 → 50 % in 5 % steps.
    - Random comparator: 1,000 draws for the point estimate, 20 per bootstrap resample.
  - **(e) Bootstrap sizes:** RQ1 and RQ4 use 10,000 participant resamples. RQ3 uses 2,000 for AUC, balanced accuracy and the disagreement-vs-visibility difference, and 1,000 for the disagreement-vs-random difference, to keep compute time manageable. The bootstrap RNG seed is 20261110.
  - **(f) RQ4 alert:** fires when |estimate − 45°| > 10°, scored against the truth |nominal view − 45°| > 10°. Estimates are taken as the circular median over the repetition's frames.
- v0.5 (2026-11-10, **after** the first results): the RQ1 view-dependence summary is reverted from v0.4(b) to the **v0.1 pairwise specification**, mean |θ_i − θ_j| per camera pair by orientation (`src/paper2/rq1_pairwise.py`).
  - **Reason:** the v0.4(b) metric |θ_c − mean of the other two| is confounded. One badly wrong camera, such as Ex1 cam1 at views −60…−90° where the right arm is self-occluded, inflates the deviation of the correct cameras.
  - This is a correction of a summary metric, not a change of outcome. The ICC/SEM/MDC primary results are unchanged, and both versions stay in `results/paper2/`.
  - The RQ3 disagreement flag (v0.4(d)) is **kept as pre-specified**. Any alternative flag will be labelled exploratory.
- v0.6 (2026-11-10): **scope boundary with Paper 1** (`docs/paper_scope_boundaries.md`), set before any D2 analysis was run. The rule is that no result appears in both papers.
  - D2 (REHAB24-6) is removed from RQ1.
  - The 2D-vs-3D contrast is removed from Paper 2 entirely.
  - RQ2 is restricted to the disagreement → error relationship (ρ, AUC). Per-camera error values are cited from Paper 1, not re-reported.
  - No visibility analysis on D2 (that is Paper 1's RQ3).
- v0.9 (2026-11-16): anti-salami audit (`docs/paper_scope_boundaries.md` §3). The v0.7 permission to show MoVi per-camera MediaPipe-vs-mocap error "as descriptive context" is **withdrawn**: it would restate Paper 1's finding that 3D world landmarks underestimate knee flexion. Paper 2 reports only the pre-specified RQ2 ranking statistics (ρ, AUC, within-action ρ) and cites Paper 1 where needed.
- v0.8 (2026-11-14): RQ2-on-MoVi implementation details, fixed **before the first run** of `src/paper2/analyze_movi.py`:
  - **Angles:** averaged over left and right per frame (the same convention as D1 squats).
  - **Primary angle:** knee flexion (peak per action). Secondary: hip flexion (lower-limb actions), shoulder abduction and elbow flexion (upper-limb actions).
  - **Segment-length screen:** thigh, shank, upper arm and forearm lengths, each compared with its own subject median.
  - **Frame mapping:** video frame = `flags30` − 1 (`flags30` is 1-based; it matches the PG video length, e.g. S1 3,441 frames = 114.7 s mocap).
  - **Sync check:** per subject, knee flexion, MP PG1 vs mocap, ±10 frames.
  - **Subject 6 (PG2 only)** is excluded from RQ2, which needs both views. It contributes nothing else.
- v0.7 (2026-11-10): **REHAB24-6 removed from Paper 2 entirely.** RQ2 moves to MoVi round F with the hardware-synchronised PG1/PG2 cameras (7 participants), as specified in "RQ2 on MoVi".
  - Papers 1 and 2 now share **no data**: Paper 1 uses REHAB24-6 + VIDIMU; Paper 2 uses REHAB26 + MoVi.
  - Based on the MoVi structure audit (`notes/movi_data_check.md`). That audit computed only sync lags and r, on 600-frame windows of the CP videos; no RQ2 statistic was computed.
- v0.10 (2026-11-16): the two pre-specified synchronisation sensitivity analyses were run (no primary choice changed):
  - D1: `src/paper2/sensitivity_lag.py` re-estimates the per-recording lag of cameras 2 and 3 relative to camera 1 with the plan's sync signals (±10 frames) and shifts the repetition windows. Output `results/paper2/rq1_reliability_lagcorrected.csv`.
  - MoVi: `src/paper2/analyze_movi.py --optimal-lag` applies each subject's optimal lag to both PG cameras. Output `results/paper2/movi_sens_optimal_lag/`.
- v0.11 (2026-11-17): exploratory mixed model of pairwise disagreement (`src/paper2/mixed_disagreement.py`). A model including visibility was fitted first; occlusion and visibility were collinear (r = -0.86), so the geometry-only model (obliquity, separation, occlusion) is reported in the manuscript and both are kept in `results/paper2/mixed_disagreement.csv`.
- v0.12 (2026-11-17, BEFORE any new subject was downloaded or analysed): **pre-specified extension/replication on the full MoVi round F**. The user approved downloading all available PG1/PG2 videos (about 87 subjects) and the subject 46–90 mocap.
  - RQ2 will be re-run with **identical code and parameters** on all subjects with both PG views.
  - The **original 7-subject results remain the primary pre-registered analysis and are reported unchanged**. The extended sample is reported as a replication with its own CIs.
  - Exclusion and synchronisation rules are unchanged (documented mapping; optimal lag only if > 2 frames).
  - No new outcome, angle or threshold is added.
- v0.13 (2026-11-26, before any new subject was analysed): v0.12 implemented as `src/queue_p2_movi.sh`, which calls `analyze_movi.py --replication`.
  - Subjects included: every subject with PG1 and PG2 MediaPipe output and a mocap file. Code paths are otherwise identical.
  - The primary 7-subject results are unchanged.
  - Outputs go to `results/paper2/movi_replication/` and to the optimal-lag sensitivity folder.

## 2026-12-02: MoVi replication (plan v0.12) completed
The automatic replication run of 1 Dec crashed on subjects whose motion-capture files lack usable virtual-marker labels. Fix (data-quality, before inspecting any replication outcome): such subjects are skipped and listed (21, 26: no marker names; 33: unreadable file). Result (`results/paper2/movi_replication/`, 84 subjects, identical code): knee ρ 0.32 [0.23, 0.41], AUC 0.60; hip ρ 0.22 [0.13, 0.31], AUC 0.56; shoulder abduction ρ 0.79 [0.74, 0.83], AUC 0.85; elbow ρ 0.55 [0.48, 0.61], AUC 0.75. Reported in the paper.
