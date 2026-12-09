# Same Movement, Different Angles: Viewpoint Dependence of MediaPipe 3D Joint Angles for Home Rehabilitation

Code and result tables for the paper of the same title. The same repetitions filmed by several synchronised cameras (REHAB26-ViewAngles; replication on MoVi with motion capture) are used to measure how much MediaPipe 3D world-landmark joint angles depend on the viewpoint, whether disagreement between cameras flags errors, and whether camera orientation can be estimated from the landmarks.

## Contents

| Path | What it is |
|---|---|
| `src/angles.py` | Joint-angle definitions, gap filling and filtering, shared by MediaPipe and mocap data. |
| `src/figstyle.py` | Shared figure style for all four papers (IEEE: 3.5 in single column, 7.16 in double column). |
| `src/extract_mediapipe.py` | Run MediaPipe PoseLandmarker (Tasks API) on a video and save per-frame landmarks. |
| `src/run_mp_jobs.py` | Generic MediaPipe job runner for Papers 5-7 (2026-11-17). |
| `src/extract_rtmpose.py` | Second-estimator extraction (pre-registered 2026-11-17, docs/second_estimator_plan.md). |
| `src/run_rtm_jobs.py` | Job runner for the second estimator (docs/second_estimator_plan.md). Mirrors each paper's MediaPipe job list (same videos, frame rates, keep patterns and crops) and writes to results/paperN/rtmpose[_3d]/... . Usage: python src/run_rtm_jobs.py STAGE [workers]   STAGE in p1 p3 p4 p5 p6 p8 p2_3d p7_3d |
| `src/calibrate_rtm3d.py` | Reference-free depth-scale calibration for RTMW3D output (docs/second_estimator_plan.md, fixed 2026-11-17). RTMW3D gives x, y in model-input pixels and a normalised depth z (not metric). For each video one factor s rescales z (z' = s*z), chosen on a log grid (10 to 2000, 200 values) to minimise the summed coefficient of variation across frames of four limb-length ratios: thigh, shank, upper arm and forearm (left and right averaged), each divided by the frame's summed length of all eight limbs. Uses the video only, never a reference. Usage: python src/calibrate_rtm3d.py <in_dir> <out_dir>   (writes the same npz with 'world' = calibrated x, y, s*z) |
| `src/paper2/align_check.py` | Paper 2: find the offset between REHAB26 video frames and the dataset's MediaPipe 2D landmark index (cam1 video has 178 more frames than landmarks). Runs MediaPipe (image mode) on candidate video frames and compares with the stored 2D. Prints the mean landmark distance (normalised units) per candidate offset. |
| `src/paper2/analyze_d1.py` | Paper 2, D1 analyses (plan v0.3): RQ1 cross-view reliability, RQ3 LOPO detection + quality flag, RQ4 orientation. |
| `src/paper2/analyze_movi.py` | Paper 2, RQ2 on MoVi round F (plan docs/analysis_plan_paper2.md v0.7-v0.8). |
| `src/paper2/build_reps.py` | Paper 2, D1 (REHAB26-ViewAngles): per-frame 3D angles -> per-repetition x camera table. |
| `src/paper2/fetch_rehab26_clips.py` | Fetch only selected video files out of REHAB26's 8.4 GB videos.zip (Zenodo 10.5281/zenodo.23018128, CC BY-NC 4.0) using HTTP range requests, without downloading the whole archive. Usage: python src/paper2/fetch_rehab26_clips.py list <substring>        python src/paper2/fetch_rehab26_clips.py get <member> [<member> ...] Files are written to data/rehab26-viewangles/videos_subset/<member basename>. |
| `src/paper2/fig_three_views.py` | Paper 2, figure: one squat seen by three synchronised cameras (REHAB26-ViewAngles; MediaPipe world landmarks only, no video frames). The repetition is chosen objectively as the valid three-camera squat repetition whose cross-camera range of peak knee flexion is the median of all such repetitions. (a) Each camera's 3D skeleton at its own peak knee flexion, rotated into a common body frame (hip axis -> lateral,     trunk -> vertical) and shown from the side; (b) knee-flexion time series of the repetition from each camera. Output: figures/paper2/fig5_three_views.pdf/png |
| `src/paper2/make_figures.py` | Paper 2 figures: cross-camera agreement (REHAB26), orientation estimation, disagreement vs error (MoVi), abstention. Outputs: figures/paper2/fig{2..5}_*.pdf/.png |
| `src/paper2/mixed_disagreement.py` | Paper 2, exploratory analysis 2A (added 2026-11-17 after internal review; plan v0.11). |
| `src/paper2/rq1_pairwise.py` | RQ1 view dependence, as specified in plan v0.1: mean /theta_i - theta_j/ per camera pair, tabulated by the two cameras' viewing angles (pairwise; no 'mean of others' contamination). |
| `src/paper2/run_movi.py` | Paper 2 (plan v0.7): MediaPipe (full) on MoVi round F hardware-synchronised cameras PG1/PG2. |
| `src/paper2/sensitivity_lag.py` | Paper 2, D1 pre-specified sensitivity analysis (plan v0.1/v0.2): RQ1 with per-recording optimal lag. |
| `docs/` | Pre-registered analysis plan(s) with dated amendments, written before outcomes were computed. |
| `results/` | Result tables (37 files: CSV, JSON, text summaries). Landmark files and videos are not included. |
| `data/<dataset>/` | Checksum manifests only (MD5/SHA-256 of the files we downloaded). The data are not included. |
| `models/SHA256SUMS` | SHA-256 of the MediaPipe Pose Landmarker model files used. |

Internal numbering: plans and script names still carry the working numbers used during the study (for example a script or plan titled 'Paper 6' or a runner stage `p6`). The README and the `Reproduce` steps below give the mapping used for this paper.

## Data (not included)

- **REHAB26-ViewAngles**: Zenodo, doi:10.5281/zenodo.23018128; licence: CC BY-NC 4.0. Put the downloaded files in `data/rehab26-viewangles/raw/` and extract `jointSequences-mediapipe.zip` to `data/rehab26-viewangles/mediapipe/`. Video clips for the three-view figure are fetched with `src/paper2/fetch_rehab26_clips.py`.
- **MoVi**: Borealis Dataverse, doi:10.5683/SP2/JRHDRN (Ghorbani et al., PLoS ONE 2021); licence: MoVi data licence (non-commercial research; no redistribution). Put the round-F videos (`F_PG1_Subject_*_L.avi`, `F_PG2_...`, `F_CP1_Subject_*.mp4`) in `data/movi/`, extract the Visual3D files of `F_Subjects_1_45.tar` and `F_Subjects_46_90.tar` to `data/movi/F_Subjects_1_45/` and `data/movi/F_Subjects_46_90/`, and `Camera Parameters.tar` to `data/movi/Calib/`. Round-S files (Paper 10) go to `data/movi/S/`.

Check the downloaded files against the manifests in `data/<dataset>/`. The datasets' licences do not allow redistribution of videos or derived per-frame data, so neither is included here.

MediaPipe models: download `pose_landmarker_lite.task`, `pose_landmarker_full.task` and `pose_landmarker_heavy.task` from the MediaPipe Pose Landmarker model page into `models/`, and check them against `models/SHA256SUMS` (the results were produced with these exact files).

## Reproduce

Python 3.12 (versions used are in `results/ENVIRONMENT.txt`).

```
pip install -r requirements.txt
python src/paper2/build_reps.py               # per-repetition x camera angle table (REHAB26)
python src/paper2/rq1_pairwise.py && python src/paper2/analyze_d1.py && python src/paper2/sensitivity_lag.py
python src/paper2/run_movi.py 2              # MediaPipe on MoVi round F, PG1/PG2
python src/paper2/analyze_movi.py            # RQ2 against motion capture
python src/paper2/mixed_disagreement.py      # exploratory 2A
python src/run_rtm_jobs.py p2_3d             # second estimator
python src/paper2/make_figures.py && python src/paper2/fig_three_views.py
```

Run the commands from the repository root. Each script's docstring lists its options and outputs. MediaPipe runs skip outputs that already exist, so they can be restarted.

## Notes

- All bootstrap intervals use fixed seeds, so the analysis scripts regenerate the tables exactly from the same landmark files.
- Path columns in the result tables are relative to the repository root.
- No video frames are included. Figures that show people use frames with faces blurred and are produced only from the licensed data on your own machine.
