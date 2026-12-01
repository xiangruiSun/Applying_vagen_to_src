
## Surrogate (up to 300 episodes per cell)

### Surrogate: success rate (%)

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far | OOD mean | worst | gap (ID - OOD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 100 | 100 | 96 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 96 | 0 |
| untrained | 62 | 51 | 33 | 38 | 43 | 7 | 100 | 48 | 51 | 39 | 100 | 90 | 6 | 51 | 6 | 11 |
| untrained_rag | 100 |  | 97 | 100 |  | 99 | 100 | 100 | 100 | 99 | 100 | 99 | 99 | 99 | 97 | 1 |
| grpo_ambf_compact | 100 | 92 | 79 | 96 | 90 | 78 | 100 | 97 | 100 | 100 | 100 | 97 | 83 | 93 | 78 | 7 |
| grpo_ambf_rag | 100 |  | 95 | 100 |  | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 96 | 99 | 95 | 1 |
| sft_offset_none_narrow | 100 |  | 97 | 100 |  | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 97 | 0 |
| sft_offset_none_dr | 100 |  | 97 | 100 |  | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 97 | 0 |
| sft_pose_none_narrow | 100 |  | 95 | 100 |  | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 43 | 94 | 43 | 6 |
| sft_pose_none_dr | 100 |  | 97 | 100 |  | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99 | 100 | 97 | 0 |
| sft_pose_wm_dr | 100 |  | 97 | 100 |  | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 97 | 0 |

### Surrogate: model turns per successful episode

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 2.75 | 2.82 | 3.08 | 2.85 | 3.97 | 7.57 | 1.95 | 2.75 | 2.74 | 2.75 | 2.75 | 4.66 | 5.35 |
| untrained | 1.96 | 2.27 | 2.31 | 2.11 | 3.12 | 4.95 | 1.02 | 2.27 | 2.09 | 1.91 | 2.11 | 3.97 | 5.32 |
| untrained_rag | 2.01 |  | 2.54 | 2.27 |  | 5.42 | 1.80 | 3.11 | 2.04 | 2.01 | 1.98 | 3.84 | 5.01 |
| grpo_ambf_compact | 4.49 | 5.03 | 5.30 | 4.73 | 6.53 | 11.84 | 2.07 | 5.14 | 4.33 | 4.46 | 3.69 | 6.73 | 9.40 |
| grpo_ambf_rag | 4.77 |  | 5.81 | 4.96 |  | 11.17 | 2.04 | 5.11 | 4.65 | 4.55 | 3.83 | 6.72 | 9.28 |
| sft_offset_none_narrow | 2.73 |  | 3.02 | 2.89 |  | 5.75 | 2.68 | 2.73 | 2.74 | 2.74 | 2.73 | 4.04 | 5.21 |
| sft_offset_none_dr | 2.73 |  | 3.08 | 2.89 |  | 7.50 | 2.01 | 2.73 | 2.74 | 2.74 | 2.73 | 4.63 | 5.24 |
| sft_pose_none_narrow | 2.74 |  | 3.09 | 2.90 |  | 5.76 | 2.64 | 2.74 | 2.74 | 2.74 | 2.74 | 4.01 | 5.91 |
| sft_pose_none_dr | 2.79 |  | 3.12 | 2.91 |  | 6.68 | 2.01 | 2.78 | 2.78 | 2.80 | 2.79 | 4.66 | 5.27 |
| sft_pose_wm_dr | 2.73 |  | 3.07 | 2.90 |  | 7.52 | 1.95 | 2.73 | 2.75 | 2.73 | 2.73 | 4.63 | 5.24 |

### Surrogate: SPL (success weighted by turn efficiency, %)

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 99 | 98 | 94 | 99 | 100 | 100 | 100 | 99 | 99 | 99 | 99 | 99 | 100 |
| untrained | 61 | 50 | 32 | 38 | 43 | 7 | 100 | 47 | 51 | 39 | 99 | 89 | 6 |
| untrained_rag | 100 |  | 96 | 100 |  | 99 | 98 | 95 | 99 | 99 | 100 | 97 | 96 |
| grpo_ambf_compact | 68 | 55 | 48 | 64 | 64 | 56 | 96 | 56 | 71 | 69 | 78 | 71 | 47 |
| grpo_ambf_rag | 65 |  | 54 | 65 |  | 75 | 96 | 60 | 66 | 67 | 76 | 74 | 56 |
| sft_offset_none_narrow | 99 |  | 95 | 98 |  | 100 | 75 | 99 | 99 | 99 | 99 | 100 | 100 |
| sft_offset_none_dr | 99 |  | 94 | 98 |  | 100 | 97 | 99 | 99 | 99 | 99 | 99 | 100 |
| sft_pose_none_narrow | 99 |  | 91 | 98 |  | 100 | 76 | 99 | 99 | 99 | 99 | 99 | 38 |
| sft_pose_none_dr | 99 |  | 94 | 98 |  | 100 | 97 | 99 | 99 | 99 | 99 | 99 | 99 |
| sft_pose_wm_dr | 100 |  | 94 | 98 |  | 100 | 100 | 100 | 99 | 99 | 100 | 99 | 100 |

### Surrogate: episodes with the jaw closed away from the target (%)

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| untrained | 95 | 96 | 96 | 93 | 100 | 100 | 2 | 100 | 95 | 94 | 6 | 88 | 100 |
| untrained_rag | 95 |  | 97 | 95 |  | 100 | 78 | 100 | 95 | 95 | 95 | 100 | 100 |
| grpo_ambf_compact | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| grpo_ambf_rag | 100 |  | 100 | 100 |  | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| sft_offset_none_narrow | 0 |  | 7 | 0 |  | 41 | 0 | 0 | 0 | 0 | 0 | 31 | 15 |
| sft_offset_none_dr | 0 |  | 1 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sft_pose_none_narrow | 0 |  | 13 | 1 |  | 43 | 0 | 0 | 0 | 0 | 0 | 41 | 70 |
| sft_pose_none_dr | 0 |  | 0 | 0 |  | 5 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| sft_pose_wm_dr | 0 |  | 0 | 0 |  | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |

### Surrogate: state estimation accuracy (%), all six numbers within 0.5 mm / 1 deg

| policy | id | needle_x3 | start_jitter | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_pose_wm_dr | 96 | 94 | 98 | 98 | 95 | 96 | 0 | 92 | 89 | 77 | 94 |

### Surrogate: state estimation error, position (mm)

| policy | id | needle_x3 | start_jitter | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_pose_wm_dr | 0.04 | 0.07 | 0.03 | 0.04 | 0.04 | 0.04 | 0.82 | 0.03 | 0.04 | 0.08 | 0.08 |

### Surrogate: transition prediction accuracy (%), turns >= 2

| policy | id | needle_x3 | start_jitter | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_pose_wm_dr | 98 | 95 | 100 | 99 | 98 | 98 | 1 | 94 | 0 | 0 | 95 |

### Surrogate: transition prediction accuracy (%), all turns

| policy | id | needle_x3 | start_jitter | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_pose_wm_dr | 62 | 66 | 65 | 86 | 48 | 62 | 0 | 60 | 0 | 0 | 93 |

### Surrogate: prediction consistent with own perception and action (%)

| policy | id | needle_x3 | start_jitter | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_pose_wm_dr | 100 | 100 | 100 | 99 | 100 | 100 | 100 | 100 | 100 | 99 | 99 |

### Surrogate: action cancels the stated offset (%)

| policy | id | needle_x3 | start_jitter | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_pose_wm_dr | 100 | 100 | 100 | 97 | 98 | 100 | 100 | 100 | 100 | 99 | 100 |

## AMBF (up to 50 episodes per cell)

### AMBF: success rate (%)

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | OOD mean | worst | gap (ID - OOD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 100 | 100 | 94 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99 | 94 | 1 |
| grpo_ambf_compact | 100 |  | 93 |  |  |  |  |  |  |  |  | 90 | 92 | 90 | 8 |
| grpo_ambf_rag | 97 |  | 93 |  |  |  |  |  |  |  |  | 100 | 97 | 93 | 0 |
| sft_offset_none_dr | 100 |  | 100 |  |  |  |  |  |  |  |  | 100 | 100 | 100 | 0 |
| sft_pose_wm_dr | 100 |  | 100 |  |  |  |  |  |  |  |  | 100 | 100 | 100 | 0 |

### AMBF: model turns per successful episode

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 2.74 | 2.86 | 3.21 | 2.86 | 3.90 | 7.44 | 2.00 | 2.74 | 2.74 | 2.74 | 2.74 | 4.76 |
| grpo_ambf_compact | 4.70 |  | 5.29 |  |  |  |  |  |  |  |  | 7.48 |
| grpo_ambf_rag | 5.24 |  | 5.82 |  |  |  |  |  |  |  |  | 7.37 |
| sft_offset_none_dr | 2.70 |  | 3.23 |  |  |  |  |  |  |  |  | 4.77 |
| sft_pose_wm_dr | 2.70 |  | 3.30 |  |  |  |  |  |  |  |  | 4.77 |

### AMBF: SPL (success weighted by turn efficiency, %)

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 98 | 96 | 90 | 97 | 100 | 99 | 94 | 99 | 99 | 99 | 99 | 95 |
| grpo_ambf_compact | 64 |  | 56 |  |  |  |  |  |  |  |  | 59 |
| grpo_ambf_rag | 56 |  | 51 |  |  |  |  |  |  |  |  | 67 |
| sft_offset_none_dr | 98 |  | 94 |  |  |  |  |  |  |  |  | 94 |
| sft_pose_wm_dr | 100 |  | 93 |  |  |  |  |  |  |  |  | 95 |

### AMBF: episodes with the jaw closed away from the target (%)

| policy | id | needle_x2 | needle_x3 | start_jitter | limit_12_18 | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 0 |
| grpo_ambf_compact | 100 |  | 100 |  |  |  |  |  |  |  |  | 100 |
| grpo_ambf_rag | 100 |  | 100 |  |  |  |  |  |  |  |  | 100 |
| sft_offset_none_dr | 0 |  | 0 |  |  |  |  |  |  |  |  | 0 |
| sft_pose_wm_dr | 0 |  | 0 |  |  |  |  |  |  |  |  | 0 |

### AMBF: state estimation accuracy (%), all six numbers within 0.5 mm / 1 deg

| policy | id | needle_x3 | combined |
|---|---|---|---|
| sft_pose_wm_dr | 99 | 96 | 78 |

### AMBF: state estimation error, position (mm)

| policy | id | needle_x3 | combined |
|---|---|---|---|
| sft_pose_wm_dr | 0.03 | 0.07 | 0.06 |

### AMBF: transition prediction accuracy (%), turns >= 2

| policy | id | needle_x3 | combined |
|---|---|---|---|
| sft_pose_wm_dr | 100 | 99 | 0 |

### AMBF: transition prediction accuracy (%), all turns

| policy | id | needle_x3 | combined |
|---|---|---|---|
| sft_pose_wm_dr | 63 | 69 | 0 |

### AMBF: prediction consistent with own perception and action (%)

| policy | id | needle_x3 | combined |
|---|---|---|---|
| sft_pose_wm_dr | 100 | 100 | 99 |

### AMBF: action cancels the stated offset (%)

| policy | id | needle_x3 | combined |
|---|---|---|---|
| sft_pose_wm_dr | 99 | 100 | 99 |
