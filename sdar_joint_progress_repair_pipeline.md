# SDAR Joint Progress-Repair Pipeline

這份文件描述的是 **目前主線版本** 的方法，不是舊版的 periodic remask，也不是早期把 denoising 和 remasking 拆成兩步的做法。

目標只有一個：

> 讓 training、rollout、與 eval 使用同一種「單步決定下一個 state」的 progress-repair 解碼介面。

---

## 1. 核心想法

目前每一步 action 都同時決定三件事：

- 哪些 masked token 要 `commit / unmask`
- 哪些 visible token 要 `remask / rollback`
- 哪些 token 維持原狀 `keep`

也就是：

- 不是先 denoise 一次
- 再另外跑一次 remask
- 而是 **同一次 model forward 直接決定下一個 state**

這和舊版最大的差別是：

1. decision interface 統一
2. SFT 和 RL 學的是同一個 action semantics
3. eval 端也可以直接對齊這個 joint transition

---

## 2. 單步解碼規則

參考實作：

- [Models/SDAR-1.7B-Chat-/modeling_sdar.py](/work/leotsia0416/projects/SDAR/Models/SDAR-1.7B-Chat-/modeling_sdar.py)
- [evaluation/opencompass/opencompass/models/lmdeploy_gap_remask_patch.py](/work/leotsia0416/projects/SDAR/evaluation/opencompass/opencompass/models/lmdeploy_gap_remask_patch.py)

### 2.1 Commit side

對目前 state 中仍 masked 的位置：

1. 找出最前面的 masked frontier block
2. 只在 `commit_window_blocks` 範圍內選 commit candidates
3. 先套 `commit_threshold`
4. 如果通過 threshold 的候選為空，退回全部 commit candidates
5. 再依 `commit_budget_tokens` 選出這一步要 reveal 的 token
6. 若 `policy_temperature > 0`，用 tempered sampling
7. 否則用 top-score / greedy

### 2.2 Repair side

對目前已 visible 的答案 token：

1. 只看最近的 `repair_window_blocks`
2. 用 `gap_remask_head` 輸出的 repair score 判斷是否 abnormal
3. 套 `repair_threshold`
4. 只從通過 threshold 的 visible tokens 中選 repair candidates
5. repair 數量受三個條件共同限制：
   - `max_repair_tokens`
   - 通過 threshold 的候選數
   - `selected_commits - net_growth_tokens`

這個限制保證：

> 每一步都至少淨增長 `net_growth_tokens`

### 2.3 最終 transition

當步的 next state 由下面規則決定：

- `reveal_mask = 這一步 commit 的 token`
- `remask_mask = 這一步 rollback 的 token`
- `remask_mask &= ~reveal_mask`

因此 reveal 和 remask 不會撞在同一個 token 上。

---

## 3. 這版和舊版的差異

### 舊版

- denoising 和 remasking 分兩個步驟
- remask 常是 interval-based heuristic
- reward 也可能綁在 base / commit-only branch
- training 與 inference 的 action semantics 不一致

### 現版

- 單次 forward 決定 joint action
- dual-threshold controller
- progress 和 repair 共用同一步 state transition
- SFT、RL、LMDeploy eval 都往同一個 decode rule 對齊

---

## 4. SFT / Warmup 目標

目前 SFT 改成 `joint_transition` supervision。

相關檔案：

- [Models/SDAR-1.7B-Chat-/modeling_sdar.py](/work/leotsia0416/projects/SDAR/Models/SDAR-1.7B-Chat-/modeling_sdar.py)
- [script/experiments/submit_training_joint_sft_warmup.sh](/work/leotsia0416/projects/SDAR/script/experiments/submit_training_joint_sft_warmup.sh)

### 4.1 SFT 在學什麼

SFT 不再只是訓練一個獨立的 remask score head 去看「哪些位置該遮回去」。

現在它學的是：

- 這一步哪些 masked positions 屬於 commit window
- 這一步哪些 visible positions 屬於 repair window
- 同一步 transition 下的 commit / remask supervision

### 4.2 SFT 的 supervision 單位

一個 training sample 不是在學：

- 全序列未來哪些 token 終究會被 reveal

而是在學：

> 給定當前 state，這一步 joint action 應該怎麼把 state 推到下一步

也就是 step-level supervision，而不是 only-remask binary probe。

### 4.3 為什麼要這樣改

如果 warmup 還停留在舊介面：

- RL 會先花力氣重學 action interface
- 而不是直接優化 correction policy

所以現在的 SFT 角色是：

> 先把 joint progress-repair 介面學會，再交給 RL 去做 policy refinement

---

## 5. RL / GRPO 目標

目前 RL 方向是 group-based multibranch rollout，而不是舊的 base-branch repair advantage。

關鍵設定出現在：

- [script/training.sh](/work/leotsia0416/projects/SDAR/script/training.sh)
- [Models/SDAR-1.7B-Chat-/configuration_sdar.py](/work/leotsia0416/projects/SDAR/Models/SDAR-1.7B-Chat-/configuration_sdar.py)
- [Models/SDAR-1.7B-Chat-/modeling_sdar.py](/work/leotsia0416/projects/SDAR/Models/SDAR-1.7B-Chat-/modeling_sdar.py)

### 5.1 目前 RL 的方向

- `gap_grpo_joint_progress_repair = true`
- `gap_grpo_num_samples = N`
- 從同一個 parent state rollout 多條 stochastic branches
- 每條 branch 都是多步 action 組成，不是 only same-state one-step perturbation

### 5.2 Advantage 幾何

目前主線不是：

- `R(repair_i) - R(base_commit_only)`

而是更接近：

> 同一組 branch 內做 group comparison / normalized GRPO

這樣可以避免 reward 被固定 baseline branch 綁死。

### 5.3 為什麼不再保留 base branch

早期 `commit-only/base branch` 的問題是：

- reward 很容易被 baseline 幾何主導
- 多 branch 雖然形式上存在，學到的仍像在做對 baseline 的微小修補

現在改成 no-base multibranch 的原因是：

> 讓 policy 直接比較多條完整 rollout，而不是只比較「修不修 base branch」

---

## 6. 目前的主要控制參數

### 解碼相關

- `commit_threshold`
- `repair_threshold`
- `commit_window_blocks`
- `commit_budget_tokens`
- `repair_window_blocks`
- `max_repair_tokens`
- `net_growth_tokens`
- `policy_temperature`

### SFT 相關

- `gap_remask_supervision = joint_transition`

### RL 相關

- `gap_grpo_joint_progress_repair`
- `gap_grpo_num_samples`
- `gap_grpo_commit_window_blocks`
- `gap_grpo_commit_budget_tokens`
- `gap_grpo_repair_window_blocks`
- `gap_grpo_max_repair_tokens`
- `gap_grpo_net_growth_tokens`
- `gap_grpo_rollout_temperature`

---

## 7. Eval 對齊原則

目前 LMDeploy 路徑已改成和 training 對齊的 joint decode。

相關檔案：

- [evaluation/opencompass/opencompass/models/lmdeploy_gap_remask_patch.py](/work/leotsia0416/projects/SDAR/evaluation/opencompass/opencompass/models/lmdeploy_gap_remask_patch.py)
- [evaluation/opencompass/opencompass/models/lmdeploy_gap_remask.py](/work/leotsia0416/projects/SDAR/evaluation/opencompass/opencompass/models/lmdeploy_gap_remask.py)
- [evaluation/opencompass/configs/eval_sdar_lmdeploy_gap_remask.py](/work/leotsia0416/projects/SDAR/evaluation/opencompass/configs/eval_sdar_lmdeploy_gap_remask.py)
- [script/experiments/run_lmdeploy_gap_remask_gsm8k_bs1.sh](/work/leotsia0416/projects/SDAR/script/experiments/run_lmdeploy_gap_remask_gsm8k_bs1.sh)

eval 端現在的原則是：

- 不再使用舊的 `interval remask`
- 不再依賴 `max tokens per block` 這種舊 heuristic
- 直接使用 joint progress-repair decode rule

預設 deterministic eval：

- `policy_temperature = 0.0`
- `temperature = 0.0`
- top-k / top-p 關閉成 greedy 型設定

如果要做 RL rollout 或 branch exploration，才把 temperature 打開。

---

## 8. 這個方法的差異性在哪

目前和 Remedi 最接近的地方是：

- correction 被做成 learned policy
- action 是 state-dependent 的
- RL 也用 group comparison 的思路

但這條線的差異性仍然在：

1. **SDAR blockwise progress 約束還在**
2. **commit 與 repair 是 dual-control**
3. **net growth constraint 明確存在**
4. **decode 不只是固定 schedule correction**

因此這條方法比較準確的描述是：

> 在 SDAR blockwise progressive decoding 上，加入 joint progress-repair controller，並以對齊 action semantics 的 SFT + multibranch GRPO 進行訓練。

---

## 9. 現在不再建議的舊設計

下面這些設計現在都不建議再當主線：

- denoising / remasking 分兩步
- periodic remask interval
- base branch 對照式 reward 幾何
- 只訓練 remask head，但 RL 學另一套 action
- eval 端還在跑舊 decode heuristic

---

## 10. 一句話總結

目前這條方法不是「先生成，再局部修補」。

而是：

> 每一步都把生成與修補視為同一個 joint state transition，並讓 SFT、RL、與 eval 都學同一套 progress-repair policy。
