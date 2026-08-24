# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/language-modeling/run_clm.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, Optional, Union

import torch
from transformers.training_args import _convert_str_dict
from typing_extensions import Self

from ..extras.constants import AttentionFunction, EngineName, QuantizationMethod, RopeScaling


@dataclass
class BaseModelArguments:
    r"""Arguments pertaining to the model."""

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to model weights or an identifier from huggingface.co/models or modelscope.cn/models."
        },
    )
    model_code_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Canonical local directory containing trusted model Python code. "
                "When set, model_name_or_path supplies weights only."
            )
        },
    )
    adapter_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to the adapter weight or identifier from huggingface.co/models. "
                "Use commas to separate multiple adapters."
            )
        },
    )
    adapter_folder: Optional[str] = field(
        default=None,
        metadata={"help": "The folder containing the adapter weights to load."},
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where to store the pre-trained models downloaded from huggingface.co or modelscope.cn."},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether or not to use one of the fast tokenizer (backed by the tokenizers library)."},
    )
    resize_vocab: bool = field(
        default=False,
        metadata={"help": "Whether or not to resize the tokenizer vocab and the embedding layers."},
    )
    split_special_tokens: bool = field(
        default=False,
        metadata={"help": "Whether or not the special tokens should be split during the tokenization process."},
    )
    add_tokens: Optional[str] = field(
        default=None,
        metadata={
            "help": "Non-special tokens to be added into the tokenizer. Use commas to separate multiple tokens."
        },
    )
    add_special_tokens: Optional[str] = field(
        default=None,
        metadata={"help": "Special tokens to be added into the tokenizer. Use commas to separate multiple tokens."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    low_cpu_mem_usage: bool = field(
        default=True,
        metadata={"help": "Whether or not to use memory-efficient model loading."},
    )
    rope_scaling: Optional[RopeScaling] = field(
        default=None,
        metadata={"help": "Which scaling strategy should be adopted for the RoPE embeddings."},
    )
    flash_attn: AttentionFunction = field(
        default=AttentionFunction.AUTO,
        metadata={"help": "Enable FlashAttention for faster training and inference."},
    )
    shift_attn: bool = field(
        default=False,
        metadata={"help": "Enable shift short attention (S^2-Attn) proposed by LongLoRA."},
    )
    mixture_of_depths: Optional[Literal["convert", "load"]] = field(
        default=None,
        metadata={"help": "Convert the model to mixture-of-depths (MoD) or load the MoD model."},
    )
    use_unsloth: bool = field(
        default=False,
        metadata={"help": "Whether or not to use unsloth's optimization for the LoRA training."},
    )
    use_unsloth_gc: bool = field(
        default=False,
        metadata={"help": "Whether or not to use unsloth's gradient checkpointing (no need to install unsloth)."},
    )
    enable_liger_kernel: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable liger kernel for faster training."},
    )
    moe_aux_loss_coef: Optional[float] = field(
        default=None,
        metadata={"help": "Coefficient of the auxiliary router loss in mixture-of-experts model."},
    )
    disable_gradient_checkpointing: bool = field(
        default=False,
        metadata={"help": "Whether or not to disable gradient checkpointing."},
    )
    use_reentrant_gc: bool = field(
        default=True,
        metadata={"help": "Whether or not to use reentrant gradient checkpointing."},
    )
    upcast_layernorm: bool = field(
        default=False,
        metadata={"help": "Whether or not to upcast the layernorm weights in fp32."},
    )
    upcast_lmhead_output: bool = field(
        default=False,
        metadata={"help": "Whether or not to upcast the output of lm_head in fp32."},
    )
    train_from_scratch: bool = field(
        default=False,
        metadata={"help": "Whether or not to randomly initialize the model weights."},
    )
    infer_backend: EngineName = field(
        default=EngineName.HF,
        metadata={"help": "Backend engine used at inference."},
    )
    offload_folder: str = field(
        default="offload",
        metadata={"help": "Path to offload model weights."},
    )
    use_cache: bool = field(
        default=True,
        metadata={"help": "Whether or not to use KV cache in generation."},
    )
    infer_dtype: Literal["auto", "float16", "bfloat16", "float32"] = field(
        default="auto",
        metadata={"help": "Data type for model weights and activations at inference."},
    )
    hf_hub_token: Optional[str] = field(
        default=None,
        metadata={"help": "Auth token to log in with Hugging Face Hub."},
    )
    ms_hub_token: Optional[str] = field(
        default=None,
        metadata={"help": "Auth token to log in with ModelScope Hub."},
    )
    om_hub_token: Optional[str] = field(
        default=None,
        metadata={"help": "Auth token to log in with Modelers Hub."},
    )
    print_param_status: bool = field(
        default=False,
        metadata={"help": "For debugging purposes, print the status of the parameters in the model."},
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Whether to trust the execution of code from datasets/models defined on the Hub or not."},
    )
    gap_enable: bool = field(
        default=False,
        metadata={"help": "Enable GAP/remask teacher-forced rollout training for SDAR models."},
    )
    gap_training_mode: Optional[Literal["remask", "puma"]] = field(
        default=None,
        metadata={"help": "Training objective variant for GAP: remask novelty or pure PUMA-style teacher-forced rollout."},
    )
    gap_puma_streaming: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether to keep a streaming teacher-forced chain buffer when GAP training mode is PUMA."},
    )
    gap_rollout_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Number of rollout denoising steps before GAP projection. Defaults to block_size."},
    )
    gap_rollout_strategy: Optional[Literal["sequential", "low_confidence_static", "low_confidence_dynamic"]] = field(
        default=None,
        metadata={"help": "Token reveal strategy used during GAP teacher-forced rollout."},
    )
    gap_rollout_confidence_threshold: Optional[float] = field(
        default=None,
        metadata={"help": "Confidence threshold for dynamic GAP rollout token reveal."},
    )
    gap_rollout_scope: Optional[Literal["all", "frontier_block"]] = field(
        default=None,
        metadata={"help": "Scope of tokens eligible for GAP rollout reveals during training."},
    )
    gap_reveal_ratio: Optional[float] = field(
        default=None,
        metadata={"help": "Fraction of masked tokens selected as GAP remask candidates."},
    )
    gap_min_reveal_tokens: Optional[int] = field(
        default=None,
        metadata={"help": "Minimum number of candidate tokens selected per sample in GAP remask training."},
    )
    gap_remask_threshold: Optional[float] = field(
        default=None,
        metadata={"help": "Sigmoid threshold used to turn GAP remask logits into remask decisions."},
    )
    gap_remask_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Loss weight applied to the GAP remask classification loss."},
    )
    gap_global_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Auxiliary diffusion loss weight applied to masked targets outside the frontier scope."},
    )
    gap_diffusion_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Global weight applied to the main GAP diffusion cross-entropy loss."},
    )
    gap_remask_default_p_mask: Optional[float] = field(
        default=None,
        metadata={"help": "Fallback p_mask assigned to projected GAP remask tokens."},
    )
    gap_remask_scope: Optional[Literal["all", "frontier_block"]] = field(
        default=None,
        metadata={"help": "Scope of tokens eligible for GAP remask candidate selection during training."},
    )
    gap_loss_scope: Optional[Literal["all", "frontier_block"]] = field(
        default=None,
        metadata={"help": "Legacy scope selector for auxiliary GAP diffusion losses."},
    )
    gap_noisy_context_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Legacy auxiliary loss weight on noisy-context GAP targets."},
    )
    gap_projected_aux_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Legacy auxiliary loss weight on projected GAP states."},
    )
    gap_remask_stage_mode: Optional[str] = field(
        default=None,
        metadata={"help": "Legacy GAP remask stage mode flag kept for backward-compatible config parsing."},
    )
    gap_remask_supervision: Optional[str] = field(
        default=None,
        metadata={"help": "Legacy GAP remask supervision mode kept for backward-compatible config parsing."},
    )
    gap_remask_adv_warmup_ratio: Optional[float] = field(
        default=None,
        metadata={"help": "Legacy GAP remask advantage warmup ratio kept for backward-compatible config parsing."},
    )
    gap_remask_adv_max_candidates: Optional[int] = field(
        default=None,
        metadata={"help": "Legacy cap on GAP remask advantage candidates kept for backward-compatible config parsing."},
    )
    gap_curriculum_enable: Optional[bool] = field(
        default=None,
        metadata={"help": "Legacy GAP curriculum flag kept for backward-compatible config parsing."},
    )
    gap_curriculum_warmup_ratio: Optional[float] = field(
        default=None,
        metadata={"help": "Legacy GAP curriculum warmup ratio kept for backward-compatible config parsing."},
    )
    gap_curriculum_min_coupling: Optional[float] = field(
        default=None,
        metadata={"help": "Legacy GAP curriculum minimum coupling kept for backward-compatible config parsing."},
    )
    gap_grpo_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Loss weight applied to the GAP remask GRPO objective."},
    )
    gap_grpo_num_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Number of remask action samples drawn per state for GAP GRPO."},
    )
    gap_grpo_num_parents: Optional[int] = field(
        default=None,
        metadata={"help": "Number of parent rollouts sampled per state before sampling remask-action branches for GAP GRPO."},
    )
    gap_grpo_action_granularity: Optional[str] = field(
        default=None,
        metadata={"help": "Action space used by GAP GRPO, such as threshold, block_topk, or rollback_depth."},
    )
    gap_grpo_min_visible_blocks: Optional[int] = field(
        default=None,
        metadata={"help": "Minimum number of generated answer blocks before GAP GRPO may start rollback/remask branching."},
    )
    gap_grpo_fixed_visible_blocks: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether GAP GRPO should keep the visible prefix length fixed when sampling same-state parent branches."},
    )
    gap_grpo_candidate_window_blocks: Optional[int] = field(
        default=None,
        metadata={"help": "Number of generated answer blocks exposed as rollback candidates for GAP GRPO branching."},
    )
    gap_grpo_anchor_bias_power: Optional[float] = field(
        default=None,
        metadata={"help": "Power-law bias applied when sampling GAP GRPO anchors. Values > 1.0 bias anchors earlier in the answer."},
    )
    gap_grpo_diverse_rollbacks: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether GAP GRPO should spread rollback branches across the candidate window instead of only taking the top-salience blocks."},
    )
    gap_grpo_clip_eps: Optional[float] = field(
        default=None,
        metadata={"help": "Clipping epsilon used by the PPO-style GAP GRPO objective."},
    )
    gap_grpo_entropy_coef: Optional[float] = field(
        default=None,
        metadata={"help": "Entropy regularization coefficient used by the GAP GRPO objective."},
    )
    gap_grpo_remask_penalty: Optional[float] = field(
        default=None,
        metadata={"help": "Penalty coefficient applied to remask rate inside the GAP GRPO reward."},
    )
    gap_grpo_advantage_eps: Optional[float] = field(
        default=None,
        metadata={"help": "Numerical stabilizer used when normalizing GAP GRPO rewards into advantages."},
    )
    gap_grpo_value_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Loss weight for the GAP GRPO diffusion value head."},
    )
    gap_grpo_value_baseline_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Blend weight for using the GAP GRPO value head as an advantage baseline."},
    )
    gap_grpo_use_baseline_branch: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether GAP GRPO should include a no-remask baseline branch when computing reward gains and debug outputs."},
    )
    gap_grpo_advantage_mode: Optional[Literal["shared", "separate"]] = field(
        default=None,
        metadata={"help": "Use one shared advantage for both actions, or separate denoising and KEEP-relative remasking advantages."},
    )
    gap_grpo_two_advantage: Optional[bool] = field(
        default=None,
        metadata={"help": "Deprecated alias: true selects separate advantage mode and false selects shared mode."},
    )
    gap_grpo_sample_prob_eps: Optional[float] = field(
        default=None,
        metadata={"help": "Probability clamp used before sampling GAP GRPO Bernoulli remask actions."},
    )
    gap_grpo_dense_reward_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Weight applied to the dense future-diffusion shaping reward inside GAP GRPO."},
    )
    gap_grpo_terminal_reward_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Weight applied to the terminal final-answer correctness reward inside GAP GRPO."},
    )
    gap_grpo_format_reward_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Weight applied to the terminal output-format reward inside GAP GRPO."},
    )
    gap_grpo_mixed_terminal_filter: Optional[bool] = field(
        default=None,
        metadata={"help": "If enabled, update GAP GRPO only on groups with both correct and incorrect terminal branches."},
    )
    gap_grpo_correct_threshold: Optional[float] = field(
        default=None,
        metadata={"help": "Terminal reward threshold used to count a GAP GRPO branch as correct for mixed-group filtering."},
    )
    gap_grpo_min_correct_count: Optional[int] = field(
        default=None,
        metadata={"help": "Minimum number of correct terminal branches required for a GAP GRPO group to be kept."},
    )
    gap_grpo_max_correct_count: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum number of correct terminal branches allowed for a GAP GRPO group. Negative means branch_count - 1."},
    )
    gap_grpo_rollout_temperature: Optional[float] = field(
        default=None,
        metadata={"help": "Temperature for stochastic sampling during GAP GRPO terminal rollouts. 0 = greedy argmax."},
    )
    gap_grpo_initial_rollout_temperature: Optional[float] = field(
        default=None,
        metadata={"help": "Temperature for stochastic sampling while building the initial GAP GRPO generated window. 0 = greedy argmax."},
    )
    gap_grpo_rollout_top_k: Optional[int] = field(
        default=None,
        metadata={"help": "Top-k truncation used for stochastic GAP GRPO proposal sampling. 0 disables top-k truncation."},
    )
    gap_rollback_max_blocks: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum rollback depth in answer blocks considered by rollback-depth GAP GRPO."},
    )
    gap_rollback_age_threshold_slope: Optional[float] = field(
        default=None,
        metadata={"help": "Slope controlling how rollback eligibility changes with block age for rollback-depth GAP GRPO."},
    )
    gap_rollback_token_cost: Optional[float] = field(
        default=None,
        metadata={"help": "Per-token rollback cost used when scoring rollback-depth GAP GRPO actions."},
    )
    gap_rollback_depth_cost: Optional[float] = field(
        default=None,
        metadata={"help": "Additional cost applied to deeper rollback actions in rollback-depth GAP GRPO."},
    )
    gap_rollback_churn_cost: Optional[float] = field(
        default=None,
        metadata={"help": "Penalty applied to rollback actions that cause excessive remask churn."},
    )
    gap_grpo_rollout_top_p: Optional[float] = field(
        default=None,
        metadata={"help": "Top-p truncation used for stochastic GAP GRPO proposal sampling. 1.0 disables top-p truncation."},
    )
    gap_grpo_terminal_rollout_strategy: Optional[Literal["sequential", "low_confidence_static", "low_confidence_dynamic"]] = field(
        default=None,
        metadata={"help": "Reveal strategy used only for terminal GAP GRPO rollouts after the teacher-forced frontier state is prepared."},
    )
    gap_grpo_terminal_rollout_scope: Optional[Literal["all", "frontier_block"]] = field(
        default=None,
        metadata={"help": "Reveal scope used only for terminal GAP GRPO rollouts after the teacher-forced frontier state is prepared."},
    )
    gap_grpo_kl_coef: Optional[float] = field(
        default=None,
        metadata={"help": "Coefficient of the reference-policy KL penalty applied during GAP GRPO training."},
    )
    gap_grpo_ref_model_path: Optional[str] = field(
        default=None,
        metadata={"help": "Reference model path used to compute the GAP GRPO KL anchor."},
    )
    gap_grpo_sft_ce_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Weight of the clean supervised causal cross-entropy anchor used alongside GAP GRPO."},
    )
    gap_grpo_denoising_policy_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Optional weight for the GAP GRPO denoising-policy objective."},
    )
    gap_grpo_branch_debug_interval: Optional[int] = field(
        default=None,
        metadata={"help": "Print a compact GAP GRPO branch snapshot every N optimizer steps on rank 0. Disabled when unset or <= 0."},
    )
    gap_grpo_branch_debug_once: Optional[bool] = field(
        default=None,
        metadata={"help": "When enabled, print only the first GAP GRPO branch debug snapshot."},
    )
    gap_grpo_branch_debug_max_examples: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum number of batch examples included in each GAP GRPO branch debug snapshot."},
    )
    gap_grpo_branch_debug_max_branches: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum number of sampled branches shown per example in each GAP GRPO debug snapshot."},
    )
    gap_grpo_branch_debug_max_chars: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum number of characters kept per decoded text in GAP GRPO branch debug snapshots."},
    )
    gap_vgr_enable: Optional[bool] = field(
        default=None,
        metadata={"help": "Enable paper-faithful VGR. False preserves the legacy DRPO/GRPO path."},
    )
    gap_vgr_credit_mode: Optional[Literal["legacy", "paper_outcome", "paper_vgr"]] = field(
        default=None,
        metadata={"help": "Explicit revision-credit semantics; legacy never reinterprets old value-head options."},
    )
    gap_vgr_experiment_mode: Optional[Literal["outcome_single", "outcome_multi", "immediate_value_multi", "delayed_value_multi"]] = field(
        default=None,
        metadata={"help": "Controlled VGR experiment mode."},
    )
    gap_vgr_training_stage: Optional[Literal["joint", "value_only", "remask_only"]] = field(
        default=None,
        metadata={"help": "Train all VGR components jointly, only the state-value critic, or only the remask policy."},
    )
    gap_vgr_alpha_max: Optional[float] = field(default=None, metadata={"help": "Maximum delayed-value credit coefficient."})
    gap_vgr_q0: Optional[int] = field(default=None, metadata={"help": "Optimizer step before which alpha is zero."})
    gap_vgr_q1: Optional[int] = field(default=None, metadata={"help": "Optimizer step at which the linear alpha ramp saturates."})
    gap_vgr_value_loss_weight: Optional[float] = field(default=None, metadata={"help": "Weight for VGR critic BCE L_v."})
    gap_vgr_value_pos_weight_max: Optional[float] = field(
        default=None,
        metadata={"help": "Maximum dynamic positive-class weight for terminal-correct VGR critic states."},
    )
    gap_vgr_denoise_loss_weight: Optional[float] = field(default=None, metadata={"help": "Weight for outcome policy-gradient L_d."})
    gap_vgr_revision_loss_weight: Optional[float] = field(default=None, metadata={"help": "Weight for revision-policy L_r."})
    gap_vgr_revision_cost_weight: Optional[float] = field(default=None, metadata={"help": "Lambda multiplying normalized revision cost outside outcome normalization."})
    gap_vgr_value_credit_scope: Optional[Literal["joint_action", "remask_only"]] = field(
        default=None,
        metadata={"help": "Whether alpha*A_v weights the full Bernoulli action or only executed remask bits."},
    )
    gap_vgr_value_pooling: Optional[Literal["mean_visible_answer"]] = field(
        default=None,
        metadata={"help": "Detached backbone pooling used by the state-value critic."},
    )
    gap_vgr_value_mlp_size: Optional[int] = field(default=None, metadata={"help": "Hidden width of the VGR state-value MLP."})
    gap_vgr_max_critic_states_per_branch: Optional[int] = field(
        default=None,
        metadata={"help": "Uniform per-branch cap for online critic states."},
    )
    gap_vgr_critic_denoise_stride: Optional[int] = field(
        default=None,
        metadata={"help": "Store one online critic feature every N denoising checkpoints."},
    )
    gap_vgr_rollout_gen_length: Optional[int] = field(
        default=None,
        metadata={"help": "Number of answer tokens generated by each VGR terminal rollout."},
    )
    gap_vgr_max_policy_records_per_branch: Optional[int] = field(
        default=None,
        metadata={"help": "Uniform per-branch cap for full-backbone denoising-policy replay records. Zero keeps all records."},
    )
    gap_vgr_policy_replay_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Number of VGR denoising-policy replay records evaluated in one backbone batch."},
    )

    def __post_init__(self):
        if self.model_name_or_path is None:
            raise ValueError("Please provide `model_name_or_path`.")

        if self.split_special_tokens and self.use_fast_tokenizer:
            raise ValueError("`split_special_tokens` is only supported for slow tokenizers.")

        if self.adapter_name_or_path is not None:  # support merging multiple lora weights
            self.adapter_name_or_path = [path.strip() for path in self.adapter_name_or_path.split(",")]

        if self.add_tokens is not None:  # support multiple tokens
            self.add_tokens = [token.strip() for token in self.add_tokens.split(",")]

        if self.add_special_tokens is not None:  # support multiple special tokens
            self.add_special_tokens = [token.strip() for token in self.add_special_tokens.split(",")]


@dataclass
class QuantizationArguments:
    r"""Arguments pertaining to the quantization method."""

    quantization_method: QuantizationMethod = field(
        default=QuantizationMethod.BNB,
        metadata={"help": "Quantization method to use for on-the-fly quantization."},
    )
    quantization_bit: Optional[int] = field(
        default=None,
        metadata={"help": "The number of bits to quantize the model using on-the-fly quantization."},
    )
    quantization_type: Literal["fp4", "nf4"] = field(
        default="nf4",
        metadata={"help": "Quantization data type to use in bitsandbytes int4 training."},
    )
    double_quantization: bool = field(
        default=True,
        metadata={"help": "Whether or not to use double quantization in bitsandbytes int4 training."},
    )
    quantization_device_map: Optional[Literal["auto"]] = field(
        default=None,
        metadata={"help": "Device map used to infer the 4-bit quantized model, needs bitsandbytes>=0.43.0."},
    )


@dataclass
class ProcessorArguments:
    r"""Arguments pertaining to the image processor."""

    image_max_pixels: int = field(
        default=768 * 768,
        metadata={"help": "The maximum number of pixels of image inputs."},
    )
    image_min_pixels: int = field(
        default=32 * 32,
        metadata={"help": "The minimum number of pixels of image inputs."},
    )
    image_do_pan_and_scan: bool = field(
        default=False,
        metadata={"help": "Use pan and scan to process image for gemma3."},
    )
    crop_to_patches: bool = field(
        default=False,
        metadata={"help": "Whether to crop the image to patches for internvl."},
    )
    video_max_pixels: int = field(
        default=256 * 256,
        metadata={"help": "The maximum number of pixels of video inputs."},
    )
    video_min_pixels: int = field(
        default=16 * 16,
        metadata={"help": "The minimum number of pixels of video inputs."},
    )
    video_fps: float = field(
        default=2.0,
        metadata={"help": "The frames to sample per second for video inputs."},
    )
    video_maxlen: int = field(
        default=128,
        metadata={"help": "The maximum number of sampled frames for video inputs."},
    )
    use_audio_in_video: bool = field(
        default=False,
        metadata={"help": "Whether or not to use audio in video inputs."},
    )
    audio_sampling_rate: int = field(
        default=16000,
        metadata={"help": "The sampling rate of audio inputs."},
    )

    def __post_init__(self):
        if self.image_max_pixels < self.image_min_pixels:
            raise ValueError("`image_max_pixels` cannot be smaller than `image_min_pixels`.")

        if self.video_max_pixels < self.video_min_pixels:
            raise ValueError("`video_max_pixels` cannot be smaller than `video_min_pixels`.")


@dataclass
class ExportArguments:
    r"""Arguments pertaining to the model export."""

    export_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the directory to save the exported model."},
    )
    export_size: int = field(
        default=5,
        metadata={"help": "The file shard size (in GB) of the exported model."},
    )
    export_device: Literal["cpu", "auto"] = field(
        default="cpu",
        metadata={"help": "The device used in model export, use `auto` to accelerate exporting."},
    )
    export_quantization_bit: Optional[int] = field(
        default=None,
        metadata={"help": "The number of bits to quantize the exported model."},
    )
    export_quantization_dataset: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the dataset or dataset name to use in quantizing the exported model."},
    )
    export_quantization_nsamples: int = field(
        default=128,
        metadata={"help": "The number of samples used for quantization."},
    )
    export_quantization_maxlen: int = field(
        default=1024,
        metadata={"help": "The maximum length of the model inputs used for quantization."},
    )
    export_legacy_format: bool = field(
        default=False,
        metadata={"help": "Whether or not to save the `.bin` files instead of `.safetensors`."},
    )
    export_hub_model_id: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the repository if push the model to the Hugging Face hub."},
    )

    def __post_init__(self):
        if self.export_quantization_bit is not None and self.export_quantization_dataset is None:
            raise ValueError("Quantization dataset is necessary for exporting.")


@dataclass
class VllmArguments:
    r"""Arguments pertaining to the vLLM worker."""

    vllm_maxlen: int = field(
        default=4096,
        metadata={"help": "Maximum sequence (prompt + response) length of the vLLM engine."},
    )
    vllm_gpu_util: float = field(
        default=0.7,
        metadata={"help": "The fraction of GPU memory in (0,1) to be used for the vLLM engine."},
    )
    vllm_enforce_eager: bool = field(
        default=False,
        metadata={"help": "Whether or not to disable CUDA graph in the vLLM engine."},
    )
    vllm_max_lora_rank: int = field(
        default=32,
        metadata={"help": "Maximum rank of all LoRAs in the vLLM engine."},
    )
    vllm_config: Optional[Union[dict, str]] = field(
        default=None,
        metadata={"help": "Config to initialize the vllm engine. Please use JSON strings."},
    )

    def __post_init__(self):
        if isinstance(self.vllm_config, str) and self.vllm_config.startswith("{"):
            self.vllm_config = _convert_str_dict(json.loads(self.vllm_config))


@dataclass
class SGLangArguments:
    r"""Arguments pertaining to the SGLang worker."""

    sglang_maxlen: int = field(
        default=4096,
        metadata={"help": "Maximum sequence (prompt + response) length of the SGLang engine."},
    )
    sglang_mem_fraction: float = field(
        default=0.7,
        metadata={"help": "The memory fraction (0-1) to be used for the SGLang engine."},
    )
    sglang_tp_size: int = field(
        default=-1,
        metadata={"help": "Tensor parallel size for the SGLang engine."},
    )
    sglang_config: Optional[Union[dict, str]] = field(
        default=None,
        metadata={"help": "Config to initialize the SGLang engine. Please use JSON strings."},
    )
    sglang_lora_backend: Literal["triton", "flashinfer"] = field(
        default="triton",
        metadata={
            "help": "The backend of running GEMM kernels for Lora modules. Recommend using the Triton LoRA backend for better performance and stability."
        },
    )

    def __post_init__(self):
        if isinstance(self.sglang_config, str) and self.sglang_config.startswith("{"):
            self.sglang_config = _convert_str_dict(json.loads(self.sglang_config))


@dataclass
class ModelArguments(
    SGLangArguments, VllmArguments, ExportArguments, ProcessorArguments, QuantizationArguments, BaseModelArguments
):
    r"""Arguments pertaining to which model/config/tokenizer we are going to fine-tune or infer.

    The class on the most right will be displayed first.
    """

    compute_dtype: Optional[torch.dtype] = field(
        default=None,
        init=False,
        metadata={"help": "Torch data type for computing model outputs, derived from `fp/bf16`. Do not specify it."},
    )
    device_map: Optional[Union[str, dict[str, Any]]] = field(
        default=None,
        init=False,
        metadata={"help": "Device map for model placement, derived from training stage. Do not specify it."},
    )
    model_max_length: Optional[int] = field(
        default=None,
        init=False,
        metadata={"help": "The maximum input length for model, derived from `cutoff_len`. Do not specify it."},
    )
    block_diag_attn: bool = field(
        default=False,
        init=False,
        metadata={"help": "Whether use block diag attention or not, derived from `neat_packing`. Do not specify it."},
    )

    def __post_init__(self):
        BaseModelArguments.__post_init__(self)
        ProcessorArguments.__post_init__(self)
        ExportArguments.__post_init__(self)
        VllmArguments.__post_init__(self)
        SGLangArguments.__post_init__(self)

    @classmethod
    def copyfrom(cls, source: "Self", **kwargs) -> "Self":
        init_args, lazy_args = {}, {}
        for attr in fields(source):
            if attr.init:
                init_args[attr.name] = getattr(source, attr.name)
            else:
                lazy_args[attr.name] = getattr(source, attr.name)

        init_args.update(kwargs)
        result = cls(**init_args)
        for name, value in lazy_args.items():
            setattr(result, name, value)

        return result

    def to_dict(self) -> dict[str, Any]:
        args = asdict(self)
        args = {k: f"<{k.upper()}>" if k.endswith("token") else v for k, v in args.items()}
        return args
