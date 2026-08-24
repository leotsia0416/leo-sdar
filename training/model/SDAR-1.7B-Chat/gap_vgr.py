"""Value-Guided Revision (VGR) trace and objective helpers.

This module deliberately contains no SDAR backbone code.  Rollouts are collected
under ``no_grad`` by ``modeling_sdar.py`` and retain only detached sufficient
statistics.  Consequently the three strict losses have disjoint routes:

* denoising policy loss -> SDAR backbone / LM head (theta),
* revision policy loss -> ``GapRemaskHead`` (phi), and
* value loss -> ``GapStateValueHead`` (psi).

The value difference used below is temporal shaping between consecutive
executed revisions.  It is not a causal counterfactual effect estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, TypeVar

import torch
from torch import nn
import torch.nn.functional as F


VGR_CREDIT_MODES = {"legacy", "paper_outcome", "paper_vgr"}
VGR_CREDIT_SCOPES = {"joint_action", "remask_only"}
VGR_TRAINING_STAGES = {"joint", "value_only", "remask_only"}
GRPO_ADVANTAGE_MODES = {"legacy", "shared", "separate"}
VGR_EXPERIMENT_MODES = {
    "outcome_single",
    "outcome_multi",
    "immediate_value_multi",
    "delayed_value_multi",
}


T = TypeVar("T")


def resolve_grpo_advantage_mode(config) -> str:
    """Resolve the explicit mode, with the old two-advantage flag as an alias."""
    explicit_mode = getattr(config, "gap_grpo_advantage_mode", None)
    if explicit_mode is not None:
        mode = str(explicit_mode)
    else:
        legacy_two_advantage = getattr(config, "gap_grpo_two_advantage", None)
        if legacy_two_advantage is None:
            mode = "legacy"
        else:
            mode = "separate" if bool(legacy_two_advantage) else "shared"
    if mode not in GRPO_ADVANTAGE_MODES:
        raise ValueError(f"Unsupported gap_grpo_advantage_mode: {mode}")
    return mode


def validate_grpo_advantage_config(config) -> None:
    """Validate only explicit shared/separate recipes; legacy configs stay stable."""
    if getattr(config, "gap_grpo_advantage_mode", None) is None:
        return
    mode = resolve_grpo_advantage_mode(config)
    if bool(getattr(config, "gap_vgr_enable", False)):
        raise ValueError("gap_grpo_advantage_mode is for the non-VGR DRPO path")
    use_baseline = bool(getattr(config, "gap_grpo_use_baseline_branch", True))
    if mode == "shared" and use_baseline:
        raise ValueError("shared advantage mode requires gap_grpo_use_baseline_branch=false")
    if mode == "separate" and not use_baseline:
        raise ValueError("separate advantage mode requires gap_grpo_use_baseline_branch=true")
    if float(getattr(config, "gap_grpo_denoising_policy_weight", 0.0) or 0.0) <= 0.0:
        raise ValueError(
            f"{mode} advantage mode requires gap_grpo_denoising_policy_weight > 0 "
            "so both denoising and remasking are updated"
        )


def select_grpo_action_advantages(
    *,
    mode: str,
    shared_group_advantages: torch.Tensor,
    denoising_group_advantages: torch.Tensor,
    keep_relative_remasking_advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(denoising_advantages, remasking_advantages)`` for a recipe."""
    if mode == "shared":
        return shared_group_advantages, shared_group_advantages
    if mode == "separate":
        return denoising_group_advantages, keep_relative_remasking_advantages
    if mode == "legacy":
        return shared_group_advantages, shared_group_advantages
    raise ValueError(f"Unsupported GRPO advantage mode: {mode}")


@dataclass
class GapDenoisingAction:
    """A fixed denoising action sampled during a rollout."""

    checkpoint_index: int
    token_ids: torch.LongTensor
    action_positions: torch.LongTensor
    state_token_ids: torch.LongTensor
    position_ids: torch.LongTensor
    valid_length: int
    state_feature: Optional[torch.Tensor] = None
    progress: float = 0.0
    masked_fraction: float = 0.0
    executed_revision_count: int = 0
    sampling_temperature: float = 1.0
    sampling_top_k: int = 0
    sampling_top_p: float = 1.0

    def __post_init__(self) -> None:
        for name in ("token_ids", "action_positions", "state_token_ids", "position_ids", "state_feature"):
            value = getattr(self, name)
            if torch.is_tensor(value):
                setattr(self, name, value.detach())

    def metadata_tensor(self, *, device=None, dtype=None) -> torch.Tensor:
        remaining_budget = 1.0 / (1.0 + float(self.executed_revision_count))
        return torch.tensor(
            [self.progress, self.masked_fraction, remaining_budget],
            device=device or self.state_feature.device,
            dtype=dtype or self.state_feature.dtype,
        )


@dataclass
class GapRevisionDecision:
    """One complete factorized-Bernoulli action at a policy checkpoint."""

    branch_index: int
    checkpoint_index: int
    state_id: str
    candidate_positions: torch.LongTensor
    candidate_hidden_features: torch.Tensor
    candidate_confidence_features: torch.Tensor
    candidate_low_confidence: torch.Tensor
    sampled_actions: torch.BoolTensor
    progress: float
    masked_fraction: float
    executed_revision_count: int
    state_feature: torch.Tensor
    post_remask_state_feature: Optional[torch.Tensor] = None
    denoising_action_offset: int = 0

    def __post_init__(self) -> None:
        # Never keep a rollout autograd graph alive.
        for name in (
            "candidate_positions",
            "candidate_hidden_features",
            "candidate_confidence_features",
            "candidate_low_confidence",
            "sampled_actions",
            "state_feature",
            "post_remask_state_feature",
        ):
            value = getattr(self, name)
            if torch.is_tensor(value):
                setattr(self, name, value.detach())

    @property
    def executed(self) -> bool:
        return bool(self.sampled_actions.any().item())

    @property
    def num_remasked_tokens(self) -> int:
        return int(self.sampled_actions.sum().item())

    @property
    def num_candidates(self) -> int:
        return int(self.sampled_actions.numel())

    def metadata_tensor(self, *, device=None, dtype=None) -> torch.Tensor:
        remaining_budget = 1.0 / (1.0 + float(self.executed_revision_count))
        return torch.tensor(
            [self.progress, self.masked_fraction, remaining_budget],
            device=device or self.state_feature.device,
            dtype=dtype or self.state_feature.dtype,
        )


@dataclass
class GapRolloutTrace:
    parent_state_id: str
    branch_index: int
    is_keep_branch: bool
    decisions: list[GapRevisionDecision] = field(default_factory=list)
    denoising_actions: list[GapDenoisingAction] = field(default_factory=list)
    terminal_state: Optional[torch.LongTensor] = None
    terminal_correct: float = 0.0
    total_return: float = 0.0

    @property
    def executed_events(self) -> list[GapRevisionDecision]:
        return [decision for decision in self.decisions if decision.executed]

    @property
    def total_candidate_bits(self) -> int:
        return sum(decision.num_candidates for decision in self.decisions)

    @property
    def total_remask_bits(self) -> int:
        return sum(decision.num_remasked_tokens for decision in self.decisions)

    @property
    def revision_cost(self) -> float:
        denominator = self.total_candidate_bits
        return float(self.total_remask_bits / denominator) if denominator else 0.0


@dataclass(frozen=True)
class GapRevisionSegment:
    start: GapRevisionDecision
    endpoint: Optional[GapRevisionDecision]
    terminal_correct: Optional[float]

    @property
    def checkpoint_length(self) -> int:
        if self.endpoint is None:
            return 0
        return self.endpoint.checkpoint_index - self.start.checkpoint_index


class GapStateValueHead(nn.Module):
    """Small detached-feature critic for P(final answer correct | state).

    The default state representation is a mean-pooled visible-answer hidden
    vector concatenated with progress, masked fraction, and a monotonic proxy
    for remaining revision budget.  Its final layer is zero initialized, so a
    fresh critic predicts sigmoid(0) == 0.5.
    """

    def __init__(self, hidden_size: int, mlp_size: int = 256, metadata_dim: int = 3):
        super().__init__()
        self.metadata_dim = metadata_dim
        self.input_norm = nn.LayerNorm(hidden_size + metadata_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size + metadata_dim, mlp_size),
            nn.GELU(),
            nn.Linear(mlp_size, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, pooled_hidden: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        pooled_hidden = torch.nan_to_num(
            pooled_hidden.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_(min=-1.0e4, max=1.0e4)
        metadata = metadata.detach().to(device=pooled_hidden.device, dtype=torch.float32)
        metadata = torch.nan_to_num(metadata, nan=0.0, posinf=0.0, neginf=0.0)
        critic_input = torch.cat((pooled_hidden, metadata), dim=-1)
        # The online critic is intentionally tiny; keep it out of bf16 autocast
        # so large-but-finite rollout activations cannot overflow its normalization.
        with torch.autocast(device_type=critic_input.device.type, enabled=False):
            return self.mlp(self.input_norm(critic_input)).squeeze(-1)


def validate_vgr_config(config) -> None:
    if not bool(getattr(config, "gap_vgr_enable", False)):
        return
    mode = str(getattr(config, "gap_vgr_credit_mode", "paper_vgr"))
    if mode not in VGR_CREDIT_MODES - {"legacy"}:
        raise ValueError("gap_vgr_enable=true requires gap_vgr_credit_mode=paper_outcome or paper_vgr")
    scope = str(getattr(config, "gap_vgr_value_credit_scope", "joint_action"))
    if scope not in VGR_CREDIT_SCOPES:
        raise ValueError(f"Unsupported gap_vgr_value_credit_scope: {scope}")
    pooling = str(getattr(config, "gap_vgr_value_pooling", "mean_visible_answer"))
    if pooling != "mean_visible_answer":
        raise ValueError(f"Unsupported gap_vgr_value_pooling: {pooling}")
    experiment = str(getattr(config, "gap_vgr_experiment_mode", "delayed_value_multi"))
    if experiment not in VGR_EXPERIMENT_MODES:
        raise ValueError(f"Unsupported gap_vgr_experiment_mode: {experiment}")
    training_stage = str(getattr(config, "gap_vgr_training_stage", "joint"))
    if training_stage not in VGR_TRAINING_STAGES:
        raise ValueError(f"Unsupported gap_vgr_training_stage: {training_stage}")
    q0 = int(getattr(config, "gap_vgr_q0", 0))
    q1 = int(getattr(config, "gap_vgr_q1", 1))
    if q0 < 0 or q1 <= q0:
        raise ValueError("VGR requires 0 <= gap_vgr_q0 < gap_vgr_q1")
    kl_coef = float(getattr(config, "gap_grpo_kl_coef", 0.0) or 0.0)
    if kl_coef < 0.0:
        raise ValueError("gap_grpo_kl_coef must be non-negative")
    if kl_coef > 0.0 and not getattr(config, "gap_grpo_ref_model_path", None):
        raise ValueError("Positive gap_grpo_kl_coef requires gap_grpo_ref_model_path")
    for name in (
        "gap_vgr_alpha_max",
        "gap_vgr_value_loss_weight",
        "gap_vgr_denoise_loss_weight",
        "gap_vgr_revision_loss_weight",
        "gap_vgr_revision_cost_weight",
    ):
        if float(getattr(config, name, 0.0) or 0.0) < 0.0:
            raise ValueError(f"{name} must be non-negative")
    value_weight = float(getattr(config, "gap_vgr_value_loss_weight", 1.0) or 0.0)
    denoise_weight = float(getattr(config, "gap_vgr_denoise_loss_weight", 1.0) or 0.0)
    revision_weight = float(getattr(config, "gap_vgr_revision_loss_weight", 1.0) or 0.0)
    alpha_max = float(getattr(config, "gap_vgr_alpha_max", 0.0) or 0.0)
    if training_stage == "value_only":
        if value_weight <= 0.0:
            raise ValueError("value_only VGR requires gap_vgr_value_loss_weight > 0")
        if denoise_weight != 0.0 or revision_weight != 0.0 or alpha_max != 0.0:
            raise ValueError(
                "value_only VGR requires zero denoise/revision loss weights and gap_vgr_alpha_max=0"
            )
        if kl_coef != 0.0:
            raise ValueError("value_only VGR requires gap_grpo_kl_coef=0 because the actor is frozen")
    elif training_stage == "remask_only":
        if revision_weight <= 0.0:
            raise ValueError("remask_only VGR requires gap_vgr_revision_loss_weight > 0")
        if denoise_weight != 0.0 or value_weight != 0.0:
            raise ValueError("remask_only VGR requires zero denoise and value loss weights")
        if alpha_max <= 0.0:
            raise ValueError("remask_only VGR requires gap_vgr_alpha_max > 0")
        if kl_coef != 0.0:
            raise ValueError("remask_only VGR requires gap_grpo_kl_coef=0 because the actor is frozen")
    value_pos_weight_max = float(getattr(config, "gap_vgr_value_pos_weight_max", 1.0) or 0.0)
    if value_pos_weight_max < 1.0:
        raise ValueError("gap_vgr_value_pos_weight_max must be at least 1")
    if int(getattr(config, "gap_vgr_max_critic_states_per_branch", 1)) <= 0:
        raise ValueError("gap_vgr_max_critic_states_per_branch must be positive")
    if int(getattr(config, "gap_vgr_critic_denoise_stride", 1)) <= 0:
        raise ValueError("gap_vgr_critic_denoise_stride must be positive")
    if int(getattr(config, "gap_vgr_rollout_gen_length", 1024) or 0) <= 0:
        raise ValueError("gap_vgr_rollout_gen_length must be positive")
    if int(getattr(config, "gap_vgr_max_policy_records_per_branch", 0) or 0) < 0:
        raise ValueError("gap_vgr_max_policy_records_per_branch must be non-negative")
    if int(getattr(config, "gap_vgr_policy_replay_batch_size", 1) or 0) <= 0:
        raise ValueError("gap_vgr_policy_replay_batch_size must be positive")


def vgr_alpha(step: int, q0: int, q1: int, alpha_max: float) -> float:
    if q1 <= q0:
        raise ValueError("q1 must be greater than q0")
    if step < q0:
        return 0.0
    if step >= q1:
        return float(alpha_max)
    return float(alpha_max) * float(step - q0) / float(q1 - q0)


def paper_outcome_advantages(
    keep_return: torch.Tensor,
    revision_returns: torch.Tensor,
    revision_costs: torch.Tensor,
    lambda_cost: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Implement paper Eq. 11/12 using population std over keep + revisions.

    Returns ``(A_d_all, A_r_revision, sigma_R, zero_sigma)``.  Cost is applied
    after normalized keep-relative outcome gain, and A_r is never re-centered.
    """

    if revision_returns.shape != revision_costs.shape:
        raise ValueError("revision_returns and revision_costs must have identical shapes")
    keep_return = keep_return.to(dtype=revision_returns.dtype, device=revision_returns.device)
    all_returns = torch.cat((keep_return.reshape(1), revision_returns.reshape(-1)))
    mean_return = all_returns.mean()
    sigma = all_returns.std(unbiased=False)
    denominator = sigma + float(eps)
    denoise_advantage = (all_returns - mean_return) / denominator
    revision_advantage = (
        (revision_returns - keep_return) / denominator
        - float(lambda_cost) * revision_costs
    )
    zero_sigma = sigma.abs().le(max(float(eps), torch.finfo(sigma.dtype).eps))
    return denoise_advantage, revision_advantage, sigma, zero_sigma


def apply_sampled_reference_kl(
    returns: torch.Tensor,
    actor_logprob: torch.Tensor,
    reference_logprob: torch.Tensor,
    coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same one-sided sampled KL reward anchor used by DRPO.

    Log probabilities are sequence-level means for fixed sampled terminal
    actions.  The penalty is detached because it shapes the policy return; the
    policy-gradient surrogate supplies the actor gradient on replay.
    """

    if returns.shape != actor_logprob.shape or returns.shape != reference_logprob.shape:
        raise ValueError("returns, actor_logprob, and reference_logprob must have identical shapes")
    if coefficient < 0.0:
        raise ValueError("KL coefficient must be non-negative")
    sampled_kl = (actor_logprob.float() - reference_logprob.float()).clamp_min(0.0)
    penalized_returns = returns - float(coefficient) * sampled_kl.detach().to(returns.dtype)
    return penalized_returns, sampled_kl


def build_revision_segments(trace: GapRolloutTrace) -> list[GapRevisionSegment]:
    events = trace.executed_events
    segments: list[GapRevisionSegment] = []
    for index, event in enumerate(events):
        next_event = events[index + 1] if index + 1 < len(events) else None
        segments.append(
            GapRevisionSegment(
                start=event,
                endpoint=next_event,
                terminal_correct=None if next_event is not None else float(trace.terminal_correct),
            )
        )
    return segments


def delayed_value_advantages(
    trace: GapRolloutTrace,
    decision_values: Sequence[torch.Tensor],
) -> dict[int, torch.Tensor]:
    if len(decision_values) != len(trace.decisions):
        raise ValueError("decision_values must align with every policy checkpoint")
    by_identity = {id(decision): value.detach() for decision, value in zip(trace.decisions, decision_values)}
    advantages: dict[int, torch.Tensor] = {}
    for segment in build_revision_segments(trace):
        start_value = by_identity[id(segment.start)]
        if segment.endpoint is None:
            endpoint_value = start_value.new_tensor(float(trace.terminal_correct))
        else:
            endpoint_value = by_identity[id(segment.endpoint)]
        advantages[segment.start.checkpoint_index] = endpoint_value - start_value
    return advantages


def bernoulli_logprob_terms(
    logits: torch.Tensor,
    actions: torch.BoolTensor,
) -> torch.Tensor:
    if logits.shape != actions.shape:
        raise ValueError("logits and actions must have identical shapes")
    return -F.binary_cross_entropy_with_logits(logits, actions.to(logits.dtype), reduction="none")


def sample_factorized_bernoulli(
    probabilities: torch.Tensor,
    eligible_mask: torch.BoolTensor,
) -> torch.BoolTensor:
    """Sample the literal paper action without a post-sampling projection."""
    if probabilities.shape != eligible_mask.shape:
        raise ValueError("probabilities and eligible_mask must have identical shapes")
    return torch.bernoulli(probabilities).to(torch.bool) & eligible_mask


def restore_sampled_token_support(
    filtered_logits: torch.Tensor,
    original_logits: torch.Tensor,
    sampled_token_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep replay log-prob finite when current top-k/top-p drops a sampled action."""
    sampled_token_ids = sampled_token_ids.to(device=filtered_logits.device)
    gather_index = sampled_token_ids.unsqueeze(-1)
    filtered_targets = filtered_logits.gather(-1, gather_index)
    original_targets = original_logits.gather(-1, gather_index)
    forced_count = (~torch.isfinite(filtered_targets) & torch.isfinite(original_targets)).sum()
    restored_logits = filtered_logits.scatter(-1, gather_index, original_targets)
    return restored_logits, forced_count


def revision_checkpoint_loss(
    logits: torch.Tensor,
    actions: torch.BoolTensor,
    branch_advantage: torch.Tensor,
    value_advantage: Optional[torch.Tensor],
    alpha: float,
    scope: str,
) -> torch.Tensor:
    """Eq. 16/32/33, with an explicit joint-action/remask-only ablation."""

    if scope not in VGR_CREDIT_SCOPES:
        raise ValueError(f"Unsupported value credit scope: {scope}")
    terms = bernoulli_logprob_terms(logits, actions)
    branch_loss = -(branch_advantage.detach() * terms.sum())
    if value_advantage is None or not bool(actions.any().item()) or alpha == 0.0:
        return branch_loss
    value_terms = terms if scope == "joint_action" else terms[actions]
    return branch_loss - float(alpha) * value_advantage.detach() * value_terms.sum()


def uniformly_subsample_sequence(items: Sequence[T], max_items: int) -> list[T]:
    """Select deterministic, uniformly spaced representatives including both ends."""
    if max_items <= 0:
        raise ValueError("max_items must be positive")
    if len(items) <= max_items:
        return list(items)
    # Deterministic uniform coverage avoids adding another RNG stream to DDP.
    indices = torch.linspace(0, len(items) - 1, steps=max_items).round().long().tolist()
    return [items[index] for index in indices]


def uniformly_subsample_decisions(
    decisions: Sequence[GapRevisionDecision],
    max_states: int,
) -> list[GapRevisionDecision]:
    return uniformly_subsample_sequence(decisions, max_states)


def tensor_scale_metrics(values: Iterable[torch.Tensor], prefix: str, reference: torch.Tensor) -> dict[str, torch.Tensor]:
    values = list(values)
    flat = torch.stack([value.detach().float() for value in values]) if values else reference.new_zeros(1).float()
    return {
        f"{prefix}_mean": flat.mean(),
        f"{prefix}_std": flat.std(unbiased=False),
        f"{prefix}_mean_abs": flat.abs().mean(),
    }


def linear_gradient_surrogate(
    parameters: Sequence[torch.nn.Parameter],
    gradients: Sequence[Optional[torch.Tensor]],
    value: torch.Tensor,
) -> torch.Tensor:
    """Return ``value`` in forward and the supplied per-parameter gradients in backward."""
    if len(parameters) != len(gradients):
        raise ValueError("parameters and gradients must align")
    if not parameters:
        return value
    surrogate = parameters[0].sum() * 0.0
    for parameter, gradient in zip(parameters, gradients):
        if gradient is not None:
            surrogate = surrogate + (parameter * gradient.detach().to(parameter.dtype)).sum()
    return surrogate - surrogate.detach() + value.detach().to(surrogate.dtype)
