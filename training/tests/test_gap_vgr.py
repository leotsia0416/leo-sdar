import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


MODULE_PATH = Path(__file__).parents[1] / "model" / "SDAR-1.7B-Chat" / "gap_vgr.py"
SPEC = importlib.util.spec_from_file_location("gap_vgr_test_module", MODULE_PATH)
vgr = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
import sys
sys.modules[SPEC.name] = vgr
SPEC.loader.exec_module(vgr)


def decision(checkpoint, actions, state_value_feature, hidden_value=None):
    actions = torch.tensor(actions, dtype=torch.bool)
    hidden_value = float(checkpoint if hidden_value is None else hidden_value)
    return vgr.GapRevisionDecision(
        branch_index=1,
        checkpoint_index=checkpoint,
        state_id=f"s{checkpoint}",
        candidate_positions=torch.arange(actions.numel()),
        candidate_hidden_features=torch.full((actions.numel(), 2), hidden_value),
        candidate_confidence_features=torch.zeros(actions.numel(), 4),
        candidate_low_confidence=torch.full((actions.numel(),), 0.5),
        sampled_actions=actions,
        progress=checkpoint / 10,
        masked_fraction=0.25,
        executed_revision_count=0,
        state_feature=torch.tensor([state_value_feature, 0.0]),
    )


def test_vgr_disabled_accepts_legacy_configuration():
    config = SimpleNamespace(gap_vgr_enable=False, gap_vgr_q0=10, gap_vgr_q1=10)
    vgr.validate_vgr_config(config)  # gate-off path must not reinterpret legacy settings


def test_shared_advantage_routes_one_tensor_to_both_actions():
    config = SimpleNamespace(
        gap_vgr_enable=False,
        gap_grpo_advantage_mode="shared",
        gap_grpo_use_baseline_branch=False,
        gap_grpo_denoising_policy_weight=0.05,
    )
    vgr.validate_grpo_advantage_config(config)
    shared = torch.tensor([[1.0, -1.0]])
    denoising, remasking = vgr.select_grpo_action_advantages(
        mode=vgr.resolve_grpo_advantage_mode(config),
        shared_group_advantages=shared,
        denoising_group_advantages=torch.tensor([[0.5, -0.5]]),
        keep_relative_remasking_advantages=torch.tensor([[2.0, -2.0]]),
    )
    assert denoising is shared and remasking is shared


def test_separate_advantage_routes_distinct_action_credit():
    config = SimpleNamespace(
        gap_vgr_enable=False,
        gap_grpo_advantage_mode="separate",
        gap_grpo_use_baseline_branch=True,
        gap_grpo_denoising_policy_weight=0.05,
    )
    vgr.validate_grpo_advantage_config(config)
    denoising_group = torch.tensor([[0.5, -0.5]])
    keep_relative = torch.tensor([[2.0, -2.0]])
    denoising, remasking = vgr.select_grpo_action_advantages(
        mode=vgr.resolve_grpo_advantage_mode(config),
        shared_group_advantages=torch.tensor([[1.0, -1.0]]),
        denoising_group_advantages=denoising_group,
        keep_relative_remasking_advantages=keep_relative,
    )
    assert denoising is denoising_group and remasking is keep_relative


def test_value_only_config_requires_disjoint_loss_route():
    config = SimpleNamespace(
        gap_vgr_enable=True,
        gap_vgr_credit_mode="paper_vgr",
        gap_vgr_value_credit_scope="joint_action",
        gap_vgr_value_pooling="mean_visible_answer",
        gap_vgr_experiment_mode="delayed_value_multi",
        gap_vgr_training_stage="value_only",
        gap_vgr_q0=0,
        gap_vgr_q1=1,
        gap_vgr_alpha_max=0.0,
        gap_vgr_value_loss_weight=1.0,
        gap_vgr_denoise_loss_weight=0.0,
        gap_vgr_revision_loss_weight=0.0,
        gap_vgr_revision_cost_weight=0.0,
        gap_vgr_value_pos_weight_max=16.0,
        gap_grpo_kl_coef=0.0,
    )
    vgr.validate_vgr_config(config)
    config.gap_vgr_revision_loss_weight = 1.0
    with pytest.raises(ValueError, match="zero denoise/revision"):
        vgr.validate_vgr_config(config)


def test_paper_ar_is_keep_relative_positive_and_population_normalized():
    ad, ar, sigma, zero = vgr.paper_outcome_advantages(
        torch.tensor(0.0), torch.tensor([1.0, 1.0]), torch.zeros(2), 0.0, 0.0
    )
    assert torch.all(ar > 0)
    assert not torch.isclose(ar.mean(), torch.tensor(0.0))  # no second centering
    assert torch.isclose(sigma, torch.tensor(math.sqrt(2.0) / 3.0), atol=1e-6)
    assert torch.isclose(ad.mean(), torch.tensor(0.0), atol=1e-6)
    assert not zero


def test_revision_cost_is_outside_normalized_gain():
    _, no_cost, sigma, _ = vgr.paper_outcome_advantages(
        torch.tensor(0.0), torch.tensor([1.0]), torch.tensor([0.5]), 0.0, 1e-4
    )
    _, with_cost, _, _ = vgr.paper_outcome_advantages(
        torch.tensor(0.0), torch.tensor([1.0]), torch.tensor([0.5]), 0.4, 1e-4
    )
    assert torch.isclose(no_cost - with_cost, torch.tensor([0.2])).all()
    assert sigma > 0


def test_zero_sigma_is_finite_and_cost_can_still_be_negative():
    ad, ar, sigma, zero = vgr.paper_outcome_advantages(
        torch.tensor(1.0), torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.5]), 2.0, 1e-4
    )
    assert zero and sigma == 0
    assert torch.isfinite(ad).all() and torch.isfinite(ar).all()
    assert ar.tolist() == pytest.approx([0.0, -1.0])


def test_sampled_reference_kl_is_one_sided_and_detached():
    returns = torch.tensor([1.0, 0.0])
    actor = torch.tensor([-1.0, -3.0], requires_grad=True)
    reference = torch.tensor([-2.0, -2.0])
    penalized, sampled_kl = vgr.apply_sampled_reference_kl(
        returns, actor, reference, 0.02
    )
    assert sampled_kl.tolist() == pytest.approx([1.0, 0.0])
    assert penalized.tolist() == pytest.approx([0.98, 0.0])
    assert not penalized.requires_grad


def test_factorized_bernoulli_has_no_action_projection(monkeypatch):
    monkeypatch.setattr(torch, "bernoulli", lambda probabilities: torch.ones_like(probabilities))
    eligible = torch.tensor([True, True, False, True])
    sampled = vgr.sample_factorized_bernoulli(torch.full((4,), 0.9), eligible)
    assert sampled.tolist() == [True, True, False, True]  # no max-candidate truncation


def test_replay_restores_sampled_token_dropped_by_top_p():
    original = torch.tensor([[4.0, 3.0, 2.0]])
    filtered = torch.tensor([[4.0, float("-inf"), float("-inf")]])
    restored, forced = vgr.restore_sampled_token_support(
        filtered, original, torch.tensor([2])
    )
    assert forced.item() == 1
    assert torch.isfinite(restored.log_softmax(dim=-1)[0, 2])
    assert restored[0, 1].isneginf()


def test_revision_segments_are_pre_revision_to_next_pre_revision_then_terminal():
    d0 = decision(1, [True, False], 0.2)
    keep = decision(3, [False, False], 0.4)
    d1 = decision(6, [True, True], 0.7)
    trace = vgr.GapRolloutTrace("p", 1, False, [d0, keep, d1], terminal_correct=1.0)
    segments = vgr.build_revision_segments(trace)
    assert [(s.start.checkpoint_index, None if s.endpoint is None else s.endpoint.checkpoint_index) for s in segments] == [(1, 6), (6, None)]
    assert segments[0].checkpoint_length == 5
    assert segments[-1].terminal_correct == 1.0
    av = vgr.delayed_value_advantages(trace, [torch.tensor(0.2), torch.tensor(0.4), torch.tensor(0.7)])
    assert av[1].item() == pytest.approx(0.5)
    assert av[6].item() == pytest.approx(0.3)
    assert 3 not in av  # KEEP-only checkpoints receive no A_v


def test_joint_action_and_remask_only_credit_scopes():
    logits = torch.zeros(2, requires_grad=True)
    actions = torch.tensor([True, False])
    joint = vgr.revision_checkpoint_loss(logits, actions, torch.tensor(0.0), torch.tensor(1.0), 1.0, "joint_action")
    remask = vgr.revision_checkpoint_loss(logits, actions, torch.tensor(0.0), torch.tensor(1.0), 1.0, "remask_only")
    assert joint.item() == pytest.approx(2 * math.log(2))
    assert remask.item() == pytest.approx(math.log(2))
    keep_loss = vgr.revision_checkpoint_loss(logits, torch.zeros(2, dtype=torch.bool), torch.tensor(2.0), None, 1.0, "joint_action")
    assert keep_loss.item() == pytest.approx(4 * math.log(2))


def test_later_checkpoint_uses_its_own_features():
    phi = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        phi.weight.copy_(torch.tensor([[1.0, -1.0]]))
    first = decision(1, [True], 0.0, hidden_value=1.0)
    later = decision(5, [True], 0.0, hidden_value=3.0)
    first_logits = phi(first.candidate_hidden_features).squeeze(-1)
    later_logits = phi(later.candidate_hidden_features).squeeze(-1)
    # Perturb only the actual later-state feature; recomputation must change only that checkpoint.
    later.candidate_hidden_features[:, 1] += 2.0
    assert torch.equal(first_logits, phi(first.candidate_hidden_features).squeeze(-1))
    assert not torch.equal(later_logits, phi(later.candidate_hidden_features).squeeze(-1))


def test_critic_zero_initialization_target_and_gradient_route():
    critic = vgr.GapStateValueHead(hidden_size=2, mlp_size=4)
    backbone_feature = torch.tensor([[2.0, 3.0]], requires_grad=True)
    metadata = torch.tensor([[0.2, 0.3, 1.0]], requires_grad=True)
    logits = critic(backbone_feature, metadata)
    assert logits.item() == pytest.approx(0.0)
    assert logits.sigmoid().item() == pytest.approx(0.5)
    target_terminal_correctness = torch.tensor([1.0])
    torch.nn.functional.binary_cross_entropy_with_logits(logits, target_terminal_correctness).backward()
    assert backbone_feature.grad is None and metadata.grad is None
    assert critic.mlp[-1].weight.grad is not None


def test_critic_sanitizes_nonfinite_rollout_features():
    critic = vgr.GapStateValueHead(hidden_size=2, mlp_size=4)
    hidden = torch.tensor(
        [[float("nan"), float("inf")], [1.0e30, -1.0e30]], requires_grad=True
    )
    metadata = torch.tensor(
        [[0.2, float("nan"), 1.0], [0.2, 0.3, 1.0]], requires_grad=True
    )
    logits = critic(hidden, metadata)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert hidden.grad is None and metadata.grad is None


def test_alpha_schedule():
    assert vgr.vgr_alpha(4, 5, 15, 0.8) == 0.0
    assert vgr.vgr_alpha(10, 5, 15, 0.8) == pytest.approx(0.4)
    assert vgr.vgr_alpha(20, 5, 15, 0.8) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        vgr.vgr_alpha(1, 2, 2, 1.0)


def test_uniform_branch_state_cap_and_branch_types():
    decisions = [decision(i, [False], 0.0) for i in range(9)]
    sampled = vgr.uniformly_subsample_decisions(decisions, 3)
    assert [item.checkpoint_index for item in sampled] == [0, 4, 8]
    traces = [vgr.GapRolloutTrace("p", 0, True, decisions[:2]), vgr.GapRolloutTrace("p", 1, False, decisions)]
    assert {trace.is_keep_branch for trace in traces} == {True, False}


def test_uniform_sequence_subsampling_includes_trajectory_endpoints():
    assert vgr.uniformly_subsample_sequence(list(range(9)), 3) == [0, 4, 8]
    assert vgr.uniformly_subsample_sequence(list(range(3)), 5) == [0, 1, 2]
    with pytest.raises(ValueError):
        vgr.uniformly_subsample_sequence([1], 0)


def test_two_revision_smoke_exact_ar_av_abar_and_assignment():
    d0 = decision(2, [True, False], 0.25)
    keep = decision(4, [False, False], 0.5)
    d1 = decision(8, [False, True], 0.75)
    trace = vgr.GapRolloutTrace("p", 1, False, [d0, keep, d1], terminal_correct=1.0)
    _, ar, sigma, _ = vgr.paper_outcome_advantages(
        torch.tensor(0.0), torch.tensor([1.0]), torch.tensor([0.5]), 0.2, 0.0
    )
    assert sigma.item() == pytest.approx(0.5)
    assert ar.item() == pytest.approx(1.9)
    av = vgr.delayed_value_advantages(trace, [torch.tensor(0.25), torch.tensor(0.5), torch.tensor(0.75)])
    assert av[2].item() == pytest.approx(0.5)
    assert av[8].item() == pytest.approx(0.25)
    alpha = 0.4
    assert (ar + alpha * av[2]).item() == pytest.approx(2.1)
    assert (ar + alpha * av[8]).item() == pytest.approx(2.0)
    assert 4 not in av and ar.item() == pytest.approx(1.9)  # KEEP checkpoint: branch credit only
