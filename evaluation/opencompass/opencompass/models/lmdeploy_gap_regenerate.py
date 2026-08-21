import json
import os
import subprocess
import sys
import time
from typing import List

import torch

from .huggingface_above_v4_33 import (
    _convert_chat_messages,
    _format_with_fast_chat_template,
)
from .lmdeploy_with_tf_above_v4_33 import GenerationConfig, LMDeploywithChatTemplate
from .lmdeploy_gap_remask_patch import apply_gap_remask_patch


class LMDeployGapRegeneratewithChatTemplate(LMDeploywithChatTemplate):
    """LMDeploy generation with HF-parity learned GAP scoring.

    LMDeploy is used as the denoising backend. A side HF scorer evaluates the
    same frontier window that the HF GAP path would score, then this wrapper
    rolls back the trailing window and asks LMDeploy to regenerate it.

    This is intentionally separate from the older native LMDeploy monkey-patch
    route: the scoring logic is easier to keep aligned with gap_HF, while the
    regeneration backend can still be made faster than pure HF eval.
    """

    def _load_model(self, path: str, added_model_kwargs: dict = dict()):
        added_model_kwargs = added_model_kwargs.copy()
        self.gap_remask_threshold = float(
            added_model_kwargs.pop("gap_remask_threshold", 0.5)
        )
        self.gap_remask_interval_blocks = int(
            added_model_kwargs.pop("gap_remask_interval_blocks", 1)
        )
        self.gap_remask_start_block = int(
            added_model_kwargs.pop("gap_remask_start_block", 0)
        )
        self.gap_remask_prefix_guard_tokens = int(
            added_model_kwargs.pop(
                "gap_remask_prefix_guard_tokens",
                self.gap_remask_start_block
                * int(os.getenv("SDAR_BLOCK_LENGTH", "4")),
            )
        )
        self.gap_remask_tail_guard_blocks = int(
            added_model_kwargs.pop("gap_remask_tail_guard_blocks", 1)
        )
        self.gap_remask_max_tokens_per_block = int(
            added_model_kwargs.pop("gap_remask_max_tokens_per_block", 0)
        )
        self.gap_regenerate_window_blocks = max(
            1, int(added_model_kwargs.pop("gap_regenerate_window_blocks", 1))
        )
        self.gap_regenerate_check_interval_blocks = int(
            added_model_kwargs.pop("gap_regenerate_check_interval_blocks", 0)
        )
        self.gap_regenerate_max_total_rollbacks = int(
            added_model_kwargs.pop("gap_regenerate_max_total_rollbacks", 1)
        )
        self.gap_regenerate_max_total_tokens = int(
            added_model_kwargs.pop("gap_regenerate_max_total_tokens", 4)
        )
        self.gap_regenerate_sampling_top_k = max(
            2, int(added_model_kwargs.pop("gap_regenerate_sampling_top_k", 8))
        )
        self.gap_regenerate_sampling_top_p = float(
            added_model_kwargs.pop("gap_regenerate_sampling_top_p", 0.95)
        )
        self.gap_regenerate_sampling_temperature = float(
            added_model_kwargs.pop("gap_regenerate_sampling_temperature", 0.8)
        )
        self.gap_regenerate_seed = int(
            added_model_kwargs.pop("gap_regenerate_seed", 20260615)
        )
        self.gap_score_requests = 0
        self.gap_score_payloads = 0
        self.gap_score_micro_batches = 0
        self.gap_score_max_micro_batch = 0
        self.gap_score_subprocess = None
        # Reuse the SDAR compatibility patch (not the native remask strategy)
        # so checkpoints without pad_token_id load correctly in LMDeploy.
        apply_gap_remask_patch()
        super()._load_model(path, added_model_kwargs)
        if self.gap_regenerate_max_total_rollbacks > 0:
            self._start_gap_scorer(path)

    def _worker_script_path(self) -> str:
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        return os.path.join(repo_root, "script", "gap_regen_score_worker.py")

    def _start_gap_scorer(self, path: str):
        device_name = os.getenv("SDAR_LMDEPLOY_GAP_SCORE_DEVICE", "cuda:0").strip()
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            device_name = "cpu"

        worker_env = os.environ.copy()
        if device_name.startswith("cuda"):
            visible = worker_env.get("CUDA_VISIBLE_DEVICES", "").strip()
            slurm_visible = (
                worker_env.get("SLURM_STEP_GPUS", "").strip()
                or worker_env.get("SLURM_JOB_GPUS", "").strip()
            )
            source = visible or slurm_visible
            requested_idx = 0
            if ":" in device_name:
                try:
                    requested_idx = int(device_name.split(":", 1)[1])
                except ValueError:
                    requested_idx = 0
            if source:
                gpu_list = [item.strip() for item in source.split(",") if item.strip()]
                if gpu_list:
                    bound_idx = min(max(requested_idx, 0), len(gpu_list) - 1)
                    worker_env["CUDA_VISIBLE_DEVICES"] = gpu_list[bound_idx]
                    device_name = "cuda:0"

        worker_env["SDAR_GAP_SCORE_MODEL_PATH"] = path
        worker_env["SDAR_GAP_SCORE_DEVICE"] = device_name
        worker_env["PYTHONUNBUFFERED"] = "1"
        worker_env["TOKENIZERS_PARALLELISM"] = "false"
        worker_cwd = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        default_worker_python = os.path.join(worker_cwd, ".venv", "bin", "python")
        worker_python = os.getenv(
            "SDAR_LMDEPLOY_GAP_SCORE_PYTHON",
            default_worker_python if os.path.isfile(default_worker_python) else sys.executable,
        ).strip()
        self.gap_score_subprocess = subprocess.Popen(
            [worker_python, self._worker_script_path()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=worker_cwd,
            env=worker_env,
        )
        ready = self._read_gap_scorer_message()
        if ready.get("status") != "ready":
            raise RuntimeError(f"Gap scorer worker init failed: {ready}")

    def _read_gap_scorer_message(self):
        if self.gap_score_subprocess is None or self.gap_score_subprocess.stdout is None:
            raise RuntimeError("Gap scorer worker is not available.")
        while True:
            line = self.gap_score_subprocess.stdout.readline()
            if not line:
                stderr_output = ""
                if self.gap_score_subprocess.stderr is not None:
                    stderr_output = self.gap_score_subprocess.stderr.read().strip()
                raise RuntimeError(
                    f"Gap scorer worker exited unexpectedly. stderr={stderr_output}"
                )
            decoder = json.JSONDecoder()
            for start_idx, char in enumerate(line):
                if char != "{":
                    continue
                try:
                    message, _ = decoder.raw_decode(line[start_idx:])
                except json.JSONDecodeError:
                    continue
                if isinstance(message, dict) and "status" in message:
                    return message

    def _gap_score_payload(
        self, prompt_ids: torch.LongTensor, generated_ids: torch.LongTensor
    ):
        return dict(
            prompt_ids=prompt_ids.tolist(),
            generated_ids=generated_ids.tolist(),
            block_length=int(os.getenv("SDAR_BLOCK_LENGTH", "4")),
            threshold=self.gap_remask_threshold,
            start_block=self.gap_remask_start_block,
            interval_blocks=self.gap_remask_interval_blocks,
            window_blocks=self.gap_regenerate_window_blocks,
            max_tokens_per_block=self.gap_remask_max_tokens_per_block,
            prefix_guard_tokens=self.gap_remask_prefix_guard_tokens,
            tail_guard_blocks=self.gap_remask_tail_guard_blocks,
            remask_policy=os.getenv("SDAR_REMASK_POLICY", "gap_head"),
            remask_budget_ratio=float(os.getenv("SDAR_REMASK_BUDGET_RATIO", "0.0")),
        )

    def _query_gap_scorer_batch(self, score_inputs):
        if self.gap_score_subprocess is None or self.gap_score_subprocess.stdin is None:
            raise RuntimeError("Gap scorer worker is not available.")
        payload = dict(
            cmd="score_windows",
            payloads=[
                self._gap_score_payload(prompt_ids, generated_ids)
                for prompt_ids, generated_ids in score_inputs
            ],
        )
        self.gap_score_subprocess.stdin.write(json.dumps(payload) + "\n")
        self.gap_score_subprocess.stdin.flush()
        response = self._read_gap_scorer_message()
        if response.get("status") != "ok":
            raise RuntimeError(f"Gap scorer worker error: {response}")
        proposals = response.get("proposals")
        if not isinstance(proposals, list) or len(proposals) != len(score_inputs):
            raise RuntimeError(
                "Gap scorer worker returned an invalid proposal batch: "
                f"expected={len(score_inputs)}, got={len(proposals or [])}"
            )
        batch_stats = response.get("batch_stats", {})
        self.gap_score_requests += 1
        self.gap_score_payloads += len(score_inputs)
        self.gap_score_micro_batches += int(
            batch_stats.get("num_micro_batches", 0)
        )
        self.gap_score_max_micro_batch = max(
            self.gap_score_max_micro_batch,
            int(batch_stats.get("max_micro_batch", 0)),
        )
        return proposals

    def _query_gap_scorer(
        self, prompt_ids: torch.LongTensor, generated_ids: torch.LongTensor
    ):
        return self._query_gap_scorer_batch([(prompt_ids, generated_ids)])[0]

    def _build_prompts(self, inputs: List[str]) -> List[str]:
        messages = _convert_chat_messages(inputs)
        if self.fastchat_template:
            return _format_with_fast_chat_template(messages, self.fastchat_template)
        prompts = [
            self.tokenizer.apply_chat_template(
                message, add_generation_prompt=True, tokenize=False
            )
            for message in messages
        ]
        if self.tokenizer.bos_token:
            bos_token = self.tokenizer.bos_token
            prompts = [
                prompt.removeprefix(bos_token) if prompt.startswith(bos_token) else prompt
                for prompt in prompts
            ]
        return prompts

    def _make_generation_config(
        self, max_out_len: int, stopping_criteria: List[str], **kwargs
    ):
        sampling_kwargs = {
            "temperature": 0,
            "max_new_tokens": max_out_len,
            "stop_words": list(set(self.stop_words + stopping_criteria)),
        }
        sampling_kwargs.update(self.generation_kwargs)
        sampling_kwargs.update(kwargs)
        sampling_kwargs["max_new_tokens"] = max_out_len
        return GenerationConfig(**sampling_kwargs)

    def _retokenize_generated_ids(
        self, prompt: str, generated_text: str
    ) -> torch.LongTensor:
        prompt_ids = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0]
        full_ids = self.tokenizer(
            prompt + generated_text, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0]
        return full_ids[len(prompt_ids) :]

    def _should_score_window(
        self, generated_ids: torch.LongTensor, block_length: int
    ) -> bool:
        num_generated_tokens = int(generated_ids.numel())
        if num_generated_tokens < block_length:
            return False
        num_generated_blocks = num_generated_tokens // block_length
        if num_generated_blocks <= 0:
            return False
        # Prompt lengths are not necessarily block-aligned. Let the HF scorer
        # apply the exact start/interval rule using the original prompt offset.
        earliest_query_block = max(1, self.gap_remask_start_block - 1)
        return num_generated_blocks >= earliest_query_block

    def _append_trace(self, trace_record: dict):
        trace_path = os.getenv("SDAR_LMDEPLOY_REMASK_TRACE_PATH", "").strip()
        if not trace_path:
            return
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
        with open(trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace_record, ensure_ascii=True) + "\n")

    def generate(self, inputs, max_out_len, stopping_criteria=[], **kwargs):
        prompts = self._build_prompts(inputs)
        block_length = int(os.getenv("SDAR_BLOCK_LENGTH", "4"))
        prompt_ids = [
            self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ][0]
            for prompt in prompts
        ]
        states = [
            dict(
                prompt=prompt,
                prompt_ids=prompt_ids[idx],
                generated_ids=torch.empty((0,), dtype=prompt_ids[idx].dtype),
                applied_rollbacks=0,
                applied_rollback_tokens=0,
                proposed_steps=0,
                proposed_tokens=0,
                proposed_block_ids=[],
                rollback_window_blocks=[],
                applied_frontier_blocks=[],
                applied_frontier_block_set=set(),
                session=self.pipe.session(),
                session_started=False,
                rebuild_input_ids=None,
                replay_until_len=0,
                replay_prefix_len=0,
                replay_reference_ids=None,
                replay_seed=None,
                regeneration_changed_windows=[],
                done=False,
            )
            for idx, prompt in enumerate(prompts)
        ]
        start_time = time.time()
        active = list(range(len(states)))
        while active:
            requests = []
            next_active = []
            chunk_len = block_length
            for idx in active:
                state = states[idx]
                remaining = max_out_len - int(state["generated_ids"].numel())
                if remaining <= 0 or state["done"]:
                    state["done"] = True
                    continue
                chunk_len = min(chunk_len, max(1, remaining))
                next_active.append(idx)
            active = next_active
            if not active:
                break

            for idx in active:
                state = states[idx]
                rebuild_input_ids = state["rebuild_input_ids"]
                replay_active = (
                    state["replay_reference_ids"] is not None
                    and int(state["generated_ids"].numel())
                    < state["replay_until_len"]
                )
                generation_overrides = dict(kwargs)
                if replay_active:
                    generation_overrides.update(
                        do_sample=True,
                        top_k=self.gap_regenerate_sampling_top_k,
                        top_p=self.gap_regenerate_sampling_top_p,
                        temperature=self.gap_regenerate_sampling_temperature,
                        random_seed=state["replay_seed"],
                    )
                gen_config = self._make_generation_config(
                    chunk_len, stopping_criteria, **generation_overrides
                )
                request = dict(
                    session_id=state["session"],
                    messages=(
                        state["prompt"]
                        if not state["session_started"] and rebuild_input_ids is None
                        else None
                    ),
                    gen_config=gen_config,
                    stream_response=False,
                    sequence_start=not state["session_started"],
                    sequence_end=False,
                    step=state["session"].step,
                    do_preprocess=False,
                )
                if rebuild_input_ids is not None:
                    request["input_ids"] = rebuild_input_ids.tolist()
                elif state["session_started"]:
                    request["input_ids"] = []
                requests.append(request)

            batch_outputs = []
            for response_stream in self.pipe._infer(
                iter(requests), multiplex=False
            ):
                response = None
                for output in response_stream:
                    response = response.extend(output) if response else output
                batch_outputs.append(response)

            iteration_states = {}
            score_indices = []
            for local_idx, idx in enumerate(active):
                state = states[idx]
                resolved_replay = False
                response = batch_outputs[local_idx]
                if response is None or not response.token_ids:
                    state["done"] = True
                    continue
                prev_generated_len = int(state["generated_ids"].numel())
                new_ids = torch.tensor(
                    response.token_ids, dtype=state["generated_ids"].dtype
                )
                state["generated_ids"] = torch.cat(
                    (state["generated_ids"], new_ids)
                )[:max_out_len]
                state["session"].step += (
                    int(response.input_token_len) + int(response.generate_token_len)
                )
                state["session_started"] = True
                state["rebuild_input_ids"] = None
                if (
                    state["replay_reference_ids"] is not None
                    and int(state["generated_ids"].numel())
                    >= state["replay_until_len"]
                ):
                    resolved_replay = True
                    replay_ids = state["generated_ids"][
                        state["replay_prefix_len"] : state["replay_until_len"]
                    ]
                    reference_ids = state["replay_reference_ids"]
                    changed = not torch.equal(
                        replay_ids.cpu(), reference_ids.cpu()
                    )
                    state["regeneration_changed_windows"].append(changed)
                    state["replay_reference_ids"] = None
                    state["replay_seed"] = None

                iteration_states[idx] = dict(
                    response=response,
                    prev_generated_len=prev_generated_len,
                )
                if (
                    self.gap_regenerate_max_total_rollbacks > 0
                    and not resolved_replay
                    and state["replay_reference_ids"] is None
                    and self._should_score_window(
                        state["generated_ids"], block_length
                    )
                ):
                    score_indices.append(idx)

            proposals_by_idx = {}
            if score_indices:
                proposals = self._query_gap_scorer_batch(
                    [
                        (states[idx]["prompt_ids"], states[idx]["generated_ids"])
                        for idx in score_indices
                    ]
                )
                proposals_by_idx = dict(zip(score_indices, proposals))

            new_active = []
            for idx in active:
                iteration_state = iteration_states.get(idx)
                if iteration_state is None:
                    continue
                state = states[idx]
                response = iteration_state["response"]
                prev_generated_len = iteration_state["prev_generated_len"]
                did_rollback = False
                proposal = proposals_by_idx.get(idx)
                if proposal is not None:
                    frontier_block = int(proposal.get("window_last_block_idx", -1))
                    state["proposed_steps"] += 1
                    state["proposed_tokens"] += int(proposal["proposed_tokens"])
                    state["proposed_block_ids"].extend(
                        int(block["generated_block_idx"])
                        for block in proposal.get("triggered_blocks", [])
                    )
                    can_rollback = (
                        proposal["proposed_tokens"] > 0
                        and state["applied_rollbacks"]
                        < self.gap_regenerate_max_total_rollbacks
                        and int(state["generated_ids"].numel()) >= block_length
                        and frontier_block
                        not in state["applied_frontier_block_set"]
                    )
                    if can_rollback:
                        available_blocks = max(
                            1, int(state["generated_ids"].numel()) // block_length
                        )
                        rollback_blocks = min(
                            self.gap_regenerate_window_blocks, available_blocks
                        )
                        rollback_tokens = rollback_blocks * block_length
                        remaining_budget = (
                            self.gap_regenerate_max_total_tokens
                            - state["applied_rollback_tokens"]
                        )
                        rollback_tokens = min(
                            rollback_tokens,
                            remaining_budget,
                            int(state["generated_ids"].numel()),
                        )
                        can_rollback = rollback_tokens >= block_length
                    if can_rollback:
                        previous_generated_ids = state["generated_ids"].clone()
                        replay_until_len = int(previous_generated_ids.numel())
                        replay_prefix_len = replay_until_len - rollback_tokens
                        state["generated_ids"] = state["generated_ids"][
                            :-rollback_tokens
                        ]
                        state["session"].close()
                        state["session"] = self.pipe.session()
                        state["session_started"] = False
                        state["rebuild_input_ids"] = torch.cat(
                            (state["prompt_ids"], state["generated_ids"])
                        )
                        state["replay_until_len"] = replay_until_len
                        state["replay_prefix_len"] = replay_prefix_len
                        state["replay_reference_ids"] = previous_generated_ids[
                            replay_prefix_len:replay_until_len
                        ].clone()
                        state["replay_seed"] = (
                            self.gap_regenerate_seed
                            + idx * 1000003
                            + frontier_block * 1009
                            + state["applied_rollbacks"]
                        )
                        did_rollback = True
                        state["applied_rollbacks"] += 1
                        state["applied_rollback_tokens"] += rollback_tokens
                        state["applied_frontier_block_set"].add(frontier_block)
                        state["applied_frontier_blocks"].append(frontier_block)
                        state["rollback_window_blocks"].append(
                            int(rollback_tokens // block_length)
                        )

                added_tokens = int(state["generated_ids"].numel()) - prev_generated_len
                if did_rollback:
                    new_active.append(idx)
                elif (
                    int(state["generated_ids"].numel()) < max_out_len
                    and added_tokens > 0
                    and response.finish_reason != "stop"
                ):
                    new_active.append(idx)
                else:
                    state["done"] = True
            active = new_active

        outputs = []
        for idx, state in enumerate(states):
            output_text = self.tokenizer.decode(
                state["generated_ids"], skip_special_tokens=False
            )
            for stop in stopping_criteria:
                output_text = output_text.split(stop)[0]
            outputs.append(output_text)
            self._append_trace(
                dict(
                    input_index=idx,
                    gap_route="lmdeploy_external_regenerate",
                    elapsed_sec=round(time.time() - start_time, 3),
                    generated_tokens=int(state["generated_ids"].numel()),
                    proposed_steps=state["proposed_steps"],
                    proposed_tokens=state["proposed_tokens"],
                    proposed_block_ids=state["proposed_block_ids"],
                    rollback_window_blocks=state["rollback_window_blocks"],
                    applied_frontier_blocks=state["applied_frontier_blocks"],
                    applied_rollbacks=state["applied_rollbacks"],
                    applied_rollback_tokens=state["applied_rollback_tokens"],
                    regeneration_changed_windows=state[
                        "regeneration_changed_windows"
                    ],
                    gap_remask_threshold=self.gap_remask_threshold,
                    gap_remask_start_block=self.gap_remask_start_block,
                    gap_remask_prefix_guard_tokens=self.gap_remask_prefix_guard_tokens,
                    gap_remask_tail_guard_blocks=self.gap_remask_tail_guard_blocks,
                    gap_remask_interval_blocks=self.gap_remask_interval_blocks,
                    gap_regenerate_window_blocks=self.gap_regenerate_window_blocks,
                    gap_regenerate_sampling_top_k=self.gap_regenerate_sampling_top_k,
                    gap_regenerate_sampling_top_p=self.gap_regenerate_sampling_top_p,
                    gap_regenerate_sampling_temperature=self.gap_regenerate_sampling_temperature,
                    gap_score_requests=self.gap_score_requests,
                    gap_score_payloads=self.gap_score_payloads,
                    gap_score_micro_batches=self.gap_score_micro_batches,
                    gap_score_max_micro_batch=self.gap_score_max_micro_batch,
                )
            )
            state["session"].close()
        return outputs

    def close(self):
        proc = getattr(self, "gap_score_subprocess", None)
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        self.gap_score_subprocess = None
