import concurrent.futures
import json
import os
import tempfile
import time

from .lmdeploy_gap_remask_patch import (
    GAP_REMASK_STRATEGY,
    apply_gap_remask_patch,
    gap_remask_head_loaded,
    get_remask_trace,
    reset_remask_trace,
)
from .lmdeploy_with_tf_above_v4_33 import LMDeploywithChatTemplate


class LMDeployGapRemaskwithChatTemplate(LMDeploywithChatTemplate):
    """LMDeploy SDAR wrapper with installed-LMDeploy GAP remask patching."""

    @staticmethod
    def _remask_enabled() -> bool:
        return os.getenv('SDAR_ENABLE_REMASK', '1').strip().lower() in {
            '1', 'true', 'yes', 'on'
        }

    @staticmethod
    def _history_rollback_enabled() -> bool:
        return os.getenv('SDAR_ENABLE_HISTORY_ROLLBACK', '0').strip().lower() in {
            '1', 'true', 'yes', 'on'
        }

    def _append_remask_trace(self, inputs, outputs, max_out_len):
        trace_path = os.getenv('SDAR_LMDEPLOY_REMASK_TRACE_PATH', '').strip()
        if not trace_path:
            return
        trace = get_remask_trace()
        marker_path = getattr(self, '_gap_remask_head_marker_path', '')
        marker_loaded = bool(marker_path and os.path.exists(marker_path))
        record = dict(
            remask_enabled=self._remask_enabled(),
            batch_size=len(inputs),
            max_out_len=max_out_len,
            commit_threshold=os.getenv('SDAR_LMDEPLOY_COMMIT_THRESHOLD', ''),
            repair_threshold=os.getenv('SDAR_LMDEPLOY_REPAIR_THRESHOLD', ''),
            commit_window_blocks=os.getenv('SDAR_LMDEPLOY_COMMIT_WINDOW_BLOCKS', ''),
            commit_budget_tokens=os.getenv('SDAR_LMDEPLOY_COMMIT_BUDGET_TOKENS', ''),
            repair_window_blocks=os.getenv('SDAR_LMDEPLOY_REPAIR_WINDOW_BLOCKS', ''),
            max_repair_tokens=os.getenv('SDAR_LMDEPLOY_MAX_REPAIR_TOKENS', ''),
            net_growth_tokens=os.getenv('SDAR_LMDEPLOY_NET_GROWTH_TOKENS', ''),
            policy_temperature=os.getenv('SDAR_LMDEPLOY_POLICY_TEMPERATURE', ''),
            repair_start_block=os.getenv('SDAR_LMDEPLOY_REPAIR_START_BLOCK', ''),
            gap_remask_head_loaded=marker_loaded or gap_remask_head_loaded(),
            gap_remask_head_marker_path=marker_path,
            steps_with_remask=trace['steps_with_remask'],
            total_remasked_tokens=trace['total_remasked_tokens'],
            remasked_tokens_per_step=trace['remasked_tokens_per_step'],
            total_eligible_blocks=trace['total_eligible_blocks'],
            eligible_blocks_per_step=trace['eligible_blocks_per_step'],
            dllm_masked_tokens=trace['dllm_masked_tokens'],
            dllm_unmasked_tokens=trace['dllm_unmasked_tokens'],
            dllm_cached_tokens=trace['dllm_cached_tokens'],
            editable_visible_tokens=trace['editable_visible_tokens'],
            editable_visible_tokens_per_step=trace['editable_visible_tokens_per_step'],
            max_remask_prob=trace['max_remask_prob'],
            mean_eligible_remask_prob=trace['mean_eligible_remask_prob'],
            gap_logits_missing_steps=trace['gap_logits_missing_steps'],
            gap_logits_shape_mismatch_steps=trace['gap_logits_shape_mismatch_steps'],
            pre_unmasked_blocks_total=trace['pre_unmasked_blocks_total'],
            pre_unmasked_blocks_per_step=trace['pre_unmasked_blocks_per_step'],
            get_logits_hook_steps=trace['get_logits_hook_steps'],
            gap_logits_set_steps=trace['gap_logits_set_steps'],
            history_rollback_events=trace['history_rollback_events'],
            history_rollback_tokens=trace['history_rollback_tokens'],
            history_rollback_window_tokens=trace['history_rollback_window_tokens'],
            prompt_chars=[len(str(item)) for item in inputs],
            output_chars=[len(str(item)) for item in outputs],
        )
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
        with open(trace_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=True) + '\n')

    def _configure_gap_runtime(self, added_model_kwargs: dict):
        remask_enabled = self._remask_enabled()
        if not remask_enabled:
            return remask_enabled
        marker_path = os.getenv('SDAR_LMDEPLOY_REMASK_HEAD_MARKER_PATH', '').strip()
        if not marker_path:
            marker_dir = tempfile.gettempdir()
            marker_path = os.path.join(
                marker_dir,
                f'sdar_gap_remask_head_loaded_{os.getpid()}_{time.time_ns()}.json',
            )
            os.environ['SDAR_LMDEPLOY_REMASK_HEAD_MARKER_PATH'] = marker_path
        self._gap_remask_head_marker_path = marker_path
        if os.path.exists(marker_path):
            os.remove(marker_path)
        os.environ['SDAR_LMDEPLOY_COMMIT_THRESHOLD'] = str(
            added_model_kwargs.pop(
                'commit_threshold',
                added_model_kwargs.get('dllm_confidence_threshold', 0.95),
            )
        )

        if remask_enabled:
            repair_threshold = added_model_kwargs.pop(
                'repair_threshold',
                added_model_kwargs.pop('gap_remask_threshold', 0.5),
            )
            max_repair_tokens = added_model_kwargs.pop('max_repair_tokens', 3)
            repair_start_block = added_model_kwargs.pop(
                'repair_start_block',
                added_model_kwargs.pop('gap_remask_start_block', 0),
            )
        else:
            repair_threshold = 2.0
            max_repair_tokens = 0
            repair_start_block = 1 << 30

        os.environ['SDAR_LMDEPLOY_REPAIR_THRESHOLD'] = str(repair_threshold)
        os.environ['SDAR_LMDEPLOY_COMMIT_WINDOW_BLOCKS'] = str(
            added_model_kwargs.pop('commit_window_blocks', 4)
        )
        os.environ['SDAR_LMDEPLOY_COMMIT_BUDGET_TOKENS'] = str(
            added_model_kwargs.pop('commit_budget_tokens', 4)
        )
        os.environ['SDAR_LMDEPLOY_REPAIR_WINDOW_BLOCKS'] = str(
            added_model_kwargs.pop('repair_window_blocks', 8)
        )
        os.environ['SDAR_LMDEPLOY_MAX_REPAIR_TOKENS'] = str(max_repair_tokens)
        os.environ['SDAR_LMDEPLOY_NET_GROWTH_TOKENS'] = str(
            added_model_kwargs.pop('net_growth_tokens', 1)
        )
        os.environ['SDAR_LMDEPLOY_POLICY_TEMPERATURE'] = str(
            added_model_kwargs.pop(
                'policy_temperature',
                added_model_kwargs.get('temperature', 0.0),
            )
        )
        os.environ['SDAR_LMDEPLOY_REPAIR_START_BLOCK'] = str(repair_start_block)
        return remask_enabled

    def _load_model(self, path: str, added_model_kwargs: dict = dict()):
        added_model_kwargs = added_model_kwargs.copy()
        os.environ['SDAR_LMDEPLOY_MODEL_PATH'] = os.path.abspath(path)
        remask_enabled = self._configure_gap_runtime(added_model_kwargs)
        if not remask_enabled:
            super()._load_model(path, added_model_kwargs)
            return

        apply_gap_remask_patch()
        super()._load_model(path, added_model_kwargs)
        marker_loaded = bool(
            getattr(self, '_gap_remask_head_marker_path', '')
            and os.path.exists(self._gap_remask_head_marker_path)
        )
        if remask_enabled and not (marker_loaded or gap_remask_head_loaded()):
            self.logger.warning(
                'GAP remask head weights were not loaded; remask decisions will use random initialization.'
            )

    def _generate_via_async_engine(self, inputs, max_out_len, stopping_criteria, **kwargs):
        import asyncio

        messages = self._prepare_messages(inputs)
        sampling_kwargs = self._build_generation_config(
            max_out_len, stopping_criteria, **kwargs
        )
        self.logger.info('Sampling Params of LMDeploy: ')
        self.logger.info(sampling_kwargs)

        idle_timeout = max(
            5.0, float(os.getenv('SDAR_LMDEPLOY_IDLE_TIMEOUT_SEC', '60'))
        )
        block_size = max(
            1, int(getattr(self.pipe.backend_config, 'dllm_block_length', 4) or 4)
        )
        effective_max_out_len = max_out_len
        if effective_max_out_len is None:
            effective_max_out_len = getattr(sampling_kwargs, 'max_new_tokens', None)
        if effective_max_out_len is None:
            effective_max_out_len = self.generation_kwargs.get('max_new_tokens')
        if effective_max_out_len is None:
            effective_max_out_len = 1024
        synthetic_finish_min_tokens = max(
            block_size * 8,
            int(
                os.getenv(
                    'SDAR_LMDEPLOY_SYNTHETIC_FINISH_MIN_TOKENS',
                    str(max(block_size * 8, min(128, effective_max_out_len // 2))),
                )
            ),
        )
        max_consecutive_timeouts = max(
            1, int(os.getenv('SDAR_LMDEPLOY_MAX_CONSECUTIVE_TIMEOUTS', '2'))
        )
        loop = self.pipe.internal_thread.loop
        outputs = []

        for message in messages:
            session = self.pipe.session_mgr.get()
            agen = self.pipe.async_engine.generate(
                messages=message,
                session_id=session,
                gen_config=sampling_kwargs,
                stream_response=True,
                sequence_start=True,
                sequence_end=True,
                do_preprocess=False,
            )
            response_parts = []
            last_gen_len = 0
            synthetic_finish = False
            consecutive_timeouts = 0
            next_future = None
            try:
                while True:
                    next_future = asyncio.run_coroutine_threadsafe(agen.__anext__(), loop)
                    try:
                        item = next_future.result(timeout=idle_timeout)
                    except StopAsyncIteration:
                        break
                    except concurrent.futures.TimeoutError:
                        if next_future.done():
                            try:
                                item = next_future.result(timeout=0)
                            except StopAsyncIteration:
                                break
                            except Exception:
                                pass
                            else:
                                consecutive_timeouts = 0
                                if item.response:
                                    response_parts.append(item.response)
                                last_gen_len = max(
                                    last_gen_len,
                                    int(getattr(item, 'generate_token_len', 0) or 0),
                                )
                                if getattr(item, 'finish_reason', None) is not None:
                                    break
                                continue
                        consecutive_timeouts += 1
                        if (
                            last_gen_len >= synthetic_finish_min_tokens
                            and consecutive_timeouts >= max_consecutive_timeouts
                        ):
                            synthetic_finish = True
                            self.logger.warning(
                                'LMDeploy async generator stalled at %d tokens; synthesize finish (threshold=%d, timeouts=%d).',
                                last_gen_len,
                                synthetic_finish_min_tokens,
                                consecutive_timeouts,
                            )
                            next_future.cancel()
                            try:
                                next_future.result(timeout=1)
                            except Exception:
                                pass
                            break
                        raise

                    consecutive_timeouts = 0
                    if item.response:
                        response_parts.append(item.response)
                    last_gen_len = max(
                        last_gen_len,
                        int(getattr(item, 'generate_token_len', 0) or 0),
                    )
                    if getattr(item, 'finish_reason', None) is not None:
                        break
            finally:
                if next_future is not None:
                    next_future.cancel()
                try:
                    asyncio.run_coroutine_threadsafe(session.async_abort(), loop).result(
                        timeout=5
                    )
                except Exception:
                    pass
                try:
                    asyncio.run_coroutine_threadsafe(agen.aclose(), loop).result(timeout=5)
                except Exception:
                    pass
                if self.pipe.session_mgr.has(session.session_id):
                    self.pipe.session_mgr.remove(session)

            if synthetic_finish:
                self.logger.info(
                    'Synthetic length finish for session %s at %d tokens.',
                    session.session_id,
                    last_gen_len,
                )
            outputs.append(''.join(response_parts))

        return outputs

    def generate(self, inputs, max_out_len, stopping_criteria=[], **kwargs):
        if not self._remask_enabled():
            return super().generate(
                inputs,
                max_out_len,
                stopping_criteria=stopping_criteria,
                **kwargs,
            )

        reset_remask_trace()
        use_base_generate = not self._history_rollback_enabled()
        debug_flag = os.getenv('SDAR_LMDEPLOY_GAP_REMASK_DEBUG', '').strip().lower()
        if debug_flag in {'1', 'true', 'yes', 'on'}:
            prompt_lens = [len(str(item)) for item in inputs]
            self.logger.info(
                'GAP remask generate begin: batch=%d max_out_len=%s prompt_chars_min=%s prompt_chars_max=%s '
                'history_rollback=%s generate_path=%s',
                len(inputs),
                max_out_len,
                min(prompt_lens) if prompt_lens else 0,
                max(prompt_lens) if prompt_lens else 0,
                self._history_rollback_enabled(),
                'base' if use_base_generate else 'async_wrapper',
            )
            start = time.time()
            if use_base_generate:
                outputs = super().generate(
                    inputs,
                    max_out_len,
                    stopping_criteria=stopping_criteria,
                    **kwargs,
                )
            else:
                outputs = self._generate_via_async_engine(
                    inputs,
                    max_out_len,
                    stopping_criteria=stopping_criteria,
                    **kwargs,
                )
            self._append_remask_trace(inputs, outputs, max_out_len)
            trace = get_remask_trace()
            self.logger.info(
                'GAP remask generate end: batch=%d elapsed=%.2fs output_chars_min=%s output_chars_max=%s '
                'remask_steps=%d remask_tokens=%d',
                len(inputs),
                time.time() - start,
                min(len(str(item)) for item in outputs) if outputs else 0,
                max(len(str(item)) for item in outputs) if outputs else 0,
                trace['steps_with_remask'],
                trace['total_remasked_tokens'],
            )
            return outputs
        if use_base_generate:
            outputs = super().generate(
                inputs,
                max_out_len,
                stopping_criteria=stopping_criteria,
                **kwargs,
            )
        else:
            outputs = self._generate_via_async_engine(
                inputs,
                max_out_len,
                stopping_criteria=stopping_criteria,
                **kwargs,
            )
        self._append_remask_trace(inputs, outputs, max_out_len)
        return outputs
