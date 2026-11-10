"""Pipeline profiling and granular telemetry sidecar for G0 Bước 6.

Measures end-to-end wall time and stage breakdowns using monotonic clocks:
  - extraction_mineru / stage_extraction
  - load_cache_and_ir / stage_cache_and_ir
  - segmentation / stage_parse_and_chunk
  - qwen_correction / stage_qwen_correction
  - serialize_and_gate

Collects exact token and duration metrics returned by Ollama API without guessing.
Privacy guarantee: Never records prompts, responses, or raw question content.
"""

from __future__ import annotations

import contextlib
import json
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import re

QUESTION_ID_PATTERN = re.compile(
    r'^(?:doc_[a-fA-F0-9]{64}_[pP][1-3]_[qQ][0-9]{1,2}|(?:202[0-9]_[a-zA-Z0-9_-]+_)?[pP][1-3]_[qQ][0-9]{1,2}|[qQ][0-9]{1,2}|sample_[qQ][0-9]{1,2})$'
)
CHUNK_ID_PATTERN = re.compile(r'^(?:c|chunk_)[0-9]{1,4}(?:_[0-9]+)?$', re.IGNORECASE)
MODEL_PATTERN = re.compile(r'^[a-zA-Z0-9._-]+:[a-zA-Z0-9_.-]+$')
DIGEST_PATTERN = re.compile(r'^(?:sha256:)?[a-fA-F0-9]{64}$')

KNOWN_MODELS = {
    'qwen3.5:4b',
    'qwen2.5:3b-instruct-q5_K_M', 'qwen2.5:7b-instruct-q5_K_M',
    'qwen2.5:14b-instruct-q5_K_M', 'qwen2.5:14b-instruct-q4_K_M', 'qwen2.5:72b-instruct-q5_K_M',
    'source_rules_v1', 'qwen2.5:3b', 'qwen2.5:7b', 'qwen2.5:14b',
    'deepseek-math:7b', 'deepseek-math:7b-instruct'
}
KNOWN_MODEL_PREFIXES = ('qwen', 'llama', 'mistral', 'deepseek', 'gemma', 'phi', 'source_rules')

VALID_DONE_REASONS = {'stop', 'length', 'load'}
VALID_STATUSES = {'success', 'failed', 'skipped', 'pending'}
VALID_TASK_TYPES = {
    'stem_correction', 'solution_chunk', 'monolithic_correction', 'unspecified',
    'math_classification', 'monolithic_recovery'
}
VALID_FIELDS = {'stem', 'solution', 'options', 'statements', 'metadata', 'raw'}
VALID_OUTCOMES = {
    'accepted', 'applied_with_warnings', 'pending', 'unspecified'
}
SAFE_ERROR_CODES = {
    'http_error', 'connection_error', 'timeout', 'json_decode_error',
    'length_exceeded', 'schema_error', 'request_failed', 'unknown_error'
}


def sanitize_int(val: Any, default: Optional[int] = None, min_val: int = 0, max_val: int = 2147483647) -> Optional[int]:
    if isinstance(val, int) and not isinstance(val, bool):
        if min_val <= val <= max_val:
            return val
        return default
    if isinstance(val, str) and val.strip().isdigit():
        v = int(val.strip())
        if min_val <= v <= max_val:
            return v
    return default


def sanitize_wall_time(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        v = float(val)
        if 0.0 <= v <= 86400.0:
            return round(v, 6)
    return None


def sanitize_question_id(val: Any, default: Optional[str] = None) -> Optional[str]:
    if isinstance(val, str) and QUESTION_ID_PATTERN.match(val.strip()):
        return val.strip()
    return default


def sanitize_chunk_id(val: Any) -> Optional[str]:
    if isinstance(val, str) and CHUNK_ID_PATTERN.match(val.strip()):
        return val.strip()
    return None


QUANT_SUFFIX = r'(?:-(?:instruct(?:-(?:q[458]_[kK]_[mM]|q8_0))?|q[458]_[kK]_[mM]|q8_0|fp16))?'
STRICT_MODEL_PATTERN = re.compile(
    r'^(?:(?:qwen2\.5(?:-coder)?|qwen3\.5|llama3(?:\.[1-3])?|deepseek-math|mistral|phi3):(?:\d+(?:\.\d+)?b' + QUANT_SUFFIX + r'|latest)|source_rules_v1)$',
    re.IGNORECASE
)


def sanitize_model(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, str):
        v = val.strip()
        if v in KNOWN_MODELS or STRICT_MODEL_PATTERN.match(v):
            return v
    return 'invalid_model_identifier'


def sanitize_digest(val: Any) -> Optional[str]:
    if isinstance(val, str) and DIGEST_PATTERN.match(val.strip()):
        return val.strip()
    return None


def sanitize_outcome(val: Any) -> str:
    if isinstance(val, str) and val.strip().lower() in VALID_OUTCOMES:
        return val.strip().lower()
    return 'unspecified'


def sanitize_done_reason(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in VALID_DONE_REASONS:
        return val.strip().lower()
    return 'unknown'


def sanitize_status(val: Any) -> str:
    if isinstance(val, str) and val.strip().lower() in VALID_STATUSES:
        return val.strip().lower()
    return 'unknown'


def sanitize_task_type(val: Any) -> str:
    if isinstance(val, str) and val.strip() in VALID_TASK_TYPES:
        return val.strip()
    return 'other'


def sanitize_field(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in VALID_FIELDS:
        return val.strip().lower()
    return 'other'




def sanitize_error(error: Any) -> Optional[str]:
    if error is None:
        return None
    if isinstance(error, str):
        err_clean = error.strip().lower()
        if err_clean in SAFE_ERROR_CODES:
            return err_clean
        if 'connection' in err_clean or 'refused' in err_clean or 'url' in err_clean:
            return 'connection_error'
        if 'timeout' in err_clean:
            return 'timeout'
        if 'http' in err_clean:
            return 'http_error'
        if 'json' in err_clean or 'decode' in err_clean:
            return 'json_decode_error'
        return 'unknown_error'
    if isinstance(error, Exception):
        cls_name = error.__class__.__name__.lower()
        if 'timeout' in cls_name:
            return 'timeout'
        if 'connection' in cls_name or 'url' in cls_name or 'refused' in cls_name:
            return 'connection_error'
        if 'http' in cls_name:
            return 'http_error'
        if 'json' in cls_name or 'decode' in cls_name or 'value' in cls_name:
            return 'json_decode_error'
        return 'unknown_error'
    return 'unknown_error'



class PipelineProfiler:
    """Collects stage timing and request telemetry for pipeline runs."""

    def __init__(
        self,
        enabled: bool = True,
        pdf_path: Optional[Any] = None,
        output_dir: Optional[Any] = None,
        mode: Optional[str] = None,
        model: Optional[str] = None,
        source_sha256: Optional[str] = None,
        **kwargs: Any
    ):
        self.enabled = bool(enabled)
        self.pdf_path = str(pdf_path) if pdf_path else None
        self.output_dir = Path(output_dir) if output_dir else None
        self.mode = mode
        self.model = model
        self.source_sha256 = source_sha256
        self.question_count: Optional[int] = None
        self.start_time: Optional[float] = time.monotonic() if self.enabled else None
        self.end_time: Optional[float] = None
        self.total_wall_time_s: Optional[float] = None
        self.stages: Dict[str, Dict[str, Any]] = {}
        self._active_stages: Dict[str, float] = {}
        self.requests: List[Dict[str, Any]] = []
        self.model_requests = self.requests
        self._request_counter: int = 0
        self._lock = threading.Lock()
        self.system_metrics: Dict[str, Any] = {
            'platform': platform.platform(),
            'python_version': sys.version.split()[0],
            'model_digest': None,
            'ram_bytes_total': None,
            'ram_bytes_available': None,
            'vram_bytes_used': None,
            'cold_warm': 'unverified'
        }

    def start_pipeline(self) -> None:
        """Mark pipeline start time using monotonic clock."""
        if not self.enabled:
            return
        self.start_time = time.monotonic()

    def end_pipeline(self) -> None:
        """Mark pipeline end time and compute total wall time."""
        if not self.enabled:
            return
        self.end_time = time.monotonic()
        if self.start_time is not None:
            self.total_wall_time_s = round(self.end_time - self.start_time, 6)

    def set_question_count(self, count: int) -> None:
        """Record number of detected questions."""
        if not self.enabled:
            return
        self.question_count = int(count)

    def start_stage(self, stage_name: str) -> None:
        """Start a named stage timer."""
        if not self.enabled:
            return
        self._active_stages[stage_name] = time.monotonic()

    def end_stage(self, stage_name: str, status: str = 'completed') -> None:
        """End a named stage timer and record elapsed duration."""
        if not self.enabled:
            return
        start = self._active_stages.pop(stage_name, None)
        if start is not None:
            dur = round(time.monotonic() - start, 6)
            if stage_name in self.stages:
                prev = self.stages[stage_name]
                prev['duration_s'] = round(prev['duration_s'] + dur, 6)
                prev['call_count'] = prev.get('call_count', 1) + 1
                if status != 'completed':
                    prev['status'] = status
            else:
                self.stages[stage_name] = {
                    'duration_s': dur,
                    'status': status,
                    'call_count': 1
                }

    def skip_stage(self, stage_name: str, reason: str = 'skipped') -> None:
        """Record a skipped stage with a reason."""
        if not self.enabled:
            return
        if stage_name not in self.stages:
            self.stages[stage_name] = {
                'duration_s': 0.0,
                'status': f'skipped:{reason}',
                'call_count': 0
            }

    @contextlib.contextmanager
    def measure_stage(self, stage_name: str):
        """Context manager for measuring stage wall time."""
        if not self.enabled:
            yield
            return
        self.start_stage(stage_name)
        status = 'completed'
        try:
            yield
        except Exception:
            status = 'failed'
            raise
        finally:
            self.end_stage(stage_name, status=status)

    def record_ollama_request(
        self,
        *,
        wall_time_s: float,
        envelope: Optional[Dict[str, Any]],
        status: str,
        error: Optional[str] = None,
        request_context: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
    ) -> int:
        """Record Ollama API request telemetry.

        Never records prompt or response content. Missing metrics are stored as None (null).
        """
        if not self.enabled:
            return 0

        with self._lock:
            self._request_counter += 1
            current_id = self._request_counter
        ctx = request_context or {}

        # Extract genuine Ollama metrics; missing fields stay None
        ollama_metrics: Dict[str, Any] = {
            'total_duration_ns': None,
            'load_duration_ns': None,
            'prompt_eval_count': None,
            'prompt_eval_duration_ns': None,
            'eval_count': None,
            'eval_duration_ns': None,
            'done_reason': None
        }

        model_digest = None
        if isinstance(envelope, dict):
            ollama_metrics['total_duration_ns'] = sanitize_int(envelope.get('total_duration'), max_val=86400 * 10**9)
            ollama_metrics['load_duration_ns'] = sanitize_int(envelope.get('load_duration'), max_val=86400 * 10**9)
            ollama_metrics['prompt_eval_count'] = sanitize_int(envelope.get('prompt_eval_count'))
            ollama_metrics['prompt_eval_duration_ns'] = sanitize_int(envelope.get('prompt_eval_duration'), max_val=86400 * 10**9)
            ollama_metrics['eval_count'] = sanitize_int(envelope.get('eval_count'))
            ollama_metrics['eval_duration_ns'] = sanitize_int(envelope.get('eval_duration'), max_val=86400 * 10**9)
            ollama_metrics['done_reason'] = sanitize_done_reason(envelope.get('done_reason'))
            raw_digest = envelope.get('model_digest') or envelope.get('digest')
            model_digest = sanitize_digest(raw_digest) if raw_digest else None

        wall_s = sanitize_wall_time(wall_time_s)
        clean_task = sanitize_task_type(ctx.get('purpose', 'unspecified'))
        clean_field = sanitize_field(ctx.get('field'))
        clean_qid = sanitize_question_id(ctx.get('question_id'), default=None)
        clean_chunk = sanitize_chunk_id(ctx.get('chunk_id'))
        raw_model = model or (envelope.get('model') if isinstance(envelope, dict) else None)
        clean_model = sanitize_model(raw_model)
        clean_status = sanitize_status(status)
        clean_error = sanitize_error(error)
        clean_chunk_idx = sanitize_int(ctx.get('chunk_index'), default=None, min_val=0, max_val=1000)

        record = {
            'request_id': current_id,
            'task_type': clean_task,
            'purpose': clean_task,
            'question_id': clean_qid,
            'field': clean_field,
            'field_or_chunk': clean_field,
            'chunk_id': clean_chunk,
            'chunk_index': clean_chunk_idx,
            'model': clean_model,
            'model_digest': model_digest,
            'wall_time_s': wall_s,
            'wall_time_seconds': wall_s,
            'status': clean_status,
            'error': clean_error,
            'question_outcome': sanitize_outcome(ctx.get('outcome', 'pending')),
            'audit_status': None,
            'ollama_metrics': ollama_metrics
        }
        with self._lock:
            self.requests.append(record)
        return current_id

    def update_request_status(
        self,
        request_id: int,
        *,
        status: str,
        error: Optional[Any] = None
    ) -> None:
        """Update terminal status and safe error code for an existing request."""
        if not self.enabled or not request_id:
            return
        with self._lock:
            for r in self.requests:
                if r.get('request_id') == request_id:
                    r['status'] = sanitize_status(status)
                    r['error'] = sanitize_error(error)
                    break

    def record_model_request(
        self,
        *,
        task_type: str = 'unknown',
        question_id: Optional[str] = None,
        field_or_chunk: Optional[str] = None,
        wall_time_seconds: float = 0.0,
        status: str = 'success',
        chunk_id: Optional[str] = None,
        chunk_index: Optional[int] = None,
        envelope: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        outcome: Optional[str] = None,
        model: Optional[str] = None,
    ) -> int:
        """Compatibility wrapper for recording model requests."""
        ctx = {
            'purpose': task_type,
            'question_id': question_id,
            'field': field_or_chunk,
            'chunk_id': chunk_id,
            'chunk_index': chunk_index,
            'outcome': outcome or 'pending'
        }
        return self.record_ollama_request(
            wall_time_s=wall_time_seconds,
            envelope=envelope,
            status=status,
            error=error,
            request_context=ctx,
            model=model
        )

    def update_question_outcome(self, question_id: str, outcome: str) -> None:
        """Update question outcome for all requests of a question."""
        if not self.enabled or not question_id:
            return
        clean_outcome = sanitize_outcome(outcome)
        with self._lock:
            for r in self.requests:
                if r.get('question_id') == question_id:
                    r['question_outcome'] = clean_outcome
                    if r.get('audit_status') is None:
                        r['audit_status'] = clean_outcome

    def compute_summary(self) -> Dict[str, Any]:
        """Compute aggregated request statistics."""
        total_reqs = len(self.requests)
        succ_reqs = sum(1 for r in self.requests if r.get('status') == 'success')
        fail_reqs = sum(1 for r in self.requests if r.get('status') != 'success')

        prompt_tokens_list = [
            r['ollama_metrics']['prompt_eval_count']
            for r in self.requests
            if isinstance(r.get('ollama_metrics', {}).get('prompt_eval_count'), int)
        ]
        eval_tokens_list = [
            r['ollama_metrics']['eval_count']
            for r in self.requests
            if isinstance(r.get('ollama_metrics', {}).get('eval_count'), int)
        ]
        durations_list = [
            r['ollama_metrics']['total_duration_ns'] / 1e9
            for r in self.requests
            if isinstance(r.get('ollama_metrics', {}).get('total_duration_ns'), (int, float))
        ]

        return {
            'total_requests': total_reqs,
            'successful_requests': succ_reqs,
            'failed_requests': fail_reqs,
            'total_prompt_tokens': sum(prompt_tokens_list) if prompt_tokens_list else None,
            'total_eval_tokens': sum(eval_tokens_list) if eval_tokens_list else None,
            'total_ollama_duration_s': round(sum(durations_list), 6) if durations_list else None
        }

    def to_dict(self, source_file: str = '', source_sha256: str = '') -> Dict[str, Any]:
        """Serialize complete profile data to a dictionary."""
        src_file = source_file or self.pdf_path or ''
        src_sha = source_sha256 or self.source_sha256 or ''
        return {
            'metadata': {
                'schema_version': '1.0',
                'profiler_version': 'g0_step6_v1',
                'source_file': str(src_file),
                'source_sha256': str(src_sha),
                'created_at': datetime.now(timezone.utc).isoformat(),
                'total_wall_time_s': self.total_wall_time_s if self.total_wall_time_s is not None else (round((self.end_time or time.monotonic()) - self.start_time, 6) if self.start_time else None),
                'total_questions': self.question_count,
                'stages': self.stages,
                'request_summary': self.compute_summary(),
                'system_metrics': self.system_metrics
            },
            'requests': self.requests
        }

    def write_sidecar(self, output_dir: Optional[Path] = None, source_file: str = '', source_sha256: str = '') -> Path:
        """Write profile.json to destination output directory."""
        target_dir = Path(output_dir or self.output_dir or 'output')
        dest = target_dir / 'profile.json'
        if not self.enabled:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict(source_file=source_file, source_sha256=source_sha256)
        dest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        return dest

    def save(self, output_dir: Optional[Path] = None, source_file: str = '', source_sha256: str = '') -> Path:
        """Alias for write_sidecar."""
        return self.write_sidecar(output_dir=output_dir, source_file=source_file, source_sha256=source_sha256)

    def export_profile(self, output_dir: Optional[Path] = None, source_file: str = '', source_sha256: str = '') -> Path:
        """Finalize pipeline wall time and export profile.json if enabled."""
        if not self.enabled:
            target_dir = Path(output_dir or self.output_dir or 'output')
            return target_dir / 'profile.json'
        if self.end_time is None:
            self.end_pipeline()
        return self.write_sidecar(output_dir=output_dir, source_file=source_file, source_sha256=source_sha256)
