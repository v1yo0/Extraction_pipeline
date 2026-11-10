"""Qwen 3.5 defaults and Ollama's structured-output controls."""

import inspect
import json

from Extraction_pipeline import qwen_corrector
from Extraction_pipeline.pipeline_profiler import sanitize_model
from Extraction_pipeline.run_pipeline import process_single_pdf


def test_default_model_is_accepted_through_the_pipeline():
    model = qwen_corrector.DEFAULT_QWEN_MODEL
    assert model == 'qwen3.5:4b'
    assert inspect.signature(process_single_pdf).parameters['model'].default == model
    assert inspect.signature(qwen_corrector.correct_question).parameters['model'].default == model
    assert sanitize_model(model) == model


def test_qwen35_json_request_disables_thinking(monkeypatch):
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *args):
            return b'{"response":"{\\"answer\\":\\"4\\"}","done":true}'

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(qwen_corrector, 'require_qwen_gpu', lambda *args: {})
    monkeypatch.setattr(qwen_corrector.urllib.request, 'urlopen', fake_urlopen)
    schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}},
              'required': ['answer'], 'additionalProperties': False}
    assert qwen_corrector.call_ollama('2 + 2?', schema) == {'answer': '4'}
    assert requests[0]['model'] == 'qwen3.5:4b'
    assert requests[0]['format'] == schema
    assert requests[0]['think'] is False
    assert 'images' not in requests[0]
