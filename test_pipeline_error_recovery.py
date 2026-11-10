"""Regression checks for malformed Qwen keys and external PDF provenance."""

import json

import pytest

from Extraction_pipeline.artifact_consistency import _sha256, check_output
from Extraction_pipeline.qwen_corrector import correct_question


@pytest.mark.parametrize('retry_valid', [True, False])
def test_duplicate_statement_keys_recover_without_guessing(monkeypatch, retry_valid):
    import Extraction_pipeline.qwen_corrector as module

    monkeypatch.setattr(module, 'count_qwen_tokens', lambda value: max(1, len(value) // 4))
    question = {
        'id': 'P2_Q04', 'type': 'true_false', 'question': 'Xét các mệnh đề.',
        'solution': '', 'answer': None, 'review_issues': [],
        'statements': [{'key': key, 'text': f'Mệnh đề {key}.'} for key in 'abcd'],
        'provenance': {}, 'snapshots': {}, 'diffs': {},
    }
    malformed = [{'key': key, 'text': f'Sửa {index}.'}
                 for index, key in enumerate('bcdb')]
    repaired = [{'key': key, 'text': f'Sửa {key}.'} for key in 'abcd']
    calls = []

    def fake_call(*args, **kwargs):
        calls.append(args[0])
        statements = malformed if len(calls) == 1 or not retry_valid else repaired
        return ({'corrected_question': question['question'],
                 'corrected_solution': '', 'corrected_statements': statements,
                 'needs_review': False, 'correction_notes': ''}, '{}')

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    monkeypatch.setattr(module, 'call_ollama_with_length_retry',
                        lambda *args, **kwargs: ({'topic': 'Hàm số mũ, logarit',
                                                   'cognitive_level': 'Nhận biết'}, '{}'))
    result, _ = correct_question(question)
    assert len(calls) == 2
    assert [item['key'] for item in result['statements']] == list('abcd')
    if retry_valid:
        assert 'qwen_statement_keys_invalid:source_statements_retained' not in result['review_issues']
    else:
        assert result['statements'] == question['statements']
        assert 'qwen_statement_keys_invalid:source_statements_retained' in result['review_issues']


def test_external_source_path_is_hash_verified(tmp_path):
    project = tmp_path / 'project'
    output = project / 'output'
    output.mkdir(parents=True)
    source = tmp_path / 'input' / 'exam.pdf'
    source.parent.mkdir()
    source.write_bytes(b'%PDF-1.4 test')
    (output / 'quality.json').write_text(json.dumps({
        'questions_needing_review': 0, 'publication_ready': False,
        'automated_gate_passed': False, 'source_review_complete': False}))
    (output / 'candidate_questions.json').write_text(json.dumps({
        'metadata': {'total_questions': 0}, 'questions': []}))
    (output / 'questions.json').write_text('[]')
    (output / 'provenance.jsonl').write_text('')
    manifest = {
        'source_file': source.name, 'source_path': str(source),
        'source_sha256': _sha256(source), 'total_questions': 0,
        'questions_needing_review': 0, 'publication_ready': False,
        'quality_gate_passed': False, 'source_review_complete': False,
        'status': 'incomplete', 'accepted_questions': 0,
        'provenance_sha256': _sha256(output / 'provenance.jsonl'),
    }
    report = check_output(output, project, manifest_override=manifest)
    assert report['passed']
    assert not any(item['code'] in ('source_unavailable', 'source_hash_mismatch')
                   for item in report['issues'])
    source.write_bytes(b'%PDF-1.4 changed')
    report = check_output(output, project, manifest_override=manifest)
    assert any(item['code'] == 'source_hash_mismatch' for item in report['issues'])


def test_draft_questions_are_exported_without_publication(tmp_path):
    project = tmp_path / 'project'
    output = project / 'output'
    output.mkdir(parents=True)
    source = project / 'exam.pdf'
    source.write_bytes(b'%PDF-1.4 test')
    source_hash = _sha256(source)
    candidate = {
        'id': 'q1', 'type': 'multiple_choice', 'question': 'Câu hỏi?',
        'answer': None, 'solution': '', 'topic': None,
        'cognitive_level': 'nhận biết', 'status': 'needs_review',
        'review_issues': ['answer_missing'], 'provenance': {},
    }
    final = {
        'id': 'q1', 'type': 'multiple_choice', 'question': 'Câu hỏi?',
        'options': ['A. 1', 'B. 2', 'C. 3', 'D. 4'], 'answer': '',
        'solution': '', 'topic': '', 'cognitive_level': 'nhận biết',
        'images': [],
    }
    (output / 'candidate_questions.json').write_text(json.dumps({
        'metadata': {'total_questions': 1}, 'questions': [candidate]}))
    (output / 'questions.json').write_text(json.dumps([final]))
    (output / 'quality.json').write_text(json.dumps({
        'questions_needing_review': 1, 'publication_ready': False,
        'automated_gate_passed': False, 'source_review_complete': False}))
    (output / 'provenance.jsonl').write_text(json.dumps({
        'id': 'q1', 'source_sha256': source_hash}) + '\n')
    manifest = {
        'source_file': 'exam.pdf', 'source_sha256': source_hash,
        'total_questions': 1, 'questions_needing_review': 1,
        'publication_ready': False, 'quality_gate_passed': False,
        'source_review_complete': False, 'status': 'incomplete',
        'accepted_questions': 0, 'exported_questions': 1,
        'draft_export': True,
        'provenance_sha256': _sha256(output / 'provenance.jsonl'),
    }
    report = check_output(output, project, manifest_override=manifest)
    assert report['passed'], report['issues']
    final['answer'] = 'A'
    (output / 'questions.json').write_text(json.dumps([final]))
    report = check_output(output, project, manifest_override=manifest)
    assert any(issue['code'] == 'final_candidate_content_mismatch' for issue in report['issues'])
