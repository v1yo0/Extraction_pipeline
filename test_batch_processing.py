"""Batch runs keep per-file artifacts and continue after an individual failure."""

import json
import sys
from pathlib import Path

from Extraction_pipeline import run_pipeline


def test_nested_batch_records_failure_then_resumes_without_reprocessing_success(tmp_path, monkeypatch):
    monkeypatch.setattr(run_pipeline, 'write_json_atomic',
                        lambda path, value: path.write_text(json.dumps(value), encoding='utf-8'))
    root = tmp_path / 'mounted_dataset' / 'Data'
    failed_pdf = root / 'NoSolutionTest' / '2025' / 'bad.PDF'
    good_pdf = root / 'SolutionTest' / '2026' / 'good.pdf'
    for pdf in (failed_pdf, good_pdf):
        pdf.parent.mkdir(parents=True)
        pdf.write_bytes(pdf.name.encode())
    output = tmp_path / 'output'
    visited = []

    def first_run(pdf, dest, **kwargs):
        visited.append(pdf.name)
        if pdf == failed_pdf:
            raise ValueError('bad source')
        checkpoint = json.loads((output / 'batch_summary.json').read_text(encoding='utf-8'))
        assert checkpoint[0]['status'] == 'failed'
        assert checkpoint[1]['status'] == 'pending'
        dest.mkdir(parents=True)
        (dest / 'questions.json').write_text('[]', encoding='utf-8')
        (dest / 'manifest.json').write_text(json.dumps({
            'execution_status': 'completed', 'source_sha256': run_pipeline.sha256(pdf),
            'publication_ready': False,
        }), encoding='utf-8')
        return {'quality': {'publication_ready': False, 'questions_needing_review': 2}}

    monkeypatch.setattr(run_pipeline, 'process_single_pdf', first_run)
    monkeypatch.setattr(sys, 'argv', ['run_pipeline', str(root), '--output', str(output)])
    assert run_pipeline.main() == 1
    assert visited == ['bad.PDF', 'good.pdf']
    summary = json.loads((output / 'batch_summary.json').read_text(encoding='utf-8'))
    assert [row['status'] for row in summary] == ['failed', 'completed']
    assert summary[0]['source_file'] == 'NoSolutionTest/2025/bad.PDF'
    assert summary[1]['source_file'] == 'SolutionTest/2026/good.pdf'
    assert json.loads((output / 'NoSolutionTest/2025' /
                       (failed_pdf.stem + '-' + run_pipeline.sha256(failed_pdf)[:10]) /
                       'run_failure.json').read_text(encoding='utf-8'))['error'] == 'bad source'

    def second_run(pdf, dest, **kwargs):
        assert pdf == failed_pdf
        assert dest.name.endswith('-attempt-2')
        dest.mkdir(parents=True)
        (dest / 'questions.json').write_text('[]', encoding='utf-8')
        (dest / 'manifest.json').write_text(json.dumps({
            'execution_status': 'completed', 'source_sha256': run_pipeline.sha256(pdf),
            'publication_ready': False,
        }), encoding='utf-8')
        return {'quality': {'publication_ready': False, 'questions_needing_review': 1}}

    monkeypatch.setattr(run_pipeline, 'process_single_pdf', second_run)
    assert run_pipeline.main() == 0
    summary = json.loads((output / 'batch_summary.json').read_text(encoding='utf-8'))
    assert [row['status'] for row in summary] == ['completed', 'skipped']

    monkeypatch.setattr(run_pipeline, 'process_single_pdf',
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('should skip')))
    assert run_pipeline.main() == 0
    summary = json.loads((output / 'batch_summary.json').read_text(encoding='utf-8'))
    assert [row['status'] for row in summary] == ['skipped', 'skipped']


def test_unreadable_pdf_is_logged_and_next_pdf_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(run_pipeline, 'write_json_atomic',
                        lambda path, value: path.write_text(json.dumps(value), encoding='utf-8'))
    root = tmp_path / 'Data'
    root.mkdir()
    bad = root / 'a.pdf'
    good = root / 'b.pdf'
    bad.write_bytes(b'bad')
    good.write_bytes(b'good')
    original_sha = run_pipeline.sha256

    def fake_sha(path):
        if path == bad:
            raise OSError('cannot read PDF')
        return original_sha(path)

    monkeypatch.setattr(run_pipeline, 'sha256', fake_sha)
    monkeypatch.setattr(run_pipeline, 'process_single_pdf',
                        lambda pdf, dest, **kwargs: {'quality': {'publication_ready': False}})
    output = tmp_path / 'output'
    monkeypatch.setattr(sys, 'argv', ['run_pipeline', str(root), '--output', str(output)])
    assert run_pipeline.main() == 1
    summary = json.loads((output / 'batch_summary.json').read_text(encoding='utf-8'))
    assert [row['status'] for row in summary] == ['failed', 'completed']
    failure = json.loads((Path(summary[0]['output_dir']) /
                          'run_failure.json').read_text(encoding='utf-8'))
    assert failure['error'] == 'cannot read PDF'
