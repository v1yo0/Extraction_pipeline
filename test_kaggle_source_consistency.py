"""Regression checks for source PDFs mounted outside the pipeline workspace."""

from pathlib import Path
import json

from Extraction_pipeline.artifact_consistency import check_output


def test_exact_external_source_is_checked_without_scanning(tmp_path, monkeypatch):
    project = tmp_path / 'working'
    project.mkdir()
    source = tmp_path / 'input' / 'paper.pdf'
    source.parent.mkdir()
    source.write_bytes(b'%PDF-1.4 example')
    import hashlib
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / 'output'
    output.mkdir()
    (output / 'quality.json').write_text(json.dumps({}), encoding='utf-8')
    (output / 'candidate_questions.json').write_text(json.dumps({'questions': []}), encoding='utf-8')
    (output / 'questions.json').write_text('[]', encoding='utf-8')

    def no_scan(self, *args, **kwargs):
        raise AssertionError('source scan should not run with an exact path')

    monkeypatch.setattr(Path, 'rglob', no_scan)
    manifest = {'source_file': 'Data/paper.pdf', 'source_sha256': source_hash}
    report = check_output(output, project, manifest_override=manifest,
                          source_path=source)
    assert not any(item['code'].startswith('source_') for item in report['issues'])

    source.write_bytes(b'%PDF-1.4 changed')
    report = check_output(output, project, manifest_override=manifest,
                          source_path=source)
    assert any(item['code'] == 'source_hash_mismatch' for item in report['issues'])
