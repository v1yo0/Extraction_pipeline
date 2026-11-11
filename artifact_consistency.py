"""Read-only consistency check for one extraction output directory.

This audits claims that can be verified from the present artifact schema. Missing
run/hash links are reported as unverifiable; they are never treated as proof of
same-run provenance.
"""

import argparse
import hashlib
import json
from pathlib import Path


FINAL_KEYS = {
    'id', 'type', 'question', 'options', 'answer', 'solution',
    'topic', 'cognitive_level', 'images',
}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_output(output_dir, project_root, manifest_override=None, source_path=None):
    """Return a JSON-serializable report without changing source or output files."""
    output = Path(output_dir).resolve()
    project = Path(project_root).resolve()
    issues = []

    def issue(code, severity='error', **details):
        issues.append({'code': code, 'severity': severity, **details})

    def read_json(name, required=True):
        path = output / name
        if not path.is_file():
            if required:
                issue('missing_artifact', artifact=name)
            return None
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            issue('invalid_json', artifact=name, detail=str(exc))
            return None

    manifest = manifest_override if manifest_override is not None else read_json('manifest.json')
    quality = read_json('quality.json')
    candidate = read_json('candidate_questions.json')
    final = read_json('questions.json')
    if not isinstance(manifest, dict) or not isinstance(quality, dict) or not isinstance(candidate, dict) or not isinstance(final, list):
        return {'output_dir': str(output), 'passed': False, 'issues': issues}

    records = candidate.get('questions')
    if not isinstance(records, list):
        issue('invalid_candidate_questions')
        records = []
    meta = candidate.get('metadata') if isinstance(candidate.get('metadata'), dict) else {}
    source_name = manifest.get('source_file')
    source_hash = manifest.get('source_sha256')
    if not isinstance(source_name, str) or not isinstance(source_hash, str):
        issue('missing_source_identity')
    else:
        explicit_source = source_path if source_path is not None else manifest.get('source_path')
        if explicit_source is not None and (not isinstance(explicit_source, (str, Path))
                                            or not Path(explicit_source).is_absolute()):
            issue('invalid_source_path', source_path=str(explicit_source))
            source = None
        elif explicit_source:
            source = Path(explicit_source).resolve()
        else:
            source = (project / source_name).resolve()
            if not source.is_relative_to(project):
                issue('invalid_source_path', source_file=source_name)
                source = None
        if source is None or not source.is_file():
            issue('source_unavailable', source_file=source_name)
        elif _sha256(source) != source_hash:
            issue('source_hash_mismatch', source_file=source_name)
    for name, data in [('candidate', meta), ('review', manifest.get('review_metadata'))]:
        if isinstance(data, dict):
            for field, expected in [('source_file', source_name), ('source_sha256', source_hash)]:
                if field in data and data[field] != expected:
                    issue('source_identity_mismatch', artifact=name, field=field)

    if meta.get('total_questions') != len(records) or manifest.get('total_questions') != len(records):
        issue('candidate_count_mismatch', candidate=len(records))
    ids = [record.get('id') for record in records if isinstance(record, dict)]
    if len(ids) != len(records) or len(ids) != len(set(ids)) or any(not value for value in ids):
        issue('duplicate_or_missing_candidate_id')
    review_count = sum(
        record.get('status') != 'automated_checks_passed'
        or bool(record.get('review_issues'))
        or bool(record.get('provenance', {}).get('answer_decision', {}).get('needs_review'))
        for record in records if isinstance(record, dict)
    )
    if quality.get('questions_needing_review') != review_count:
        issue('quality_review_count_mismatch', actual=review_count, reported=quality.get('questions_needing_review'))
    if manifest.get('questions_needing_review') != quality.get('questions_needing_review'):
        issue('manifest_quality_review_count_mismatch', manifest=manifest.get('questions_needing_review'), quality=quality.get('questions_needing_review'))

    ready = quality.get('publication_ready') is True
    gate = quality.get('automated_gate_passed') is True
    reviewed = quality.get('source_review_complete') is True
    if ready != (manifest.get('publication_ready') is True) or ready != (manifest.get('quality_gate_passed') is True):
        issue('publication_gate_disagreement')
    if reviewed != (manifest.get('source_review_complete') is True):
        issue('source_review_disagreement')
    if ready and (not gate or not reviewed):
        issue('publication_without_clearance')
    if manifest.get('publication_ready') is True and not reviewed:
        issue('manifest_published_without_source_review')
    if manifest.get('status') != ('completed' if ready else 'incomplete'):
        issue('manifest_status_disagreement', status=manifest.get('status'))
    if ready:
        review = manifest.get('review_metadata')
        if review is not None:
            if not isinstance(review, dict) or review.get('approval_status') != 'approved' or review.get('source_review_complete') is not True:
                issue('missing_review_approval')
            elif not all(review.get(key) for key in ('candidate_sha256', 'acceptance_sha256', 'approval_sha256', 'reviewer')):
                issue('incomplete_review_approval')
    if manifest.get('draft_export') is True:
        if ready:
            issue('draft_export_with_publication_ready')
        if manifest.get('accepted_questions') != 0:
            issue('draft_accepted_count_mismatch')
    elif not ready and (final or manifest.get('accepted_questions') != 0):
        issue('final_leak_while_gate_closed', final=len(final))
    if (ready or manifest.get('draft_export') is True) and (
            len(final) != len(records) or manifest.get('exported_questions', len(final)) != len(final)
            or (ready and manifest.get('accepted_questions') != len(final))):
        issue('final_count_mismatch', final=len(final), candidate=len(records))

    candidate_by_id = {q.get('id'): q for q in records if isinstance(q, dict)}
    for index, row in enumerate(final):
        if not isinstance(row, dict) or set(row) != FINAL_KEYS:
            issue('final_schema_mismatch', index=index)
            continue
        original = candidate_by_id.get(row['id'])
        if original is None:
            issue('final_id_without_candidate', id=row['id'])
        elif (any(row.get(key) != original.get(key) for key in ('type', 'question', 'cognitive_level'))
              or row.get('solution') != ([original.get('solution')] if original.get('solution') else [])
              or row.get('topic') != (original.get('topic') or '')):
            issue('final_candidate_content_mismatch', id=row['id'])
        if not isinstance(row.get('solution'), list) or any(
                not isinstance(item, str) or not item for item in row['solution']):
            issue('invalid_solution', id=row['id'])
        if original is not None:
            answer = original.get('answer')
            if original.get('type') == 'true_false':
                expected_answer = {key: answer.get(key, '') for key in 'abcd'} if isinstance(answer, dict) else {}
            elif original.get('type') == 'multiple_choice':
                expected_answer = str(answer).strip().upper() if answer else ''
            else:
                expected_answer = str(answer).strip() if answer is not None else ''
            if row.get('answer') != expected_answer:
                issue('final_candidate_content_mismatch', id=row['id'], field='answer')
        for asset in row.get('images', []):
            if (not isinstance(asset, dict) or set(asset) != {'img_url', 'description'}
                    or not isinstance(asset.get('img_url'), str)
                    or not isinstance(asset.get('description'), str)
                    or not asset['description'].strip()):
                issue('invalid_asset_path', id=row['id'])
                continue
            path = asset['img_url']
            target = (output / path).resolve()
            if not target.is_relative_to(output / 'images'):
                issue('asset_outside_output', id=row['id'], asset=asset)
            elif not target.is_file():
                issue('missing_asset', id=row['id'], asset=asset)

    provenance_path = output / 'provenance.jsonl'
    if not provenance_path.is_file():
        issue('missing_artifact', artifact='provenance.jsonl')
    else:
        if manifest.get('provenance_sha256') != _sha256(provenance_path):
            issue('provenance_hash_mismatch')
        try:
            provenance = [json.loads(line) for line in provenance_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            if len(provenance) != len(records):
                issue('provenance_count_mismatch', actual=len(provenance), expected=len(records))
            for row in provenance:
                if row.get('id') not in candidate_by_id or row.get('source_sha256') != source_hash:
                    issue('provenance_identity_mismatch', id=row.get('id'))
        except (OSError, ValueError) as exc:
            issue('invalid_provenance', detail=str(exc))

    audit = read_json('audit.json', required=False)
    if isinstance(audit, dict) and isinstance(audit.get('metadata'), dict):
        if audit['metadata'].get('source_sha256') != source_hash:
            issue('audit_source_hash_mismatch')
    elif manifest.get('use_correction'):
        issue('missing_correction_audit')

    artifact_hashes = manifest.get('artifact_sha256')
    if isinstance(artifact_hashes, dict):
        required_hashes = {
            'questions.json', 'quality.json', 'candidate_questions.json',
            'provenance.jsonl'
        }
        for name in required_hashes - artifact_hashes.keys():
            issue('missing_artifact_hash', artifact=name)
        for name, expected_hash in artifact_hashes.items():
            if not isinstance(name, str) or not isinstance(expected_hash, str):
                issue('invalid_artifact_hash_entry', artifact=str(name))
                continue
            target = (output / name).resolve()
            if not target.is_relative_to(output) or not target.is_file():
                issue('hashed_artifact_missing_or_unsafe', artifact=name)
            elif _sha256(target) != expected_hash:
                issue('artifact_hash_mismatch', artifact=name)
    else:
        # Legacy snapshots did not bind sidecars to one committed run.
        issue('same_run_unverifiable', 'unverifiable', artifacts=['blocks', 'source', 'candidate', 'quality', 'audit'])
    return {'output_dir': str(output), 'run_id': manifest.get('run_id'),
            'passed': not any(item['severity'] == 'error' for item in issues), 'issues': issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--source-path', type=Path, help='Exact source PDF path for an artifact outside the project root')
    parser.add_argument('--report', type=Path, help='Optional report file outside the inspected output')
    args = parser.parse_args()
    report = check_output(args.output_dir, args.project_root, source_path=args.source_path)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        target = args.report.resolve()
        if target.is_relative_to(args.output_dir.resolve()):
            parser.error('--report must be outside the inspected output')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload + '\n', encoding='utf-8')
    print(payload)
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
