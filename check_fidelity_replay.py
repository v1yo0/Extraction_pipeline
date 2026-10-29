"""Replay local source-backed corrections without rerunning OCR or models."""
import argparse
import json
import time
from pathlib import Path
from Extraction_pipeline.run_pipeline import attach_pdf_prose_evidence
from Extraction_pipeline.source_fidelity import prepare_question_from_pdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = json.loads((args.run / 'candidate_questions.json').read_text(encoding='utf-8'))
    questions = data['questions']
    attach_pdf_prose_evidence(questions, data['metadata']['source_file'])
    start = time.perf_counter()
    changes = []
    for q in questions:
        for change in prepare_question_from_pdf(q):
            changes.append(dict(id=q['local_id'], **change))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'replay.json').write_text(json.dumps(dict(
        elapsed_seconds=time.perf_counter()-start, changes=changes,
        note='Offline replay; no new model calls, no publication approval.'),
        ensure_ascii=False, indent=2), encoding='utf-8')
    # A replay is not a new pipeline candidate: old snapshots/gates describe
    # the old run, so export only the explicitly previewed fields.
    preview = [{key: q.get(key) for key in ('local_id', 'question', 'choices', 'statements',
               'solution', 'answer', 'topic', 'cognitive_level')} for q in questions]
    (args.output / 'preview_questions.json').write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Changed fields:', len(changes), 'seconds:', round(time.perf_counter()-start, 3))


if __name__ == '__main__':
    main()
