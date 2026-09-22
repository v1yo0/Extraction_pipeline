"""Run one PDF or recursively process a dataset, with explicit quality gates (Streamlined without VLM)."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.chunker import parse_document
from pipeline.extraction import extract_pdf, sha256
from pipeline.latex_sanitizer import latex_issues, text_fields
from pipeline.llm_structurer import classify, source_topic


def validate(questions, document_issues, directory):
    # Critical blocking issues vs informative notices
    critical_prefixes = ('choices.', 'statements.', 'question:unbalanced_', 'solution:unbalanced_', 'question:unclosed_', 'solution:unclosed_')
    
    for q in questions:
        issues = list(q['review_issues'])
        for field, text in text_fields(q):
            field_issues = latex_issues(text)
            issues.extend(field + ':' + x for x in field_issues)
            
        if q['type'] == 'multiple_choice':
            if set(q['choices']) != set('ABCD'):
                issues.append('missing_choices')
            vals = [re.sub(r'\s+', '', v) for v in q['choices'].values()]
            if len(set(vals)) < len(vals):
                issues.append('duplicate_choices')
            if q['answer'] is not None and q['answer'] not in q['choices']:
                issues.append('invalid_choice_answer')
                
        if q['type'] == 'true_false':
            if [s['key'] for s in q['statements']] != list('abcd'):
                issues.append('missing_statements')
            if any(s['answer'] is None for s in q['statements']):
                issues.append('missing_statement_answers')
                
        for name in q['question_images'] + q['solution_images']:
            path = (directory / name).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.is_file():
                issues.append('missing_or_unsafe_image:' + name)
                
        if q['bloom'] is None:
            issues.append('bloom_unclassified')
        if q['topic'] is None:
            issues.append('topic_unclassified')
        if q['topic'] == 'Hình học không gian' and not any(
            word in q['question'].lower()
            for word in ['không gian', 'hình chóp', 'lăng trụ', 'hình hộp', 'khối', 'hình nón', 'hình trụ', 'mặt cầu']
        ):
            issues.append('spatial_topic_without_spatial_evidence')
            
        q['review_issues'] = sorted(set(issues))
        
        # Determine question status:
        # Note: answer_table_disagreement is an informative provenance record, not a blocker if answer exists
        blocking_issues = [
            iss for iss in q['review_issues']
            if iss not in ('answer_table_disagreement',)
        ]
        q['status'] = 'needs_review' if blocking_issues else 'automated_checks_passed'
        
    return {
        'questions': len(questions),
        'by_type': dict(Counter(q['type'] for q in questions)),
        'document_issues': document_issues,
        'questions_needing_review': sum(q['status'] == 'needs_review' for q in questions),
        'issue_counts': dict(Counter(x for q in questions for x in q['review_issues'])),
        'latex_fields_checked': sum(1 for q in questions for _ in text_fields(q)),
        'latex_fields_with_issues': sum(bool(latex_issues(t)) for q in questions for _, t in text_fields(q)),
        'publication_ready': False,
        'note': 'Automated checks are not a source-fidelity score or proof of 10/10. Source and rendered-math review required.'
    }


def write_preview(data, output):
    parts = [
        '<!doctype html><meta charset="utf-8"><title>Đối chiếu trích xuất</title>'
        '<style>body{max-width:1000px;margin:40px auto;font:16px/1.6 system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f8;padding:16px}img{max-width:650px;max-height:420px}small{color:#555}h2{border-top:2px solid #ddd;padding-top:20px}.tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;margin-right:8px}.pass{background:#e6f4ea;color:#137333}.warn{background:#fef7e0;color:#b06000}</style>'
        '<h1>Đối chiếu dữ liệu trích xuất</h1>'
        '<p>Công thức hiển thị dưới dạng mã LaTeX để kiểm tra; trang review.html chính thức có KaTeX render.</p>'
    ]
    for q in data['questions']:
        status_cls = 'pass' if q.get('status') == 'automated_checks_passed' else 'warn'
        parts.append(f'<h2>{q["id"]} <span class="tag {status_cls}">{q.get("status")}</span></h2>')
        parts.append(f'<small>Trang: {html.escape(json.dumps(q["provenance"]["pages"]))}</small>')
        for field, text in text_fields(q):
            if text:
                parts.append(f'<h3>{field}</h3><pre>{html.escape(text)}</pre>')
        for image in dict.fromkeys(q['question_images'] + q['solution_images']):
            parts.append(f'<img src="{html.escape(image, quote=True)}">')
        ans_str = str(q['answer'])
        if any(e.get('source') == 'answer_table' for e in q['provenance'].get('answer_evidence', [])):
            if any('disagreement' in str(e) for e in q['provenance'].get('answer_evidence', [])):
                ans_str += ' (Ưu tiên Lời giải; Bảng đáp án khác)'
        parts.append(f'<p><strong>Đáp án:</strong> {html.escape(ans_str)} | <strong>Bloom:</strong> {html.escape(str(q["bloom"]))} | <strong>Topic:</strong> {html.escape(str(q["topic"]))}</p>')
        if q['review_issues']:
            parts.append(f'<pre>{html.escape(chr(10).join(q["review_issues"]))}</pre>')
    output.write_text('\n'.join(parts), encoding='utf-8')


def clean_question_for_export(q):
    """Keep only essential clean fields for production output (Scheme B: separate images)."""
    statements = []
    if q.get('type') == 'true_false':
        for s in q.get('statements', []):
            statements.append({
                'key': s['key'],
                'text': s['text'],
                'answer': s.get('answer')
            })
    return {
        'id': q['id'],
        'part': q['part'],
        'question_number': q['question_number'],
        'type': q['type'],
        'question': q['question'],
        'choices': q.get('choices', {}),
        'statements': statements,
        'answer': q.get('answer'),
        'solution': q.get('solution', ''),
        'topic': q.get('topic'),
        'bloom': q.get('bloom'),
        'question_images': q.get('question_images', []),
        'solution_images': q.get('solution_images', [])
    }


def process_single_pdf(pdf_path, output_json_dir='output', *, mode='ocr', mineru_exe=None, extraction_dir=None, use_llm=True, model='qwen2.5:7b', base_url='http://127.0.0.1:11434', classification_cache=None, overwrite=False, reuse_source=False):
    pdf = Path(pdf_path).resolve()
    if not pdf.is_file() or pdf.suffix.lower() != '.pdf':
        raise ValueError('Input must be a PDF file')
    output = Path(output_json_dir).resolve()
    if pdf.is_relative_to(output):
        raise ValueError('Output directory must not contain source PDF')
    workspace = Path(__file__).resolve().parent.parent
    if any(output.is_relative_to(workspace / name) for name in ['Data', 'VNHSGE']):
        raise ValueError('Data and VNHSGE are read-only source directories')
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise ValueError('Output must be empty; choose a new output directory or specify --overwrite')
    output.mkdir(parents=True, exist_ok=True)
    
    print('Extracting:', pdf.name, flush=True)
    text, spans = extract_pdf(pdf, output, mode, mineru_exe, extraction_dir, reuse_source=reuse_source)
    questions, document_issues = parse_document(text, spans)
    
    label_cache = {}
    if classification_cache:
        cached = json.loads(Path(classification_cache).read_text(encoding='utf-8'))
        if cached['metadata']['source_sha256'] != sha256(pdf):
            raise ValueError('Classification cache source hash mismatch')
        label_cache = {q['id']: q for q in cached['questions']}
        
    print('Detected questions:', len(questions), flush=True)
    for i, q in enumerate(questions):
        source_label = source_topic(q)
        if source_label:
            q['topic'] = source_label['topic']
            q['provenance']['topic_classification'] = source_label
        if use_llm and (q['topic'] is None or q['bloom'] is None):
            try:
                old = label_cache.get(q['id'], {})
                labels = old.get('provenance', {}).get('classification')
                if not labels or labels.get('model') != model or any(old.get(k) != q.get(k) for k in ['question', 'choices', 'statements', 'solution']):
                    labels = classify(q, model, base_url)
                if q['topic'] is None:
                    q['topic'] = labels['topic']
                q['provenance']['classification'] = labels
                if q['bloom'] is None:
                    q['bloom'] = labels['bloom']
                    q['provenance']['bloom_source'] = 'model_inference'
            except Exception as exc:
                q['review_issues'].append('classification_failed:' + type(exc).__name__)
        q['bloom_level'] = q['bloom']  # Backward compatibility
        print(f'[{i+1}/{len(questions)}] {q["id"]}', flush=True)
        
    quality = validate(questions, document_issues, output)
    
    # Internal full representation for preview and validation
    internal_data = {
        'metadata': {
            'schema_version': '2.2',
            'source_file': str(pdf),
            'source_sha256': sha256(pdf),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'total_questions': len(questions),
            'extraction_mode': mode,
            'answer_policy': 'solution_first_v1',
            'style_reference': 'https://arxiv.org/pdf/2305.12199#page=6',
            'quality': quality
        },
        'questions': questions
    }
    
    write_preview(internal_data, output / 'review_preview.html')
    
    from pipeline.render_review import render_review
    quality['render_validation'] = render_review(internal_data, output)
    quality['automated_gate_passed'] = not (
        document_issues or quality['questions_needing_review'] or
        quality['render_validation'].get('status') != 'completed' or
        quality['render_validation'].get('syntax_errors')
    )
    quality['publication_ready'] = bool(
        quality['automated_gate_passed'] and
        quality['latex_fields_with_issues'] == 0 and
        quality.get('source_review_complete', False)
    )
    
    # Persist internal IR state with completed quality review to pipeline/work/<source-hash>
    try:
        work_dir = Path(__file__).resolve().parent / 'work' / sha256(pdf)[:16]
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / 'state.json').write_text(json.dumps(internal_data, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception as state_err:
        sys.stderr.write(f"Warning: Failed to persist internal IR state: {state_err}\n")
    
    manifest = {
        'run_id': datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'),
        'created_at': datetime.now(timezone.utc).isoformat(),
        'source_file': str(pdf),
        'source_sha256': sha256(pdf),
        'pipeline_version': '2.2.0-vnhsge',
        'mineru_mode': mode,
        'model': model if use_llm else None,
        'answer_policy': 'solution_first_v1',
        'total_questions': len(questions),
        'status': 'completed'
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    
    # Clean export data: keep only essential fields per question
    clean_questions = [clean_question_for_export(q) for q in questions]
    export_data = {
        'metadata': {
            'schema_version': '2.2',
            'source_file': str(pdf),
            'source_sha256': sha256(pdf),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'total_questions': len(questions),
            'extraction_mode': mode,
            'answer_policy': 'solution_first_v1',
            'style_reference': 'https://arxiv.org/pdf/2305.12199#page=6',
            'quality': quality
        },
        'questions': clean_questions
    }
    
    (output / 'questions.json').write_text(json.dumps(export_data, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'quality.json').write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding='utf-8')
    return export_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--mode', choices=['ocr', 'auto', 'txt'], default='ocr')
    parser.add_argument('--mineru-exe')
    parser.add_argument('--extraction-dir', type=Path, help='Explicit cache; source hash must match')
    parser.add_argument('--no-llm', action='store_true')
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--classification-cache', type=Path, help='Reuse labels only when source, model and question contents match')
    parser.add_argument('--ollama-url', default='http://127.0.0.1:11434')
    parser.add_argument('--strict', action='store_true', help='Nonzero exit when review issues exist')
    parser.add_argument('--overwrite', action='store_true', help='Allow overwriting output directory')
    parser.add_argument('--reuse-source', action='store_true', help='Reuse existing source.md in output directory')
    args = parser.parse_args()
    
    files = sorted(args.input.rglob('*.pdf')) if args.input.is_dir() else [args.input]
    if not files:
        parser.error('No PDF files found')
    if len(files) > 1 and args.extraction_dir:
        parser.error('Cache reuse is only allowed for a single PDF')
        
    results = []
    for pdf in files:
        dest = args.output / (pdf.stem + '-' + sha256(pdf)[:10]) if args.input.is_dir() else args.output
        try:
            data = process_single_pdf(
                pdf, dest, mode=args.mode, mineru_exe=args.mineru_exe,
                extraction_dir=args.extraction_dir, use_llm=not args.no_llm,
                model=args.model, base_url=args.ollama_url,
                classification_cache=args.classification_cache,
                overwrite=args.overwrite,
                reuse_source=args.reuse_source
            )
            results.append(data['metadata']['quality'])
        except Exception as exc:
            if not args.input.is_dir():
                raise
            print(f'FAILED {pdf}: {exc}', file=sys.stderr, flush=True)
            results.append({'source': str(pdf), 'error': str(exc)})
            
    if args.input.is_dir():
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'batch_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        
    if any('error' in r for r in results) or (args.strict and any(not r.get('automated_gate_passed') for r in results)):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
