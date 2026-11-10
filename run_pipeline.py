"""Run one PDF or recursively process a dataset, with explicit quality gates."""
import argparse
import copy
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

sys.dont_write_bytecode = True
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from Extraction_pipeline.chunker import parse_document
    from Extraction_pipeline.extraction import extract_pdf, effective_mineru_tier, sha256
    from Extraction_pipeline.latex_sanitizer import latex_issues, text_fields
    from Extraction_pipeline.pipeline_profiler import PipelineProfiler
    from Extraction_pipeline.pdf_option_recovery import recover_incomplete_choices
    from Extraction_pipeline.qwen_corrector import DEFAULT_QWEN_MODEL, correct_question, require_qwen_gpu, unload_qwen_model
    from Extraction_pipeline.source_fidelity import prepare_question_from_pdf
    from Extraction_pipeline.answer_resolver import resolve_multiple_choice
except ImportError:
    from chunker import parse_document
    from extraction import extract_pdf, effective_mineru_tier, sha256
    from latex_sanitizer import latex_issues, text_fields
    from pipeline_profiler import PipelineProfiler
    from pdf_option_recovery import recover_incomplete_choices
    from qwen_corrector import DEFAULT_QWEN_MODEL, correct_question, require_qwen_gpu, unload_qwen_model
    from source_fidelity import prepare_question_from_pdf
    from answer_resolver import resolve_multiple_choice


COGNITIVE_LEVEL_MAP = {
    'nhận biết': 'nhận biết',
    'thông hiểu': 'thông hiểu',
    'vận dụng': 'vận dụng',
    'vận dụng cao': 'vận dụng cao',
    'Nhận biết': 'nhận biết',
    'Thông hiểu': 'thông hiểu',
    'Vận dụng': 'vận dụng',
    'Vận dụng cao': 'vận dụng cao',
    'NB': 'nhận biết',
    'TH': 'thông hiểu',
    'VD': 'vận dụng',
    'VDC': 'vận dụng cao'
}


def _native_question_pattern(number=None):
    label = str(number) if number is not None else r'\d+'
    return re.compile(
        rf'(?im)(?:^\s*|[»•●▪]\s*|(?<=[^\w\s]))Câu\s+{label}\s*[.:)]\s*'
    )


def extract_native_question_excerpt(page_text, question_number):
    """Read prose evidence from the PDF text layer without replacing MinerU math."""
    marker = _native_question_pattern(int(question_number))
    match = marker.search(page_text or '')
    if not match:
        return ''
    next_question = _native_question_pattern().search(page_text[match.end():])
    end = match.end() + next_question.start() if next_question else len(page_text)
    return page_text[match.start():end].strip()[:2500]


def extract_native_question_across_pages(page_texts, start_index, question_number, max_pages=4):
    """Follow a question into page-leading continuation text, stopping at the next question."""
    marker = _native_question_pattern(int(question_number))
    question = _native_question_pattern()
    first = page_texts[start_index]
    match = marker.search(first)
    if not match:
        return ''
    parts = []
    for index in range(start_index, min(len(page_texts), start_index + max_pages)):
        text = page_texts[index]
        start = match.start() if index == start_index else 0
        next_match = question.search(text, match.end() if index == start_index else 0)
        parts.append(text[start:next_match.start() if next_match else len(text)])
        if next_match:
            break
    return '\n'.join(parts).strip()[:6000]


def attach_pdf_prose_evidence(questions, pdf, output_dir=None):
    """Attach page-local native prose as evidence for OCR correction and Bloom."""
    import pymupdf
    from Extraction_pipeline.source_fidelity import spaced_page_text, simple_equation_lines, short_native_solution

    with pymupdf.open(str(pdf)) as document:
        if output_dir is not None:
            recover_incomplete_choices(questions, document, output_dir)
        page_texts = [spaced_page_text(page) for page in document]
        equations = {}
        ambiguous_equations = set()
        for page in document:
            for key, value in simple_equation_lines(page).items():
                if key in equations and equations[key] != value:
                    ambiguous_equations.add(key)
                equations[key] = value
        for key in ambiguous_equations:
            equations.pop(key, None)
        for question in questions:
            provenance = question.setdefault('provenance', {})
            for role in ('exam', 'solution'):
                for page in provenance.get('pages', {}).get(role, []):
                    if not isinstance(page, int) or not 1 <= page <= len(document):
                        continue
                    excerpt = extract_native_question_across_pages(
                        page_texts, page - 1, question.get('source_question_number', question.get('question_number', 0)))
                    if not excerpt:
                        continue
                    if role == 'solution':
                        marker = re.search(r'(?i)lời\s*giải\s*[.:]?', excerpt)
                        if not marker:
                            continue
                        excerpt = excerpt[marker.start():]
                    provenance[f'native_{role}_reference'] = excerpt
                    if role == 'solution':
                        simple = short_native_solution(excerpt, equations)
                        if simple:
                            provenance['native_simple_solution'] = simple
                    break


def normalize_cognitive_level(bloom_val):
    if not bloom_val:
        raise ValueError('Qwen cognitive_level is required')
    norm = str(bloom_val).strip()
    return COGNITIVE_LEVEL_MAP.get(norm, norm.lower())


def stage1_structure_errors(document_issues, questions=None):
    """Stop before expensive models when question coverage is incomplete."""
    critical = (
        'unparsed_question_marker:', 'question_number_gaps:',
        'questions_missing_from_declared_range:',
        'part_heading_without_questions:',
        'no_questions_detected',
    )
    errors = [issue for issue in document_issues if issue.startswith(critical)]
    if questions is not None:
        for part, expected in ((1, 12), (2, 4), (3, 6)):
            actual = sorted(q['question_number'] for q in questions
                            if q['part'] == part)
            if actual != list(range(1, expected + 1)):
                errors.append(f'question_coverage:part{part}:expected1-{expected}:actual{actual}')
    return errors


def apply_publication_gate(quality, questions, document_issues, source_review_complete):
    """Keep candidate generation separate from source-reviewed publication."""
    quality['source_review_complete'] = bool(source_review_complete)
    quality['automated_gate_passed'] = bool(
        questions and not document_issues
        and quality.get('questions_needing_review', 0) == 0
        and quality.get('latex_fields_with_issues', 0) == 0
    )
    quality['publication_ready'] = bool(
        quality['automated_gate_passed'] and quality['source_review_complete']
    )
    return quality


def get_relative_source_path(pdf_path) -> str:
    """Always return normalized relative POSIX path, never absolute drive path."""
    if not pdf_path:
        raise ValueError('Source PDF path is required')
    p = Path(pdf_path).resolve()
    cwd = Path.cwd().resolve()
    try:
        return str(p.relative_to(cwd)).replace('\\', '/')
    except ValueError:
        pass

    repo_root = Path(__file__).resolve().parent.parent
    try:
        return str(p.relative_to(repo_root)).replace('\\', '/')
    except ValueError:
        pass

    return p.name


@lru_cache(maxsize=512)
def _content_document_id(path, size, mtime_ns):
    return f"doc_{sha256(path)}"


def get_document_id(pdf_path) -> str:
    """Generate a stable document ID from PDF bytes, independent of its location."""
    if not pdf_path:
        raise ValueError('Source PDF path is required')
    p = Path(pdf_path)
    if not p.is_file():
        raise ValueError(f'Source PDF does not exist: {p}')
    stat = p.stat()
    return _content_document_id(str(p.resolve()), stat.st_size, stat.st_mtime_ns)


def make_global_id(pdf_path, part, question_number):
    """Generate stable question ID from the source PDF and parsed question position."""
    doc_id = get_document_id(pdf_path)
    return f"{doc_id}_p{part}_q{question_number:02d}"


def serialize_candidate(q, pdf_path=None):
    """Serialize question in candidate IR schema for review queue and provenance tracking."""
    global_id = make_global_id(pdf_path, q.get('part', 1), q.get('question_number', 1)) if pdf_path else q.get('id', '')
    statements = []
    if q.get('type') == 'true_false':
        for s in q.get('statements', []):
            statements.append({
                'key': s['key'],
                'text': s['text'],
                'answer': s.get('answer'),
                'answer_source': s.get('answer_source')
            })
    cand = {
        'id': global_id,
        'local_id': q.get('id', ''),
        'part': q.get('part', 1),
        'question_number': q.get('question_number', 1),
        'source_question_number': q.get('source_question_number', q.get('question_number', 1)),
        'type': q.get('type', 'multiple_choice'),
        'status': q.get('status', 'automated_checks_passed'),
        'question': q.get('question', ''),
        'choices': q.get('choices', {}),
        'statements': statements,
        'answer': q.get('answer'),
        'solution': q.get('solution', '') or '',
        'topic': q.get('topic'),
        'bloom': q.get('bloom'),
        'cognitive_level': normalize_cognitive_level(q.get('bloom')),
        'review_issues': q.get('review_issues', []),
        'raw_option_region': q.get('raw_option_region'),
        'question_images': q.get('question_images', []),
        'solution_images': q.get('solution_images', []),
        'provenance': q.get('provenance', {})
    }
    if 'snapshots' in q:
        cand['snapshots'] = q['snapshots']
    if 'diffs' in q:
        cand['diffs'] = q['diffs']
    if 'human_review' in q:
        cand['human_review'] = q['human_review']
    return cand


def canonical_snapshot_hash(obj):
    """Compute deterministic SHA-256 hash of a JSON snapshot object."""
    if not isinstance(obj, dict):
        return None
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def is_publication_ready(q, source_review_complete=False):
    """A question is only publication-ready if fully automated-checked AND source review is confirmed."""
    if not (source_review_complete or q.get('reviewer_approved', False)):
        return False
    if q.get('status') != 'automated_checks_passed':
        return False
    if q.get('review_issues'):
        return False
    if q.get('provenance', {}).get('answer_decision', {}).get('needs_review'):
        return False
    if q.get('answer') is None:
        return False
    return True


def clean_question_for_export(q):
    """Backward compatibility alias returning candidate question schema."""
    return serialize_candidate(q)


def serialize_final(q, pdf_path=None, directory=None):
    """Serialize question strictly adhering to the 9-field final publication contract.

    Fields:
      1. id: content-derived string (e.g. 'doc_<sha256>_p1_q01')
      2. type: 'multiple_choice' | 'true_false' | 'short_answer'
      3. question: string
      4. options: array of formatted options
      5. answer: str (A-D) | dict ({a: Đúng, ...}) | str (short answer)
      6. solution: string
      7. topic: string
      8. cognitive_level: 'nhận biết' | 'thông hiểu' | 'vận dụng' | 'vận dụng cao'
      9. images: array of existing relative image paths
    """
    global_id = make_global_id(pdf_path, q.get('part', 1), q.get('question_number', 1)) if pdf_path else q.get('id', '')
    q_type = q.get('type', 'multiple_choice')

    # options array
    if q_type == 'multiple_choice':
        options = []
        choices = q.get('choices', {})
        for k in "ABCD":
            val = choices.get(k, "")
            options.append(f"{k}. {val}".strip())
    elif q_type == 'true_false':
        options = []
        for s in q.get('statements', []):
            k = s.get('key', '')
            t = s.get('text', '')
            options.append(f"{k}) {t}".strip())
    else:
        options = []

    # answer
    ans = q.get('answer')
    if q_type == 'multiple_choice':
        ans_clean = str(ans).strip().upper() if ans else ""
    elif q_type == 'true_false':
        ans_clean = {}
        if isinstance(ans, dict):
            for k in "abcd":
                ans_clean[k] = ans.get(k, "")
    else:
        ans_clean = str(ans).strip() if ans is not None else ""

    cog_level = normalize_cognitive_level(q.get('cognitive_level') or q.get('bloom'))

    all_imgs = list(dict.fromkeys(q.get('question_images', []) + q.get('solution_images', [])))
    valid_imgs = []
    if directory:
        dir_p = Path(directory)
        for img in all_imgs:
            p = (dir_p / img).resolve()
            if p.is_file():
                valid_imgs.append(img)
    else:
        valid_imgs = all_imgs

    return {
        'id': global_id,
        'type': q_type,
        'question': q.get('question', ''),
        'options': options,
        'answer': ans_clean,
        'solution': q.get('solution', '') or "",
        'topic': q.get('topic') or "",
        'cognitive_level': cog_level,
        'images': valid_imgs
    }


def separate_source_images(output, questions):
    """Keep each distinct figure used by a question or solution once in images."""
    output = Path(output)
    images_dir = output / 'images'
    if not images_dir.is_dir():
        return
    image_pattern = re.compile(r'!\[[^\]]*\]\(([^)]+)\)')
    option_crop = re.compile(r'images/option_p\d+_q\d+_[A-D]\.png$')
    for q in questions:
        # Recovery crops encode option text; they are support artifacts, not
        # illustrations present as images in the original question.
        q['choices'] = {
            key: image_pattern.sub(
                lambda m: m.group().replace(m.group(1), 'rawimg/' + m.group(1)[7:])
                if option_crop.fullmatch(m.group(1)) else m.group(), value)
            for key, value in q.get('choices', {}).items()
        }
        question_fields = [q.get('question', '')]
        question_fields.extend(q.get('choices', {}).values())
        question_fields.extend(s.get('text', '') for s in q.get('statements', []))
        q['question_images'] = list(dict.fromkeys(
            name for field in question_fields for name in image_pattern.findall(field)
            if name.startswith('images/')))
        q['solution_images'] = list(dict.fromkeys(
            name for name in image_pattern.findall(q.get('solution', ''))
            if name.startswith('images/')))
    selected = {
        name for q in questions
        for name in q.get('question_images', []) + q.get('solution_images', [])
    }
    for name in selected:
        path = (output / name).resolve()
        if not path.is_relative_to(images_dir.resolve()) or not path.is_file():
            raise ValueError(f'Question image missing or unsafe: {name}')

    # Same bytes may be emitted under different MinerU filenames or reused by
    # multiple questions. Keep the first stable path and update every reference.
    digest_to_name = {}
    aliases = {}
    for name in sorted(selected):
        digest = sha256(output / name)
        aliases[name] = digest_to_name.setdefault(digest, name)
    if any(name != canonical for name, canonical in aliases.items()):
        def canonicalize(value):
            return image_pattern.sub(
                lambda m: m.group().replace(m.group(1), aliases.get(m.group(1), m.group(1))),
                value)

        for q in questions:
            q['question'] = canonicalize(q.get('question', ''))
            q['solution'] = canonicalize(q.get('solution', ''))
            q['choices'] = {key: canonicalize(value) for key, value in q.get('choices', {}).items()}
            for statement in q.get('statements', []):
                statement['text'] = canonicalize(statement.get('text', ''))
            q['question_images'] = list(dict.fromkeys(aliases[name] for name in q['question_images']))
            q['solution_images'] = list(dict.fromkeys(aliases[name] for name in q['solution_images']))
        selected = set(digest_to_name.values())

    raw_dir = output / 'rawimg'
    for source in images_dir.rglob('*'):
        if not source.is_file():
            continue
        relative = source.relative_to(images_dir)
        raw_copy = raw_dir / relative
        raw_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, raw_copy)
        if source.relative_to(output).as_posix() not in selected:
            source.unlink()

    # The replacement has the same length, preserving span offsets in source.md.
    source_path = output / 'source.md'
    if source_path.is_file():
        source_path.write_text(source_path.read_text(encoding='utf-8').replace('](images/', '](rawimg/'), encoding='utf-8')
    blocks_path = output / 'blocks.json'
    if blocks_path.is_file():
        blocks = json.loads(blocks_path.read_text(encoding='utf-8'))
        for block in blocks:
            if isinstance(block.get('asset'), str) and block['asset'].startswith('images/'):
                block['asset'] = 'rawimg/' + block['asset'][7:]
            if isinstance(block.get('text'), str):
                block['text'] = block['text'].replace('](images/', '](rawimg/')
        blocks_path.write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding='utf-8')


def prepare_mineru_questions_for_qwen(questions):
    """Freeze MinerU output and attach source evidence before Qwen edits it."""
    for q in questions:
        q.setdefault('snapshots', {})['stage1_mineru'] = {
            'question': q.get('question', ''),
            'choices': copy.deepcopy(q.get('choices', {})),
            'statements': copy.deepcopy(q.get('statements', [])),
            'solution': q.get('solution', '') or '',
            'raw_blocks': copy.deepcopy(q.get('provenance', {}).get('block_ids', {})),
            'spans': copy.deepcopy(q.get('provenance', {}).get('spans', [])),
        }
        q.setdefault('diffs', {})
        prepare_question_from_pdf(q)
    return questions


def refresh_missing_mc_answers_from_source(questions):
    """Read explicit source answers without changing the question text."""
    for q in questions:
        if q.get('type') != 'multiple_choice' or q.get('answer') is not None:
            continue
        provenance = q.setdefault('provenance', {})
        answer_tables = [c.get('raw_text') for c in provenance.get('answer_candidates', [])
                         if c.get('source') == 'answer_table']
        result = resolve_multiple_choice(
            q.get('solution', ''), answer_tables, q.get('choices'),
            pages=provenance.get('pages', {}).get('solution'),
            block_ids=provenance.get('block_ids', {}).get('solution'))
        selected_source = 'mineru_solution'
        if result['answer'] is None and provenance.get('native_solution_reference'):
            native_result = resolve_multiple_choice(
                provenance['native_solution_reference'], answer_tables, q.get('choices'),
                pages=provenance.get('pages', {}).get('solution'),
                block_ids=provenance.get('block_ids', {}).get('solution'))
            if native_result['answer'] is not None and not native_result['disagreement']:
                result = native_result
                selected_source = 'native_pdf_solution'
        if result['answer'] is None:
            continue
        q['answer'] = result['answer']
        q['review_issues'] = [issue for issue in q.get('review_issues', [])
                              if issue != 'answer_missing_or_conflicting']
        provenance.update({
            'answer_source': selected_source,
            'answer_evidence': result['evidence'],
            'answer_candidates': result['candidates'],
            'answer_decision': result['decision'],
        })
        provenance['answer_decision']['selected_source'] = selected_source
        provenance['audit_flags'] = sorted(set(provenance.get('audit_flags', []) + result['audit_flags']))
        if result['disagreement']:
            q['review_issues'].append('answer_table_disagreement')


def topic_evidence_issues(question, topic):
    """Flag only strong, visible conflicts between the stem and Qwen's topic."""
    text = question.lower()
    expected = None
    if '\\int' in text or 'tích phân' in text or 'nguyên hàm' in text:
        expected = 'Nguyên hàm và tích phân'
    elif 'cấp số cộng' in text or 'cấp số nhân' in text:
        expected = 'Cấp số cộng, cấp số nhân'
    elif 'tứ phân vị' in text or 'trung vị' in text or 'mẫu số liệu' in text:
        expected = 'Các số đặc trưng của mẫu số liệu ghép nhóm'
    elif 'tiệm cận' in text:
        expected = 'Ứng dụng đạo hàm khảo sát hàm số'
    elif 'xác suất' in text and topic not in ('Xác suất', 'Xác suất có điều kiện', 'Logic, sơ đồ cây'):
        expected = 'Xác suất'
    return [f'topic_conflicts_with_stem:{expected}'] if expected and topic != expected else []


def validate(questions, document_issues, directory):
    # Critical blocking issues vs informative notices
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
        issues.extend(topic_evidence_issues(q['question'], q.get('topic')))
        if q['topic'] == 'Hình học không gian' and not any(
            word in q['question'].lower()
            for word in ['không gian', 'hình chóp', 'lăng trụ', 'hình hộp', 'lập phương', 'tứ diện', 'khối', 'hình nón', 'hình trụ', 'mặt cầu']
        ):
            issues.append('spatial_topic_without_spatial_evidence')

        q['review_issues'] = sorted(set(issues))

        # Determine question status:
        # ANY review_issues or decision needs_review blocks automated pass and requires reviewer verification
        has_review_need = bool(q['review_issues']) or bool(q.get('provenance', {}).get('answer_decision', {}).get('needs_review'))
        q['status'] = 'needs_review' if has_review_need else 'automated_checks_passed'

    levels = Counter(q.get('bloom') for q in questions)
    if len(questions) >= 10 and levels and max(levels.values()) / len(questions) >= 0.8:
        document_issues.append('cognitive_level_distribution_suspicious')

    return {
        'questions': len(questions),
        'by_type': dict(Counter(q['type'] for q in questions)),
        'document_issues': document_issues,
        'questions_needing_review': sum(q['status'] == 'needs_review' for q in questions),
        'issue_counts': dict(Counter(x for q in questions for x in q['review_issues'])),
        'latex_fields_checked': sum(1 for q in questions for _ in text_fields(q)),
        'latex_fields_with_issues': sum(bool(latex_issues(t)) for q in questions for _, t in text_fields(q)),
        'publication_ready': False,
        'note': 'Automated checks are not a source-fidelity score or proof of 10/10. Source review required.'
    }


def write_json_atomic(path, value):
    """Replace one JSON artifact only after its complete content is on disk."""
    pending = path.with_name(path.name + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    pending.replace(path)





def validate_review_approval(pdf_path, source_review_complete, reviewer, review_metadata=None):
    """Validate that human review approval is authentic, bound to the source, and has a concrete named reviewer.

    Returns: (is_approved: bool, review_audit_dict_or_none)
    Rejects generic placeholder names ('Verified Reviewer', 'default', 'none') and unconfirmed requests.
    Strict validation:
    - review_metadata:
      * 'approved' MUST be boolean True (isinstance(..., bool) and val is True). Strings like 'yes', '1', 'false' are strictly rejected.
      * 'source_review_complete' must NOT be False.
      * 'reviewer' MUST be a non-empty string, length >= 2, not a number, and not in INVALID_NAMES.
      * If 'source_sha256' is provided in metadata, it MUST match sha256(pdf_path) exactly.
    - CLI arguments:
      * source_review_complete MUST be boolean True.
      * reviewer MUST be a string, length >= 2, not a number, and not in INVALID_NAMES.
    """
    INVALID_NAMES = {'', 'verified reviewer', 'default', 'none', 'null', 'test', 'unknown'}
    source_rel = get_relative_source_path(pdf_path)
    src_sha = sha256(pdf_path)

    # 1. Structured review_metadata dict validation
    if review_metadata is not None:
        if not isinstance(review_metadata, dict):
            return False, None

        raw_approved = review_metadata.get('approved')
        raw_src_rev = review_metadata.get('source_review_complete')

        # 'approved' must be strictly boolean True
        if not (isinstance(raw_approved, bool) and raw_approved is True):
            return False, None

        # 'source_review_complete' must not be explicitly False
        if raw_src_rev is False:
            return False, None

        # Check source_sha256 if supplied (must be exact 100% string match, no casing or padding leniency)
        meta_sha = review_metadata.get('source_sha256')
        if meta_sha is not None and (not isinstance(meta_sha, str) or meta_sha != src_sha):
            return False, None

        rev_name = review_metadata.get('reviewer')
        if not isinstance(rev_name, str):
            return False, None
        rev_name_clean = rev_name.strip()
        if not rev_name_clean or len(rev_name_clean) < 2 or rev_name_clean.isdigit() or rev_name_clean.lower() in INVALID_NAMES:
            return False, None

        return True, {
            'source_review_complete': True,
            'reviewer': rev_name_clean,
            'reviewed_at': review_metadata.get('reviewed_at') or datetime.now(timezone.utc).isoformat(),
            'source_sha256': src_sha,
            'source_file': source_rel,
            'approval_status': 'approved'
        }

    # 2. CLI flag validation: REQUIRES BOTH confirmation flag AND concrete reviewer string
    if source_review_complete is True and reviewer is not None:
        if not isinstance(reviewer, str):
            return False, None
        rev_name_clean = reviewer.strip()
        if rev_name_clean and len(rev_name_clean) >= 2 and not rev_name_clean.isdigit() and rev_name_clean.lower() not in INVALID_NAMES:
            return True, {
                'source_review_complete': True,
                'reviewer': rev_name_clean,
                'reviewed_at': datetime.now(timezone.utc).isoformat(),
                'source_sha256': src_sha,
                'source_file': source_rel,
                'approval_status': 'approved'
            }

    # Any partial or generic attempt is strictly unapproved
    return False, None


def validate_candidate_acceptance(pdf_path, candidate_path, questions, review_metadata):
    """Require a source-bound, field-level approval package for imported candidates."""
    if not isinstance(review_metadata, dict) or not review_metadata.get('approved'):
        return False, 'missing_candidate_approval'
    required = ('candidate_sha256', 'acceptance_file', 'acceptance_sha256',
                'approval_file', 'approval_sha256')
    if any(not review_metadata.get(key) for key in required):
        return False, 'missing_candidate_approval_package'
    candidate_sha = sha256(candidate_path)
    if review_metadata['candidate_sha256'] != candidate_sha:
        return False, 'candidate_approval_hash_mismatch'
    try:
        acceptance_path = Path(review_metadata['acceptance_file']).resolve()
        approval_path = Path(review_metadata['approval_file']).resolve()
        if (sha256(acceptance_path) != review_metadata['acceptance_sha256'] or
                sha256(approval_path) != review_metadata['approval_sha256']):
            return False, 'approval_package_hash_mismatch'
        acceptance = json.loads(acceptance_path.read_text(encoding='utf-8'))
        approval = json.loads(approval_path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return False, 'unreadable_approval_package'

    pdf_sha = sha256(pdf_path)
    meta = acceptance.get('metadata', {})
    if (meta.get('source_sha256') != pdf_sha or
            meta.get('candidate_sha256') != candidate_sha or
            meta.get('total_questions') != len(questions)):
        return False, 'acceptance_source_mismatch'
    if (approval.get('decision') != 'approved' or
            approval.get('reviewer') != review_metadata.get('reviewer') or
            not approval.get('reviewed_at') or
            approval.get('source_sha256') != pdf_sha or
            approval.get('candidate_sha256') != candidate_sha or
            approval.get('acceptance_sha256') != review_metadata['acceptance_sha256']):
        return False, 'missing_source_approval_record'

    records = acceptance.get('questions', [])
    matrix = acceptance.get('answer_keys_matrix', [])
    if not isinstance(records, list) or len(records) != len(questions):
        return False, 'incomplete_field_matrix'
    if not isinstance(matrix, list) or len(matrix) != sum(
            4 if q.get('type') == 'true_false' else 1 for q in questions):
        return False, 'incomplete_answer_matrix'

    def has_evidence(item):
        evidence = item.get('evidence') if isinstance(item, dict) else None
        return (isinstance(evidence, list) and bool(evidence) and all(
            isinstance(ev, dict) and ev.get('page') and
            (ev.get('quote') or ev.get('block_id') or ev.get('crop'))
            for ev in evidence))

    by_id = {rec.get('global_id'): rec for rec in records if isinstance(rec, dict)}
    if len(by_id) != len(questions):
        return False, 'incomplete_field_matrix'
    expected_answers = {}
    for q in questions:
        rec = by_id.get(q.get('id'))
        fields = rec.get('fields', {}) if rec else {}
        if not rec or rec.get('acceptance_verdict') != 'pass':
            return False, 'unapproved_question_field'
        provenance = q.get('provenance', {})
        if not provenance.get('answer_evidence') or (
                q.get('type') == 'true_false' and
                len(provenance['answer_evidence']) < 4):
            return False, 'missing_candidate_answer_evidence'
        field_provenance = fields.get('provenance')
        if not isinstance(field_provenance, dict) or (
                field_provenance.get('pages') != provenance.get('pages') or
                field_provenance.get('block_ids') != provenance.get('block_ids')):
            return False, 'provenance_mismatch'
        for name in ('question', 'answer', 'solution', 'topic', 'cognitive_level',
                     'images', 'provenance'):
            field = fields.get(name)
            if not isinstance(field, dict) or field.get('status') != 'pass' or not has_evidence(field):
                return False, 'missing_field_evidence'
        if q.get('type') == 'multiple_choice':
            option_keys = 'ABCD'
            expected_answers[q.get('local_id')] = q.get('answer')
        elif q.get('type') == 'true_false':
            option_keys = 'abcd'
            expected_answers.update({f"{q.get('local_id')}_{key}": q.get('answer', {}).get(key)
                                     for key in option_keys})
        else:
            option_keys = ''
            expected_answers[q.get('local_id')] = str(q.get('answer'))
        options = fields.get('options', {})
        if any(not isinstance(options.get(key), dict) or
               options[key].get('status') != 'pass' or not has_evidence(options[key])
               for key in option_keys):
            return False, 'missing_option_evidence'
    by_key = {entry.get('key'): entry for entry in matrix if isinstance(entry, dict)}
    if (len(by_key) != len(matrix) or set(by_key) != set(expected_answers) or any(
            str(entry.get('candidate_answer')) != str(expected_answers[key]) or
            str(entry.get('verified_value')) != str(expected_answers[key]) or
            entry.get('status') != 'pass' or not has_evidence(entry) or
            not isinstance(entry.get('reviewer_decision'), dict) or
            entry['reviewer_decision'].get('status') != 'approved' or
            entry['reviewer_decision'].get('reviewer') != approval['reviewer']
            for key, entry in by_key.items())):
        return False, 'missing_answer_evidence_or_decision'
    return True, None


def process_single_pdf(pdf_path, output_json_dir='output', *, mode='ocr', mineru_exe=None, mineru_tier=None, model=DEFAULT_QWEN_MODEL, base_url='http://127.0.0.1:11434', source_review_complete=False, reviewer=None, review_metadata=None, candidate_file=None, profile=False, llm_concurrency=1):
    pdf = Path(pdf_path).resolve()
    if not pdf.is_file() or pdf.suffix.lower() != '.pdf':
        raise ValueError('Input must be a PDF file')
    if isinstance(review_metadata, dict) and review_metadata.get('question_reviews'):
        raise ValueError('Question edits require a separately frozen candidate; this command does not mutate stage snapshots')
    correction_run = not candidate_file

    source_review_complete, review_audit = validate_review_approval(
        pdf, source_review_complete, reviewer, review_metadata
    )
    # Raw extraction produces a review candidate. Publication uses a frozen candidate
    # snapshot and its separate, source-bound acceptance package.
    if not candidate_file:
        source_review_complete = False
        review_audit = None
    output = Path(output_json_dir).resolve()
    if pdf.is_relative_to(output):
        raise ValueError('Output directory must not contain source PDF')
    workspace = Path(__file__).resolve().parent.parent
    if any(output.is_relative_to(workspace / name) for name in ['Data', 'VNHSGE']):
        raise ValueError('Data and VNHSGE are read-only source directories')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be new and empty for a strict three-stage run')
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / 'questions.json', [])

    profiler = PipelineProfiler(
        pdf_path=pdf,
        output_dir=output,
        enabled=profile,
        mode=mode,
        model=model,
        source_sha256=sha256(pdf)
    )
    if not correction_run:
        stale_audit = output / 'audit.json'
        if stale_audit.is_file():
            stale_audit.unlink()
    if not profile:
        stale_profile = output / 'profile.json'
        if stale_profile.is_file():
            stale_profile.unlink()

    if candidate_file:
        profiler.start_stage('stage_cache_and_ir')
        cand_path = Path(candidate_file).resolve()
        if not cand_path.is_file():
            raise FileNotFoundError(f'Candidate file not found: {candidate_file}')
        cand_data = json.loads(cand_path.read_text(encoding='utf-8'))
        cand_src_sha = cand_data.get('metadata', {}).get('source_sha256')
        pdf_sha = sha256(pdf)
        if cand_src_sha != pdf_sha:
            raise ValueError(f'Candidate source SHA-256 mismatch: {cand_src_sha} vs {pdf_sha}')

        # Candidate assets/sidecars may only come from the candidate snapshot.
        # Candidate assets must come from this candidate snapshot.
        src_cand_dir = cand_path.parent
        snapshot_manifest = src_cand_dir / 'manifest.json'
        if snapshot_manifest.is_file():
            snapshot_data = json.loads(snapshot_manifest.read_text(encoding='utf-8'))
            if not isinstance(snapshot_data, dict) or snapshot_data.get('source_sha256') != pdf_sha:
                raise ValueError('Candidate snapshot manifest source SHA-256 mismatch')
            source_dir = src_cand_dir / 'images'
            if source_dir.is_dir() and not (output / 'images').exists():
                shutil.copytree(source_dir, output / 'images')
            raw_dir = src_cand_dir / 'rawimg'
            if raw_dir.is_dir() and not (output / 'rawimg').exists():
                shutil.copytree(raw_dir, output / 'rawimg')
            for sidecar_name in ['blocks.json', 'spans.json', 'source.md', 'extraction_audit.json']:
                source_file = src_cand_dir / sidecar_name
                if source_file.is_file() and not (output / sidecar_name).exists():
                    shutil.copy2(source_file, output / sidecar_name)

        questions = [dict(q) for q in cand_data.get('questions', [])]
        document_issues = list(cand_data.get('metadata', {}).get('quality', {}).get('document_issues', []))
        if not snapshot_manifest.is_file():
            document_issues.append('candidate_snapshot_manifest_missing')
        audit_records = []
        for q in questions:
            q['global_id'] = q.get('id') or make_global_id(pdf, q.get('part', 1), q.get('question_number', 1))
        package_ok, package_issue = validate_candidate_acceptance(
            pdf, cand_path, questions, review_metadata
        )
        if not package_ok:
            source_review_complete = False
            review_audit = None
            document_issues.append(package_issue)
        elif review_audit is not None:
            review_audit.update({
                'candidate_sha256': review_metadata['candidate_sha256'],
                'acceptance_sha256': review_metadata['acceptance_sha256'],
                'approval_sha256': review_metadata['approval_sha256']
            })
        profiler.end_stage('stage_cache_and_ir')
        profiler.skip_stage('stage_extraction', 'candidate_file_provided')
        profiler.skip_stage('stage_parse_and_chunk', 'candidate_file_provided')
        profiler.skip_stage('stage_qwen_correction', 'candidate_file_provided')
        profiler.set_question_count(len(questions))
    else:
        print('Extracting with MinerU:', pdf.name, flush=True)
        profiler.start_stage('stage_extraction')
        text, spans = extract_pdf(pdf, output, mode, mineru_exe, tier=mineru_tier)
        profiler.end_stage('stage_extraction')

        profiler.start_stage('stage_cache_and_ir')
        blocks_path = output / 'blocks.json'
        audit_path = output / 'extraction_audit.json'
        if not blocks_path.is_file() or not audit_path.is_file():
            raise ValueError('MinerU stage missing required block or audit sidecar')
        blocks = json.loads(blocks_path.read_text(encoding='utf-8'))
        source_audit = json.loads(audit_path.read_text(encoding='utf-8'))
        if not isinstance(blocks, list) or not isinstance(source_audit, list):
            raise ValueError('MinerU block or audit sidecar has invalid schema')
        profiler.end_stage('stage_cache_and_ir')

        profiler.start_stage('stage_parse_and_chunk')
        questions, document_issues = parse_document(text, spans, blocks=blocks, pdf_path=pdf)
        document_issues.extend(
            f"pdf_text_fallback:page{event['page']}"
            for event in source_audit if event.get('type') == 'pdf_text_fallback'
        )
        attach_pdf_prose_evidence(questions, pdf, output)
        profiler.end_stage('stage_parse_and_chunk')
        if not questions:
            raise ValueError('MinerU produced no questions')
        structure_errors = stage1_structure_errors(document_issues, questions)
        if structure_errors:
            raise ValueError('MinerU question coverage incomplete: ' + ', '.join(structure_errors))
        profiler.set_question_count(len(questions))
        print('Detected questions:', len(questions), flush=True)

        block_offsets = {}
        cursor = 0
        for block in blocks:
            content = (block.get('text') or '').strip() + '\n\n'
            block_offsets[block.get('block_id')] = {
                'block_id': block.get('block_id'), 'start': cursor,
                'end': cursor + len(content), 'page': block.get('page')
            }
            cursor += len(content)
        for q in questions:
            q['global_id'] = make_global_id(pdf, q.get('part', 1), q.get('question_number', 1))
            ids = q.get('provenance', {}).get('block_ids', {})
            selected = list(dict.fromkeys(ids.get('exam', []) + ids.get('solution', [])))
            q.setdefault('provenance', {})['spans'] = [block_offsets[bid] for bid in selected if bid in block_offsets]

        prepare_mineru_questions_for_qwen(questions)
        refresh_missing_mc_answers_from_source(questions)

        audit_records = []
        profiler.start_stage('stage_qwen_correction')
        print('Running Stage 2: Qwen correction and classification...', flush=True)
        try:
            qwen_device = require_qwen_gpu(base_url, model, preload=True)
            if llm_concurrency > 1 and len(questions) > 1:
                from concurrent.futures import ThreadPoolExecutor

                print(f'  Using LLM concurrency: {llm_concurrency} workers', flush=True)

                worker_limits = {'num_ctx': 8192}
                def _correct_worker(item):
                    idx, q_item = item
                    try:
                        corr_q, rec = correct_question(
                            q_item, model=model, base_url=base_url,
                            source_blocks=blocks, source_audit=source_audit,
                            limits=worker_limits,
                            profiler=profiler)
                    except Exception as exc:
                        raise RuntimeError(f'Stage 2 {q_item["id"]}: {exc}') from exc
                    return idx, corr_q, rec

                with ThreadPoolExecutor(max_workers=llm_concurrency) as executor:
                    parallel_results = list(executor.map(_correct_worker, enumerate(questions)))

                parallel_results.sort(key=lambda x: x[0])
                for idx, corr_q, rec in parallel_results:
                    questions[idx] = corr_q
                    audit_records.append(rec)
                    print(f'  [Corrected {idx + 1}/{len(questions)}] {corr_q["id"]}: {rec["status"]}', flush=True)
            else:
                for index, q in enumerate(questions):
                    try:
                        corrected, record = correct_question(
                            q, model=model, base_url=base_url,
                            source_blocks=blocks, source_audit=source_audit,
                            profiler=profiler)
                    except Exception as exc:
                        raise RuntimeError(f'Stage 2 {q["id"]}: {exc}') from exc
                    questions[index] = corrected
                    audit_records.append(record)
                    print(f'  [Corrected {index + 1}/{len(questions)}] {corrected["id"]}: {record["status"]}', flush=True)
            profiler.end_stage('stage_qwen_correction')
            if any(q.get('snapshots', {}).get('stage2_qwen', {}).get('status') != 'applied'
                   for q in questions):
                raise RuntimeError('Stage 2 incomplete')
            qwen_device = require_qwen_gpu(base_url, model)
        finally:
            stage_failed = sys.exc_info()[0] is not None
            try:
                unload_qwen_model(base_url, model)
            except Exception:
                if not stage_failed:
                    raise

    separate_source_images(output, questions)
    profiler.start_stage('stage_quality_check')
    quality = apply_publication_gate(
        validate(questions, document_issues, output),
        questions, document_issues, source_review_complete,
    )
    profiler.end_stage('stage_quality_check')

    # Internal full representation for validation
    internal_data = {
        'metadata': {
            'schema_version': '2.2',
            'source_file': str(pdf),
            'source_sha256': sha256(pdf),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'total_questions': len(questions),
            'extraction_mode': mode,
            'mineru_tier': effective_mineru_tier(mode, mineru_tier) if correction_run else None,
            'answer_policy': 'solution_then_unique_table_v2',
            'style_reference': 'https://arxiv.org/pdf/2305.12199#page=6',
            'quality': quality
        },
        'questions': questions
    }

    # Persist internal IR state with completed quality review to pipeline/work/<source-hash>
    try:
        work_dir = Path(__file__).resolve().parent / 'work' / sha256(pdf)[:16]
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / 'state.json').write_text(json.dumps(internal_data, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception as state_err:
        sys.stderr.write(f"Warning: Failed to persist internal IR state: {state_err}\n")

    profiler.start_stage('stage_manifest_and_gate')
    if audit_records:
        audit_summary = {
            'metadata': {
                'source_file': str(pdf),
                'source_sha256': sha256(pdf),
                'created_at': datetime.now(timezone.utc).isoformat(),
                'model': model,
                'total_questions': len(questions),
                'total_accepted': sum(a.get('status') == 'accepted' for a in audit_records),
                'total_applied_with_warnings': sum(str(a.get('status', '')).startswith('applied_with_') for a in audit_records),
                'total_warnings_latex': sum(bool(a.get('latex_syntax', {}).get('issues')) for a in audit_records),
                'total_warnings_invariant': sum(bool(a.get('invariant_check', {}).get('issues')) for a in audit_records),
                'total_rejected_invariant': sum(a.get('status') == 'rejected_invariant' for a in audit_records),
                'total_rejected_latex': sum(a.get('status') == 'rejected_latex_syntax' for a in audit_records),
                'total_rejected_schema': sum(a.get('status') == 'rejected_schema' for a in audit_records),
                'total_failed_api': sum(a.get('status') in ('correction_failed_api', 'json_decode_error') for a in audit_records)
            },
            'stages': {
                'stage_1_mineru': {
                    'status': 'completed',
                    'total_questions': len(questions)
                },
                'stage_2_qwen': {
                    'model': model,
                    'endpoint': base_url,
                    'gpu_required': not candidate_file,
                    'concurrency': llm_concurrency,
                    'device_evidence': qwen_device if not candidate_file else {'status': 'candidate_file'},
                    'total_records': len(audit_records)
                }
            },
            'records': audit_records
        }
        (output / 'audit.json').write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding='utf-8')

    # Normalized relative POSIX path, never absolute drive path
    source_rel = get_relative_source_path(pdf)

    # Serialize candidate records (for review queue) and provenance sidecar
    candidate_questions = [serialize_candidate(q, pdf) for q in questions]
    provenance_records = []
    for q in questions:
        gid = make_global_id(pdf, q.get('part', 1), q.get('question_number', 1))
        exam_pages = q.get('provenance', {}).get('pages', {}).get('exam', [])
        sol_pages = q.get('provenance', {}).get('pages', {}).get('solution', [])
        flat_pages = sorted(set(exam_pages + sol_pages))

        if exam_pages and sol_pages:
            cov_status = 'full'
        elif exam_pages:
            cov_status = 'exam_only'
        elif sol_pages:
            cov_status = 'solution_only'
        else:
            cov_status = 'missing'

        prov_decision = q.get('provenance', {}).get('answer_decision', {})
        audit_flags = sorted(set(
            q.get('provenance', {}).get('audit_flags', []) +
            prov_decision.get('audit_flags', []) +
            [iss for iss in q.get('review_issues', []) if any(k in iss for k in ('disagreement', 'match', 'statement_'))]
        ))

        # Extract true raw_answer from answer_candidates
        cands = q.get('provenance', {}).get('answer_candidates', [])
        sel_source = prov_decision.get('selected_source')
        sel_val = prov_decision.get('selected_value')

        if q.get('type') == 'true_false':
            raw_ans_map = {}
            item_sources = (
                prov_decision.get('item_sources') or
                {s['key']: s.get('answer_source') for s in q.get('statements', []) if s.get('key')}
            )
            for k in 'abcd':
                # Explicit statement source priority: item_sources[k] -> sel_source
                target_src = item_sources.get(k) or sel_source
                cand_k = next(
                    (c for c in cands if c.get('statement_key') == k and (target_src is None or c.get('source') == target_src)),
                    None
                )
                if cand_k and cand_k.get('raw_text'):
                    raw_ans_map[k] = cand_k['raw_text']
                elif isinstance(sel_val, dict) and k in sel_val:
                    raw_ans_map[k] = sel_val[k]
            raw_ans = raw_ans_map if raw_ans_map else q.get('answer')
        else:
            matching_cand = next(
                (c for c in cands if c.get('source') == sel_source and c.get('normalized_value') == sel_val),
                None
            )
            if not matching_cand:
                matching_cand = next((c for c in cands if c.get('raw_text')), None)
            raw_ans = matching_cand.get('raw_text') if matching_cand else q.get('answer')

        # Evidence string per DATA_OVERVIEW.md section 8
        evidence_entries = q.get('provenance', {}).get('answer_evidence', [])
        ev_quotes = []
        for ev in evidence_entries:
            if isinstance(ev, dict):
                ev_quote = ev.get('quote') or ev.get('text') or ev.get('value')
                if ev_quote:
                    ev_quotes.append(str(ev_quote))
        if ev_quotes:
            evidence_str = "; ".join(ev_quotes)
        elif isinstance(raw_ans, dict):
            evidence_str = "; ".join(f"{k}) {v}" for k, v in raw_ans.items() if v)
        elif raw_ans:
            evidence_str = str(raw_ans)
        else:
            evidence_str = ""


        # Explicit table_answer and solution_answer fields per DATA_OVERVIEW.md section 8
        if q.get('type') == 'true_false':
            tbl_dict = {c.get('statement_key'): c.get('normalized_value') for c in cands if c.get('source') == 'answer_table' and c.get('statement_key')}
            sol_dict = {c.get('statement_key'): c.get('normalized_value') for c in cands if c.get('source') == 'solution' and c.get('statement_key')}
            tbl_ans = tbl_dict if tbl_dict else None
            sol_ans = sol_dict if sol_dict else None
        else:
            tbl_cand = next((c for c in cands if c.get('source') == 'answer_table'), None)
            tbl_ans = tbl_cand.get('normalized_value') if tbl_cand else None
            sol_cand = next((c for c in cands if c.get('source') == 'solution'), None)
            sol_ans = sol_cand.get('normalized_value') if sol_cand else None

        prov_rec = {
            'id': gid,
            'question_key': q.get('id', ''),
            'local_id': q.get('id', ''),
            'pdf': pdf.name,
            'source_file': source_rel,
            'source_sha256': sha256(pdf),
            'status': q.get('status', 'needs_review'),
            'coverage_status': cov_status,
            'page': flat_pages,
            'pages': q.get('provenance', {}).get('pages', {}),
            'block_ids': q.get('provenance', {}).get('block_ids', {}),
            'spans': q.get('provenance', {}).get('spans', []),
            'normalized_answer': q.get('answer'),
            'raw_answer': raw_ans,
            'evidence': evidence_str,
            'table_answer': tbl_ans,
            'solution_answer': sol_ans,
            'audit_flags': audit_flags,
            'part': q.get('part', 1),
            'question_number': q.get('question_number', 1),
            'answer_source': q.get('provenance', {}).get('answer_source'),
            'answer_evidence': q.get('provenance', {}).get('answer_evidence', []),
            'answer_candidates': q.get('provenance', {}).get('answer_candidates', []),
            'answer_decision': prov_decision,
            'bloom_source': q.get('provenance', {}).get('bloom_source'),
            'classification_fusion': q.get('provenance', {}).get('classification_fusion'),
            'human_review': q.get('human_review'),
            'qwen_corrected': q.get('provenance', {}).get('qwen_corrected', False),
            'corrected_by_qwen': q.get('provenance', {}).get('corrected_by_qwen', False),
            'rejected_reasons': q.get('provenance', {}).get('rejected_reasons', []),
            'stage1_sha256': canonical_snapshot_hash(q.get('snapshots', {}).get('stage1_mineru')),
            'stage2_sha256': canonical_snapshot_hash(q.get('snapshots', {}).get('stage2_qwen')),
            'review_issues': q.get('review_issues', []),
            'review_audit': review_audit
        }
        provenance_records.append(prov_rec)

    with open(output / 'provenance.jsonl', 'w', encoding='utf-8') as f:
        for prec in provenance_records:
            f.write(json.dumps(prec, ensure_ascii=False) + '\n')

    cand_export = {
        'metadata': {
            'schema_version': '2.3-candidate',
            'source_file': source_rel,
            'source_sha256': sha256(pdf),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'total_questions': len(questions),
            'quality': quality
        },
        'questions': candidate_questions
    }
    (output / 'candidate_questions.json').write_text(json.dumps(cand_export, ensure_ascii=False, indent=2), encoding='utf-8')

    is_gate_passed = quality['publication_ready']
    # A successful extraction must leave a usable 9-field export. The
    # publication gate remains separate and is recorded in the sidecars.
    final_questions = [serialize_final(q, pdf, output) for q in questions]
    accepted_questions = questions if is_gate_passed else []

    profiler.start_stage('stage_manifest_and_gate')
    try:
        # The manifest is the final commit marker. Hash every available sidecar
        # before publishing it so readers can reject a mixed or partial package.
        write_json_atomic(output / 'questions.json', final_questions)
        write_json_atomic(output / 'quality.json', quality)
        cand_export['metadata']['quality'] = quality
        write_json_atomic(output / 'candidate_questions.json', cand_export)
        artifact_names = [
            'questions.json', 'quality.json', 'candidate_questions.json',
            'provenance.jsonl',
            'source.md', 'blocks.json', 'spans.json', 'extraction_audit.json',
            'audit.json'
        ]
        for asset_dir in ('images', 'rawimg'):
            asset_root = output / asset_dir
            if asset_root.is_dir():
                artifact_names.extend(
                    path.relative_to(output).as_posix()
                    for path in sorted(asset_root.rglob('*')) if path.is_file()
                )
        artifact_hashes = {
            name: sha256(output / name)
            for name in artifact_names if (output / name).is_file()
        }

        manifest = {
            'run_id': datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'source_file': source_rel,
            # External inputs (for example /kaggle/input) cannot be resolved
            # from the project-relative display name alone.
            **({'source_path': str(pdf)} if not pdf.is_relative_to(workspace) else {}),
            'source_sha256': sha256(pdf),
            'pipeline_version': '4.0.0-mineru-qwen',
            'mineru_mode': mode,
            'mineru_tier': effective_mineru_tier(mode, mineru_tier) if correction_run else None,
            'model': model if not candidate_file else None,
            'qwen_gpu_required': correction_run,
            'use_correction': correction_run,
            'status': 'completed' if is_gate_passed else 'incomplete',
            'execution_status': 'completed',
            'quality_gate_passed': is_gate_passed,
            'publication_ready': is_gate_passed,
            'source_review_complete': quality['source_review_complete'],
            'review_status': 'clean' if (quality.get('questions_needing_review', 0) == 0 and not document_issues) else 'needs_review',
            'review_metadata': review_audit,
            'total_questions': len(questions),
            'accepted_questions': len(accepted_questions),
            'exported_questions': len(final_questions),
            'draft_export': not is_gate_passed,
            'questions_needing_review': quality.get('questions_needing_review', 0),
            'candidate_questions_file': 'candidate_questions.json',
            'final_questions_file': 'questions.json',
            'provenance_file': 'provenance.jsonl',
            'provenance_sha256': sha256(output / 'provenance.jsonl'),
            'artifact_sha256': artifact_hashes
        }
        from Extraction_pipeline.artifact_consistency import check_output
        consistency = check_output(output, workspace, manifest_override=manifest, source_path=pdf)
        if not consistency['passed']:
            raise ValueError('Artifact consistency gate failed: ' + ', '.join(
                item['code'] for item in consistency['issues'] if item['severity'] == 'error'
            ))
        write_json_atomic(output / 'manifest.json', manifest)
    except Exception as exc:
        # Fail closed on write error: enforce empty final questions and closed gate
        write_json_atomic(output / 'questions.json', [])
        quality['publication_ready'] = False
        quality['automated_gate_passed'] = False
        write_json_atomic(output / 'quality.json', quality)
        manifest_fail = {
            'run_id': datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'source_file': source_rel,
            'source_sha256': sha256(pdf),
            'pipeline_version': '4.0.0-mineru-qwen',
            'status': 'incomplete',
            'execution_status': 'failed',
            'quality_gate_passed': False,
            'publication_ready': False,
            'source_review_complete': False,
            'review_status': 'needs_review',
            'total_questions': len(questions),
            'accepted_questions': 0,
            'questions_needing_review': len(questions),
            'candidate_questions_file': 'candidate_questions.json',
            'final_questions_file': 'questions.json',
            'provenance_file': 'provenance.jsonl',
            'provenance_sha256': sha256(output / 'provenance.jsonl') if (output / 'provenance.jsonl').is_file() else ''
        }
        (output / 'manifest.json').write_text(json.dumps(manifest_fail, ensure_ascii=False, indent=2), encoding='utf-8')
        raise exc
    finally:
        profiler.end_stage('stage_manifest_and_gate')

    profiler.export_profile(output)
    if profile and not candidate_file and (output / 'profile.json').is_file():
        profile_path = output / 'profile.json'
        profile_data = json.loads(profile_path.read_text(encoding='utf-8'))
        profile_data['metadata']['qwen_device_evidence'] = qwen_device
        profile_data['metadata']['mineru_tier'] = effective_mineru_tier(mode, mineru_tier)
        write_json_atomic(profile_path, profile_data)

    export_data = {
        'metadata': internal_data['metadata'],
        'questions': candidate_questions,
        'final_questions': final_questions,
        'quality': quality,
        'manifest': manifest
    }
    return export_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--mode', choices=['ocr', 'auto', 'txt'], default='ocr',
                        help='MinerU OCR mode')
    parser.add_argument('--mineru-exe')
    parser.add_argument('--mineru-tier', choices=['flash', 'basic', 'standard', 'advanced'],
                        help='MinerU 4 quality tier')
    parser.add_argument('--model', default=DEFAULT_QWEN_MODEL)
    parser.add_argument('--qwen-model', dest='model', help='Qwen model (alias of --model)')
    parser.add_argument('--qwen-endpoint', dest='ollama_url', help='Qwen Ollama endpoint (alias of --ollama-url)')
    parser.add_argument('--llm-concurrency', type=int, default=1, help='Number of concurrent workers for Qwen inference (default: 1; increase only after benchmarking available VRAM)')
    parser.add_argument('--ollama-url', default='http://127.0.0.1:11434')
    parser.add_argument('--strict', action='store_true', help='Nonzero exit when review issues exist or document not publication ready')
    parser.add_argument('--reviewed', action='store_true', help='Confirm source review is complete')
    parser.add_argument('--reviewer', type=str, default=None, help='Reviewer name or approval signature')
    parser.add_argument('--candidate-file', type=Path, help='Load candidate questions from JSON snapshot instead of raw extraction')
    parser.add_argument('--review-metadata-file', type=Path,
                        help='JSON approval package metadata for a frozen candidate snapshot')
    parser.add_argument('--profile', action='store_true', help='Generate non-invasive stage and model execution profile sidecar')
    args = parser.parse_args()
    if args.llm_concurrency < 1:
        parser.error('--llm-concurrency must be positive')
    args.model = args.model or DEFAULT_QWEN_MODEL
    args.ollama_url = args.ollama_url or 'http://127.0.0.1:11434'

    review_metadata = None
    if args.review_metadata_file:
        metadata_path = args.review_metadata_file.resolve()
        review_metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if not isinstance(review_metadata, dict):
            parser.error('--review-metadata-file must contain a JSON object')
        for key in ('acceptance_file', 'approval_file'):
            if review_metadata.get(key):
                path = Path(review_metadata[key])
                review_metadata[key] = str((metadata_path.parent / path).resolve())

    batch = args.input.is_dir()
    if batch and args.candidate_file:
        parser.error('--candidate-file requires a single PDF input')
    files = (sorted((path for path in args.input.rglob('*')
                     if path.is_file() and path.suffix.lower() == '.pdf'),
                    key=lambda path: path.relative_to(args.input).as_posix().casefold())
             if batch else [args.input])
    if not files:
        parser.error('No PDF files found')

    results = []
    if batch:
        args.output.mkdir(parents=True, exist_ok=True)
        results = [
            {'source_file': path.relative_to(args.input).as_posix(), 'status': 'pending'}
            for path in files
        ]
        write_json_atomic(args.output / 'batch_summary.json', results)
    for index, pdf in enumerate(files):
        relative = pdf.relative_to(args.input) if batch else Path(pdf.name)
        source_file = relative.as_posix()
        source_hash = None
        dest = None
        fresh_dest = False
        try:
            source_hash = sha256(pdf)
            if batch:
                base_dest = args.output / relative.parent / (pdf.stem + '-' + source_hash[:10])
                attempt = 1
                completed = None
                while True:
                    dest = (base_dest if attempt == 1 else
                            base_dest.with_name(f'{base_dest.name}-attempt-{attempt}'))
                    if not dest.exists() or (dest.is_dir() and not any(dest.iterdir())):
                        break
                    manifest_path = dest / 'manifest.json'
                    if dest.is_dir() and manifest_path.is_file() and (dest / 'questions.json').is_file():
                        try:
                            previous = json.loads(manifest_path.read_text(encoding='utf-8'))
                        except (OSError, ValueError):
                            previous = None
                        if (isinstance(previous, dict)
                                and previous.get('execution_status') == 'completed'
                                and previous.get('source_sha256') == source_hash):
                            completed = previous
                            break
                    attempt += 1
                if completed is not None:
                    results[index] = {
                        'source_file': source_file, 'source_sha256': source_hash,
                        'output_dir': str(dest), 'status': 'skipped',
                        'publication_ready': completed.get('publication_ready') is True,
                    }
                    print(f'[{index + 1}/{len(files)}] Already completed: {source_file}', flush=True)
                    continue
            else:
                dest = args.output
            fresh_dest = not dest.exists() or not any(dest.iterdir())
            print(f'[{index + 1}/{len(files)}] Processing: {source_file}', flush=True)
            data = process_single_pdf(
                pdf, dest, mode=args.mode, mineru_exe=args.mineru_exe,
                mineru_tier=args.mineru_tier,
                model=args.model, base_url=args.ollama_url,
                source_review_complete=bool(args.reviewed and args.reviewer),
                reviewer=args.reviewer,
                review_metadata=review_metadata,
                candidate_file=args.candidate_file,
                profile=args.profile,
                llm_concurrency=args.llm_concurrency,
            )
            if batch:
                results[index] = {
                    'source_file': source_file, 'source_sha256': source_hash,
                    'output_dir': str(dest), 'status': 'completed',
                    'publication_ready': data['quality'].get('publication_ready') is True,
                    'questions_needing_review': data['quality'].get('questions_needing_review'),
                }
            else:
                results.append(data['quality'])
        except Exception as exc:
            failure = {
                'source_file': source_file, 'source_sha256': source_hash,
                'status': 'failed', 'error_type': type(exc).__name__,
                'error': str(exc),
            }
            if batch and dest is None:
                # A damaged or unreadable PDF can fail before its content hash exists.
                path_hash = hashlib.sha256(source_file.encode('utf-8')).hexdigest()[:10]
                base_dest = args.output / relative.parent / (pdf.stem + '-unreadable-' + path_hash)
                dest = base_dest
                attempt = 2
                while dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
                    dest = base_dest.with_name(f'{base_dest.name}-attempt-{attempt}')
                    attempt += 1
                fresh_dest = True
            if dest is not None:
                failure['output_dir'] = str(dest)
            if fresh_dest and dest is not None:
                dest.mkdir(parents=True, exist_ok=True)
                write_json_atomic(dest / 'questions.json', [])
                for stale in ('candidate_questions.json', 'provenance.jsonl', 'quality.json', 'manifest.json'):
                    path = dest / stale
                    if path.is_file():
                        path.unlink()
                write_json_atomic(dest / 'run_failure.json', failure)
            if not batch:
                raise
            results[index] = failure
            print(f'[{index + 1}/{len(files)}] Failed {source_file}: {type(exc).__name__}: {exc}', flush=True)
        finally:
            if batch:
                write_json_atomic(args.output / 'batch_summary.json', results)

    if batch:
        counts = {status: sum(item['status'] == status for item in results)
                  for status in ('completed', 'skipped', 'failed', 'pending')}
        print(f"Batch complete: {counts['completed']} completed, {counts['skipped']} skipped, "
              f"{counts['failed']} failed, {counts['pending']} pending. "
              f"Summary: {args.output / 'batch_summary.json'}", flush=True)

    if any(r.get('status') == 'failed' or 'error' in r for r in results) or (args.strict and any(not r.get('publication_ready') for r in results)):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
