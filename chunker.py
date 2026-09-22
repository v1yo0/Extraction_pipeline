import json
import re
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from .latex_sanitizer import MATH, BLOOM_MAP, normalize_question
from .answer_resolver import resolve_multiple_choice, resolve_true_false, resolve_short_answer

PART = re.compile(
    r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:'
    r'PHẦN\s+(III|II|I|[123])|'
    r'([A-C])\.\s*Câu\s+hỏi\s*[-–—]\s*Trả\s+lời\s+(?:trắc\s+nghiệm|đúng/sai|ngắn)|'
    r'Phần\s+thứ\s+(nhất|hai|ba)'
    r')\b[^\n]*'
)
QUESTION = re.compile(r'(?im)(?<!\w)Câu\s+(\d+)\s*(?:\((NB|TH|VD|VDC)\))?\s*[:.)](?:\s*\(ID\s*:[^)]+\))?')
SOLUTION = re.compile(
    r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:'
    r'LỜI\s+GIẢI\s+CHI\s+TIẾT|'
    r'HƯỚNG\s+DẪN\s+GIẢI\s+CHI\s+TIẾT(?:\s+THAM\s+KHẢO)?|'
    r'HƯỚNG\s+DẪN\s+(?:GIẢI|CHẤM)|'
    r'HƯỚNG\s+DẪN\s+TÌM\s+L[ỜỞ]I\s+GIẢI|'
    r'ĐÁP\s+ÁN\s+VÀ\s+LỜI\s+GIẢI(?:\s+CHI\s+TIẾT|\s+ĐỀ\s+SỐ\s+\d+)?|'
    r'ĐÁP\s+ÁN\s+CHI\s+TIẾT|'
    r'PHẦN\s+ĐÁP\s+ÁN|'
    r'BẢNG\s+ĐÁP\s+ÁN(?: VÀ LỜI GIẢI)?|'
    r'ĐÁP\s+ÁN\s+VÀ\s+(?:LỜI GIẢI|HƯỚNG DẪN)|'
    r'ĐÁP\s+ÁN\s+THAM\s+KHẢO\s*$|'
    r'GIẢI\s+CHI\s+TIẾT'
    r')[^\n]*'
)
INLINE_SOLUTION = re.compile(r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Lời giải|Cách giải|Phương pháp|Hướng dẫn(?:\s+giải)?)\s*[:.]?\s*(?:\*\*)?\s*$')
IMAGE = re.compile(r'!\[[^\]]*\]\(([^)]+)\)')


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows = []; self.row = []; self.cell = None
    def handle_starttag(self, tag, attrs):
        if tag == 'tr': self.row = []
        if tag in ('td', 'th'): self.cell = []
        if tag == 'br' and self.cell is not None: self.cell.append(' ')
    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)
    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(''.join(self.cell).strip()); self.cell = None
        if tag == 'tr' and self.row: self.rows.append(self.row)


def table_rows(html):
    parser = TableParser(); parser.feed(html); return parser.rows


def clean_tables(text):
    def convert(match):
        html = match.group()
        # Complex spans must retain their layout, never silently flatten.
        if re.search(r'(?:rowspan|colspan)=["\']?([2-9]|\d{2,})', html):
            return html
        rows = table_rows(html)
        if not rows: return html
        width = max(map(len, rows))
        def row(cells):
            return '| ' + ' | '.join(c.replace('|', r'\vert ') for c in cells + ['']*(width-len(cells))) + ' |'
        return '\n' + row(rows[0]) + '\n' + row(['---']*width) + '\n' + '\n'.join(row(r) for r in rows[1:]) + '\n'
    return re.sub(r'<table\b.*?</table>', convert, text, flags=re.S|re.I)


def visible(text):
    return MATH.sub(lambda m: '\u25a0'*len(m.group()), text)


def split_options(text, true_false=False):
    pattern = r'(?<!\w)([a-d])\)\s*' if true_false else r'(?<!\w)([A-D])[.:][ \t]*'
    matches = list(re.finditer(pattern, visible(text)))
    if not matches: return text.strip(), {}, []
    keys = [m[1] for m in matches]
    issues = [] if keys == list('abcd' if true_false else 'ABCD') else ['option_markers_incomplete_or_ambiguous']
    options = {}
    for i, match in enumerate(matches):
        if match[1] in options: continue
        opt_text = text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
        # Clean trailing standalone page numbers dropped from footer
        if '\n' in opt_text and not re.fullmatch(r'[-+]?\d+', opt_text):
            opt_text = re.sub(r'\n\s*(?:Trang\s+)?\d+\s*$', '', opt_text).strip()
        options[match[1]] = opt_text
    return text[:matches[0].start()].strip(), options, issues


def table_answers(text, part):
    out = {}
    def add(n, value):
        out.setdefault(int(n), []).append(value)
        
    for match in re.finditer(r'<table\b.*?</table>', text, re.I|re.S):
        rows = table_rows(match.group())
        for row in rows:
            for cell in row:
                m = re.fullmatch(r'(\d+)[.:]\s*([A-D])', cell, re.I)
                if m: add(m[1], m[2].upper())
        for a, b in zip(rows, rows[1:]):
            if a and re.search(r'(?i)câu', a[0]) and b and re.search(r'(?i)đáp|kết quả', b[0]):
                for n, val in zip(a[1:], b[1:]):
                    if n.strip().isdigit(): add(n, val)
                    
        # Support True/False matrix tables where rows are a, b, c, d and cols are questions
        if part == 2 and len(rows) >= 4:
            first_col = [r[0].lower().strip().rstrip(')') for r in rows if r]
            if any('a' in first_col and 'b' in first_col for _ in [1]):
                header = rows[0]
                q_cols = []
                for idx, col in enumerate(header):
                    if col.strip().isdigit():
                        q_cols.append((int(col.strip()), idx))
                if q_cols:
                    for r in rows[1:]:
                        if not r: continue
                        stmt_key = r[0].lower().strip().rstrip(')')
                        if stmt_key in 'abcd':
                            for q_num, col_idx in q_cols:
                                if col_idx < len(r):
                                    val = r[col_idx].strip()
                                    if val:
                                        out.setdefault(q_num, []).append({stmt_key: val})
                                        
    return out


def parse_part_id(match):
    for group in match.groups():
        if not group:
            continue
        g = group.strip().upper()
        if g in ('I', '1', 'A', 'NHẤT'):
            return 1
        if g in ('II', '2', 'B', 'HAI'):
            return 2
        if g in ('III', '3', 'C', 'BA'):
            return 3
    return 1


def clean_footer_and_page_noise(text):
    """Strip exam end markers, page breaks, and detached log bases."""
    # Re-attach detached log base across line breaks: e.g. log $b=3$.\nGiá trị bằng\na $\log_{a^2}...
    text = re.sub(r'\blog\s*\$([A-Za-z])\s*=\s*(-?\d+)\$([^\n]*)\n\s*([A-Za-z])\s*\$\\log', r'$\\log_{\4} \1 = \2$\3 $\\log', text)
    # Strip exam end markers like "----- HÉT ---" or "--- HẾT ---"
    text = re.sub(r'(?im)^\s*[-–—=]+\s*H[EÊÉeêé]T\s*[-–—=]+.*$', '', text)
    # Strip standalone page footers: "Trang 1/5", "Trang 1"
    text = re.sub(r'(?im)^\s*Trang\s+\d+(?:\s*/\s*\d+)?\s*$', '', text)
    return text


def parse_document(text, page_spans=None):
    page_spans = page_spans or []
    text = clean_footer_and_page_noise(text)
    events = [(m.start(), 'part', m) for m in PART.finditer(text)]
    events += [(m.start(), 'solution', m) for m in SOLUTION.finditer(text)]
    events += [(m.start(), 'question', m) for m in QUESTION.finditer(visible(text))]
    events.sort(key=lambda e: (e[0], e[1]))
    
    part, stream = 1, 'exam'
    records, tables, document_issues = {}, {}, []
    part_seen = set()
    
    for i, (start, event, match) in enumerate(events):
        end = events[i+1][0] if i+1 < len(events) else len(text)
        if event == 'solution':
            stream = 'solution'
            continue
        if event == 'part':
            part = parse_part_id(match)
            if part in part_seen:
                stream = 'solution'
            part_seen.add(part)
            for n, vals in table_answers(text[match.end():end], part).items():
                tables.setdefault((part, n), []).extend(vals)
            continue
            
        n = int(match[1])
        key = (part, n)
        body = text[match.end():end].strip()
        body = re.split(r'(?im)^\s*[-–—=]+\s*H[EÊÉeêé]T\s*[-–—=]*\s*$', body)[0].strip()
        pages = sorted({p for a, b, p in page_spans if a < end and b > start})
        info = records.setdefault(key, {'exam': [], 'solution': [], 'tags': [], 'pages': {'exam': [], 'solution': []}})
        
        # Number restart in an unsectioned legacy exam starts its solution stream.
        if stream == 'exam' and info['exam']:
            stream = 'solution'
            document_issues.append('number_restart_used_as_solution_boundary')
            
        if match[2]:
            info['tags'].append(match[2].upper())
            
        inline = INLINE_SOLUTION.search(body) if stream == 'exam' else None
        if inline:
            info['exam'].append(body[:inline.start()].strip())
            info['solution'].append(body[inline.start():].strip())
            info['pages']['solution'].extend(pages)
        else:
            info[stream].append(body)
        info['pages'][stream].extend(pages)
        
    questions = []
    for (part, n), info in records.items():
        if not info['exam']:
            document_issues.append(f'orphan_solution:P{part}_Q{n}')
            continue
            
        issues = []
        if len(info['exam']) != 1 or len(info['solution']) > 1:
            issues.append('duplicate_question_or_solution')
            
        exam = '\n\n'.join(info['exam'])
        sol = '\n\n'.join(info['solution'])
        
        sol_marker = INLINE_SOLUTION.search(sol)
        if sol_marker:
            sol = sol[sol_marker.start():]
            
        kind = 'true_false' if part == 2 else ('short_answer' if part == 3 else 'multiple_choice')
        table_vals = tables.get((part, n), [])
        
        # Answer resolution following solution-first policy
        if kind == 'multiple_choice':
            stem, options, split_issues = split_options(exam, False)
            issues.extend(split_issues)
            res = resolve_multiple_choice(sol, table_vals, options)
            answer = res['answer']
            evidence = res['evidence']
            if res['disagreement']:
                issues.append('answer_table_disagreement')
            if not answer:
                issues.append('answer_missing_or_conflicting')
        elif kind == 'true_false':
            stem, options, split_issues = split_options(exam, True)
            issues.extend(split_issues)
            res = resolve_true_false(sol, table_vals, options)
            answer = res['answer']
            evidence = res['evidence']
            if res['disagreements']:
                issues.append('answer_table_disagreement')
            if not answer or any(answer.get(k) is None for k in 'abcd'):
                issues.append('missing_statement_answers')
        else: # short_answer
            stem, options, split_issues = exam, {}, []
            # Strip trailing footer artifacts from short answer stem
            stem = re.sub(r'(?im)^\s*[-–—=]+\s*H[EÊÉeêé]T\s*[-–—=]*\s*$', '', stem).strip()
            res = resolve_short_answer(sol, table_vals, stem)
            answer = res['answer']
            evidence = res['evidence']
            if res['disagreement']:
                issues.append('answer_table_disagreement')
            if not answer:
                issues.append('answer_missing_or_conflicting')
                
        if not sol:
            issues.append('solution_not_found')
        if not stem:
            issues.append('empty_question')
            
        tags = list(dict.fromkeys(info['tags']))
        if len(tags) > 1:
            issues.append('bloom_tag_conflict')
            
        q = {
            'id': f'P{part}_Q{n:02d}',
            'part': part,
            'question_number': n,
            'type': kind,
            'question': clean_tables(stem),
            'choices': options if kind == 'multiple_choice' else {},
            'statements': [
                {
                    'key': k,
                    'text': v,
                    'answer': answer.get(k) if isinstance(answer, dict) else None,
                    'answer_source': res.get('item_sources', {}).get(k) if kind == 'true_false' else None
                }
                for k, v in options.items()
            ] if kind == 'true_false' else [],
            'answer': answer,
            'solution': clean_tables(sol),
            'bloom': BLOOM_MAP.get(tags[0]) if len(tags) == 1 else None,
            'topic': None,
            'question_images': list(dict.fromkeys(IMAGE.findall(exam))),
            'solution_images': list(dict.fromkeys(IMAGE.findall(sol))),
            'provenance': {
                'answer_source': res.get('source'),
                'answer_policy': 'solution_first_v1',
                'pages': {k: sorted(set(v)) for k, v in info['pages'].items()},
                'answer_evidence': evidence,
                'bloom_source': 'source_tag' if len(tags) == 1 else None
            },
            'review_issues': sorted(set(issues))
        }
        questions.append(normalize_question(q))
        
    if not questions:
        document_issues.append('no_questions_detected')
    for part in sorted({q['part'] for q in questions}):
        nums = [q['question_number'] for q in questions if q['part'] == part]
        if sorted(nums) != list(range(1, max(nums) + 1)):
            document_issues.append(f'question_number_gaps:part{part}')
            
    return questions, sorted(set(document_issues))


def chunk_exam_document(markdown_path, pdf_path=None):
    text = Path(markdown_path).read_text(encoding='utf-8')
    spans = []
    sidecar = Path(markdown_path).with_name('spans.json')
    if sidecar.exists():
        try:
            spans = json.loads(sidecar.read_text(encoding='utf-8'))
        except json.JSONDecodeError as err:
            import warnings
            warnings.warn(f"Failed to decode spans sidecar {sidecar}: {err}")
            spans = []
    return parse_document(text, spans)[0]
