import json
import re
import unicodedata
from difflib import SequenceMatcher
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from .latex_sanitizer import MATH, BLOOM_MAP, normalize_question
from .answer_resolver import resolve_multiple_choice, resolve_true_false, resolve_short_answer

PART = re.compile(
    r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:(?:I{1,3}|[123])\s+)?(?:'
    r'PH[ẦÀẨẢÃẠÂNÂA\s]{1,3}\s+(III|II|I|[123])\b|'
    r'([A-C])\.\s*Câu\s+hỏi\s*[-–—]\s*Trả\s+lời\s+(?:trắc\s+nghiệm|đúng/sai|ngắn)|'
    r'Phần\s+thứ\s+(nhất|hai|ba)'
    r')\b[^\n]*'
)
INLINE_PART = re.compile(
    r'(?i)PHẦN\s+(III|II|I|[123])\b[.:]?\s*'
    r'(?:(?:\([^\n)]*\)\s*)?(?:Câu\s+)?trắc\s+nghiệm|Thí\s+sinh)[^\n]*'
)
QUESTION = re.compile(r'(?m)(?<!\w)(C[âaÂA]u|c[âaÂA]u)\s+(\d+)[ \t]*(?:\((NB|TH|VD|VDC)\)|\(\d+-\d+\))?[ \t]*([:.)]?)(?:[ \t]*\(ID\s*:[^)]+\))?')
SOLUTION = re.compile(
    r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:'
    r'L[ỜỞOÒIƯUÀa-z]{1,3}[ \t]+GI[ẢÅAảa-z]{1,4}[ \t]+CHI[ \t]+TI[ẾÉa-z]{1,4}|'
    r'LỜI[ \t]+GIẢI[ \t]+THAM[ \t]+KHẢO|'
    r'H[ƯUỚOỜÓuươoòng]{2,6}[ \t]+D[ẪÃAÂẢÀa-z]{1,4}[ \t]+(?:GI[ẢÅAảa-z]{1,4}|CH[ẤAấm\s]{1,4})(?:[ \t]+CHI[ \t]+TI[ẾÉa-z]{1,4})?(?:[ \t]+THAM[ \t]+KH[ẢÅAa-z]{1,4})?|'
    r'H[ƯUỚOỜÓuươoòng]{2,6}[ \t]+D[ẪÃAÂẢÀa-z]{1,4}[ \t]+TÌM[ \t]+L[ỜỞOÒI][ \t]+GI[ẢÅA]I|'
    r'Đ[ÁA]P[ \t]+[ÁA]N[ \t]+VÀ[ \t]+L[ỜỞOÒI][ \t]+GI[ẢÅA]I(?:[ \t]+CHI[ \t]+TI[ẾÉa-z]{1,4}|[ \t]+ĐỀ[ \t]+SỐ[ \t]+\d+)?|'
    r'Đ[ÁA]P[ \t]+[ÁA]N[ \t]+CHI[ \t]+TI[ẾÉa-z]{1,4}|'
    r'PH[ẦÀÂNÂA][ \t]+Đ[ÁA]P[ \t]+[ÁA]N|'
    r'BẢNG[ \t]+Đ[ÁA]P[ \t]+[ÁA]N(?:[ \t]+VÀ[ \t]+L[ỜỞOÒI][ \t]+GI[ẢÅA]I)?|'
    r'Đ[ÁA]P[ \t]+[ÁA]N[ \t]+VÀ[ \t]+(?:L[ỜỞOÒI][ \t]+GI[ẢÅA]I|H[ƯUỚOỜÓuươoòng]{2,6}[ \t]+D[ẪÃAÂẢÀa-z]{1,4})|'
    r'Đ[ÁA]P[ \t]+[ÁA]N[ \t]+THAM[ \t]+KH[ẢÅAa-z]{1,4}\s*$|'
    r'GI[ẢÅA]I[ \t]+CHI[ \t]+TI[ẾÉa-z]{1,4}'
    r')[^\n]*'
)
INLINE_SOLUTION = re.compile(
    r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Lời[ \t]+giải|Cách[ \t]+giải|Phương[ \t]+pháp|Hướng[ \t]+dẫn(?:[ \t]+giải)?|Lòi[ \t]+gii|Li[ \t]+gii|Lòi[ \t]+giäi)\s*[:.]?\s*(?:\*\*)?\s*$'
)
INLINE_SOL_FLEX = re.compile(
    r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Lời[ \t]+giải|Cách[ \t]+giải|Phương[ \t]+pháp|Hướng[ \t]+dẫn(?:[ \t]+giải)?|Lòi[ \t]+gii|Li[ \t]+gii|Lòi[ \t]+giäi)\b'
)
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


def render_tables_for_question(text, block_ids, blocks):
    """Keep complex table geometry as its source image when one is available."""
    assets = {}
    for block in blocks:
        if block.get('block_id') in block_ids and block.get('type') == 'table' and block.get('asset'):
            for match in re.finditer(r'<table\b.*?</table>', block.get('text', ''), re.S | re.I):
                assets[match.group()] = block['asset']

    def replace(match):
        table = match.group()
        rows = table_rows(table)
        # OCR may collapse a wide variation table into two HTML cells, putting
        # many x values and signs into one cell. Markdown then presents a
        # plausible but false table. Keep the source crop instead.
        collapsed_math_row = (rows and max(map(len, rows)) <= 2 and any(
            len(re.findall(r'(?:\d+(?:[.,]\d+)?|[+−-]|∞|→|×)', cell)) >= 4
            for row in rows for cell in row))
        if (collapsed_math_row or
                re.search(r'(?:rowspan|colspan)=["\']?(?:[2-9]|\d{2,})', table, re.I)):
            asset = assets.get(table)
            if asset:
                return f'\n![]({asset})\n'
        return clean_tables(table)

    return re.sub(r'<table\b.*?</table>', replace, text, flags=re.S | re.I)


def visible(text):
    def mask(match):
        segment = match.group()
        # A stray dollar sign in PDF text can pair with one many pages later.
        # Such a match is not a math fragment when it contains exam structure.
        if re.search(r'(?i)\b(?:c[âa]u\s+\d+|ph[ầa]n\s+(?:I|II|III)\b)', segment):
            return segment
        return '\u25a0' * len(segment)
    return MATH.sub(mask, text)


def pick_ordered_markers(matches, expected_keys):
    filtered = [m for m in matches if m[1] in expected_keys]
    n = len(expected_keys)
    valid_sequences = []

    def search(exp_idx, match_idx, current_seq):
        if exp_idx == n:
            valid_sequences.append(list(current_seq))
            return
        target_key = expected_keys[exp_idx]
        for j in range(match_idx, len(filtered)):
            if filtered[j][1] == target_key:
                current_seq.append(filtered[j])
                search(exp_idx + 1, j + 1, current_seq)
                current_seq.pop()

    search(0, 0, [])
    is_ambiguous = len(valid_sequences) > 1
    if valid_sequences:
        # Choose the first canonical sequence rather than silently picking the last
        return valid_sequences[0], is_ambiguous
    return matches, False


def clean_diagram_noise_from_options(options):
    cleaned = {}
    for k, v in options.items():
        val = v.strip()
        # Clean trailing images attached to the last option
        val = re.sub(r'\s*!\[[^\]]*\]\([^)]+\)\s*$', '', val)
        # Clean trailing standalone geometric vertex labels: e.g. "D'C' A B" -> "D'C'"
        val = re.sub(r'(?<=[A-Za-z0-9\'])\s+[A-D]\s+[A-D]\s*$', '', val)
        # Clean vertex label noise like "Dó c" or "A B"
        val = re.sub(r'\s+D[oóòõọOÓÒÕỌ]\s+[cC]\b', '', val)
        val = re.sub(r'(?<=[.:])\s+(?:[A-D]\s+[A-D]|[A-Za-z\']{1,4})\s*$', '', val)
        cleaned[k] = val.strip()
    return cleaned


def split_options(text, true_false=False):
    pattern = r'(?<!\w)([a-d])\)\s*' if true_false else r'(?<!\w)([A-D])[.:][ \t]*'
    vis = visible(text)
    raw_matches = list(re.finditer(pattern, vis))

    if not true_false:
        valid_matches = []
        for m in raw_matches:
            snippet = text[m.start():m.start()+10]
            if re.match(r'[A-D]:\s*[A-D]\b', snippet):
                continue
            prefix = text[max(0, m.start()-10):m.start()]
            if re.search(r'[-+*/=<>±×÷\\–—\u2212]\s*$', prefix):
                continue
            valid_matches.append(m)
        # Some OCR engines omit the punctuation after option letters. Accept
        # them only before a math/value-shaped option, then require the normal
        # ordered A-D sequence (or leave an incomplete-options review issue).
        bare_pattern = r'(?<![\w])([A-D])(?=\s*(?:\u25a0|[-+]?\d|\(|[xyz]\s*=|\\(?:overrightarrow|widehat|frac|begin)))'
        for m in re.finditer(bare_pattern, vis):
            if all(m.start() != old.start() for old in valid_matches):
                valid_matches.append(m)
        valid_matches.sort(key=lambda m: m.start())
        matches, is_ambiguous = pick_ordered_markers(valid_matches, list('ABCD'))
    else:
        valid_matches = []
        for m in raw_matches:
            prefix = text[max(0, m.start()-10):m.start()]
            if re.search(r'[-+*/=<>±×÷\\–—\u2212]\s*$', prefix):
                continue
            valid_matches.append(m)
        matches, is_ambiguous = pick_ordered_markers(valid_matches, list('abcd'))

    if not matches: return text.strip(), {}, [], None
    keys = [m[1] for m in matches]
    issues = [] if keys == list('abcd' if true_false else 'ABCD') else ['option_markers_incomplete_or_ambiguous']
    if is_ambiguous:
        issues.append('option_markers_ambiguous')

    raw_option_region = text[matches[0].start():].strip() if is_ambiguous else None
    options = {}
    for i, match in enumerate(matches):
        if match[1] in options: continue
        opt_text = text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
        # Clean trailing standalone page numbers dropped from footer
        if '\n' in opt_text and not re.fullmatch(r'[-+]?\d+', opt_text):
            opt_text = re.sub(r'\n\s*(?:Trang\s+)?\d+\s*$', '', opt_text).strip()
        options[match[1]] = opt_text
    options = clean_diagram_noise_from_options(options)
    return text[:matches[0].start()].strip(), options, issues, raw_option_region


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


ANSWER_KEY_HEADING = re.compile(
    r'(?im)^[ \t]*(?:#{1,6}\s*)?(?:\*\*)?'
    r'(?:BẢNG\s+ĐÁP\s+ÁN[^\n]*|ĐÁP\s+ÁN(?:\s+THAM\s+KHẢO)?)'
    r'\s*(?:\*\*)?[ \t]*$'
)


def appendix_answers(text):
    """Read an answer-only appendix without treating its 'Câu' labels as exam questions.

    Return the offset and answers. Multiple exam codes are accepted only when
    the code printed on the exam uniquely identifies one key block.
    """
    heading = ANSWER_KEY_HEADING.search(text)
    if not heading:
        return None, {}
    appendix = text[heading.end():]
    if re.search(r'(?i)\b(?:lời\s+giải|giải\s+chi\s+tiết|hướng\s+dẫn\s+giải)\b',
                 heading.group() + appendix):
        return None, {}
    exam_prefix = text[:heading.start()]
    code_match = re.search(r'(?i)\bmã\s*đề\s*[:.]?\s*(\d{2,4})\b', exam_prefix)
    code_sections = list(re.finditer(r'(?im)^\s*mã\s*đề\s*[:.]?\s*(\d{2,4})\b[^\n]*$', appendix))
    codes = {m.group(1) for m in code_sections}
    if len(codes) > 1:
        if not code_match or code_match.group(1) not in codes:
            return heading.start(), {}
        selected = next(m for m in code_sections if m.group(1) == code_match.group(1))
        next_code = next((m for m in code_sections if m.start() > selected.start()), None)
        appendix = appendix[selected.end():next_code.start() if next_code else None]
    elif code_match and codes and code_match.group(1) not in codes:
        return heading.start(), {}

    # MinerU may emit HTML tables, Markdown tables, or one PDF cell per line.
    appendix = re.sub(r'<table\b.*?</table>',
                      lambda m: '\n' + '\n'.join(
                          '\n'.join(cell for cell in row)
                          for row in table_rows(m.group())) + '\n',
                      appendix, flags=re.I | re.S)
    cells = []
    for line in appendix.splitlines():
        if line.strip().startswith('|') and line.strip().endswith('|'):
            cells.extend(cell.strip() for cell in line.strip().strip('|').split('|'))
        else:
            cells.append(line.strip())
    cells = [unescape(c) for c in cells if c and not re.fullmatch(r'[:|\-\s]+', c)]
    sections = {}
    part = None
    for cell in cells:
        match = re.match(r'(?i)^phần\s*(III|II|I|[123])\b', cell)
        if match:
            part = {'I': 1, 'II': 2, 'III': 3, '1': 1, '2': 2, '3': 3}[match.group(1).upper()]
            sections.setdefault(part, [])
        elif part:
            sections[part].append(cell)
    answers = {}
    for part, lines in sections.items():
        i = 0
        while i < len(lines):
            if re.fullmatch(r'(?i)câu', lines[i]):
                i += 1
                nums = []
                while i < len(lines) and (m := re.fullmatch(r'(?i)(?:câu\s*)?(\d{1,2})', lines[i])):
                    nums.append(int(m.group(1))); i += 1
                if i < len(lines) and re.fullmatch(r'(?i)(?:đáp\s*án|kết\s*quả)', lines[i]) and nums:
                    i += 1
                    if part == 2:
                        pairs = []
                        while i + 1 < len(lines):
                            label = re.fullmatch(r'(?i)([a-d])[).]?', lines[i])
                            value = re.fullmatch(r'(?i)(?:đúng|sai|đ|s|d)', lines[i + 1])
                            if not label or not value:
                                break
                            pairs.append((label.group(1).lower(), lines[i + 1]))
                            i += 2
                        if len(pairs) == 4 * len(nums):
                            row_major = [key for key, _ in pairs] == [
                                key for key in 'abcd' for _ in nums]
                            grouped = {n: {} for n in nums}
                            for j, (key, value) in enumerate(pairs):
                                n = nums[j % len(nums)] if row_major else nums[j // 4]
                                grouped[n][key] = value
                            for n, values in grouped.items():
                                if set(values) == set('abcd'):
                                    answers.setdefault((part, n), []).append(values)
                    else:
                        for n in nums:
                            if i >= len(lines): break
                            value = lines[i]
                            valid = (re.fullmatch(r'[A-D]', value, re.I) if part == 1 else
                                     re.fullmatch(r'[-+]?\d+(?:[,.]\d+)?(?:\s*/\s*\d+)?', value))
                            if not valid: break
                            answers.setdefault((part, n), []).append(value)
                            i += 1
                    continue
            i += 1
    return heading.start(), answers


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
    """Strip exam end markers and page footers preserving exact character offsets."""
    matrix = re.search(r'(?im)^[ \t]*MA[ \t]+TRẬN[ \t]+ĐỀ[ \t]+THI\b', text)
    if matrix:
        first_question = re.search(r'(?im)^[ \t]*(?:»[ \t]*)?C[âa]u[ \t]+\d+[ \t]*[:.)]', text)
        if first_question and matrix.start() < first_question.start():
            later_exam = re.search(r'(?im)^[ \t]*ĐỀ[ \t]+THI\b[^\n]*',
                                   text[matrix.end():first_question.start()])
            if later_exam:
                cut = matrix.end() + later_exam.start()
                text = ' ' * cut + text[cut:]
    # Strip exam end markers like "----- HÉT ---" or "--- HẾT ---" preserving length
    text = re.sub(r'(?im)^\s*[-–—=]+\s*H[EÊÉeêé]T\s*[-–—=]+.*$', lambda m: ' ' * len(m.group()), text)
    # Strip standalone page footers: "Trang 1/5", "Trang 1" preserving length
    text = re.sub(r'(?im)^\s*Trang\s+\d+(?:\s*/\s*\d+)?\s*$', lambda m: ' ' * len(m.group()), text)
    return text


def _duplicate_text_key(text):
    """Compare OCR copies without changing the text that will be exported."""
    text = unicodedata.normalize('NFKD', text.lower()).replace('π', 'pi')
    text = ''.join(char for char in text if not unicodedata.combining(char))
    text = text.replace('đ', 'd')
    return ''.join(re.findall(r'[a-z0-9]+', text))


def _repeats_exam_stem(exam_stem, solution_prefix):
    stem = _duplicate_text_key(exam_stem)
    prefix = _duplicate_text_key(solution_prefix)
    if len(stem) < 24 or len(prefix) < len(stem) * 0.8:
        return False
    width = min(100, len(stem))
    return SequenceMatcher(None, stem[:width], prefix[:width], autojunk=False).ratio() >= 0.82


def _same_source_paragraph(source, copied):
    """Require both OCR-tolerant prose and unchanged numeric evidence."""
    source_key, copied_key = _duplicate_text_key(source), _duplicate_text_key(copied)
    if len(source_key) < 24 or len(copied_key) < 24:
        return False
    if sorted(re.findall(r'\d+(?:[,\.]\d+)?', source)) != sorted(re.findall(r'\d+(?:[,\.]\d+)?', copied)):
        return False
    return SequenceMatcher(None, source_key, copied_key, autojunk=False).ratio() >= 0.84


def strip_duplicated_prose_from_solution(exam, sol, part):
    """Remove only paragraphs proven to be copied from the question.

    This handles short answers and true/false questions without looking for a
    solution heading, which may be missing or may occur after real reasoning.
    """
    if part == 1:
        return strip_duplicated_exam_from_solution(exam, sol)
    if not exam or not sol:
        return sol, 'unchanged'
    stem, options, _, _ = split_options(exam, part == 2) if part == 2 else (exam, {}, [], None)
    source_paragraphs = [p.strip() for p in re.split(r'\n\s*\n', stem) if p.strip()]
    copied_paragraphs = list(re.finditer(r'\S(?:.*?\S)?(?=\n\s*\n|\s*$)', sol, re.S))
    if not source_paragraphs or not copied_paragraphs:
        return sol, 'unchanged'
    copied = [m.group().strip() for m in copied_paragraphs]
    if not _same_source_paragraph(source_paragraphs[0], copied[0]):
        return sol, 'unchanged'
    if part == 2:
        first_heading = INLINE_SOL_FLEX.search(sol)
        if not first_heading:
            first_heading = re.search(r'(?im)^\s*(?:#{1,6}\s*)?L.{0,3}i\s+gi.{0,4}[.:]?\s*$', sol)
        if first_heading and first_heading.start() > copied_paragraphs[0].end():
            preamble = _duplicate_text_key(sol[:first_heading.start()])
            source = _duplicate_text_key(exam)
            ratio = len(preamble) / max(1, len(source))
            if 0.8 <= ratio <= 1.2 and SequenceMatcher(None, preamble, source, autojunk=False).ratio() >= 0.9:
                return sol[first_heading.start():].strip(), 'duplicate_removed'
        labels = list(re.finditer(r'(?im)^\s*([a-d])[).]\s+', sol))
        first_pass = ''.join(m.group(1).lower() for m in labels[:4])
        if first_pass == 'abcd' and len(labels) >= 5 and labels[4].group(1).lower() == 'a':
            return sol[labels[4].start():].strip(), 'duplicate_removed'
    index = 1
    for source in source_paragraphs[1:]:
        if index >= len(copied) or not _same_source_paragraph(source, copied[index]):
            break
        index += 1
    if part == 2:
        # Statements in a copied answer section follow the stem in source order.
        # Stop at the first changed statement: it may be actual reasoning.
        for key in 'abcd':
            if index >= len(copied):
                break
            statement = options.get(key, '')
            paragraph = re.sub(r'^\s*[a-d][).]\s*', '', copied[index], flags=re.I)
            if not statement or not _same_source_paragraph(statement, paragraph):
                break
            index += 1
    remainder = sol[copied_paragraphs[index - 1].end():].strip()
    return remainder, 'duplicate_removed' if remainder else 'duplicate_only'


def strip_duplicated_exam_from_solution(exam, sol):
    """Remove a copied exam prefix when a solution boundary has source evidence.

    OCR-tolerant heading and option boundaries are tried before the older exact
    match path. Ambiguous or duplicate-only text remains available for review.

    Trả về: (cleaned_solution, status)
    status:
      - 'duplicate_only': solution chỉ chứa bản sao đề/phương án lặp lại, không có reasoning thật.
      - 'duplicate_removed': solution bắt đầu bằng bản sao đề/phương án và có reasoning thật theo sau.
      - 'unchanged': solution không lặp đề hoặc không đủ bằng chứng lặp.
    """
    if not exam or not sol:
        return sol, 'unchanged'

    exam_stem, exam_opts, _, _ = split_options(exam, False)
    if not exam_stem:
        return sol, 'unchanged'

    def norm(s):
        s = re.sub(r'^(?:[Cc][âaÂA]u|\*\*C[âaÂA]u\*\*)\s+\d+\s*[:.]?\s*', '', s.strip())
        s = re.sub(r'\s*([=+\-<>\\/_{}()\u2212])\s*', r'\1', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s.rstrip(':;. ')

    norm_exam_stem = norm(exam_stem)
    if not norm_exam_stem:
        return sol, 'unchanged'

    m_lead = re.match(
        r'^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Lời[ \t]+giải|Cách[ \t]+giải|Hướng[ \t]+dẫn(?:[ \t]+giải)?|Lòi[ \t]+gii|Li[ \t]+gii)\s*[:.]?\s*(?:\*\*)?\s*',
        sol,
        re.I
    )
    sol_body = sol[m_lead.end():] if m_lead else sol

    m_sol_q = re.match(r'^\s*(?:[Cc][âaÂA]u|\*\*C[âaÂA]u\*\*)\s+\d+\s*[:.]?\s*', sol_body)
    sol_content = sol_body[m_sol_q.end():] if m_sol_q else sol_body

    # The answer section often repeats the entire question before a solution
    # heading. OCR variants of that heading must not make the duplicate survive.
    heading = re.compile(
        r'(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:L.{0,3}i[ \t]+gi.{0,4}|'
        r'Cách[ \t]+giải|Hướng[ \t]+dẫn(?:[ \t]+giải)?)[ \t]*[.:]?[ \t]*$'
    )
    for marker in heading.finditer(sol_content):
        before, after = sol_content[:marker.start()], sol_content[marker.start():]
        if after[marker.end() - marker.start():].strip() and _repeats_exam_stem(exam_stem, before):
            return after.strip(), 'duplicate_removed'

    # Some answer sections omit the heading. A repeated stem followed by four
    # options and a paragraph break gives a structural boundary without asking
    # the language model to invent one. Keep uncertain cases unchanged.
    if _repeats_exam_stem(exam_stem, sol_content) and len(exam_opts) >= 2:
        _, sol_opts, _, _ = split_options(sol_content, False)
        if len(sol_opts) == 4 and set(sol_opts) == set('ABCD') and list(sol_opts)[-1] == 'D':
            d_region = sol_opts['D']
            boundary = re.search(r'\n\s*\n', d_region)
            if boundary:
                copied_d = d_region[:boundary.start()]
                copied_d_start = sol_content.rfind(copied_d)
                raw_tail = sol_content[copied_d_start + len(copied_d):] if copied_d_start >= 0 else ''
                raw_boundary = re.match(r'\n\s*\n', raw_tail)
                remainder = raw_tail[raw_boundary.end():].strip() if raw_boundary else ''
                exam_d = exam_opts.get('D', '')
                d_match = bool(exam_d and
                               SequenceMatcher(None, _duplicate_text_key(exam_d),
                                               _duplicate_text_key(copied_d),
                                               autojunk=False).ratio() >= 0.8)
                incomplete_exam = (
                    len(exam_opts) < 4 and
                    any(SequenceMatcher(None, _duplicate_text_key(value),
                                        _duplicate_text_key(sol_opts.get(key, '')),
                                        autojunk=False).ratio() >= 0.9
                        for key, value in exam_opts.items())
                )
                if remainder and (d_match or incomplete_exam):
                    return remainder, 'duplicate_removed'

        # OCR can also omit all option letters while preserving one option per
        # paragraph. Require every option to match before removing the prefix.
        if len(exam_opts) == 4:
            paragraphs = re.split(r'\n\s*\n', sol_content)
            if len(paragraphs) >= 6 and _repeats_exam_stem(exam_stem, paragraphs[0]):
                copied_options = paragraphs[1:5]
                if all(SequenceMatcher(None, _duplicate_text_key(exam_opts[key]),
                                       _duplicate_text_key(copied_options[index]),
                                       autojunk=False).ratio() >= 0.85
                       for index, key in enumerate('ABCD')):
                    remainder = '\n\n'.join(paragraphs[5:]).strip()
                    if remainder:
                        return remainder, 'duplicate_removed'

    if not exam_opts or len(exam_opts) < 4:
        return sol, 'unchanged'

    vis_sol = visible(sol_content)

    m_a = re.search(r'(?<!\w)(?:A|∆)[.:][ \t]*', vis_sol)
    if not m_a:
        return sol, 'unchanged'

    candidate_stem = sol_content[:m_a.start()]
    norm_candidate_stem = norm(candidate_stem)

    # 1. BẮT BUỘC: candidate stem phải KHÔNG RỖNG VÀ KHỚP CHÍNH XÁC với exam stem
    if not norm_candidate_stem or norm_candidate_stem != norm_exam_stem:
        return sol, 'unchanged'

    m_b = re.search(r'(?<!\w)B[.:][ \t]*', vis_sol[m_a.end():])
    if not m_b:
        return sol, 'unchanged'
    pos_b_start = m_a.end() + m_b.start()
    pos_b_end = m_a.end() + m_b.end()

    m_c = re.search(r'(?<!\w)C[.:][ \t]*', vis_sol[pos_b_end:])
    if not m_c:
        return sol, 'unchanged'
    pos_c_start = pos_b_end + m_c.start()
    pos_c_end = pos_b_end + m_c.end()

    m_d = re.search(r'(?<!\w)D[.:][ \t]*', vis_sol[pos_c_end:])
    if not m_d:
        return sol, 'unchanged'
    pos_d_start = pos_c_end + m_d.start()
    pos_d_end = pos_c_end + m_d.end()

    opt_a_sol = norm(sol_content[m_a.end():pos_b_start])
    opt_b_sol = norm(sol_content[pos_b_end:pos_c_start])
    opt_c_sol = norm(sol_content[pos_c_end:pos_d_start])

    if (opt_a_sol != norm(exam_opts.get('A', '')) or
        opt_b_sol != norm(exam_opts.get('B', '')) or
        opt_c_sol != norm(exam_opts.get('C', ''))):
        return sol, 'unchanged'

    # 2. BẮT BUỘC: XÁC NHẬN PHƯƠNG ÁN D CŨNG PHẢI KHỚP HOÀN TOÀN
    after_d = sol_content[pos_d_end:]
    norm_opt_d_exam = norm(exam_opts.get('D', ''))
    norm_after_d = norm(after_d)

    if not norm_opt_d_exam:
        return sol, 'unchanged'

    # Trường hợp duplicate-only: sau D chỉ chứa đúng phương án D
    if norm_after_d == norm_opt_d_exam:
        return "", 'duplicate_only'

    # Trường hợp duplicate-prefix: phương án D của exam BẮT BUỘC phải là tiền tố của after_d
    raw_opt_d = exam_opts.get('D', '').strip()
    d_clean = re.sub(r'\s+', r'\\s+', re.escape(raw_opt_d.rstrip('. ')))
    # A D value is complete only at a separator.  An optional terminal dot
    # cannot turn "4,5", "40", "4x" or "4.5" into a match for "4".
    m_val = re.match(r'^\s*' + d_clean + r'(?:\.(?=\s|$))?(?=\s|$)', after_d)

    tail = None
    if m_val:
        tail = after_d[m_val.end():].strip()
    else:
        parts = after_d.strip().split(maxsplit=1)
        if parts and norm(parts[0]) == norm_opt_d_exam:
            tail = parts[1].strip() if len(parts) > 1 else ""

    # Nếu không chứng minh được phương án D khớp: giữ nguyên hoàn toàn
    if tail is None:
        return sol, 'unchanged'

    if not tail:
        return "", 'duplicate_only'

    return tail, 'duplicate_removed'


def parse_document(text, page_spans=None, blocks=None, pdf_path=None):
    page_spans = page_spans or []
    blocks = blocks or []
    text = clean_footer_and_page_noise(text)
    appendix_start, appendix_table = appendix_answers(text)
    if appendix_start is not None:
        # Preserve offsets so page/block evidence still refers to the source.
        text = text[:appendix_start] + re.sub(r'[^\n]', ' ', text[appendix_start:])
    part_matches = list(PART.finditer(text))
    # Text layers can attach a heading to the final word of a page footer.
    # Require section wording after it to avoid treating prose as a heading.
    part_matches.extend(m for m in INLINE_PART.finditer(text)
                        if not any(a.start() <= m.start() < a.end() for a in part_matches))
    events = [(m.start(), 'part', m) for m in part_matches]
    events += [(m.start(), 'solution', m) for m in SOLUTION.finditer(text)]

    vis = visible(text)
    skipped_question_markers = []
    last_question_number = None
    bare_solution_start = next((m.end() for m in SOLUTION.finditer(text)
                                if re.search(r'(?i)(?:LỜI\s+GIẢI\s+(?:THAM\s+KHẢO|CHI\s+TIẾT)|HƯỚNG\s+DẪN\s+GIẢI\s+CHI\s+TIẾT)', m.group())), None)
    for m in QUESTION.finditer(vis):
        word = m.group(1)
        start = m.start()
        sep = m.group(4)

        # A bare "Câu 1" is common in detailed reference solutions, but also
        # appears in answer grids, specification matrices and prose references.
        # Require the explicit detailed-solution heading for this variant.
        if not sep and (bare_solution_start is None or start < bare_solution_start):
            continue

        line_start = text.rfind('\n', 0, start)
        prefix_line = text[line_start+1:start] if line_start != -1 else text[:start]
        is_line_start = bool(re.fullmatch(
            r'\s*(?:#{1,6}\s*)?(?:\*\*)?(?:[»•●▪◦]\s*)?',
            prefix_line))
        is_after_bullet = bool(re.search(r'[»•●▪◦]\s*$', prefix_line))
        is_after_terminal = bool(re.search(r'[?!]\s*$', prefix_line))
        # PDF text order often glues a formula glyph directly to the next
        # question label. A separated label inside prose remains ambiguous.
        is_glued_to_previous = bool(prefix_line and not prefix_line[-1].isspace())
        math_tail = prefix_line.rstrip()
        is_after_formula = bool(
            math_tail and re.search(r'(?:\d|[=+\-*/∫√π()\[\]{}])$', math_tail)
            and len(re.findall(r'\b[a-zA-ZÀ-ỹ]{3,}\b', math_tail)) <= 2
        )
        is_after_part_heading = bool(PART.match(prefix_line))
        is_after_end_symbol = bool(re.search(r'[□■]\s*$', prefix_line))
        # MinerU sometimes joins the next question to the final sentence of
        # the previous solution. Promote only a sequential marker with a
        # sentence boundary and a complete A-D option set in its own body.
        next_marker = QUESTION.search(vis, m.end())
        candidate_body = vis[m.end():next_marker.start() if next_marker else len(vis)]
        inline_next_question = (
            last_question_number is not None
            and int(m.group(2)) == last_question_number + 1
            and bool(re.search(r'[.!?]\s*$', prefix_line))
            and all(re.search(rf'(?<!\w){label}[.:]\s*', candidate_body)
                    for label in 'ABCD')
        )

        prefix_context = text[max(0, start-60):start]
        is_instruction = bool(re.search(r'(?i)\b(?:t[ừùu]|đ[ếêe]n|đn|t[ớơo]i)\s*(?:[*_]*\s*c[âaÂA]u\s+\d+\s*[*_]*\s*(?:đ[ếêe]n|đn|t[ớơo]i))?\s*[*_]*\s*$', prefix_context))
        is_instruction = is_instruction or bool(re.match(
            r'(?i)\s*(?:mỗi\s+câu|thí\s+sinh|trong\s+mỗi\s+ý)\b',
            text[m.end():m.end() + 40]
        ))

        if is_instruction:
            continue
        if word[0].islower() and not is_line_start:
            continue
        if not is_line_start and not is_after_bullet and not is_after_terminal and not is_glued_to_previous and not is_after_formula and not is_after_part_heading and sep != ':' and not m.group(3):
            if not is_after_end_symbol and not inline_next_question:
                skipped_question_markers.append(start)
                continue

        events.append((start, 'question', m))
        last_question_number = int(m.group(2))

    events.sort(key=lambda e: (e[0], 0 if e[1]=='part' else (1 if e[1]=='solution' else 2)))

    part, stream = 1, 'exam'
    records, tables, document_issues = {}, dict(appendix_table), []
    numbering_starts = {}
    declared_counts = {}
    for position in skipped_question_markers:
        page = next((p for a, b, p in page_spans if a <= position < b), None)
        document_issues.append(f'unparsed_question_marker:page{page or "unknown"}:offset{position}')
    part_heading_seen = set()
    pending_prefix = {}
    continuous_part_one_offset = None
    continuous_part_two_offset = None
    continuous_part_three_offset = None

    for i, (start, event, match) in enumerate(events):
        end = events[i+1][0] if i+1 < len(events) else len(text)
        if event == 'solution':
            stream = 'solution'
            part = 1
            for n, vals in table_answers(text[match.end():end], part).items():
                tables.setdefault((part, n), []).extend(vals)
            continue
        if event == 'part':
            parsed_p = parse_part_id(match)
            if (parsed_p in part_heading_seen
                    and any(k[0] == parsed_p and record['exam'] for k, record in records.items())):
                stream = 'solution'
            else:
                part_heading_seen.add(parsed_p)
            part = parsed_p
            stated_range = re.search(r'(?i)t[ừù]\s+c[âa]u\s+(\d+)\s+đ[ếe]n\s+(?:c[âa]u\s+)?(\d+)', match.group())
            if stated_range:
                first, last = map(int, stated_range.groups())
                if 1 <= first <= last:
                    numbering_starts[(stream, part)] = first
                    if stream == 'exam':
                        declared_counts[part] = last - first + 1
            for n, vals in table_answers(text[match.end():end], part).items():
                first = numbering_starts.get((stream, part), numbering_starts.get(('exam', part), 1))
                local_n = n - first + 1 if n >= first else n
                tables.setdefault((part, local_n), []).extend(vals)
            continue

        source_n = int(match.group(2))
        numbering_start = numbering_starts.get((stream, part), numbering_starts.get(('exam', part), 1))
        n = source_n - numbering_start + 1 if source_n >= numbering_start else source_n
        raw_body = text[match.end():end].strip()
        raw_body = re.split(r'(?im)^\s*[-–—=]+\s*H[EÊÉeêé]T\s*[-–—=]*\s*$', raw_body)[0].strip()

        if (stream == 'exam' and part == 1 and n > 12
                and not any(k[0] == 1 and records[k]['exam'] for k in records)):
            continuous_part_one_offset = n - 1
            document_issues.append('part_boundary_inferred:continuous_first_part_numbering')
        if part == 1 and continuous_part_one_offset and n > continuous_part_one_offset:
            n -= continuous_part_one_offset

        # Some papers number the true/false part 13-16 after 1-12, then
        # restart at 1 for short answers. Learn the offset from the exam's
        # true/false evidence and reuse it in the solution section.
        if (stream == 'exam' and part in (1, 2) and n > (4 if part == 2 else 12)
                and all((1, k) in records and records[(1, k)]['exam']
                        for k in range(1, 13))
                and not any(k[0] == 2 and records[k]['exam'] for k in records)
                and (part == 2 or (
                    re.search(r'(?i)đúng\s*(?:/|hay|hoặc|và|\s)\s*sai', raw_body)
                    and all(re.search(rf'(?m)(?:^|\n)\s*{label}[).]\s+', raw_body)
                            for label in 'bcd')))):
            continuous_part_two_offset = n - 1
            part = 2
            document_issues.append('part_boundary_inferred:continuous_numbering')
        if part == 2 and continuous_part_two_offset and n > continuous_part_two_offset:
            n -= continuous_part_two_offset
        if (stream == 'exam' and part == 3 and n > 6
                and not any(k[0] == 3 and records[k]['exam'] for k in records)):
            continuous_part_three_offset = n - 1
            document_issues.append('part_boundary_inferred:continuous_short_answer_numbering')
        if part == 3 and continuous_part_three_offset and n > continuous_part_three_offset:
            n -= continuous_part_three_offset

        # Handle question number restarts (1 -> 1)
        if n == 1 and (part, 1) in records and bool(records[(part, 1)][stream]):
            if stream == 'solution':
                if part == 1:
                    part = 2
                    document_issues.append('solution_part_boundary_inferred:true_false')
                elif part == 2:
                    part = 3
                    document_issues.append('solution_part_boundary_inferred:short_answer')
            else: # stream == 'exam'
                if part == 1:
                    has_tf = all(re.search(rf'(?m)(?:^|\n)\s*{label}[).]\s+', raw_body) for label in 'abcd')
                    # A full first part is not evidence that the next Câu 1
                    # starts part II: an unheaded answer section restarts at 1
                    # too. Accept a displaced heading only if it occurs within
                    # the first four questions of the new numbering cycle.
                    nearby_part_two = False
                    nearby_questions = 0
                    for _, next_event, next_match in events[i + 1:]:
                        if next_event == 'solution':
                            break
                        if next_event == 'part' and parse_part_id(next_match) == 2:
                            nearby_part_two = True
                            break
                        if next_event == 'question':
                            nearby_questions += 1
                            if nearby_questions >= 4:
                                break
                    if has_tf or nearby_part_two:
                        part = 2
                        document_issues.append('part_boundary_inferred:true_false')
                    else:
                        stream = 'solution'
                        document_issues.append('number_restart_used_as_solution_boundary')
                elif part == 2:
                    part = 3
                    document_issues.append('part_boundary_inferred:short_answer')
                elif part == 3:
                    if len([k for k in records if k[0] == 3 and records[k]['exam']]) >= 6:
                        stream = 'solution'
                        part = 1
                        document_issues.append('exam_end_number_restart_used_as_solution_boundary')
                    else:
                        document_issues.append('ambiguous_short_answer_number_restart')
        key = (part, n)

        # Attach any pending prefix from previous question in the same stream
        if stream in pending_prefix:
            prefix = pending_prefix.pop(stream)
            prefix_clean = prefix.lstrip('(').strip()
            if '|' in raw_body:
                # System of inequalities: prefix "x + y - 3 < 0" and body "|x - y + 1 > 0 A. ..."
                # Also recognize OCR glyph variants like ∆. for choice A.
                raw_body = re.sub(
                    r'\|\s*([^A-D∆\n]+?)(?=\s+(?:[A-D]|∆)\.|\n|$)',
                    rf'$\\begin{{cases}} {prefix_clean} \\\\ \1 \\end{{cases}}$',
                    raw_body,
                    count=1
                )
            else:
                raw_body = prefix + '\n' + raw_body

        # Check for hoisted formula prefix at end of body intended for next question
        # General hoist for exam stream (e.g. floating prefix for next question)
        if stream == 'exam':
            m_hoist = re.search(r'\n+([^\n]*[<≤>≥=+\-\u2212][^\n]*)\s*$', raw_body)
            if m_hoist and i + 1 < len(events) and events[i+1][1] == 'question':
                candidate_line = m_hoist.group(1).strip()
                is_not_option = not re.match(r'^(?:[A-D]\.|[a-d]\))', candidate_line)
                is_not_image = not candidate_line.startswith('![')
                is_short = len(candidate_line) < 50
                prose_words = len(re.findall(r'\b[a-zA-Zà-ỹÀ-Ỹ]{3,}\b', re.sub(r'\\[a-zA-Z]+', '', candidate_line)))
                is_pure_math = (prose_words <= 1) and any(rel in candidate_line for rel in ['<', '>', '≤', '≥', '=', '\u2212'])
                has_finished_options = ('D.' in raw_body or 'd)' in raw_body or part == 3)
                if has_finished_options and is_not_option and is_not_image and is_short and is_pure_math:
                    hoisted = candidate_line
                    raw_body = raw_body[:m_hoist.start()].strip()
                    pending_prefix[stream] = hoisted

        info = records.setdefault(key, {
            'exam': [],
            'solution': [],
            'tags': [],
            'pages': {'exam': [], 'solution': []},
            'block_ids': {'exam': [], 'solution': []},
            'source_ranges': {'exam': [], 'solution': []}
        })

        # Number restart in an unsectioned legacy exam starts its solution stream.
        if stream == 'exam' and info['exam'] and not part_heading_seen and part == 1:
            stream = 'solution'
            document_issues.append('number_restart_used_as_solution_boundary')

        if match.group(3):
            info['tags'].append(match.group(3).upper())

        inline = INLINE_SOLUTION.search(raw_body) if stream == 'exam' else None
        if inline:
            exam_text = raw_body[:inline.start()].strip()
            sol_text = raw_body[inline.start():].strip()
            exam_end = match.end() + inline.start()
            sol_start = exam_end
            exam_pages = sorted({p for a, b, p in page_spans if a < exam_end and b > start})
            sol_pages = sorted({p for a, b, p in page_spans if a < end and b > sol_start}) or exam_pages
            info['exam'].append(exam_text)
            info['solution'].append(sol_text)
            info['source_ranges']['exam'].append((start, exam_end))
            info['source_ranges']['solution'].append((sol_start, end))
            info['pages']['exam'].extend(exam_pages)
            info['pages']['solution'].extend(sol_pages)
        elif stream == 'exam':
            exam_pages = sorted({p for a, b, p in page_spans if a < end and b > start})
            info['exam'].append(raw_body)
            info['source_ranges']['exam'].append((start, end))
            info['pages']['exam'].extend(exam_pages)
        else: # stream == 'solution'
            sol_m = INLINE_SOL_FLEX.search(raw_body)
            if sol_m:
                kw_offset = len(sol_m.group()) - len(sol_m.group().lstrip())
                sol_start = match.end() + sol_m.start() + kw_offset
            else:
                sol_start = start

            page_char_counts = {}
            for a, b, p in page_spans:
                overlap = max(0, min(end, b) - max(sol_start, a))
                if overlap > 0:
                    page_char_counts[p] = page_char_counts.get(p, 0) + overlap

            # A short answer line at a page boundary is still source evidence.
            # Offset ranges, rather than a percentage threshold, decide ownership.
            sol_pages = sorted(page_char_counts)
            info['solution'].append(raw_body)
            info['source_ranges']['solution'].append((start, end))
            info['pages']['solution'].extend(sol_pages)

    has_solution_stream = any(info['solution'] for info in records.values())
    # An answer-only exam is a valid source format.

    def get_blocks_for(target_pages, text_content, source_ranges):
        b_ids = []
        # Extraction writes one span per emitted block, in the same order. Match
        # source offsets instead of searching repeated prose across nearby questions.
        # A block can have extra page spans sharing the same offsets.
        span_groups = {}
        for span in page_spans:
            if len(span) >= 3:
                span_groups.setdefault(tuple(span[:2]), set()).add(span[2])
        if blocks and len(span_groups) == len(blocks) and source_ranges:
            for block, ((start, end), pages) in zip(blocks, span_groups.items()):
                if block.get('page') not in pages:
                    continue
                if any(start < right and end > left for left, right in source_ranges):
                    bid = block.get('block_id')
                    if bid and bid not in b_ids:
                        b_ids.append(bid)
            return b_ids
        # Older sidecars may not have a one-to-one block/span mapping.
        if blocks and target_pages and text_content:
            for b in blocks:
                if b.get('page') not in target_pages:
                    continue
                bt = (b.get('text') or '').strip()
                if not bt:
                    continue
                bt_no_label = re.sub(r'^(?:Câu|câu)\s+\d+\s*[:.]?\s*', '', bt).strip()
                probe_raw = bt[:min(len(bt), 35)]
                probe_no_label = bt_no_label[:min(len(bt_no_label), 35)]
                matched = False
                if len(probe_raw) >= 8 and probe_raw in text_content:
                    matched = True
                elif len(probe_no_label) >= 8 and probe_no_label in text_content:
                    matched = True
                if matched:
                    bid = b.get('block_id')
                    if bid and bid not in b_ids:
                        b_ids.append(bid)
        return b_ids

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

        if sol:
            cleaned_sol, dup_status = strip_duplicated_prose_from_solution(exam, sol, part)
            if dup_status in ('duplicate_only', 'duplicate_removed'):
                sol = cleaned_sol
            elif _repeats_exam_stem(split_options(exam, part == 2)[0] if part == 2 else exam, sol):
                issues.append('solution_possible_exam_duplicate')

        # Populate block_ids based on cleanly resolved pages
        exam_pages_clean = sorted(set(info['pages']['exam']))
        sol_pages_clean = sorted(set(info['pages']['solution']))
        info['block_ids']['exam'] = get_blocks_for(exam_pages_clean, exam, info['source_ranges']['exam'])
        info['block_ids']['solution'] = get_blocks_for(sol_pages_clean, sol, info['source_ranges']['solution'])
        related_block_ids = set(info['block_ids']['exam'] + info['block_ids']['solution'])
        math_fragment_block_ids = sorted(
            b.get('block_id') for b in (blocks or [])
            if b.get('block_id') in related_block_ids and b.get('needs_review_math_fragment')
        )
        if math_fragment_block_ids:
            issues.append('needs_review_math_fragment')
        if any(b.get('needs_review_source_recovery') for b in (blocks or [])
               if b.get('block_id') in related_block_ids):
            issues.append('needs_review_source_recovery')

        kind = 'true_false' if part == 2 else ('short_answer' if part == 3 else 'multiple_choice')
        table_vals = tables.get((part, n), [])

        # Answer resolution following solution-first policy
        if kind == 'multiple_choice':
            stem, options, split_issues, raw_option_region = split_options(exam, False)
            issues.extend(split_issues)
            missing_or_empty = [k for k in 'ABCD' if not options.get(k, '').strip()]
            if missing_or_empty:
                issues.append('choices_incomplete_or_empty')
            res = resolve_multiple_choice(sol, table_vals, options, pages=sol_pages_clean, block_ids=info['block_ids']['solution'])
            answer = res['answer']
            evidence = res['evidence']
            if res.get('audit_flags'):
                issues.extend(res['audit_flags'])
            if res['disagreement']:
                issues.append('answer_table_disagreement')
            if not answer:
                issues.append('answer_missing_or_conflicting')
        elif kind == 'true_false':
            stem, options, split_issues, raw_option_region = split_options(exam, True)
            issues.extend(split_issues)
            missing_or_empty = [k for k in 'abcd' if not options.get(k, '').strip()]
            if missing_or_empty:
                issues.append('statements_incomplete_or_empty')
            res = resolve_true_false(sol, table_vals, options, pages=sol_pages_clean, block_ids=info['block_ids']['solution'])
            answer = res['answer']
            evidence = res['evidence']
            if res.get('audit_flags'):
                issues.extend(res['audit_flags'])
            if res['disagreements']:
                issues.append('answer_table_disagreement')
            if not answer or any(answer.get(k) is None for k in 'abcd'):
                issues.append('missing_statement_answers')
        else: # short_answer
            stem, options, split_issues, raw_option_region = exam, {}, [], None
            # Strip trailing footer artifacts from short answer stem
            stem = re.sub(r'(?im)^\s*[-–—=]+\s*H[EÊÉeêé]T\s*[-–—=]*\s*$', '', stem).strip()
            res = resolve_short_answer(sol, table_vals, stem, pages=sol_pages_clean, block_ids=info['block_ids']['solution'])
            answer = res['answer']
            evidence = res['evidence']
            if res.get('audit_flags'):
                issues.extend(res['audit_flags'])
            if res['disagreement']:
                issues.append('answer_table_disagreement')
            if not answer:
                issues.append('answer_missing_or_conflicting')

        # Empty solution is an intentional value for answer-only sources.
        if not stem:
            issues.append('empty_question')

        tags = list(dict.fromkeys(info['tags']))
        if len(tags) > 1:
            issues.append('bloom_tag_conflict')

        question_text = render_tables_for_question(stem, info['block_ids']['exam'], blocks)
        solution_text = render_tables_for_question(sol, info['block_ids']['solution'], blocks)
        q = {
            'id': f'P{part}_Q{n:02d}',
            'part': part,
            'question_number': n,
            'source_question_number': n + numbering_starts.get(('exam', part), 1) - 1,
            'type': kind,
            'question': question_text,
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
            'solution': solution_text,
            'bloom': BLOOM_MAP.get(tags[0]) if len(tags) == 1 else None,
            'topic': None,
            'question_images': list(dict.fromkeys(IMAGE.findall(question_text))),
            'solution_images': list(dict.fromkeys(IMAGE.findall(solution_text))),
            'provenance': {
                'answer_source': res.get('source'),
                'solution_presence': 'confirmed_absent' if not sol else 'present',
                'answer_policy': 'solution_then_unique_table_v2',
                'pages': {
                    'exam': exam_pages_clean,
                    'solution': sol_pages_clean
                },
                'block_ids': {
                    'exam': sorted(set(info['block_ids']['exam'])),
                    'solution': sorted(set(info['block_ids']['solution']))
                },
                'answer_evidence': evidence,
                'answer_candidates': res.get('candidates', []),
                'answer_decision': res.get('decision', {}),
                'audit_flags': sorted(set(res.get('audit_flags', []))),
                'math_fragment_block_ids': math_fragment_block_ids,
                'bloom_source': 'source_tag' if len(tags) == 1 else None
            },
            'review_issues': sorted(set(issues))
        }
        if raw_option_region:
            q['raw_option_region'] = raw_option_region
        questions.append(normalize_question(q))

    if not questions:
        document_issues.append('no_questions_detected')
    for declared_part in part_heading_seen:
        if not any(q['part'] == declared_part for q in questions):
            document_issues.append(f'part_heading_without_questions:part{declared_part}')
    for part in sorted({q['part'] for q in questions}):
        nums = [q['question_number'] for q in questions if q['part'] == part]
        if sorted(nums) != list(range(1, max(nums) + 1)):
            document_issues.append(f'question_number_gaps:part{part}')
    for declared_part, expected_count in declared_counts.items():
        observed = {q['question_number'] for q in questions if q['part'] == declared_part}
        missing = sorted(set(range(1, expected_count + 1)) - observed)
        if missing:
            document_issues.append(
                f'questions_missing_from_declared_range:part{declared_part}:'
                + ','.join(map(str, missing))
            )

    return questions, sorted(set(document_issues))


def chunk_exam_document(markdown_path, pdf_path=None):
    text = Path(markdown_path).read_text(encoding='utf-8')
    spans = []
    blocks = None
    sidecar_spans = Path(markdown_path).with_name('spans.json')
    if sidecar_spans.exists():
        try:
            spans = json.loads(sidecar_spans.read_text(encoding='utf-8'))
        except json.JSONDecodeError as err:
            import warnings
            warnings.warn(f"Failed to decode spans sidecar {sidecar_spans}: {err}")
            spans = []
    sidecar_blocks = Path(markdown_path).with_name('blocks.json')
    if sidecar_blocks.exists():
        try:
            blocks = json.loads(sidecar_blocks.read_text(encoding='utf-8'))
        except json.JSONDecodeError as err:
            import warnings
            warnings.warn(f"Failed to decode blocks sidecar {sidecar_blocks}: {err}")
            blocks = None
    return parse_document(text, spans, blocks=blocks)[0]
