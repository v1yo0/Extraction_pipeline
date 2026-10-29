"""Local PDF evidence helpers; never solve or correct the source document."""
import re
from difflib import SequenceMatcher
import unicodedata


def _fold(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text.lower().replace('đ', 'd'))
                   if unicodedata.category(c) != 'Mn')


def align_prose_to_pdf(source, reference):
    """Copy short damaged prose between matching PDF anchors, never math.

    Call on unprotected prose segments only. Ambiguous repeated passages,
    mathematical identifiers, numeric data and meaning-critical words abstain.
    """
    word = re.compile(r'[A-Za-zÀ-ỹ]+')
    old, new = list(word.finditer(source)), list(word.finditer(reference))
    a, b = [_fold(m[0]) for m in old], [_fold(m[0]) for m in new]
    if len(a) < 3 or len(b) < 3:
        return source
    ops = SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    edits = []
    critical = {'khong', 'lon', 'nho', 'nhat', 'dung', 'sai', 'tang', 'giam', 'truoc', 'sau'}
    for index, (tag, i, end, j, stop) in enumerate(ops):
        if tag not in ('replace', 'equal'):
            continue
        if tag == 'equal':
            # Accent changes are still grounded in local context.
            ranges = [(k, k+1, j+k-i, j+k-i+1) for k in range(i, end)]
        else:
            ranges = [(i, end, j, stop)]
        for lo, hi, rlo, rhi in ranges:
            if not (0 < hi-lo <= 6 and 0 < rhi-rlo <= 6):
                continue
            if hi-lo != rhi-rlo:
                continue  # Glued native words require glyph spacing evidence.
            left = 0
            while lo-left-1 >= 0 and rlo-left-1 >= 0 and a[lo-left-1] == b[rlo-left-1] and left < 3:
                left += 1
            right = 0
            while hi+right < len(a) and rhi+right < len(b) and a[hi+right] == b[rhi+right] and right < 3:
                right += 1
            if not ((left >= 2 and right >= 1) or (right >= 2 and left >= 1)
                    or (lo == 0 and right >= 3) or (hi == len(a) and left >= 3)):
                continue
            before = source[old[lo].start():old[hi-1].end()]
            after = reference[new[rlo].start():new[rhi-1].end()]
            if before == after or not re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:\s+[A-Za-zÀ-ỹ]+)*', before):
                continue
            if not re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:\s+[A-Za-zÀ-ỹ]+)*', after):
                continue
            if any(len(w) == 1 or w.isupper() for w in after.split()):
                continue
            if set(a[lo:hi]) & critical != set(b[rlo:rhi]) & critical:
                continue
            if set(a[lo:hi]) & critical:
                continue
            if any(w.isupper() for w in before.split()):
                continue
            if SequenceMatcher(None, ''.join(a[lo:hi]), ''.join(b[rlo:rhi])).ratio() < .55:
                continue
            context = b[max(0, rlo-left):rhi+right]
            if sum(b[k:k+len(context)] == context for k in range(len(b))) != 1:
                continue
            edits.append((old[lo].start(), old[hi-1].end(), ' '.join(after.split())))
    for start, end, value in sorted(set(edits), reverse=True):
        source = source[:start] + value + source[end:]
    return source


def repair_visible_prose(source, reference):
    """Protect explicit math/assets but allow repair of missing prose letters.

    The model masker also protects lone letters; using it here would preserve
    damaged Vietnamese such as 'hàm s' forever. Never touch LaTeX command lines.
    """
    parts = re.split(r'(\$\$[\s\S]*?\$\$|\$[^$]*?\$|!\[[^\]]*\]\([^)]*\))', source)
    for i in range(0, len(parts), 2):
        if '\\' not in parts[i] and '|' not in parts[i]:
            parts[i] = align_prose_to_pdf(parts[i], reference)
            parts[i] = restore_prose_phrases(parts[i], reference)
    return ''.join(parts)


def restore_prose_phrases(source, reference):
    """Recover a uniquely matching prose phrase; numbers/symbols bound windows."""
    phrase = re.compile(r'[A-Za-zÀ-ỹ]+(?:[ \t\n]+[A-Za-zÀ-ỹ]+){3,}')
    reference_runs = [m[0].split() for m in phrase.finditer(reference)]
    critical = {'khong', 'lon', 'nho', 'nhat', 'dung', 'sai', 'tang', 'giam', 'truoc', 'sau'}

    def replace(match):
        old = match[0].split()
        if len(old) > 60:
            return match[0]
        folded = [_fold(w) for w in old]
        needle = ''.join(folded)
        candidates = {}
        for run in reference_runs:
            for size in range(len(old), min(len(run), len(old)+3)+1):
                for start in range(len(run)-size+1):
                    words = run[start:start+size]
                    target = [_fold(w) for w in words]
                    if set(folded) & critical != set(target) & critical:
                        continue
                    if any(x != y and _fold(x) in critical for x, y in zip(old, words)):
                        continue
                    # Do not change mathematical identifiers embedded in prose.
                    if [w for w in old if w.isupper() or w in ('Ox', 'Oy', 'Oz', 'Oxy', 'Oxyz')] != [
                            w for w in words if w.isupper() or w in ('Ox', 'Oy', 'Oz', 'Oxy', 'Oxyz')]:
                        continue
                    joined = ''.join(target)
                    if size != len(old) and joined != needle:
                        continue
                    if abs(len(joined)-len(needle)) > max(5, len(needle)*.2):
                        continue
                    score = SequenceMatcher(None, needle, joined, autojunk=False).ratio()
                    if score < .84:
                        continue
                    if folded[0] != target[0] and folded[-1] != target[-1]:
                        continue
                    value = ' '.join(words)
                    candidates[value] = max(score, candidates.get(value, 0))
        ranked = sorted(candidates, key=candidates.get, reverse=True)
        if not ranked or (len(ranked) > 1 and candidates[ranked[0]]-candidates[ranked[1]] < .045):
            return match[0]
        return ranked[0]

    return phrase.sub(replace, source)


def spaced_page_text(page):
    """Recover omitted spaces from glyph gaps, without guessing Vietnamese words.

    Only horizontal alphabetic neighbors are separated. Mathematical layout is
    left to MinerU; this text is evidence for prose, not a math transcription.
    """
    lines = []
    for block in page.get_text('rawdict', sort=True).get('blocks', []):
        for line in block.get('lines', []):
            text, previous = '', None
            for span in line['spans']:
                for char in span['chars']:
                    value = char['c']
                    if (previous and value.isalpha() and previous['c'].isalpha()
                            and line.get('dir', (1, 0)) == (1, 0)
                            and char['bbox'][0] - previous['bbox'][2] > span['size'] * .16):
                        text += ' '
                    text += value
                    previous = char
            # Page furniture is not part of a question or solution.
            if not re.match(r'^\s*Trang\s+\d+\s*/', text):
                lines.append(text)
    return '\n'.join(lines)


def simple_equation_lines(page):
    """Map unambiguous horizontal native equations to LaTeX, preserving scripts.

    Fractions, roots, matrices, overlapping glyphs and multiline math abstain.
    This narrow path recovers missing short solutions without generating math.
    """
    results = {}
    for block in page.get_text('rawdict', sort=True).get('blocks', []):
        for line in block.get('lines', []):
            spans = []
            for span in line['spans']:
                chars = [c for c in span['chars'] if not c['c'].isspace()]
                if chars:
                    spans.append(dict(span, text=''.join(c['c'] for c in span['chars']),
                                      origin=chars[0]['origin']))
            raw = ''.join(s['text'] for s in spans)
            if '=' not in raw or not re.fullmatch(r'[A-Za-z0-9\s=+−·×*/().,\-]+', raw):
                continue
            if not all(re.search(r'[A-Za-z0-9]', side) for side in raw.split('=')):
                continue
            if re.search(r'[A-Za-z]{4,}', raw) or line.get('dir') != (1, 0):
                continue
            base = max(spans, key=lambda s: s['size'])
            rendered, right, valid = '', -1, True
            for span in spans:
                value = span['text'].strip()
                if not value:
                    continue
                if span['bbox'][0] < right - .8:
                    valid = False
                    break
                right = span['bbox'][2]
                offset = span['origin'][1] - base['origin'][1]
                if span['size'] < base['size'] * .85:
                    if not rendered or not re.fullmatch(r'[A-Za-z0-9]+', value) or abs(offset) < .5:
                        valid = False
                        break
                    rendered += ('_{' if offset > 0 else '^{') + value + '}'
                elif abs(offset) > 1:
                    valid = False
                    break
                else:
                    rendered += value
            if valid:
                rendered = rendered.replace('−', '-').replace('·', r'\cdot ').replace('×', r'\times ')
                results[re.sub(r'\s+', '', raw)] = '$' + rendered.rstrip('.') + '$.'
    return results


def short_native_solution(reference, equations):
    """Accept only a short solution consisting of verified native equation lines."""
    output = []
    for line in reference.splitlines():
        line = line.strip()
        if not line or re.match(r'^(?:Lời\s*giải|Trang\s+\d)', line, re.I):
            continue
        if re.match(r'^Chọn\s+đáp\s+án\s+[A-D]', line, re.I):
            output.append(re.match(r'^Chọn\s+đáp\s+án\s+[A-D]', line, re.I)[0] + '.')
            continue
        if re.fullmatch(r'[.\s□]+', line):
            continue
        equation = equations.get(re.sub(r'\s+', '', line))
        if not equation:
            return ''
        output.append(equation)
    return '\n\n'.join(output) if any(s.startswith('$') for s in output) and len(output) <= 4 else ''


def prepare_question_from_pdf(question):
    """Repair model inputs from local PDF evidence, retaining every before/after."""
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native
    provenance = question.setdefault('provenance', {})
    changes = []
    for field in ('question', 'solution'):
        before = question.get(field, '') or ''
        reference = provenance.get('native_exam_reference' if field == 'question' else 'native_solution_reference', '')
        after = repair_prose_from_native(before, reference)
        if field == 'question':
            after = native_plain_stem(question) or after
        if (field == 'solution' and provenance.get('native_simple_solution')
                and '![' not in before and '|' not in before):
            stem = _fold(re.sub(r'\W+', '', question.get('question', '')))
            solution = _fold(re.sub(r'\W+', '', before))
            # A duplicated stem is not a solution; require strong overlap.
            if not before.strip() or (len(stem) > 25 and SequenceMatcher(None, stem, solution).ratio() > .6):
                after = provenance['native_simple_solution']
        if after != before:
            question[field] = after
            changes.append(dict(field=field, before=before, after=after, source='native_pdf'))
    for key, before in list(question.get('choices', {}).items()):
        after = repair_prose_from_native(before, provenance.get('native_exam_reference', ''))
        if before != after:
            question['choices'][key] = after
            changes.append(dict(field='choices.'+key, before=before, after=after, source='native_pdf'))
    for statement in question.get('statements', []):
        before = statement.get('text', '')
        after = repair_prose_from_native(before, provenance.get('native_exam_reference', ''))
        if before != after:
            statement['text'] = after
            changes.append(dict(field='statements.'+statement['key'], before=before, after=after, source='native_pdf'))
    if changes:
        provenance.setdefault('source_text_repairs', []).extend(changes)
    return changes


def native_plain_stem(question):
    """Use the native stem directly only for unambiguous prose-only questions.

    No equations, assets, tables or flattened mathematical scripts are allowed;
    numeric data must match exactly. Other stems retain MinerU structure.
    """
    source = question.get('question', '')
    native = question.get('provenance', {}).get('native_exam_reference', '')
    if question.get('type') not in ('short_answer', 'true_false') or not native:
        return None
    native = re.sub(r'^\s*Câu\s+\d+\s*[.:]\s*', '', native, flags=re.I)
    native = re.split(r'(?im)^\s*(?:a\)|KQ\s*:|PHẦN\s)', native)[0].strip()
    source = re.sub(r'\s*KQ\s*[:.]?\s*$', '', source).strip()
    if any(re.search(r'[$\\=<>^_{}|+*/√∫∑≤≥−]|!\[', text) for text in (source, native)):
        return None
    if len(native.split()) < 20 or len(native) > 2500:
        return None
    if re.findall(r'\d+(?:[.,]\d+)?', source) != re.findall(r'\d+(?:[.,]\d+)?', native):
        return None
    # Superscript digits in the source are mathematical layout, not prose.
    if any(c.isdigit() and c not in '0123456789' for c in source+native):
        return None
    if SequenceMatcher(None, _fold(source), _fold(native), autojunk=False).ratio() < .72:
        return None
    return ' '.join(native.split())
