"""Conservative VNHSGE presentation; never solve or guess signs.

Reference: HUONG_DAN_CAI_TIEN_TOAN_BO_DATA.md (Section 9, 19.6, 20.2, 20.3, 20.7)
"""
import re
import unicodedata
from .math_structure import (
    is_display_math,
    pull_negative_sign_into_math,
    normalize_math_spacing,
    tokenize_segments,
    extract_vietnamese_from_math,
    check_math_invariants
)

OFFICIAL_10_TOPICS = [
    'Logic, sơ đồ cây', 'Hàm số mũ, logarit', 'Hình học không gian',
    'Cấp số cộng, cấp số nhân', 'Các số đặc trưng của mẫu số liệu ghép nhóm',
    'Ứng dụng đạo hàm khảo sát hàm số', 'Nguyên hàm và tích phân',
    'Vecto trong không gian', 'Phương pháp tọa độ trong không gian',
    'Xác suất có điều kiện',
]
BLOOM_MAP = {'NB': 'Nhận biết', 'TH': 'Thông hiểu', 'VD': 'Vận dụng', 'VDC': 'Vận dụng cao'}
MATH = re.compile(r'(?<!\\)\$\$(.*?)\$\$|\\\[(.*?)\\\]|\\\((.*?)\\\)|(?<![\\$])\$(?!\$)((?:\\.|[^$])*?)(?<!\\)\$(?!\$)', re.S)

SUPERSCRIPTS = dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹', '0123456789'))
SUBSCRIPTS = dict(zip('₀₁₂₃₄₅₆₇₈₉ₐₑₒₓₕₖₗₘₙₚₛₜ', '0123456789aeoxhklmnpst'))

# Mapping for Symbol / MathType Private Use Area characters
SYMBOL_MAP = {
    '\uf02d': '-', '\uf03d': '=', '\uf02b': '+', '\uf028': '(', '\uf029': ')',
    '\uf05b': '[', '\uf05d': ']',
    '\uf0a3': r'\le ', '\uf0b3': r'\ge ', '\uf0b9': r'\ne ', '\uf044': r'\Delta ',
    '\uf05e': r'\perp ', '\uf0b0': r'^\circ', '\uf0ce': r'\in ',
    '\uf0ae': r'\to ', '\uf0de': r'\Rightarrow ', '\uf0a5': r'\infty ',
    '\uf0d7': '.', '\uf0ba': r'\equiv ',
    '\uf0e9': '[', '\uf0ea': '[', '\uf0eb': '[',
    '\uf0f9': ']', '\uf0fa': ']', '\uf0fb': ']',
    '': '[', '': '[', '': '[',
    '': ']', '': ']', '': ']',
    '': r'\to ', '': r'\Rightarrow ', '': r'\infty ',
    '': "'", '’': "'", '′': "'"
}


def unicode_scripts(text):
    text = re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹]+', lambda m: '^{' + ''.join(SUPERSCRIPTS[c] for c in m[0]) + '}', text)
    return re.sub(r'[₀-₉ₐₑₒₓₕₖₗₘₙₚₛₜ]+', lambda m: '_{' + ''.join(SUBSCRIPTS[c] for c in m[0]) + '}', text)


def clean_vietnamese_false_math(text):
    """Clean false LaTeX expressions that OCR generated from Vietnamese text without breaking delimiters."""
    if not text:
        return ''
        
    segments = tokenize_segments(text)
    out_chunks = []
    
    for seg in segments:
        stype = seg['type']
        content = seg['content']
        delim = seg['delim']
        
        if stype == 'text':
            # Clean residual false math in prose
            s = content
            s = re.sub(r'Suy\s+\$\\mathbf\s*\{\s*r\s*\}\s*\\mathbf\s*\{\s*a_\{?\\alpha\}?\s*\}\$', 'Suy ra', s)
            s = re.sub(r'\(\s*\\mathrm\s*\{\s*t\s*r\s*i\s*e\s*u\s*\\\s*d\s*\\dot\s*\{\s*o\s*\}\s*n\s*g\s*\}\s*\)', ' (triệu đồng) ', s)
            out_chunks.append(s)
        else:
            # inline_math or display_math
            cleaned = extract_vietnamese_from_math(content, delim=delim)
            out_chunks.append(cleaned)
            
    res = ''.join(out_chunks)
    res = re.sub(r'[ \t]+', ' ', res)
    return res


def wrap_math_outside(text):
    """Wrap bare LaTeX math commands and symbols found in prose outside $...$."""
    def plain(segment):
        # Substitute Symbol characters first
        for k, v in SYMBOL_MAP.items():
            if k in segment:
                segment = segment.replace(k, v)
        # Wrap bare vector command: \overrightarrow{...} (supporting nested braces)
        segment = re.sub(r'(?<![\w\\$])(\\overrightarrow\{((?:[^{}]|\{[^{}]*\})+)\})(?![\w$])', r'$\1$', segment)
        # Wrap bare LaTeX commands
        segment = re.sub(r'(?<![\w\\$])\\(perp|parallel|Delta|in|to|Rightarrow|triangle|subset|supset)(?![\w$])', r' $\\\1$ ', segment)
        # Wrap bare arrows
        segment = re.sub(r'(?<![\w\\$])[⇒](?![\w$])', r' $\\Rightarrow$ ', segment)
        segment = re.sub(r'(?<![\w\\$])[→](?![\w$])', r' $\\to$ ', segment)
        # Wrap bare Delta unicode
        segment = re.sub(r'(?<![\w\\$])Δ(?![\w$])', r' $\\Delta$ ', segment)
        return segment

    chunks = []
    end = 0
    for m in MATH.finditer(text):
        chunks.extend([plain(text[end:m.start()]), m[0]])
        end = m.end()
    chunks.append(plain(text[end:]))
    return ''.join(chunks)


def normalize_vectors(text):
    """Convert empty or broken stackrel vectors like \\stackrel{} {A B} to \\overrightarrow{AB} idempotently."""
    text = re.sub(
        r'\\stackrel\s*\{\s*\}\s*\{((?:[^{}]|\{[^{}]*\})+)\}',
        lambda m: r'\overrightarrow{' + re.sub(r'\s+', '', m.group(1)) + r'}',
        text
    )
    return text


def normalize_explicit_unicode(text):
    def outside_sub(pattern, replacement, value):
        ranges = [(m.start(), m.end()) for m in MATH.finditer(value)]
        return re.sub(pattern, lambda m: m[0] if any(a <= m.start() < b for a, b in ranges) else replacement(m), value)
        
    text = outside_sub(r'(?<![\\\w])log([₀-₉ₐₑₒₓₕₖₗₘₙₚₛₜ]+)([A-Za-z])\s*=\s*(-?\d+(?:[,\.]\d+)?)',
                       lambda m: '$\\log' + unicode_scripts(m[1]) + ' ' + m[2] + ' = ' + m[3] + '$', text)
    text = outside_sub(r'(?<![\\\w])log_\{([^{}]+)\}\s*\$([^$]+)\$',
                       lambda m: '$\\log_{' + unicode_scripts(m[1]) + '} ' + m[2] + '$', text)
                       
    def plain(segment):
        segment = re.sub(r'(?<![\w{_\\])((?:k|c|m)?m)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)',
                         lambda m: '$' + m[1] + unicode_scripts(m[2]) + '$', segment)
        segment = re.sub(r'(?<![\w$])\d+(?:[,\.]\d+)?(?:\s*[+*/-]\s*\d+(?:[,\.]\d+)?)+\s*=\s*-?\d+(?:[,\.]\d+)?',
                         lambda m: '$' + m[0] + '$', segment)
        return segment
        
    chunks = []
    end = 0
    for m in MATH.finditer(text):
        chunks.extend([plain(text[end:m.start()]), m[0]])
        end = m.end()
    chunks.append(plain(text[end:]))
    return ''.join(chunks)


def sanitize_latex(text):
    if not text:
        return ''
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n'))
    text = normalize_vectors(text)
    text = clean_vietnamese_false_math(text)
    text = normalize_vectors(text)  # Guarantee vector normalization after false math split
    text = wrap_math_outside(text)
    text = normalize_explicit_unicode(text)
    text = pull_negative_sign_into_math(text)
    
    def clean(match):
        raw_full = match.group(0)
        formula = next(g for g in match.groups() if g is not None).strip()
        formula = unicode_scripts(formula)
        formula = normalize_math_spacing(formula)
        
        # Clean primes while preserving their exact count: A ' -> A', A'' -> A''
        def fix_primes(m):
            base = m.group(1)
            primes = m.group(2)
            count = len(re.findall(r"['’′]", primes))
            return base + ("'" * max(1, count))
        formula = re.sub(r"([A-Za-z0-9])\s*([’'′]+[\s’'′]*)", fix_primes, formula)
        
        if '\n' not in formula:
            formula = re.sub(r'\s+', ' ', formula)
            
        delim = '$$' if is_display_math(formula) else '$'
        return delim + formula + delim
        
    sanitized = MATH.sub(clean, text).strip()
    return sanitized


def latex_issues(text):
    issues = []
    rest = MATH.sub('', text)
    if re.search(r'(?<!\\)\$|\\[\[\]()]', rest):
        issues.append('unclosed_math_delimiter')
    if re.search(r'\\(?:frac|sqrt|int|vec|overline|lim|log|begin|infty|Delta|in|to|perp|parallel)\b|[\^_∫√≤≥≠∞Δ]|[₀-₉ₐ-ₜ⁰¹²³⁴⁵⁶⁷⁸⁹]', rest):
        issues.append('math_outside_delimiters')
    if re.search(r'[\ue000-\uf8ff\ufffd]', text):
        issues.append('unresolved_ocr_glyph')
    if re.search(r'<(?:sup|sub|table)\b', text, re.I):
        issues.append('unconverted_html')
    if re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', text):
        issues.append('invalid_control_character')
    for m in MATH.finditer(text):
        formula = next(g for g in m.groups() if g is not None)
        level = 0
        for token in re.finditer(r'\\.|[{}]', formula):
            if token.group() == '{': level += 1
            elif token.group() == '}': level -= 1
            if level < 0: break
        if level != 0: issues.append('unbalanced_math_braces')
        environments = []
        for e in re.finditer(r'\\(begin|end)\s*\{([^}]+)\}', formula):
            if e[1] == 'begin': environments.append(e[2])
            elif not environments or environments.pop() != e[2]:
                issues.append('unbalanced_math_environment')
        if environments: issues.append('unbalanced_math_environment')
        if len(re.findall(r'\\left\b', formula)) != len(re.findall(r'\\right\b', formula)):
            issues.append('unbalanced_left_right')
        if re.search(r'\d\s+\d|\\stackrel\s*\{\s*\}', formula):
            issues.append('ambiguous_ocr_formula')
        if re.search(r'[_^]\s*\{\s*[_^]|\\(?:mathrm|mathbf)\s*\{\s*[sod]\s*\}\s*\\(?:acute|dot|hat)', formula):
            issues.append('suspicious_math_structure')
    return sorted(set(issues))


def text_fields(question):
    yield 'question', question.get('question', '')
    for key, value in question.get('choices', {}).items():
        yield 'choices.' + key, value
    for item in question.get('statements', []):
        yield 'statements.' + item['key'], item['text']
        if item.get('explanation'):
            yield 'statements.' + item['key'] + '.explanation', item['explanation']
    yield 'solution', question.get('solution', '')


def normalize_question(question):
    question['question'] = sanitize_latex(question['question'])
    question['solution'] = sanitize_latex(question['solution'])
    
    raw_choices = question.get('choices', {})
    clean_choices = {k: sanitize_latex(v) for k, v in raw_choices.items()}
    
    # Check if question is asking for angles: e.g. ASC -> \widehat{ASC}
    is_angle_question = 'góc' in question['question'].lower() or 'goc' in question['question'].lower()
    if is_angle_question and len(clean_choices) == 4:
        all_3letters = True
        normalized_angles = {}
        for k, v in clean_choices.items():
            stripped = v.strip().rstrip('.').strip('$').replace(' ', '').strip()
            if re.fullmatch(r'[A-Z]{3}', stripped):
                normalized_angles[k] = f'$\\widehat{{{stripped}}}$'
            else:
                all_3letters = False
                break
        if all_3letters:
            clean_choices = normalized_angles

    # Check if question is asking for vector sums and choices have OCR overline instead of vector
    # E.g. Question I.7: Cho hình hộp... Tổng \overrightarrow{AB} + ... bằng
    is_vector_question = (
        'vectơ' in question['question'].lower() or
        'vecto' in question['question'].lower() or
        r'\overrightarrow' in question['question'] or
        r'\vec' in question['question']
    )
    if is_vector_question and len(clean_choices) == 4:
        normalized_vectors = {}
        is_all_vector_candidates = True
        for k, v in clean_choices.items():
            # Matches \overline{{A'C}} or \vec{AC} or \overline{AC'}
            m_over = re.search(r'\$(?:\\overline|\vec)\s*\{*\{*\s*([A-Za-z0-9\s\'^]+?)\s*\}*\}*\.?\$', v)
            if m_over:
                inner = m_over.group(1).replace(' ', '').replace('{', '').replace('}', '').replace("'", "^\\prime").replace("’", "^\\prime")
                # Canonicalize overline on 2-letter point vectors to \overrightarrow
                normalized_vectors[k] = f'$\\overrightarrow{{{inner}}}$'
            else:
                is_all_vector_candidates = False
                break
        if is_all_vector_candidates:
            clean_choices = normalized_vectors
            
    question['choices'] = clean_choices
    
    for statement in question.get('statements', []):
        statement['text'] = sanitize_latex(statement['text'])
    return question
