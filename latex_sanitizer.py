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

# Danh mục nhãn chuyên đề mở rộng phục vụ metadata dự án theo quyết định điều phối (work/round10_part3_step32_plan.md)
PROJECT_METADATA_TOPICS = OFFICIAL_10_TOPICS + [
    'Hệ phương trình bậc nhất nhiều ẩn',
    'Lượng giác',
    'Xác suất',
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
    '': "'", '’': "'", '′': "'",
    # MathType / Symbol PUA and unicode math symbols
    '\uf057': r'\Omega ',
    '\uf070': r'\pi ',
    '\uf07b': '{',
    '\uf07d': '}',
    '\uf0b4': r'\times ',
    '\uf0bb': r'\approx ',
    '\uf0cf': r'\notin ',
    '\uf0db': r'\Leftrightarrow ',
    '\uf0f2': r'\int ',
    '\uf0ec': r'\left\{',
    '\uf0ed': r'\left\{',
    '\uf0ee': r'\right.',
    '\uf0ef': '|',
    '\uf0e6': r'\left(',
    '\uf0f6': r'\right)',
    '\uf0e7': '|',
    '\uf0f7': '|',
    '\uf0e8': '[',
    '\uf0f8': ']',
    '': '',
    '': '',
    '': '',
    '': '',
    '\uf075': '',
    '\uf072': '',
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
    # Recover complete OCR formula lines only; never infer missing operands or
    # join spaced digits. Reject prose, assets and structurally broken lines.
    def formula_line(match):
        line = match[0]
        if not line.lstrip().startswith('\\'):
            return line
        if '$' in line or not re.search(r'\\(?:frac|sqrt|log|int|lim|sum)\b', line):
            return line
        residue = re.sub(r'\\[A-Za-z]+', '', line)
        if re.search(r'[^A-Za-z0-9\s{}()[\]+*/=.,;:<>!|^_\-]', residue):
            return line
        if re.search(r'[A-Za-z]{3,}', residue):
            return line
        stack = []
        for token in re.findall(r'\\.|[{}()[\]]', line):
            if token in ('{', '(', '['):
                stack.append(token)
            elif token in ('}', ')', ']'):
                if not stack or stack.pop() != {'}': '{', ')': '(', ']': '['}[token]:
                    return line
        if stack:
            return line
        return '$' + line.strip() + '$'

    def plain(segment):
        recovered = re.sub(r'(?m)^[^\n]+$', formula_line, segment)
        if recovered != segment:
            # Re-enter with the recovered spans protected by MATH.
            return wrap_math_outside(recovered)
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

        # Remove stray pipe artifact from OCR system braces while strictly preserving absolute value bars (|x|, |x - 1|, |2x - 3| >= 5)
        def _strip_if_unpaired(prefix, expr, full):
            rel_ops = ['<', '>', '≤', '≥', '=', '≠', r'\le', r'\ge', r'\ne']
            positions = [expr.find(op) for op in rel_ops if expr.find(op) != -1]
            if positions:
                rel_pos = min(positions)
                pipe_pos = expr.find('|')
                if pipe_pos != -1 and pipe_pos < rel_pos:
                    return full  # Paired: absolute value like |x - 1| > 0
                return prefix + expr  # Unpaired: OCR artifact of system brace
            if '|' in expr:
                return full  # Paired like |x|
            if prefix:
                return prefix + expr
            return full

        # 1. System prefix context: "hệ (bất) phương trình |" or "hệ: |"
        def _replace_sys_prefix(m):
            return _strip_if_unpaired(m.group(1), m.group(2), m.group(0))

        sys_pattern = r'((?i:\bh[ệe]?\s*(?:[:.]|bt|b[ấa]t)?\s*ph[ưu][ơo]ng\s*tr[ìi]nh\s*[:.]?\s*|\bh[ệe]\s*[:.]\s*))\|\s*([a-zA-Z0-9\s+\-*–—−].*?)(?=$|[,\n.;])'
        segment = re.sub(sys_pattern, _replace_sys_prefix, segment)

        # 2. Standalone pipe before variable expression with relation: e.g. "|x - y + 1 > 0"
        def _replace_standalone(m):
            return _strip_if_unpaired('', m.group(2), m.group(0))

        standalone_pattern = r'(\|\s*)([a-zA-Z]\s*[-+–—−].*?[<≤>≥=≠].*?)(?=$|[,\n.;])'
        segment = re.sub(standalone_pattern, _replace_standalone, segment)

        # Wrap bare linear inequality with variables: e.g. x + y - 3 < 0, x - y + 1 > 0
        segment = re.sub(
            r'(?<![$\w])([a-zA-Z]\s*[-+–—−]\s*[a-zA-Z0-9\s+\-*–—−]+?\s*[<≤>≥=]\s*-?\d+)',
            lambda m: f'${m.group(0).strip()}$',
            segment
        )

        # Wrap bare numerical / variable relations: e.g. 0 ≤ t ≤ 12, 0 ≤ a < b ≤ 12, c ≠ 0, ad − bc ≠ 0
        def wrap_relation(m):
            raw = m.group(0).strip()
            f = raw.replace('≤', r'\le ').replace('≥', r'\ge ').replace('≠', r'\ne ')
            return f'${f}$'

        segment = re.sub(
            r'(?<![$\w])\d+\s*≤\s*[a-zA-Z]\s*(?:<\s*[a-zA-Z]\s*≤|≤|<)\s*\d+',
            wrap_relation,
            segment
        )
        segment = re.sub(
            r'(?<![$\w])[a-zA-Z0-9\s+\-*–—]+?\s*≠\s*\d+',
            wrap_relation,
            segment
        )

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
    # Clean PUA symbols at document level
    for k, v in SYMBOL_MAP.items():
        if k in text:
            text = text.replace(k, v)
    text = normalize_vectors(text)
    text = clean_vietnamese_false_math(text)
    text = normalize_vectors(text)  # Guarantee vector normalization after false math split
    text = normalize_explicit_unicode(text)
    text = wrap_math_outside(text)
    text = pull_negative_sign_into_math(text)
    # Strip stray unmatched leading curly brace before math
    text = re.sub(r'(?m)^\s*\{\s*(?=\$)', '', text)
    # Pull drifted relational operator immediately following math into math mode: e.g. $1+0-3=-2$<0 -> $1+0-3=-2 <0$
    text = re.sub(r'\$([^\$]+?)\$\s*([<≤>≥=]\s*-?\d+)', r'$\1 \2$', text)
    
    def clean(match):
        raw_full = match.group(0)
        formula = next(g for g in match.groups() if g is not None).strip()
        # Clean PUA symbols within formula
        for k, v in SYMBOL_MAP.items():
            if k in formula:
                formula = formula.replace(k, v)
        formula = unicode_scripts(formula)
        formula = normalize_math_spacing(formula)
        formula = formula.replace('–', '-').replace('—', '-')
        # Canonical differential according to QUY_UOC_LATEX_DATASET_TOAN.md §8: \,dx instead of \mathrm{d}x
        formula = re.sub(r'\\(?:mathrm|text)\s*\{\s*d\s*\}\s*([a-z])', r'\\,d\1', formula)
        # Canonicalize vector spacing
        formula = re.sub(r'\\overrightarrow\s*\{\s*([A-Za-z])\s+([A-Za-z])\s*\}', r'\\overrightarrow{\1\2}', formula)
        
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
    # 1. Document level forbidden commands according to QUY_UOC_LATEX_DATASET_TOAN.md §2.7
    if re.search(r'\\(?:documentclass|usepackage|section|subsection|chapter|author|title)\b|\\(?:begin|end)\s*\{\s*document\s*\}', text):
        issues.append('forbidden_latex_document_command')

    rest = MATH.sub('', text)
    # Strip markdown image syntax so underscores in asset paths do not trigger math_outside_delimiters
    rest = re.sub(r'!\[[^\]]*\]\([^)]+\)', '', rest)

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

    # Flag suspicious unrecognized math candidates in prose for reviewer audit (not syntax errors)
    if re.search(r'\b(?:u\d+\.q\d+|log\d+|[fgy]\'\([a-z]\))\b', rest):
        issues.append('unrecognized_math_candidate')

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
