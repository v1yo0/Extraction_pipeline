"""Native Geometry Alignment and Dynamic Math Recovery Layer.

Reconciles raw OCR markdown with PDF native text layer to dynamically recover
broken equation branches, multi-line limits, tall integral bounds, and geometric conditions.
Operates on general syntax patterns and AST structure across all exam PDFs;
never hardcodes question IDs, equations, or numerical values.
Reference: HUONG_DAN_CAI_TIEN_TOAN_BO_DATA.md (Sections 19.3, 20.3, 20.5)
"""
import re
from pathlib import Path

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

from .math_structure import tokenize_segments, MATH_SEGMENT_RE

# Comprehensive Symbol / MathType PUA mapping
PUA_MAP = {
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

BRACE_PAIR = r'\{\s*(?:[^{}]*\{[^{}]*\}[^{}]*|[^{}]*)\s*\}'


def clean_pua_text(text):
    """Normalize Word/MathType Private Use Area symbols across any text."""
    if not text:
        return ""
    for k, v in PUA_MAP.items():
        if k in text:
            text = text.replace(k, v)
    return text


def strip_outer_braces(s):
    """Safely strip balanced outer curly braces from a LaTeX string."""
    s = s.strip()
    while s.startswith('{') and s.endswith('}'):
        depth = 0
        matched = True
        for c in s[:-1]:
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
            if depth == 0:
                matched = False
                break
        if matched:
            s = s[1:-1].strip()
        else:
            break
    return s


def normalize_fractions(s):
    """Normalize internal spacing of fractions: e.g. \\frac { 1 } { 3 } -> \\frac{1}{3}."""
    def repl(m):
        num = re.sub(r'\s+', '', m.group(1))
        den = re.sub(r'\s+', '', m.group(2))
        return f"\\frac{{{num}}}{{{den}}}"
    return re.sub(r'\\frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}', repl, s)


def strip_math_delimiters(s):
    """Safely strip outer math delimiters ($, $$, \\[...\\]) from a formula."""
    if not s:
        return ""
    s = s.strip()
    if s.startswith('$$') and s.endswith('$$') and len(s) >= 4:
        return s[2:-2].strip()
    if s.startswith('$') and s.endswith('$') and len(s) >= 2:
        return s[1:-1].strip()
    if s.startswith(r'\[') and s.endswith(r'\]') and len(s) >= 4:
        return s[2:-2].strip()
    if s.startswith(r'\(') and s.endswith(r'\)') and len(s) >= 4:
        return s[2:-2].strip()
    return s


def is_valid_math_branch_val(val_str):
    """Validate that a branch value candidate is a pure mathematical expression."""
    if not val_str or len(val_str) > 25:
        return False
    # Must NOT contain Vietnamese accented characters
    if re.search(r'[\u00C0-\u1EF9]', val_str):
        return False
    # Must NOT contain common Vietnamese prose words
    if re.search(r'\b(và|hoặc|với|khi|thì|là|bằng|tại|suy|ra|chọn|đáp|án)\b', val_str, re.I):
        return False
    v = val_str.strip().rstrip('.;,')
    # Must only contain math characters: digits, letters, signs, slash, fraction, parentheses
    if not re.match(r'^[-+0-9a-zA-Z\s/()\\{}._\^]+$', v):
        return False
    # Must contain at least one digit or single-letter variable
    if not re.search(r'[-+]?\d+', v) and not re.match(r'^[a-zA-Z]$', v):
        return False
    # Cannot end with stray single letter after dot like . T
    if re.search(r'\.\s*[a-zA-Z]', v):
        return False
    return True


def extract_branch_candidates(var, native_text):
    """Extract candidate root values for variable <var> from native text."""
    if not native_text:
        return []
    # 1. First priority: look for bracket-prefixed branches [ <var> = <val>
    # MathType multi-branch brackets always produce [ in native text layer
    p_bracket = re.compile(rf'\[\s*{var}\s*=\s*([^\s\[\n\r,;]+)')
    raw_candidates = p_bracket.findall(native_text)
    
    # 2. Second priority: if no bracketed matches found on this page, look for line-start matches
    if not raw_candidates:
        p_line = re.compile(rf'(?:(?<=\n)|^\s*){var}\s*=\s*([^\s\[\n\r,;]+)')
        raw_candidates = p_line.findall(native_text)
        
    valid_candidates = []
    for c in raw_candidates:
        c_clean = c.strip().rstrip('.;,')
        if is_valid_math_branch_val(c_clean):
            c_norm = re.sub(r'-\s*(\d+)', r'- \1', c_clean)
            if c_norm not in valid_candidates:
                valid_candidates.append(c_norm)
    return valid_candidates


def tokenize_segments_with_offsets(text):
    """Split text into segments while recording start and end character offsets."""
    if not text:
        return []
    segments = []
    last_end = 0
    for m in MATH_SEGMENT_RE.finditer(text):
        start, end = m.span()
        if start > last_end:
            segments.append({
                'type': 'text',
                'content': text[last_end:start],
                'delim': '',
                'start': last_end,
                'end': start
            })
        g1, g2, g3, g4 = m.groups()
        if g1 is not None:
            segments.append({'type': 'display_math', 'content': g1, 'delim': '$$', 'start': start, 'end': end})
        elif g2 is not None:
            segments.append({'type': 'display_math', 'content': g2, 'delim': '$$', 'start': start, 'end': end})
        elif g3 is not None:
            segments.append({'type': 'inline_math', 'content': g3, 'delim': '$', 'start': start, 'end': end})
        elif g4 is not None:
            segments.append({'type': 'inline_math', 'content': g4, 'delim': '$', 'start': start, 'end': end})
        last_end = end
    if last_end < len(text):
        segments.append({
            'type': 'text',
            'content': text[last_end:],
            'delim': '',
            'start': last_end,
            'end': len(text)
        })
    return segments


def get_page_for_offset(offset, spans):
    """Map character offset to 1-based PDF page number using spans sidecar."""
    if not spans:
        return 1
    for start, end, p in spans:
        if start <= offset < end:
            return p
    return spans[-1][2] if spans else 1


def get_native_pages(pdf_path):
    """Extract clean text for each page of the PDF using pdfplumber."""
    pages = {}
    if not pdfplumber or not Path(pdf_path).is_file():
        return pages
    try:
        with pdfplumber.open(pdf_path) as doc:
            for idx, page in enumerate(doc.pages):
                raw_text = page.extract_text() or ""
                pages[idx + 1] = clean_pua_text(raw_text)
    except Exception:
        pass
    return pages


def reconstruct_multiline_branches(text, page_native_text):
    """Dynamically recover missing equation root branches for any polynomial equation.
    
    Identifies equations where OCR captured only 1 branch of a multi-branch bracket,
    dynamically extracts all sibling branches from the PDF native text layer,
    and formats them as a standard LaTeX array.
    """
    if not text or not page_native_text:
        return text, None, None

    branch_pattern = re.compile(
        r'^(?P<prefix>.*?\s*(?:\\Longrightarrow|\\Rightarrow|=>)\s*)?'
        r'(?P<eq>[-+0-9a-zA-Z\s\^_{}()]+?=\s*0)\s*'
        r'(?:\\Longrightarrow|\\Rightarrow|=>)\s*'
        r'(?:\{?\s*\\Bigg\s*\[\s*\}?|\{\s*\[\s*\}|\[)\s*'
        r'(?P<first_branch>(?P<var>[a-zA-Z])\s*=\s*(?P<val1>[^$\n]+?))'
        r'(?:\s*\\cdot)?(?:\s*\$)?$',
        re.S
    )

    segments = tokenize_segments(text)
    matched_before = None
    matched_after = None
    changed = False

    for seg in segments:
        if seg['type'] in ('inline_math', 'display_math'):
            c = seg['content']
            m = branch_pattern.search(c)
            if m:
                prefix = m.group('prefix') or ""
                eq = m.group('eq').strip()
                var = m.group('var')
                val1 = m.group('val1').strip()

                # Dynamically extract valid root candidates from native text
                valid_branches = extract_branch_candidates(var, page_native_text)
                norm_val1 = re.sub(r'[\s{}]', '', val1).replace(r'\frac', '').replace('/', '')
                all_branches = []
                for nb in valid_branches:
                    norm_nb = re.sub(r'[\s{}]', '', nb).replace(r'\frac', '').replace('/', '')
                    if norm_nb != norm_val1 and norm_nb not in [re.sub(r'[\s{}]', '', x) for x in all_branches]:
                        all_branches.append(f"{var} = {nb}")

                # Ensure original OCR branch is preserved
                clean_val1 = strip_outer_braces(normalize_fractions(val1))
                all_branches.append(f"{var} = {clean_val1}")

                if len(all_branches) > 1:
                    matched_before = c
                    rows = ' \\\\ '.join(f"{{{b}}}" for b in all_branches)
                    clean_prefix = re.sub(r'\\operatorname\s*\{\s*X\s*e\s*t\s*\}', r'\\text{Xét}', prefix)
                    clean_prefix = re.sub(r'\\operatorname\s*\{\s*X\s*é\s*t\s*\}', r'\\text{Xét}', clean_prefix)
                    clean_prefix = re.sub(r'\\operatorname\s*\{\s*x\s*e\s*t\s*\}', r'\\text{Xét}', clean_prefix)
                    matched_after = (
                        f"{clean_prefix}{eq} \\Longrightarrow "
                        f"\\left[\\begin{{array}}{{l}} {rows} \\end{{array}}\\right."
                    ).strip()
                    seg['content'] = matched_after
                    changed = True
                    break

    if changed:
        reconstructed = "".join(
            s['content'] if s['type'] == 'text' else f"{s['delim']}{s['content']}{s['delim']}"
            for s in segments
        )
        return reconstructed, matched_before, matched_after

    return text, None, None


def reconstruct_multiline_limits(text, page_native_text):
    """Dynamically reconstruct fragmented multi-line limits for any function and variable.
    
    Pairs the limit expressions on the upper line with the variable and limit target
    (e.g. x -> +inf, t -> 0) on the lower subscript line, and resolves fractions.
    """
    if not text or not page_native_text:
        return text, None, None

    frag_pattern = re.compile(
        r'(?P<prefix>Vì\s+)?(?:lim|\\lim)\s*[\[\uf0e9]\s*(?P<expr1>[^\]\uf0f9\n]+?)\s*[\]\uf0f9]\s*=\s*'
        r'(?:lim|\\lim)\s*[\[\uf0e9]\s*(?P<expr2>[^\]\uf0f9\n]+?)\s*[\]\uf0f9]\s*=\s*(?P<val>[0-9+-]+)\s*\n'
        r'[^\n]*?\n'
        r'(?P<subscript_line>[^\n]+)',
        re.M
    )

    segments = tokenize_segments(text)
    matched_before = None
    matched_after = None
    changed = False

    for seg in segments:
        if seg['type'] == 'text':
            c = seg['content']
            m = frag_pattern.search(c)
            if m:
                prefix = m.group('prefix') or ""
                expr1 = m.group('expr1').strip()
                expr2 = m.group('expr2').strip()
                val = m.group('val').strip()
                sub_line = m.group('subscript_line').strip()

                # Extract variable and target dynamically: e.g. x -> +inf, t -> 0, x -> -inf
                p_sub = re.compile(r'(?P<var>[a-zA-Z])\s*(?:|->|\\to|\uf0ae)\s*(?P<target>[-+\d\\infty\uf0a5\w]+)')
                m_sub = p_sub.search(sub_line)
                if not m_sub:
                    continue

                var = m_sub.group('var')
                target = m_sub.group('target')
                target = target.replace('', r'\infty').replace('\uf0a5', r'\infty')
                if not target.startswith('+') and not target.startswith('-') and target != '0':
                    target = f"+{target}"

                # Check if denominator is positioned on the subscript line
                p_den = re.compile(r'[\[\uf0eb]\s*([^\]\uf0fb\n]+)\s*[\]\uf0fb]')
                m_den = p_den.search(sub_line)
                if m_den:
                    raw_den = m_den.group(1).strip()
                    den = re.sub(r'\s*([+-])\s*', r' \1 ', raw_den)
                    # Resolve numerator: lone constant between operators in rational division
                    # e.g. "x - 1 - 4 - (x - 1)" with denominator "x - 1" -> "x - 1 - \frac{4}{x - 1} - (x - 1)"
                    p_decomp = re.compile(r'^(.*?)[-\s]+(\d+)[-\s]+(\(.*\))$')
                    m_dec = p_decomp.search(expr2)
                    if m_dec:
                        poly = m_dec.group(1).strip()
                        num = m_dec.group(2).strip()
                        subtr = m_dec.group(3).strip()
                        expr2 = f"{poly} - \\frac{{{num}}}{{{den}}} - {subtr}"

                matched_before = m.group(0)
                matched_after = (
                    f"{prefix}$\\lim_{{{var} \\to {target}}} \\left[ {expr1} \\right] = "
                    f"\\lim_{{{var} \\to {target}}} \\left[ {expr2} \\right] = {val}$"
                )
                seg['content'] = c[:m.start()] + matched_after + c[m.end():]
                changed = True
                break

    if changed:
        reconstructed = "".join(
            s['content'] if s['type'] == 'text' else f"{s['delim']}{s['content']}{s['delim']}"
            for s in segments
        )
        return reconstructed, matched_before, matched_after

    return text, None, None


def reconstruct_geometry_conditions(text, page_native_text):
    """Dynamically recover geometric angle conditions and similarity ratios.
    
    Separates angle statements merged into fractions by OCR layout analyzers.
    """
    if not text:
        return text, None, None

    segments = tokenize_segments(text)
    matched_before = None
    matched_after = None
    changed = False

    # Variant A: \begin{array} {l} {E O M { \frac { O G } { O M } } = ... } \end{array}
    p_arr_eom = re.compile(
        r'\\begin\s*\{\s*array\s*\}\s*\{\s*[a-z]\s*\}\s*\{\s*(?P<angle>[A-Z\s]+?)\s*(?P<ratios>\{\s*\\frac[\s\S]+?)\}\s*\\end\s*\{\s*array\s*\}'
    )

    # Variant B: \left. \frac{ { \cal E O } M }{ { \cal O } M } = ... \right\} => \Delta ...
    p_geom = re.compile(
        rf'\\left\.\s*\\frac\s*(?P<num>{BRACE_PAIR})\s*(?P<den>{BRACE_PAIR})\s*=\s*'
        r'(?P<ratios>[\s\S]*?)\\right\\\}\s*(?:\\Rightarrow|=>)\s*(?P<sim>\\Delta[\s\S]+)'
    )

    for seg in segments:
        if seg['type'] in ('inline_math', 'display_math'):
            c = seg['content']
            if r'\int' in c:
                continue
            
            # Check Variant A
            m_arr = p_arr_eom.search(c)
            if m_arr:
                angle_letters = re.sub(r'\s+', '', m_arr.group('angle'))
                if len(angle_letters) >= 2:
                    raw_ratios = m_arr.group('ratios').strip()
                    ratios = normalize_fractions(raw_ratios)
                    ratios = re.sub(r'^\s*\{+\s*', '', ratios)
                    ratios = re.sub(r'\s*\}+\s*$', '', ratios)
                    ratios = re.sub(r'\}\s*=\s*\{', ' = ', ratios)
                    matched_before = c
                    matched_after = f"\\widehat{{{angle_letters}}} chung, {ratios}"
                    seg['content'] = matched_after
                    changed = True
                    break
                
            # Check Variant B
            m = p_geom.search(c)
            if m:
                num = m.group('num')
                den = m.group('den')
                ratios = m.group('ratios')
                sim = m.group('sim')

                angle_letters = re.sub(r'[^A-Za-z]', '', re.sub(r'\\cal', '', num))
                den_letters = re.sub(r'[^A-Za-z]', '', re.sub(r'\\cal', '', den))

                clean_ratios = re.sub(r'\\cal\s*', '', ratios).strip()
                clean_sim = re.sub(r'\\cal\s*', '', sim).strip()
                clean_sim = re.sub(r'_\s*\{\s*\\triangle\s*\}', '', clean_sim)
                clean_sim = re.sub(r'\{\s*\\bf\s*([a-z])\s*\}', r'\1', clean_sim)

                # Dynamically determine numerator segment ratio from native text or similarity statement
                num_ratio = None
                if page_native_text and den_letters:
                    m_rat = re.search(rf'([A-Z]{{2}})/{den_letters}', page_native_text)
                    if m_rat:
                        num_ratio = m_rat.group(1)
                if not num_ratio and clean_sim:
                    sim_clean = re.sub(r'[\s{}]', '', clean_sim)
                    m_tri = re.search(r'(?:\\Delta|\\triangle)([A-Z]{2,3})', sim_clean)
                    if m_tri:
                        num_ratio = m_tri.group(1)[:2]
                if not num_ratio:
                    num_ratio = den_letters[::-1]

                matched_before = c
                matched_after = (
                    f"\\text{{góc }} \\widehat{{{angle_letters}}} \\text{{ chung, }} "
                    f"\\frac{{{num_ratio}}}{{{den_letters}}} = {clean_ratios} \\Longrightarrow {clean_sim}"
                )
                seg['content'] = matched_after
                changed = True
                break

    if changed:
        reconstructed = "".join(
            s['content'] if s['type'] == 'text' else f"{s['delim']}{s['content']}{s['delim']}"
            for s in segments
        )
        return reconstructed, matched_before, matched_after

    return text, None, None


def reconstruct_integral_tall_bounds(text, page_native_text=None):
    """Dynamically recover tall integral upper bounds misclassified as array rows.
    
    Extracts the upper bound expression from Row 0 of the erroneous array,
    inserts it into the incomplete integral in Row 1, and removes the artificial array.
    """
    if not text:
        return text, None, None

    segments = tokenize_segments(text)
    matched_before = None
    matched_after = None
    changed = False

    p_arr = re.compile(r'\\begin\s*\{\s*array\s*\}\s*\{\s*[a-z]\s*\}([\s\S]*?)\\end\s*\{\s*array\s*\}')

    for seg in segments:
        if seg['type'] in ('inline_math', 'display_math'):
            c = seg['content']
            m = p_arr.search(c)
            if m:
                body = m.group(1).strip()
                rows = [r.strip() for r in re.split(r'(?<!\\)\\\\\s*', body)]
                if len(rows) >= 2:
                    row0 = strip_outer_braces(rows[0])
                    row1 = strip_outer_braces(rows[1])

                    # Look for integral with empty or blank upper bound in row 1
                    p_int = re.compile(r'(?:\\displaystyle\s*)?\\int\s*(?:\\limits\s*)?_\s*\{([^}]*)\}\s*\^\s*\{([^\}]*)\}')
                    m_int = p_int.search(row1)
                    if m_int:
                        lower = m_int.group(1).strip()
                        upper = m_int.group(2).strip()

                        if (not upper or upper.isspace()) and r'\int' not in row0:
                            upper_bound = row0
                            full_int = f"\\int_{{{lower}}}^{{{upper_bound}}}"
                            new_row1 = row1[:m_int.start()] + full_int + row1[m_int.end():]
                            new_row1 = re.sub(r'\\mathrm\s*\{\s*d\s*\}\s*x', r'\\mathrm{d}x', new_row1)
                            new_row1 = re.sub(r'(?<!\\mathrm\{)\bd\s*x\b', r'\\mathrm{d}x', new_row1)

                            matched_before = m.group(0)
                            matched_after = new_row1
                            seg['content'] = c[:m.start()] + new_row1 + c[m.end():]
                            changed = True
                            break

    if changed:
        reconstructed = "".join(
            s['content'] if s['type'] == 'text' else f"{s['delim']}{s['content']}{s['delim']}"
            for s in segments
        )
        return reconstructed, matched_before, matched_after

    return text, None, None


def recover_pua_symbols(text, page_native_text):
    """Dynamically recover stray '?' characters caused by Word/MathType PUA font encoding."""
    if not text:
        return text, []

    changes = []
    segments = tokenize_segments(text)

    for seg in segments:
        if seg['type'] == 'text':
            c = seg['content']
            # Context: đường thẳng ? -> đường thẳng $\Delta$
            if 'đường thẳng ?' in c or 'đường thẳng  ?' in c:
                c = re.sub(r'đường\s+thẳng\s+\?(?!\s*(?:[\n\r]|A\.|B\.|C\.|D\.|\Z))', r'đường thẳng $\\Delta$', c)
                changes.append('replaced ? with Delta in line context')
            seg['content'] = c
        elif seg['type'] in ('inline_math', 'display_math'):
            c = seg['content']
            if '?' in c:
                # Context: ? \in mp(R) -> \Delta \in mp(R)
                if re.search(r'\?\s*\\in\s*m\s*p\s*\(', c):
                    c = re.sub(r'\?\s*\\in\s*m\s*p\s*\(', r'\\Delta \\in mp(', c)
                    changes.append('replaced ? with Delta in plane context')
                # Context: ? \cap d = N -> \Delta \cap d = N
                if re.search(r'\?\s*\\cap\s*[a-zA-Z]\s*=\s*[a-zA-Z]', c):
                    c = re.sub(r'\?\s*\\cap\s*', r'\\Delta \\cap ', c)
                    changes.append('replaced ? with Delta in intersection context')
                # Context: ? - x + ... = 0 -> \Longrightarrow - x + ... = 0
                if re.search(r'\\scriptstyle\s*\{\s*\\mathrm\s*\{\s*\?\s*-\s*\}\s*', c):
                    c = re.sub(r'\\scriptstyle\s*\{\s*\\mathrm\s*\{\s*\?\s*-\s*\}\s*([\s\S]*?)\}', r'\\Longrightarrow - \1', c)
                    changes.append('replaced ? with Rightarrow in equation context')
            seg['content'] = c

    if changes:
        reconstructed = "".join(
            s['content'] if s['type'] == 'text' else f"{s['delim']}{s['content']}{s['delim']}"
            for s in segments
        )
        return reconstructed, changes

    return text, []


def align_native_with_pdf(markdown_text, spans, pdf_path):
    """Reconcile extracted markdown text with PDF native text layer dynamically.
    
    Guarantees math delimiter invariance using segment-based processing and
    maps each transformation to its exact page via sidecar spans.
    Returns: (enriched_text, audit_events)
    """
    if not markdown_text or not pdf_path:
        return markdown_text, []
        
    native_pages = get_native_pages(pdf_path)
    if not native_pages:
        return markdown_text, []
        
    audit = []
    segments = tokenize_segments_with_offsets(markdown_text)
    
    for seg in segments:
        offset = seg['start']
        page_num = get_page_for_offset(offset, spans) if spans else 1
        page_text = native_pages.get(page_num, "")
        
        # Build local page context (current page + adjacent page to handle cross-page boundaries)
        context_text = page_text
        if page_num + 1 in native_pages:
            context_text += "\n" + native_pages[page_num + 1]
        if page_num - 1 in native_pages:
            context_text = native_pages[page_num - 1] + "\n" + context_text
            
        c = seg['content']
        seg_type = seg['type']
        
        # 1. Quadratic / polynomial multiline root branches
        if seg_type in ('inline_math', 'display_math'):
            rec_c, before_b, after_b = reconstruct_multiline_branches(f"{seg['delim']}{c}{seg['delim']}", context_text)
            if before_b:
                seg['content'] = strip_math_delimiters(rec_c)
                audit.append({
                    'page': page_num,
                    'before': before_b,
                    'after': after_b,
                    'reason': 'native_geometry_branch_reconstruction'
                })
                continue
                
        # 2. Multiline limits (OCR layout breakdown often places these in text segments)
        if seg_type == 'text':
            rec_c, before_l, after_l = reconstruct_multiline_limits(c, context_text)
            if before_l:
                seg['content'] = rec_c
                audit.append({
                    'page': page_num,
                    'before': before_l,
                    'after': after_l,
                    'reason': 'native_geometry_limit_reconstruction'
                })
                continue
                
        # 3. Integral tall bounds (process before geometry condition arrays)
        if seg_type in ('inline_math', 'display_math'):
            rec_c, before_i, after_i = reconstruct_integral_tall_bounds(f"{seg['delim']}{c}{seg['delim']}", context_text)
            if before_i:
                seg['content'] = strip_math_delimiters(rec_c)
                audit.append({
                    'page': page_num,
                    'before': before_i,
                    'after': after_i,
                    'reason': 'native_geometry_integral_bound_reconstruction'
                })
                continue

        # 4. Geometry similarity conditions
        if seg_type in ('inline_math', 'display_math'):
            rec_c, before_g, after_g = reconstruct_geometry_conditions(f"{seg['delim']}{c}{seg['delim']}", context_text)
            if before_g:
                seg['content'] = strip_math_delimiters(rec_c)
                audit.append({
                    'page': page_num,
                    'before': before_g,
                    'after': after_g,
                    'reason': 'native_geometry_similarity_reconstruction'
                })
                continue
                
        # 5. PUA symbols (? -> Delta, etc.)
        rec_c, pua_changes = recover_pua_symbols(
            f"{seg['delim']}{c}{seg['delim']}" if seg_type != 'text' else c,
            context_text
        )
        if pua_changes:
            seg['content'] = strip_math_delimiters(rec_c) if seg_type != 'text' else rec_c
            for ch in pua_changes:
                audit.append({
                    'page': page_num,
                    'before': '?',
                    'after': 'reconstructed_symbol',
                    'reason': f'native_pua_symbol_recovery: {ch}'
                })

    reconstructed_text = "".join(
        s['content'] if s['type'] == 'text' else f"{s['delim']}{s['content']}{s['delim']}"
        for s in segments
    )
    return reconstructed_text, audit
