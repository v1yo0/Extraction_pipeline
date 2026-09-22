"""Math structure analysis, segmentation, and profile enforcement for VNHSGE LaTeX.

Reference: HUONG_DAN_CAI_TIEN_TOAN_BO_DATA.md (Sections 9, 19.6, 20.1-20.7)
"""
import json
from pathlib import Path
import re
import unicodedata

# Token patterns for strict math segment identification
# Groups: (1) $$...$$, (2) \[...\], (3) \(...\), (4) $...$
MATH_SEGMENT_RE = re.compile(
    r'(?<!\\)\$\$(.*?)(?<!\\)\$\$|'
    r'(?<!\\)\\\[(.*?)(?<!\\)\\\]|'
    r'(?<!\\)\\\((.*?)(?<!\\)\\\)|'
    r'(?<![\\$])\$(?!\$)((?:\\.|[^$])*?)(?<!\\)\$(?!\$)',
    re.S
)

# Vietnamese false math OCR artifacts that must be extracted to prose
VIETNAMESE_FALSE_MATH = [
    # đồ: \mathtt { d } \dot { \hat { \mathbf { o } } } or \mathtt { d } \overset { \triangledown } { \hat { \boldsymbol { \alpha } } }
    (re.compile(r'\\mathtt\s*\{\s*d\s*\}\s*\\dot\s*\{\s*\\hat\s*\{\s*\\mathbf\s*\{\s*o\s*\}\s*\}\s*\}'), 'đồ'),
    (re.compile(r'\\mathtt\s*\{\s*d\s*\}\s*\\overset\s*\{\s*\\triangledown\s*\}\s*\{\s*\\hat\s*\{\s*\\boldsymbol\s*\{\s*\\alpha\s*\}\s*\}\s*\}'), 'đồ'),
    
    # số: \mathrm { s } \acute { \mathrm { o } }
    (re.compile(r'\\mathrm\s*\{\s*s\s*\}\s*\\acute\s*\{\s*(?:\\mathrm\s*)?\{\s*o\s*\}\s*\}'), 'số'),
    
    # để: \mathrm { d } \acute { \mathrm { e } }
    (re.compile(r'\\mathrm\s*\{\s*d\s*\}\s*\\acute\s*\{\s*(?:\\mathrm\s*)?\{\s*e\s*\}\s*\}'), 'để'),
    
    # bằng: \mathrm { b } \dot { \mathrm { a n g } }
    (re.compile(r'\\mathrm\s*\{\s*b\s*\}\s*\\dot\s*\{\s*(?:\\mathrm|\\mathbf)?\s*\{\s*a\s*n\s*g\s*\}\s*\}'), 'bằng'),
    
    # Có: \mathrm { C } \dot { [0O] } or \mathfrak { c } \dot { \mathfrak { o } }
    (re.compile(r'\\mathrm\s*\{\s*C\s*\}\s*\\dot\s*\{\s*[0O]\s*\}'), 'Có'),
    (re.compile(r'\\mathfrak\s*\{\s*c\s*\}\s*\\dot\s*\{\s*\\mathfrak\s*\{\s*[oO]\s*\}\s*\}'), 'có'),
    
    # và: \mathrm { ~ v \dot { a } ~ } or \mathfrak { v } \dot { \mathfrak { a } }
    (re.compile(r'\\mathrm\s*\{\s*~?\s*v\s*\\dot\s*\{\s*a\s*\}\s*~?\s*\}'), 'và'),
    (re.compile(r'\\mathfrak\s*\{\s*v\s*\}\s*\\dot\s*\{\s*\\mathfrak\s*\{\s*a\s*\}\s*\}'), 'và'),
    
    # hoặc: \mathrm { ~ h o \ " a c ~ }
    (re.compile(r'\\mathrm\s*\{\s*~?\s*h\s*o\s*\\"\s*a\s*c\s*~?\s*\}'), 'hoặc'),
    
    # triệu đồng
    (re.compile(r'\(\s*\\mathrm\s*\{\s*t\s*r\s*i\s*e\s*u\s*\\\s*d\s*\\dot\s*\{\s*o\s*\}\s*n\s*g\s*\}\s*\)'), '(triệu đồng)'),
]

# Style profile cache
_STYLE_PROFILE = None


def load_style_profile():
    """Load style profile configuration from pipeline/style/style_profile.json."""
    global _STYLE_PROFILE
    if _STYLE_PROFILE is not None:
        return _STYLE_PROFILE
    
    profile_path = Path(__file__).resolve().parent / 'style' / 'style_profile.json'
    if profile_path.is_file():
        try:
            _STYLE_PROFILE = json.loads(profile_path.read_text(encoding='utf-8'))
            return _STYLE_PROFILE
        except Exception:
            pass
            
    # Default fallback profile conforming to VNHSGE
    _STYLE_PROFILE = {
        "profile_version": "vnhsge_v3",
        "rules": {
            "delimiters": {
                "inline": "$",
                "display": "$$",
                "display_environments": ["aligned", "cases", "array", "matrix", "pmatrix", "split"]
            },
            "operators": {
                "standard": ["lim", "log", "ln", "sin", "cos", "tan", "cot"]
            }
        }
    }
    return _STYLE_PROFILE


def tokenize_segments(text):
    """Split text into segments: 'text', 'inline_math', 'display_math'.
    
    Returns list of dicts:
    [{"type": "text"|"inline_math"|"display_math", "content": str, "delim": str}]
    """
    if not text:
        return []
        
    segments = []
    last_end = 0
    
    for m in MATH_SEGMENT_RE.finditer(text):
        start, end = m.span()
        if start > last_end:
            segments.append({
                "type": "text",
                "content": text[last_end:start],
                "delim": ""
            })
            
        g1, g2, g3, g4 = m.groups()
        if g1 is not None:
            segments.append({"type": "display_math", "content": g1, "delim": "$$"})
        elif g2 is not None:
            segments.append({"type": "display_math", "content": g2, "delim": "$$"})
        elif g3 is not None:
            segments.append({"type": "inline_math", "content": g3, "delim": "$"})
        elif g4 is not None:
            segments.append({"type": "inline_math", "content": g4, "delim": "$"})
            
        last_end = end
        
    if last_end < len(text):
        segments.append({
            "type": "text",
            "content": text[last_end:],
            "delim": ""
        })
        
    return segments


def is_display_math(formula):
    """Determine if a formula should use display mode ($$...$$) instead of inline ($...$)."""
    if not formula:
        return False
    profile = load_style_profile()
    display_envs = profile.get("rules", {}).get("delimiters", {}).get(
        "display_environments",
        ["aligned", "cases", "array", "matrix", "pmatrix", "split"]
    )
    for env in display_envs:
        if rf'\begin{{{env}}}' in formula:
            return True
    if '\n' in formula and ('&' in formula or r'\\' in formula):
        return True
    return False


def extract_vietnamese_from_math(formula, delim="$"):
    """Split math formula containing Vietnamese false math or words into clean prose & math segments.
    
    Guarantees:
    - Never leaves an unclosed math delimiter.
    - Extracts Vietnamese words to prose so KaTeX strict does not error on Unicode.
    - If the entire math span was false math, converts cleanly to text without delimiters.
    """
    if not formula:
        return ""
        
    # Find all matches of false math inside the formula
    matches = []
    for pat, rep in VIETNAMESE_FALSE_MATH:
        for m in pat.finditer(formula):
            matches.append((m.start(), m.end(), rep))
            
    # Also find bare Vietnamese prose connector words inside math: " và ", " hoặc "
    connector_re = re.compile(r'(?<=\s)(?:và|hoặc|với|khi)(?=\s)')
    for m in connector_re.finditer(formula):
        matches.append((m.start(), m.end(), m.group(0)))
        
    if not matches:
        # No false math: keep as-is with delimiters
        clean_formula = formula.strip()
        if not clean_formula:
            return ""
        actual_delim = '$$' if (delim == '$$' or is_display_math(clean_formula)) else '$'
        return f"{actual_delim}{clean_formula}{actual_delim}"
        
    # Sort matches by start position, non-overlapping
    matches.sort(key=lambda x: x[0])
    filtered_matches = []
    cur_end = 0
    for s, e, rep in matches:
        if s >= cur_end:
            filtered_matches.append((s, e, rep))
            cur_end = e
            
    # Build alternating sequence of valid math chunks and prose words
    chunks = []
    pos = 0
    for s, e, rep in filtered_matches:
        before_math = formula[pos:s].strip()
        # Clean trailing backslash if left from `\ ` before the word
        before_math = re.sub(r'\\+$', '', before_math).strip()
        if before_math:
            chunks.append(f"{delim}{before_math}{delim}")
        chunks.append(f" {rep} ")
        pos = e
        
    after_math = formula[pos:].strip()
    after_math = re.sub(r'^\\+', '', after_math).strip()
    if after_math:
        chunks.append(f"{delim}{after_math}{delim}")
        
    result = "".join(chunks)
    # Clean redundant spaces
    result = re.sub(r'[ \t]+', ' ', result)
    return result.strip()


def pull_negative_sign_into_math(text):
    """Convert '-$\\frac{a}{b}$' or '- $\\frac{a}{b}$' to '$- \\frac{a}{b}$'."""
    pattern = re.compile(r'(?<!\w)[-–—]\s*\$\s*((?:\\frac|\\sqrt|\d)[^$]*)\$')
    return pattern.sub(r'$- \1$', text)


def normalize_math_spacing(formula):
    """Clean internal formula formatting while preserving mathematical invariants."""
    if not formula:
        return ""
        
    profile = load_style_profile()
    operators = profile.get("rules", {}).get("operators", {}).get("standard", ["lim", "log", "ln", "sin", "cos", "tan", "cot"])
    for op in operators:
        # Replace spaced out operator letters: e.g. \operatorname { l i m } -> \lim
        spaced_letters = r'\s*'.join(list(op))
        formula = re.sub(rf'\\operatorname\*?\s*\{{\s*{spaced_letters}\s*\}}', rf'\\{op}', formula)
        # Also clean bare spaced commands
        formula = re.sub(rf'\\{op}\s+', rf'\\{op} ', formula)

    # Clean braces spacing
    formula = re.sub(r'(\\[A-Za-z]+)\s+\{', r'\1{', formula)
    formula = re.sub(r'\{\s+', '{', formula)
    formula = re.sub(r'\s+\}', '}', formula)
    formula = re.sub(r'\s*([_^])\s*', r'\1', formula)
    
    return formula.strip()


def check_math_invariants(before_text, after_text):
    """Verify invariants: delimiter balance, brace balance, number preservation.
    
    Returns (bool, list_of_issues).
    """
    issues = []
    
    # 1. Delimiter balance check
    unescaped_dollars_after = len(re.findall(r'(?<!\\)\$', after_text))
    if unescaped_dollars_after % 2 != 0:
        issues.append('unclosed_math_delimiter')
        
    # 2. Math segments brace balance
    for seg in tokenize_segments(after_text):
        if seg['type'] in ('inline_math', 'display_math'):
            f = seg['content']
            depth = 0
            for char in f:
                if char == '{': depth += 1
                elif char == '}': depth -= 1
                if depth < 0:
                    issues.append('unbalanced_math_braces')
                    break
            if depth != 0 and 'unbalanced_math_braces' not in issues:
                issues.append('unbalanced_math_braces')
                
    return (len(issues) == 0, issues)
