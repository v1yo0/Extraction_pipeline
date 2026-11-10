"""Text and math protection shared by MinerU and Qwen."""

import re
import unicodedata
from typing import Dict, List, Tuple, Optional

RE_DISPLAY_MATH = re.compile(r'(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\])')
RE_INLINE_MATH = re.compile(r'(\$(?!\$)[\s\S]*?(?<!\\)\$)')
RE_LATEX_ENV = re.compile(r'(\\begin\{[a-zA-Z*]+\}[\s\S]*?\\end\{[a-zA-Z*]+\})')
RE_MD_IMAGE = re.compile(r'(!\[[^\]]*\]\([^)]+\))')
RE_TABLE_HTML = re.compile(r'(<table\b[^>]*>[\s\S]*?<\/table>|<tr\b[^>]*>[\s\S]*?<\/tr>)', re.IGNORECASE)
RE_EXAM_LABEL_PREFIX = re.compile(r'^(?:Câu\s+\d+[:.]?|PHẦN\s+[IVX]+[:.]?)')
RE_OPTION_LABEL_PREFIX = re.compile(r'^[A-Da-d][.)]')
RE_STANDALONE_NUMBER = re.compile(r'(?<![\w\\])[-+−—–]?\d+(?:[.,]\d+)*(?![\w])')

# Single sequential pattern matching all math and asset elements in left-to-right order
RE_SEQUENTIAL_MATH_AND_ASSETS = re.compile(
    r'('
    r'\\begin\{[a-zA-Z*]+\}[\s\S]*?\\end\{[a-zA-Z*]+\}'  # LaTeX environments
    r'|!\[[^\]]*\]\([^)]+\)'                                # Markdown images
    r'|<table\b[^>]*>[\s\S]*?<\/table>|<tr\b[^>]*>[\s\S]*?<\/tr>' # HTML tables
    r'|(?m:^[ \t]*\|[^\r\n]*\|(?:\r?\n[ \t]*\|[^\r\n]*\|)+)' # Markdown tables
    r'|\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)' # LaTeX delimiters
    r'|\$(?!\$)[\s\S]*?(?<!\\)\$'                          # Inline math
    r'|(?m:^[ \t]*(?:Câu\s+\d+[:.]?|PHẦN\s+[IVX]+[:.]?|[A-Da-d][.)]))' # Labels
    r'|[\u2460-\u2473\u2776-\u277f]'                       # Circled numbers (①, ②, etc.)
    r'|\b[A-Da-d][.-]'                                     # Inline option labels like A-3072, A.
    r'|(?<![\w\\])O(?:x|y|z){1,3}(?!\w)'                 # Coordinate axes and systems: Ox, Oy, Oxyz
    r'|(?<![\w\\])[A-Z]{1,4}(?!\w)'                      # Bare geometry points/segments and variables
    r'|(?<![\w\\])[-+−—–]?\d+(?:[.,]\d+)*(?![\w])'          # Independent numeric values
    r')'
)


# Regex matching ANY placeholder variant to catch all alien/malformed tokens (e.g. [MATH_], [MATH_X], MATHX9, MATHX9X)
RE_ANY_PLACEHOLDER = re.compile(r'(\[MATH_[^\]\s]*\]|(?:MATH|MAC|MAT)X?\d+\w*|M\.?A\.?[TC]?\.?H?_?X?\d+\w*)', re.IGNORECASE)
RE_RESTORE_PLACEHOLDER = re.compile(r'\(*\[*(?:M\.?A\.?[TC]?\.?H?|A\.?T\.?H)[_,\s]*X?(\d+)X?\]*\)*', re.IGNORECASE)


def numeric_token_positions(text: str) -> List[str]:
    """Extract numeric values in order of appearance to verify numbers are never modified."""
    normalized = re.sub(r'[−—–]', '-', text)
    return re.findall(r'[-+]?\d+(?:[.,]\d+)*', normalized)


def fold_vietnamese(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFD', text.casefold())
                   if not unicodedata.combining(c)).replace('đ', 'd')


def loses_vietnamese_marks(original: str, proposed: str) -> bool:
    """Prevent a later correction from erasing an already accented letter.

    Different accents remain permitted; this is not a dictionary or an answer
    specific rule. Apply only when the underlying letter sequence is identical.
    """
    old = ''.join(c for c in unicodedata.normalize('NFC', original) if c.isalpha())
    new = ''.join(c for c in unicodedata.normalize('NFC', proposed) if c.isalpha())
    if fold_vietnamese(old) != fold_vietnamese(new) or len(old) != len(new):
        return False
    return any(a.casefold() != fold_vietnamese(a) and b.casefold() == fold_vietnamese(b)
               for a, b in zip(old, new))


def safe_spacing_repair(original: str, proposed: str) -> bool:
    """Accept word boundary repairs without changing the underlying letters."""
    return (bool(re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:[ \t]+[A-Za-zÀ-ỹ]+)*', original))
            and bool(re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:[ \t]+[A-Za-zÀ-ỹ]+)*', proposed))
            and fold_vietnamese(''.join(original.split())) == fold_vietnamese(''.join(proposed.split()))
            and not loses_vietnamese_marks(original, proposed))


def mask_math_and_decorations(text: str) -> Tuple[str, Dict[str, str], List[str]]:
    """Replace all mathematical expressions, LaTeX environments, exam labels, and images with safe placeholders.

    Adheres strictly to the Data Contract format [MATH_k].
    Guarantees 100% preservation of all original whitespace, tabs, and newlines when unmasked.

    Returns:
        (masked_text, mapping, ordered_tokens)
        where:
          masked_text contains contract placeholders '[MATH_0]', '[MATH_1]', ...
          mapping maps '[MATH_0]' -> original string
          ordered_tokens lists ['[MATH_0]', '[MATH_1]', ...] in exact appearance order
    """
    if not text:
        return "", {}, []

    mapping = {}
    ordered_tokens = []
    counter = 0

    def replace_token(original_str: str) -> str:
        nonlocal counter
        token_contract = f"[MATH_{counter}]"
        mapping[token_contract] = original_str
        ordered_tokens.append(token_contract)
        counter += 1
        return token_contract

    res = text

    # 1. Match prefixes at the beginning of the text first (if present)
    m_exam = RE_EXAM_LABEL_PREFIX.match(res)
    if m_exam:
        res = replace_token(m_exam.group(0)) + res[m_exam.end():]
    else:
        m_opt = RE_OPTION_LABEL_PREFIX.match(res)
        if m_opt:
            res = replace_token(m_opt.group(0)) + res[m_opt.end():]

    # 2. Match all math formulas, environments, images, tables and numeric values.
    res = RE_SEQUENTIAL_MATH_AND_ASSETS.sub(lambda m: replace_token(m.group(0)), res)

    return res, mapping, ordered_tokens


def unmask_math_and_decorations(masked_text: str, mapping: Dict[str, str]) -> Tuple[bool, str, Optional[str]]:
    """Restore placeholders back to original mathematical content with strict invariance checks.

    Invariance verification rules:
    1. Rejects alien tokens (any placeholder variant not in the generated mapping, e.g. [MATH_X], MATHX9X).
    2. Rejects missing tokens (tokens present in mapping but absent in text).
    3. Rejects duplicate tokens (any token appearing > 1 time).
    4. Rejects order mismatch (tokens must appear in exact original relative sequence).
    5. Preserves 100% of original formatting and surrounding whitespaces without ad-hoc alterations.
    """
    found_tokens = RE_ANY_PLACEHOLDER.findall(masked_text)

    if not mapping:
        if found_tokens:
            return False, masked_text, f"alien_placeholder_detected:{found_tokens}"
        return True, masked_text, None

    expected_tokens = list(mapping.keys())

    # 1. Check alien tokens
    alien_tokens = [tok for tok in found_tokens if tok not in mapping]
    if alien_tokens:
        return False, masked_text, f"alien_placeholder_detected:{alien_tokens}"

    # 2. Check missing tokens
    missing_tokens = [tok for tok in expected_tokens if tok not in found_tokens]
    if missing_tokens:
        return False, masked_text, f"missing_placeholder:{missing_tokens}"

    # 3. Check duplicate tokens
    if len(found_tokens) != len(set(found_tokens)):
        duplicates = [tok for tok in set(found_tokens) if found_tokens.count(tok) > 1]
        return False, masked_text, f"duplicate_placeholder_detected:{duplicates}"

    # 4. Check exact sequential order matching
    if found_tokens != expected_tokens:
        return False, masked_text, f"placeholder_order_mismatch:expected_{expected_tokens}_found_{found_tokens}"

    # Restore placeholders exactly
    result = masked_text
    for token, original in mapping.items():
        result = result.replace(token, original)

    # Final check: make sure no alien or malformed tokens linger in the restored text
    remaining_aliens = RE_ANY_PLACEHOLDER.findall(result)
    if remaining_aliens:
        return False, result, f"alien_placeholder_detected:{remaining_aliens}"

    return True, result, None
