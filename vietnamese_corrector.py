"""Stage 2: Vietnamese Pretrained Model OCR & Tone Correction Module.

Uses bmd1905/vietnamese-correction-v2 (fine-tuned BARTpho-syllable) with:
1. Math Masking: Protects 100% LaTeX formulas, markdown assets, and exam labels via placeholders.
2. Invariance Verification: Rejects modification if any placeholder is lost or altered.
3. Micro-Batching: Efficient parallel inference on CPU or GPU.
4. Strict stage boundary: any inference or invariant failure aborts the run.
"""
import copy
import difflib
import re
import sys
import time
import unicodedata
from typing import Dict, List, Tuple, Any, Optional

sys.dont_write_bytecode = True
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


# --- 1. MATH MASKING & INVARIANCE PRESERVATION ---

# Regex patterns for content that MUST NEVER be altered by the language model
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


def conservative_word_edit(original: str, proposed: str) -> str:
    """Accept spelling repairs, not unrelated word substitutions."""
    if loses_vietnamese_marks(original, proposed):
        return original
    if original == proposed or not original.isalpha() or not proposed.isalpha():
        return proposed
    def fold(word):
        normalized = unicodedata.normalize('NFKD', word.casefold())
        return ''.join(c for c in normalized if not unicodedata.combining(c)).replace('đ', 'd')
    if difflib.SequenceMatcher(None, fold(original), fold(proposed)).ratio() < 0.45:
        return original
    return proposed


def align_segment(orig_seg: str, cand_seg: str) -> str:
    """Align and inject corrected words into a segment between placeholders, preserving whitespace."""
    orig_matches = list(re.finditer(r'[a-zA-ZÀ-ỹ0-9]+', orig_seg))
    cand_matches = list(re.finditer(r'[a-zA-ZÀ-ỹ0-9]+', cand_seg))
    orig_words = [m.group(0) for m in orig_matches]
    cand_words = [m.group(0) for m in cand_matches]

    if not orig_words:
        return cand_seg if cand_seg.strip() else orig_seg
    if not cand_words:
        return orig_seg

    sm = difflib.SequenceMatcher(None, orig_words, cand_words)
    res = []
    last_orig_end = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for i, j in zip(range(i1, i2), range(j1, j2)):
                m_orig = orig_matches[i]
                res.append(orig_seg[last_orig_end:m_orig.start()])
                res.append(cand_words[j])
                last_orig_end = m_orig.end()
        elif tag == 'replace':
            m_orig_start = orig_matches[i1]
            m_orig_end = orig_matches[i2 - 1]
            res.append(orig_seg[last_orig_end:m_orig_start.start()])
            if i2 - i1 == j2 - j1:
                res.append(' '.join(
                    conservative_word_edit(a, b)
                    for a, b in zip(orig_words[i1:i2], cand_words[j1:j2])
                ))
            else:
                old_group = orig_seg[m_orig_start.start():m_orig_end.end()]
                new_group = cand_seg[cand_matches[j1].start():cand_matches[j2 - 1].end()]
                res.append(new_group if safe_spacing_repair(old_group, new_group) else old_group)
            last_orig_end = m_orig_end.end()
        elif tag == 'delete':
            m_orig_start = orig_matches[i1]
            m_orig_end = orig_matches[i2 - 1]
            res.append(orig_seg[last_orig_end:m_orig_start.start()])
            res.append(orig_seg[m_orig_start.start():m_orig_end.end()])
            last_orig_end = m_orig_end.end()
        elif tag == 'insert':
            pass
    res.append(orig_seg[last_orig_end:])
    return ''.join(res)


def align_and_inject_words(masked_orig: str, cand_contract: str) -> Tuple[bool, str, Optional[str]]:
    """Inject corrected Vietnamese words back into original masked text preserving 100% exact whitespace, tabs, and newlines."""
    orig_placeholders = re.findall(r'\[MATH_\d+\]', masked_orig)
    cand_placeholders = re.findall(r'\[MATH_\d+\]', cand_contract)

    if orig_placeholders != cand_placeholders:
        return False, masked_orig, f"placeholder_sequence_mismatch:expected_{orig_placeholders}_found_{cand_placeholders}"

    orig_tokens = re.findall(r'(\[MATH_[^\]\s]*\]|[a-zA-ZÀ-ỹ0-9]+)', masked_orig)
    corr_tokens = re.findall(r'(\[MATH_[^\]\s]*\]|[a-zA-ZÀ-ỹ0-9]+)', cand_contract)

    # 1. Fast path: exact 1-to-1 token length matching
    if len(orig_tokens) == len(corr_tokens):
        is_exact_1to1 = True
        for o, c in zip(orig_tokens, corr_tokens):
            if (o.startswith('[MATH_') or c.startswith('[MATH_')) and o != c:
                is_exact_1to1 = False
                break

        if is_exact_1to1:
            res = []
            last_idx = 0
            token_idx = 0
            for m in re.finditer(r'(\[MATH_[^\]\s]*\]|[a-zA-ZÀ-ỹ0-9]+)', masked_orig):
                res.append(masked_orig[last_idx:m.start()])
                res.append(conservative_word_edit(m.group(0), corr_tokens[token_idx]))
                last_idx = m.end()
                token_idx += 1
            res.append(masked_orig[last_idx:])
            return True, "".join(res), None

    # 2. Segment-based alignment anchored by exact placeholders
    orig_segments = re.split(r'(\[MATH_\d+\])', masked_orig)
    cand_segments = re.split(r'(\[MATH_\d+\])', cand_contract)
    if len(orig_segments) != len(cand_segments):
        return False, masked_orig, "placeholder_segment_count_mismatch"

    res = []
    for i in range(len(orig_segments)):
        if i % 2 == 1:
            res.append(orig_segments[i])
        else:
            res.append(align_segment(orig_segments[i], cand_segments[i]))
    return True, "".join(res), None


def retry_prose_between_placeholders(masked_orig: str, infer_segment) -> str:
    """Re-infer prose only; protected tokens never enter the retry model input."""
    pieces = re.split(r'(\[MATH_\d+\])', masked_orig)
    repaired = []
    for piece in pieces:
        if re.fullmatch(r'\[MATH_\d+\]', piece):
            repaired.append(piece)
        elif piece.strip() and has_vietnamese_words(piece):
            proposed = infer_segment(piece)
            if not isinstance(proposed, str) or not proposed.strip():
                raise ValueError('Stage 2 prose retry returned empty output')
            if RE_ANY_PLACEHOLDER.search(proposed):
                raise ValueError('Stage 2 prose retry invented a placeholder')
            repaired.append(proposed)
        else:
            repaired.append(piece)
    return ''.join(repaired)


def split_for_model_limit(text: str, tokenizer, max_length: int) -> List[str]:
    """Split long text at protected-token or whitespace boundaries, losslessly."""
    masked, mapping, _ = mask_math_and_decorations(text)

    def token_count(piece):
        model_piece = re.sub(r'\[MATH_(\d+)\]', r'MATHX\1X', piece)
        return len(tokenizer.encode(model_piece, add_special_tokens=True))

    if token_count(masked) <= max_length:
        return [text]
    # Leave room for tokenizer boundary effects after each piece is remasked.
    target = max_length - 16
    if target < 32:
        raise ValueError('Stage 2 token limit too small to split safely')
    units = [part for part in re.split(r'(\[MATH_\d+\]|\s+)', masked) if part]
    pieces = []
    current = ''
    for unit in units:
        if token_count(current + unit) <= target:
            current += unit
            continue
        if not current or token_count(unit) > target:
            raise ValueError('Stage 2 has an indivisible segment over the token limit')
        pieces.append(current)
        current = unit
    if current:
        pieces.append(current)
    restored = []
    for piece in pieces:
        for token, original in mapping.items():
            piece = piece.replace(token, original)
        restored.append(piece)
    if ''.join(restored) != text:
        raise ValueError('Stage 2 split did not preserve source text')
    return restored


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


# --- 2. PRETRAINED VIETNAMESE MODEL INFERENCE ENGINE ---

_CORRECTOR_INSTANCE = None


LATEX_COMMANDS_MATH = {
    'frac', 'sqrt', 'left', 'right', 'pi', 'alpha', 'beta', 'gamma', 'delta', 'theta', 'lambda',
    'begin', 'end', 'widehat', 'cdot', 'int', 'limits', 'sum', 'infty', 'mathbb', 'mathbf',
    'cap', 'cup', 'in', 'subset', 'Leftrightarrow', 'Rightarrow', 'quad', 'text', 'prime',
    'partial', 'times', 'div', 'pm', 'mp', 'to', 'le', 'ge', 'leq', 'geq', 'neq', 'approx',
    'sin', 'cos', 'tan', 'cot', 'log', 'ln', 'lim', 'exp', 'deg', 'rad', 'det', 'dim', 'min', 'max',
    'cases', 'aligned', 'array', 'matrix', 'pmatrix', 'bmatrix', 'vmatrix', 'overline', 'underline',
    'vec', 'overrightarrow', 'sim', 'cong', 'parallel', 'perp', 'bot'
}

COMMON_VN_UNACCENTED = {
    'cho', 'ham', 'so', 'la', 'tap', 'nghiem', 'cua', 'phuong', 'trinh', 'trong', 'khong', 'gian',
    'mat', 'phang', 'khoang', 'cach', 'goc', 'dien', 'tich', 'the', 'tich', 'do', 'dai', 'diem',
    'duong', 'thang', 'biet', 'tim', 'tinh', 'gia', 'tri', 'lon', 'nhat', 'nho', 'dong', 'bien',
    'nghich', 'cuc', 'dai', 'tieu', 'menh', 'de', 'dung', 'sai', 'cau', 'hoi', 'chon', 'dap', 'an',
    'loi', 'giai', 'ta', 'co', 'suy', 'ra', 'khi', 'voi', 'huong', 'dan', 'thoa', 'man', 'tong',
    'hieu', 'tich', 'thuong', 'hai', 'ba', 'bon', 'nam', 'sau', 'bay', 'tam', 'chin', 'muoi',
    'hinh', 'chóp', 'lang', 'tru', 'tam', 'giac', 'tu', 'dien', 'vuong', 'deu', 'can', 'tron',
    'cau', 'toa', 'do', 'vecto', 'he', 'truc', 'thuc', 'ao', 'phuc', 'nguyen'
}

RE_VN_ACCENT = re.compile(r'[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐðů]')


def has_vietnamese_words(text_masked: str) -> bool:
    """Return True if the text contains actual Vietnamese natural language words outside placeholders.
    
    Excludes pure math formulas, LaTeX macros, and single-letter math variables.
    """
    stripped = RE_ANY_PLACEHOLDER.sub('', text_masked)
    stripped_clean = re.sub(r'\\[a-zA-Z]+', ' ', stripped)
    if RE_VN_ACCENT.search(stripped_clean):
        return True
    words = re.findall(r'[a-zA-Z]{2,}', stripped_clean)
    for w in words:
        w_lower = w.lower()
        if w_lower in LATEX_COMMANDS_MATH:
            continue
        if w_lower in COMMON_VN_UNACCENTED:
            return True
        if len(w) >= 3 and w_lower not in {'usd', 'vnd', 'max', 'min', 'lim', 'log', 'sin', 'cos', 'tan'}:
            return True
    return False


class VietnameseCorrector:
    """Manages loading and batch inference for bmd1905/vietnamese-correction-v2."""

    def __init__(self, model_name: str = "bmd1905/vietnamese-correction-v2", device: str = "auto"):
        self.model_name = model_name
        self.requested_device = device
        self.device = 'cpu'
        self.device_events = []
        self.tokenizer = None
        self.model = None
        self.available = False
        self.init_error = None
        self.last_raw_outputs = []
        self.last_devices = []
        self._load_model()

    def _load_model(self):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            if self.requested_device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA requested for Stage 2 but unavailable')
            if self.requested_device in ('auto', 'cuda') and torch.cuda.is_available():
                self.model = self.model.to('cuda')
                self.device = 'cuda'
                self.device_events.append('cuda_model_loaded')
            else:
                self.model = self.model.to('cpu')
                self.device_events.append('cpu_selected')
            self.model.eval()
            self.available = True
        except Exception as e:
            self.init_error = f"{type(e).__name__}: {str(e)}"
            raise RuntimeError(f'Stage 2 model initialization failed: {self.init_error}') from e

    def _correct_atomic_batch(self, texts: List[str], batch_size: int = 8, max_length: int = 512) -> List[Tuple[str, bool, Optional[str]]]:
        """Process a list of single-paragraph texts in token-length-bucketed micro-batches with math masking and invariance checks."""
        import torch

        if not texts:
            return []

        # Bucket by actual tokenizer length. OCR formula density makes word counts
        # a poor proxy for padding and can hide an input over the model limit.
        prepared = []
        for idx, t in enumerate(texts):
            masked, mapping, _ = mask_math_and_decorations(t or '')
            skip = not t or not t.strip() or not has_vietnamese_words(masked)
            model_text = re.sub(r'\[MATH_(\d+)\]', r'MATHX\1X', masked) if not skip else ''
            token_count = len(self.tokenizer.encode(model_text, add_special_tokens=True)) if model_text else 0
            prepared.append((idx, t, token_count, masked, mapping, model_text, skip))
        prepared.sort(key=lambda row: row[2])

        ordered_results = []
        atomic_raw_outputs = [None] * len(texts)
        total_batches = (len(prepared) + batch_size - 1) // batch_size
        for batch_num in range(total_batches):
            batch_slice = prepared[batch_num * batch_size : (batch_num + 1) * batch_size]
            batch_indices = [item[0] for item in batch_slice]
            batch_raw = [item[1] for item in batch_slice]
            batch_masked = [item[5] for item in batch_slice]
            batch_masked_orig = [item[3] for item in batch_slice]
            batch_mappings = [item[4] for item in batch_slice]
            skip_flags = [item[6] for item in batch_slice]

            try:
                valid_indices = [idx for idx, skip in enumerate(skip_flags) if not skip]
                valid_inputs = [batch_masked[idx] for idx in valid_indices]

                if valid_inputs:
                    too_long = [batch_indices[idx] for idx in valid_indices
                                if batch_slice[idx][2] > max_length]
                    if too_long:
                        raise ValueError(f'Stage 2 input exceeds {max_length} tokens at items {too_long}')
                    inputs = self.tokenizer(
                        valid_inputs,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # Dynamic generation limit based on input token length instead of fixed 512
                    max_in_tokens = int(inputs['input_ids'].shape[1])
                    dynamic_max_length = min(max_length, max(64, int(max_in_tokens * 1.3) + 32))

                    with torch.inference_mode():
                        generated = self.model.generate(
                            **inputs,
                            max_length=dynamic_max_length,
                            num_beams=1,
                            do_sample=False
                        )

                    decoded = [
                        self.tokenizer.decode(g, skip_special_tokens=True)
                        for g in generated
                    ]
                else:
                    decoded = []

                dec_idx = 0
                for idx, t_raw in enumerate(batch_raw):
                    orig_pos = batch_indices[idx]
                    if skip_flags[idx]:
                        ordered_results.append((orig_pos, (t_raw, True, None)))
                        continue

                    cand_decoded = decoded[dec_idx]
                    dec_idx += 1
                    raw_attempts = {'initial': cand_decoded, 'prose_retry': []}
                    mapping = batch_mappings[idx]
                    t_masked_orig = batch_masked_orig[idx]

                    # Clean redundant punctuation after tokens
                    for tok_contract, orig_val in mapping.items():
                        if orig_val.endswith(('.', ':', ')', '?')):
                            m_idx = re.search(r'\d+', tok_contract).group(0)
                            cand_decoded = re.sub(rf'\(*\[*(?:M\.?A\.?[TC]?\.?H?|A\.?T\.?H)[_,\s]*X?{m_idx}X?\]*\)*[.,]+', f'MATHX{m_idx}X', cand_decoded, flags=re.IGNORECASE)

                    # Restore safe tokens back to contract tokens [MATH_k]
                    cand_contract = RE_RESTORE_PLACEHOLDER.sub(r'[MATH_\1]', cand_decoded)

                    # Align and inject corrected words back into original structure
                    ok_align, aligned_text, align_err = align_and_inject_words(t_masked_orig, cand_contract)
                    if not ok_align and align_err and align_err.startswith('placeholder_sequence_mismatch:'):
                        def infer_prose(segment):
                            retry_inputs = self.tokenizer(
                                [segment], return_tensors='pt', padding=True,
                                truncation=False)
                            if int(retry_inputs['input_ids'].shape[1]) > max_length:
                                raise ValueError('Stage 2 prose retry exceeds token limit')
                            retry_inputs = {k: v.to(self.device) for k, v in retry_inputs.items()}
                            retry_max_length = min(
                                max_length,
                                max(64, int(retry_inputs['input_ids'].shape[1] * 1.3) + 32))
                            with torch.inference_mode():
                                retry_output = self.model.generate(
                                    **retry_inputs, max_length=retry_max_length,
                                    num_beams=1, do_sample=False)
                            retry_raw = self.tokenizer.decode(retry_output[0], skip_special_tokens=True)
                            raw_attempts['prose_retry'].append(retry_raw)
                            return retry_raw

                        cand_contract = retry_prose_between_placeholders(
                            t_masked_orig, infer_prose)
                        ok_align, aligned_text, align_err = align_and_inject_words(
                            t_masked_orig, cand_contract)
                    if not ok_align:
                        raise ValueError(f'Stage 2 placeholder mismatch at item {orig_pos}: {align_err}')

                    # Verify placeholders and numbers
                    ok, unmasked_text, err = unmask_math_and_decorations(aligned_text, mapping)
                    if ok and numeric_token_positions(t_raw) != numeric_token_positions(unmasked_text):
                        raise ValueError('Stage 2 numeric value or position mismatch')
                    elif ok:
                        atomic_raw_outputs[orig_pos] = raw_attempts
                        ordered_results.append((orig_pos, (unmasked_text, True, None)))
                    else:
                        raise ValueError(f'Stage 2 placeholder mismatch at item {orig_pos}: {err}')

            except Exception as batch_err:
                raise RuntimeError(f'Stage 2 bucket batch {batch_num} failed: {batch_err}') from batch_err

        ordered_results.sort(key=lambda x: x[0])
        self.last_atomic_raw_outputs = atomic_raw_outputs
        return [r[1] for r in ordered_results]

    def correct_batch(self, texts: List[str], batch_size: int = 8, max_length: int = 512) -> List[Tuple[str, bool, Optional[str]]]:
        """Process a list of texts in mini-batches with safe boundary segmentation, math masking, and invariance checks.
        
        Returns:
            List of (corrected_text, is_applied, error_note)
        """
        self.last_raw_outputs = [None] * len(texts)
        self.last_devices = ['not_used'] * len(texts)
        if not self.available:
            raise RuntimeError('Stage 2 model unavailable')

        # Split paragraphs and over-limit segments without truncating model input.
        expanded_items = []
        text_mapping = []
        for t in texts:
            parts = re.split(r'(\n{2,})', t or '')
            reconstruction = []
            for part_idx, part in enumerate(parts):
                if part_idx % 2:
                    reconstruction.append(('literal', part))
                else:
                    for segment in split_for_model_limit(part, self.tokenizer, max_length):
                        reconstruction.append(('item', len(expanded_items)))
                        expanded_items.append(segment)
            text_mapping.append(reconstruction)

        # Process atomic segments in micro-batches
        atomic_results = self._correct_atomic_batch(expanded_items, batch_size=batch_size, max_length=max_length)

        # Merge back along safe paragraph boundaries and verify overall invariant
        results = []
        field_raw_outputs = []
        for orig_idx, reconstruction in enumerate(text_mapping):
            t_orig = texts[orig_idx]
            pieces = []
            raw_segments = []
            for kind, value in reconstruction:
                if kind == 'literal':
                    pieces.append(value)
                    continue
                corr_text, applied, err = atomic_results[value]
                if not applied:
                    raise ValueError(f'Stage 2 segment failed: {err}')
                pieces.append(corr_text)
                raw_segments.append(self.last_atomic_raw_outputs[value])
            merged_text = ''.join(pieces)
            if numeric_token_positions(t_orig or '') != numeric_token_positions(merged_text):
                raise ValueError(f'Stage 2 numeric value or position mismatch on field {orig_idx}')
            results.append((merged_text, True, None))
            field_raw_outputs.append(raw_segments)

        self.last_raw_outputs = field_raw_outputs
        self.last_devices = [self.device] * len(results)
        return results

def get_corrector(model_name: str = "bmd1905/vietnamese-correction-v2", device: str = "auto") -> VietnameseCorrector:
    global _CORRECTOR_INSTANCE
    if _CORRECTOR_INSTANCE is None or _CORRECTOR_INSTANCE.model_name != model_name or _CORRECTOR_INSTANCE.requested_device != device:
        _CORRECTOR_INSTANCE = VietnameseCorrector(model_name, device)
    return _CORRECTOR_INSTANCE


def release_corrector() -> None:
    """Free ViT5 GPU memory before Ollama loads Qwen for Stage 3."""
    global _CORRECTOR_INSTANCE
    corrector = _CORRECTOR_INSTANCE
    _CORRECTOR_INSTANCE = None
    if corrector is None:
        return
    used_cuda = corrector.device == 'cuda'
    corrector.model = None
    del corrector
    if used_cuda:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


# --- 3. STAGE 2 ORCHESTRATION FUNCTION ---

def correct_questions_stage2(
    questions: List[Dict[str, Any]],
    model_name: str = "bmd1905/vietnamese-correction-v2",
    device: str = "auto",
    batch_size: int = 8,
    profiler: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply every field with ViT5 or raise before Stage 3 can start."""
    if batch_size < 1:
        raise ValueError('Stage 2 batch size must be positive')
    started = time.perf_counter()
    corrector = get_corrector(model_name, device)
    fields = []
    for q_index, q in enumerate(questions):
        q.setdefault('snapshots', {})['stage1_mineru'] = {
            'question': q.get('question', ''),
            'choices': copy.deepcopy(q.get('choices', {})),
            'statements': copy.deepcopy(q.get('statements', [])),
            'solution': q.get('solution', '') or '',
            'raw_blocks': copy.deepcopy(q.get('provenance', {}).get('block_ids', {})),
            'spans': copy.deepcopy(q.get('provenance', {}).get('spans', [])),
        }
        q.setdefault('diffs', {})
        from Extraction_pipeline.source_fidelity import prepare_question_from_pdf
        prepare_question_from_pdf(q)
        fields.append((q_index, 'question', None, q.get('question', '')))
        fields.extend((q_index, 'choices', key, value) for key, value in q.get('choices', {}).items())
        fields.extend((q_index, 'statements', st.get('key'), st.get('text', '')) for st in q.get('statements', []))
        if q.get('solution'):
            fields.append((q_index, 'solution', None, q['solution']))

    outputs = corrector.correct_batch([row[3] for row in fields], batch_size=batch_size)
    if len(outputs) != len(fields) or any(not applied for _, applied, _ in outputs):
        raise RuntimeError('Stage 2 returned incomplete field results')

    per_question = [[] for _ in questions]
    for index, ((q_index, kind, key, before), (after, _, _)) in enumerate(zip(fields, outputs)):
        per_question[q_index].append((kind, key, before, after, index))

    total_masked = 0
    for q_index, q in enumerate(questions):
        diffs = {'question': {}, 'choices': {}, 'statements': {}, 'solution': {}}
        raw_outputs = []
        field_devices = []
        masked_count = 0
        for kind, key, before, after, index in per_question[q_index]:
            masked_count += len(mask_math_and_decorations(before)[2])
            raw_outputs.append(corrector.last_raw_outputs[index])
            field_devices.append(corrector.last_devices[index])
            delta = {'before': before, 'after': after, 'changed': before != after}
            if kind == 'question':
                q['question'] = after
                diffs['question'] = delta
            elif kind == 'solution':
                q['solution'] = after
                diffs['solution'] = delta
            elif kind == 'choices':
                q['choices'][key] = after
                diffs['choices'][key] = delta
            else:
                for st in q['statements']:
                    if st.get('key') == key:
                        st['text'] = after
                        break
                diffs['statements'][key] = delta
        total_masked += masked_count
        q['snapshots']['stage2_vietnamese'] = {
            'status': 'applied', 'model': model_name, 'device': corrector.device,
            'requested_device': device, 'question': q.get('question', ''),
            'choices': copy.deepcopy(q.get('choices', {})),
            'statements': copy.deepcopy(q.get('statements', [])),
            'solution': q.get('solution', '') or '',
            'masked_tokens_count': masked_count,
            'raw_outputs': raw_outputs, 'field_devices': field_devices,
            'error_notes': None,
        }
        q['diffs']['stage1_to_stage2'] = diffs
    return questions, {
        'model': model_name, 'device': corrector.device,
        'requested_device': device, 'device_events': corrector.device_events,
        'batch_size': batch_size, 'status': 'completed',
        'total_questions': len(questions), 'applied_count': len(questions),
        'failed_count': 0, 'total_math_tokens_masked': total_masked,
        'bucketing_strategy': 'token_length_sorted',
        'execution_time_seconds': round(time.perf_counter() - started, 3),
    }
