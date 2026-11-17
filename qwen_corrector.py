"""Qwen Vietnamese typo correction, classification, and read-only quality checks."""
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from base64 import b64encode
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
import unicodedata
from typing import Dict, List, Tuple, Any, Set, Optional
from Extraction_pipeline.latex_sanitizer import PROJECT_METADATA_TOPICS, BLOOM_MAP
from Extraction_pipeline.classification_rules import COGNITIVE_LEVEL_RULES
from Extraction_pipeline.content_evidence import (TOPIC_DEFINITIONS, explicit_topic,
    cross_field_issues, topic_from_question)
from Extraction_pipeline.source_fidelity import align_prose_to_pdf, repair_visible_prose, native_plain_stem
from Extraction_pipeline.text_protection import (
    mask_math_and_decorations, loses_vietnamese_marks, safe_spacing_repair,
)

DEFAULT_QWEN_MODEL = 'qwen3.5:4b'

try:
    from Extraction_pipeline.latex_sanitizer import latex_issues
    from Extraction_pipeline.answer_resolver import (
        extract_mc_from_solution,
        extract_tf_from_solution,
        extract_short_from_solution
    )
except ImportError:
    from latex_sanitizer import latex_issues
    from answer_resolver import (
        extract_mc_from_solution,
        extract_tf_from_solution,
        extract_short_from_solution
    )


# --- 1. SCHEMA DEFINITIONS PER QUESTION TYPE ---

SCHEMA_MULTIPLE_CHOICE = {
    "type": "object",
    "properties": {
        "corrected_question": {"type": "string"},
        "corrected_choices": {
            "type": "object",
            "properties": {
                "A": {"type": "string"},
                "B": {"type": "string"},
                "C": {"type": "string"},
                "D": {"type": "string"}
            },
            "required": ["A", "B", "C", "D"],
            "additionalProperties": False
        },
        "corrected_solution": {"type": "string"},
        "topic": {"type": "string", "enum": PROJECT_METADATA_TOPICS},
        "cognitive_level": {"type": "string", "enum": list(BLOOM_MAP.values())},
        "needs_review": {"type": "boolean"},
        "correction_notes": {"type": "string"}
    },
    "required": [
        "corrected_question", "corrected_choices", "corrected_solution",
        "topic", "cognitive_level",
        "needs_review", "correction_notes"
    ],
    "additionalProperties": False
}

SCHEMA_TRUE_FALSE = {
    "type": "object",
    "properties": {
        "corrected_question": {"type": "string"},
        "corrected_statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "enum": ["a", "b", "c", "d"]},
                    "text": {"type": "string"}
                },
                "required": ["key", "text"],
                "additionalProperties": False
            },
            "minItems": 4,
            "maxItems": 4
        },
        "corrected_solution": {"type": "string"},
        "topic": {"type": "string", "enum": PROJECT_METADATA_TOPICS},
        "cognitive_level": {"type": "string", "enum": list(BLOOM_MAP.values())},
        "needs_review": {"type": "boolean"},
        "correction_notes": {"type": "string"}
    },
    "required": [
        "corrected_question", "corrected_statements", "corrected_solution",
        "topic", "cognitive_level",
        "needs_review", "correction_notes"
    ],
    "additionalProperties": False
}

SCHEMA_SHORT_ANSWER = {
    "type": "object",
    "properties": {
        "corrected_question": {"type": "string"},
        "corrected_solution": {"type": "string"},
        "topic": {"type": "string", "enum": PROJECT_METADATA_TOPICS},
        "cognitive_level": {"type": "string", "enum": list(BLOOM_MAP.values())},
        "needs_review": {"type": "boolean"},
        "correction_notes": {"type": "string"}
    },
    "required": [
        "corrected_question", "corrected_solution",
        "topic", "cognitive_level",
        "needs_review", "correction_notes"
    ],
    "additionalProperties": False
}

SCHEMA_SOLUTION_CHUNK = {
    "type": "object",
    "properties": {
        "corrected_chunk_solution": {"type": "string"},
        "needs_review": {"type": "boolean"},
        "correction_notes": {"type": "string"}
    },
    "required": ["corrected_chunk_solution", "needs_review", "correction_notes"],
    "additionalProperties": False
}



SCHEMA_STEM_MULTIPLE_CHOICE = {
    "type": "object",
    "properties": {
        "corrected_question": {"type": "string"},
        "corrected_choices": {
            "type": "object",
            "properties": {
                "A": {"type": "string"},
                "B": {"type": "string"},
                "C": {"type": "string"},
                "D": {"type": "string"}
            },
            "required": ["A", "B", "C", "D"],
            "additionalProperties": False
        },
        "topic": {"type": "string", "enum": PROJECT_METADATA_TOPICS},
        "cognitive_level": {"type": "string", "enum": list(BLOOM_MAP.values())},
        "needs_review": {"type": "boolean"},
        "correction_notes": {"type": "string"}
    },
    "required": [
        "corrected_question", "corrected_choices",
        "topic", "cognitive_level",
        "needs_review", "correction_notes"
    ],
    "additionalProperties": False
}

SCHEMA_STEM_TRUE_FALSE = {
    "type": "object",
    "properties": {
        "corrected_question": {"type": "string"},
        "corrected_statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "enum": ["a", "b", "c", "d"]},
                    "text": {"type": "string"}
                },
                "required": ["key", "text"],
                "additionalProperties": False
            },
            "minItems": 4,
            "maxItems": 4
        },
        "topic": {"type": "string", "enum": PROJECT_METADATA_TOPICS},
        "cognitive_level": {"type": "string", "enum": list(BLOOM_MAP.values())},
        "needs_review": {"type": "boolean"},
        "correction_notes": {"type": "string"}
    },
    "required": [
        "corrected_question", "corrected_statements",
        "topic", "cognitive_level",
        "needs_review", "correction_notes"
    ],
    "additionalProperties": False
}

SCHEMA_STEM_SHORT_ANSWER = {
    "type": "object",
    "properties": {
        "corrected_question": {"type": "string"},
        "topic": {"type": "string", "enum": PROJECT_METADATA_TOPICS},
        "cognitive_level": {"type": "string", "enum": list(BLOOM_MAP.values())},
        "needs_review": {"type": "boolean"},
        "correction_notes": {"type": "string"}
    },
    "required": [
        "corrected_question",
        "topic", "cognitive_level",
        "needs_review", "correction_notes"
    ],
    "additionalProperties": False
}

CLASSIFICATION_SCHEMA = {
    'type': 'object',
    'properties': {
        'required_skill': {'type': 'string', 'enum': ['recall', 'direct_substitution', 'interpretation', 'multistep_application', 'nonroutine_strategy']},
        'topic': {'type': 'string', 'enum': PROJECT_METADATA_TOPICS},
    },
    'required': ['required_skill', 'topic'],
    'additionalProperties': False,
}

SKILL_LEVELS = {
    'recall': 'Nhận biết', 'direct_substitution': 'Nhận biết',
    'interpretation': 'Thông hiểu', 'multistep_application': 'Vận dụng',
    'nonroutine_strategy': 'Vận dụng cao',
}


def normalize_classification(result):
    """Resolve contradictory labels using the model's explicit operation class."""
    if not isinstance(result, dict):
        return result
    result = dict(result)
    if result.get('required_skill') in SKILL_LEVELS:
        result['cognitive_level'] = SKILL_LEVELS[result['required_skill']]
    return result


def build_classification_prompt(question):
    """Classify the mathematical work, separately from proofreading."""
    expected_topic = topic_from_question(question)
    solution = question.get('solution', '')
    if len(solution) > 600:
        solution = solution[:300] + '\n[trích đầu/cuối lời giải]\n' + solution[-300:]
    payload = {
        'topic_definitions': TOPIC_DEFINITIONS,
        'cognitive_level_rules': COGNITIVE_LEVEL_RULES,
        'explicit_stem_topic': expected_topic,
        'type': question.get('type'),
        'question': question.get('question', ''),
        'choices_or_statements': (question.get('statements') if question.get('type') == 'true_false'
                                  else question.get('choices', {})),
        'solution': solution,
    }
    return (
        'Bạn chỉ PHÂN LOẠI độ khó nhận thức của bài Toán, không hiệu đính OCR. '
        'Đọc yêu cầu trong đề và các thao tác toán học thực sự cần làm; bỏ qua lỗi chữ OCR. '
        'Trả JSON chỉ gồm required_skill (mã thao tác khó nhất) và topic. '
        'Mã: recall=nhớ/nhận ra hoặc đọc trực tiếp dữ kiện rõ; '
        'direct_substitution=thay trực tiếp vào công thức cơ bản; '
        'interpretation=giải thích, diễn giải hoặc biến đổi quen thuộc; '
        'multistep_application=chọn phương pháp quen thuộc cho bối cảnh cụ thể, lập mô hình hoặc phối hợp nhiều kiến thức; '
        'nonroutine_strategy=chiến lược không trực tiếp, cấu trúc ẩn hoặc nhiều ràng buộc phức tạp. '
        'Hai mã đầu là Nhận biết, ba mã sau lần lượt Thông hiểu, Vận dụng, Vận dụng cao.\n'
        'Không suy ra mức từ một từ khóa, phép toán, số bước giải, độ dài lời giải hoặc dạng câu. '
        'Đọc toàn bộ dữ kiện và xác định thao tác giải thực sự cần thiết. '
        'Chọn topic theo trọng tâm kiến thức của câu, không theo kỹ thuật phụ trong lời giải. '
        'Câu đúng-sai: đọc ĐỦ a,b,c,d; chọn thao tác khó nhất trong bốn ý. '
        'Lời giải chỉ là tham khảo: phân loại yêu cầu ĐỀ, không đánh giá đáp án đúng sai. '
        'Cấu trúc tài liệu tham khảo: 12+4+6=22 câu, 34 lệnh hỏi. '
        'Không ép tỷ lệ nhãn hoặc gán mức theo số câu, phần thi, chuyên đề.\n'
        f'DỮ LIỆU BÀI TOÁN:\n{json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}'
    )


def minimum_bloom_from_evidence(question):
    """Arithmetic syntax and question format cannot establish a Bloom floor."""
    return None, None


def fused_labels(candidate):
    if not isinstance(candidate, dict):
        return None
    topic, level = (candidate.get(k) for k in ('topic', 'cognitive_level'))
    if topic in PROJECT_METADATA_TOPICS and level in BLOOM_MAP.values():
        return {'topic': topic, 'bloom': level}
    return None


def _fold_prose(word):
    normalized = unicodedata.normalize('NFKD', word.casefold()).replace('đ', 'd')
    return ''.join(char for char in normalized if not unicodedata.combining(char))


_VIETNAMESE_LETTERS = set(
    'abcdefghijklmnopqrstuvwxyz'
    'àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệ'
    'ìíỉĩịòóỏõọôồốổỗộơờớởỡợ'
    'ùúủũụưừứửữựỳýỷỹỵ'
)


def _has_foreign_diacritic(word):
    return any(char.casefold() not in _VIETNAMESE_LETTERS for char in word)


def _split_native_compound(native_word, damaged_words):
    """Restore spaces lost in a PDF text layer when OCR kept the word count."""
    if (len(damaged_words) not in (2, 3) or len(native_word) < len(damaged_words) * 2 or
            (len(damaged_words) == 3 and not all(len(word) == 1
                                                  for word in damaged_words[:2]))):
        return None
    best = None
    cuts = ((cut,) for cut in range(2, len(native_word) - 1)) if len(damaged_words) == 2 else (
        (first, second)
        for first in range(2, len(native_word) - 3)
        for second in range(first + 2, len(native_word) - 1))
    for boundaries in cuts:
        positions = (0,) + boundaries + (len(native_word),)
        parts = [native_word[a:b] for a, b in zip(positions, positions[1:])]
        scores = [SequenceMatcher(None, _fold_prose(old), _fold_prose(new)).ratio()
                  for old, new in zip(damaged_words, parts)]
        if min(scores) >= 0.5:
            score = sum(len(old) * similarity for old, similarity in zip(damaged_words, scores))
            if best is None or score > best[0]:
                best = (score, ' '.join(parts))
    return best[1] if best else None


def _restore_native_spacing(damaged_words, native_words):
    if len(damaged_words) == len(native_words):
        return ' '.join(native_words)
    if len(damaged_words) == len(native_words) + 1:
        for index, word in enumerate(native_words):
            split = _split_native_compound(word, damaged_words[index:index + 2])
            if split:
                return ' '.join(native_words[:index] + [split] + native_words[index + 1:])
    if len(damaged_words) == 3 and len(native_words) == 1:
        return _split_native_compound(native_words[0], damaged_words) or native_words[0]
    return ' '.join(native_words)


def _repair_segment_from_native(segment, native_reference, right_math_word=None):
    """Repair OCR syllables only between matching neighboring PDF words."""
    word_re = re.compile(r'[A-Za-zÀ-ỹ]+')
    # Restore accents in a unique multiword PDF phrase, including PDF words
    # glued together. Preserve source word boundaries and every nonletter.
    native_tokens = word_re.findall(native_reference or '')
    native_letters = ''.join(native_tokens)
    folded_native = _fold_prose(native_letters)
    boundaries = {0}
    position = 0
    for word in native_tokens:
        position += len(word)
        boundaries.add(position)
    source_tokens = list(word_re.finditer(segment))
    accent_edits = {}
    for i in range(len(source_tokens)):
        for size in (3, 2):
            window = source_tokens[i:i+size]
            if len(window) != size:
                continue
            raw = segment[window[0].start():window[-1].end()]
            if not re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:[ \t]+[A-Za-zÀ-ỹ]+)*', raw):
                continue
            letters = ''.join(m[0] for m in window)
            needle = _fold_prose(letters)
            start = folded_native.find(needle)
            if (len(needle) < 8 or start < 0 or folded_native.count(needle) != 1 or
                    start not in boundaries or start+len(needle) not in boundaries):
                continue
            internal = start
            glued = False
            for m in window[:-1]:
                internal += len(m[0])
                glued |= internal not in boundaries
            if not glued:
                continue
            offset = start
            for m in window:
                value = native_letters[offset:offset+len(m[0])]
                offset += len(m[0])
                if len(value) == len(m[0]) and not loses_vietnamese_marks(m[0], value):
                    if m[0].islower(): value = value.lower()
                    accent_edits[(m.start(),m.end())] = value
    for (start,end),value in sorted(accent_edits.items(),reverse=True):
        segment = segment[:start]+value+segment[end:]
    # A glued PDF term may be segmented using a syllable independently present
    # elsewhere in that same reference. Require exact flanking anchors and a
    # unique candidate; never split a term using similarity alone.
    ref_words = word_re.findall(native_reference or '')
    vocabulary = {_fold_prose(w) for w in ref_words}
    matches = list(word_re.finditer(segment))
    edits = []
    for i in range(1, len(matches) - 2):
        old = [matches[i][0], matches[i + 1][0]]
        if all(_fold_prose(w) in vocabulary for w in old):
            continue
        options = set()
        for j in range(1, len(ref_words) - 1):
            if (_fold_prose(matches[i - 1][0]) != _fold_prose(ref_words[j - 1]) or
                    _fold_prose(matches[i + 2][0]) != _fold_prose(ref_words[j + 1])):
                continue
            word = ref_words[j]
            for cut in range(2, len(word) - 1):
                parts = [word[:cut], word[cut:]]
                if not any(_fold_prose(p) in vocabulary for p in parts):
                    continue
                if all(SequenceMatcher(None, _fold_prose(a), _fold_prose(b)).ratio() >= .6
                       for a, b in zip(old, parts)):
                    options.add(' '.join(parts))
        if len(options) == 1 and re.fullmatch(r'[A-Za-zÀ-ỹ]+\s+[A-Za-zÀ-ỹ]+',
                segment[matches[i].start():matches[i + 1].end()]):
            edits.append((matches[i].start(), matches[i + 1].end(), options.pop()))
    last = len(segment)
    for start, end, value in reversed(edits):
        if end <= last:
            segment = segment[:start] + value + segment[end:]
            last = start
    source = list(word_re.finditer(segment))
    native_text = re.sub(r'(?i)^\s*Câu\s+\d+\s*[.:]\s*', '', native_reference or '')
    # PDF text extraction commonly joins adjacent syllables. Split only at a
    # syllable already visible in this source segment, leaving the PDF spelling
    # of the remaining suffix intact for source-backed matching.
    visible = {_fold_prose(m.group()) for m in source
               if len(m.group()) >= 3 or
               (len(m.group()) == 2 and _fold_prose(m.group()) != m.group().casefold())}
    def split_glued(match):
        word = match.group()
        folded = _fold_prose(word)
        cuts = [len(part) for part in visible if folded.startswith(part)
                and len(folded) - len(part) >= 3]
        if not cuts:
            return word
        cut = max(cuts)
        return word[:cut] + ' ' + word[cut:]
    native_text = word_re.sub(split_glued, native_text)
    native = list(word_re.finditer(native_text))
    if not source or not native:
        return segment
    old = [m.group() for m in source]
    ref = [m.group() for m in native]
    old_fold = [_fold_prose(w) for w in old]
    ref_fold = [_fold_prose(w) for w in ref]
    native_folded = ''.join(ref_fold)
    candidates = []
    for i in range(len(old)):
        for old_count in range(1, min(7, len(old) - i) + 1):
            before = ''.join(old_fold[i:i + old_count])
            if ((len(before) < 4 and not (old_count == 1 and
                                          _has_foreign_diacritic(old[i]))) or
                    (old_count > 1 and len(old[i + old_count - 1]) == 1 and
                     old[i + old_count - 1].isascii()) or
                    any(w in {'lon', 'nho', 'nhat', 'dung', 'sai', 'khong',
                              'tang', 'giam', 'thieu', 'truoc', 'sau'}
                        for w in old_fold[i:i + old_count])):
                continue
            start, end = source[i].start(), source[i + old_count - 1].end()
            middle = segment[start:end]
            if (not re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:\s+[A-Za-zÀ-ỹ]+)*', middle)
                    or (start and segment[start - 1] == '\\')):
                continue
            for j in range(len(ref)):
                left = i > 0 and j > 0 and old_fold[i - 1] == ref_fold[j - 1]
                # All admissible edits need a nearby matching anchor. Reject
                # impossible windows before seven similarity comparisons.
                possible_right = (i + old_count < len(old) and
                                  old_fold[i + old_count] in ref_fold[j + 1:j + 8])
                possible_suffix = (i > 0 and j > 0 and len(old_fold[i - 1]) >= 3
                                   and ref_fold[j - 1].endswith(old_fold[i - 1]))
                if not (left or possible_right or possible_suffix):
                    continue
                for new_count in range(1, min(7, len(ref) - j) + 1):
                    after = ''.join(ref_fold[j:j + new_count])
                    accent_only = before == after and old_count == new_count and any(
                        old[i + offset] != ref[j + offset] for offset in range(old_count))
                    if ((before == after and not accent_only) or
                            (before != after and before in native_folded) or
                            abs(len(before) - len(after)) > 4):
                        continue
                    if (any(any(a.islower() and b.isupper() for a, b in zip(word, word[1:]))
                            for word in ref[j:j + new_count])
                            or any(word.isupper() and len(word) <= 4 for word in ref[j:j + new_count])):
                        continue
                    right = (i + old_count < len(old) and j + new_count < len(ref)
                             and old_fold[i + old_count] == ref_fold[j + new_count])
                    math_right = (right_math_word and i + old_count == len(old) and
                                  j + new_count < len(ref) and
                                  ref_fold[j + new_count] == _fold_prose(right_math_word))
                    left_suffix = (i > 0 and j > 0 and len(old_fold[i - 1]) >= 3 and
                                   ref_fold[j - 1].endswith(old_fold[i - 1]) and
                                   len(ref_fold[j - 1]) - len(old_fold[i - 1]) <= 3)
                    two_word_context = (old_count == new_count == 1 and
                                        old_fold[i] not in _MEANING_CRITICAL_WORDS and
                                        ((left and i >= 2 and j >= 2 and
                                          old_fold[i - 2] == ref_fold[j - 2]) or
                                         (right and i + 2 < len(old) and j + 2 < len(ref) and
                                          old_fold[i + 2] == ref_fold[j + 2])))
                    if accent_only and not (left and right) and not two_word_context and not (
                            (left or right) and old_count == 1 and
                            _has_foreign_diacritic(old[i])):
                        continue
                    supported_split = ((left or left_suffix) and right and
                                       old_count == new_count + 1 and
                                       any(_split_native_compound(ref[j + offset],
                                                                  old[i + offset:i + offset + 2])
                                           for offset in range(new_count)))
                    if old_count != new_count and (
                            abs(len(before) - len(after)) > 3 or
                            any(len(word) >= 3 and folded in ref_fold
                                for word, folded in zip(old[i:i + old_count],
                                                        old_fold[i:i + old_count])) or
                            any(len(word) > 4 for word in old[i:i + old_count]) or
                            (not supported_split and (
                                sum(not word.isascii() for word in old[i:i + old_count]) > 1 or
                                not any(len(word) <= 2 for word in old[i:i + old_count])))):
                        continue
                    if not (left and (right or math_right)) and not (left_suffix and right and supported_split) and not two_word_context and not (
                            accent_only and (left or right) and old_count == 1 and
                            _has_foreign_diacritic(old[i])):
                        # At a protected math boundary, one word can anchor a
                        # short damaged phrase in the same PDF clause.
                        boundary = (i + old_count == len(old) and left and
                                    i <= 4 and old_count >= 2 and
                                    sum(not word.isascii() for word in old[i:i + old_count]) <= 1 and
                                    any(len(word) <= 2 for word in old[i:i + old_count]))
                        if not boundary:
                            continue
                    anchors = int(left) + int(bool(right or math_right))
                    if any(len(word) == 1 for word in ref[j:j + new_count]) and (
                            old_count != new_count or
                            any(old[i + offset] != ref[j + offset]
                                for offset in range(old_count))):
                        continue
                    similarity = SequenceMatcher(None, before, after).ratio()
                    if similarity < (0.6 if anchors == 2 else 0.74):
                        continue
                    if old_count == new_count and any(
                            SequenceMatcher(None, old_fold[i + offset],
                                            ref_fold[j + offset]).ratio() < 0.4
                            for offset in range(old_count)):
                        continue
                    replacement = _restore_native_spacing(
                        old[i:i + old_count], ref[j:j + new_count])
                    if old_count != new_count and len(replacement.split()) != old_count:
                        continue
                    score = (anchors, similarity, -abs(old_count - new_count),
                             min(old_count, new_count))
                    candidates.append((score, start, end, replacement))
    used = []
    edits = []
    for _, start, end, replacement in sorted(candidates, reverse=True):
        if any(start < used_end and end > used_start for used_start, used_end in used):
            continue
        used.append((start, end))
        edits.append((start, end, replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        segment = segment[:start] + replacement + segment[end:]
    return segment


def _expand_native_initial_fragment(masked, mapping, native_reference):
    """Rejoin an OCR initial split from a PDF word, with nearby prose support."""
    native_words = re.findall(r'[A-Za-zÀ-ỹ]+', native_reference or '')
    pattern = re.compile(r'(\[MATH_\d+\])\s+([A-Za-zÀ-ỹ]{2,})')

    def replace(match):
        initial = mapping.get(match.group(1), '')
        if not re.fullmatch(r'[A-Z]', initial):
            return match.group()
        following = re.findall(r'[A-Za-zÀ-ỹ]+', masked[match.end():])[:3]
        if len(following) < 2:
            return match.group()
        candidates = []
        for index, word in enumerate(native_words[:-2]):
            folded = _fold_prose(word)
            if len(folded) < 4 or folded[0] != initial.lower():
                continue
            if SequenceMatcher(None, _fold_prose(match.group(2)), folded[1:]).ratio() < .75:
                continue
            nearby = native_words[index + 1:index + 4]
            if not any(_fold_prose(old) == _fold_prose(new)
                       for old in following for new in nearby):
                continue
            before = ''.join(_fold_prose(word) for word in following)
            after = ''.join(_fold_prose(word) for word in nearby)
            similarity = SequenceMatcher(None, before, after).ratio()
            if similarity >= .78:
                split = _split_native_compound(word, [initial, match.group(2)])
                if split:
                    candidates.append((similarity, split))
        if not candidates:
            return match.group()
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[0][1] != candidates[1][1] and \
                candidates[0][0] - candidates[1][0] < .05:
            return match.group()
        return candidates[0][1]

    return pattern.sub(replace, masked)


_AXIS_POINT_PATTERN = re.compile(
    r'\btr(?:ục|c)\s+(?P<axis>O[xyz])\s+(?:tại|tai|ti)\s+\$?'
    r'(?P<point>[A-Z])(?P<coordinates>\([^()]{1,40}\))', re.I)


def _restore_pdf_backed_coordinate_axes(source, native_reference):
    """Correct an axis only when the PDF confirms the same point and coordinates."""
    def coordinate_key(value):
        return re.sub(r'\s+', '', value).replace('−', '-').replace('–', '-')

    references = {}
    for match in _AXIS_POINT_PATTERN.finditer(native_reference):
        key = (match.group('point'), coordinate_key(match.group('coordinates')))
        references.setdefault(key, set()).add(match.group('axis'))

    def replace(match):
        key = (match.group('point'), coordinate_key(match.group('coordinates')))
        axes = references.get(key, set())
        if len(axes) != 1:
            return match.group()
        axis = next(iter(axes))
        return (match.group()[:match.start('axis') - match.start()] + axis +
                match.group()[match.end('axis') - match.start():])

    return _AXIS_POINT_PATTERN.sub(replace, source)


def _repair_markdown_table_cells_from_native(source, native_reference):
    """Proofread prose cells while keeping table separators and math verbatim."""
    word_re = re.compile(r'[A-Za-zÀ-ỹ]+')
    native_words = word_re.findall(native_reference)

    def repair_cell(cell):
        value = cell.strip()
        old_words = word_re.findall(value)
        if (len(old_words) < 2 or len(old_words) > 5 or
                not re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:\s+[A-Za-zÀ-ỹ]+)*', value) or
                any(_fold_prose(word) in _MEANING_CRITICAL_WORDS for word in old_words)):
            return cell
        old_fold = ''.join(_fold_prose(word) for word in old_words)
        candidates = {}
        for start in range(len(native_words)):
            for count in range(max(1, len(old_words) - 1), len(old_words) + 1):
                words = native_words[start:start + count]
                if len(words) != count:
                    continue
                new_fold = ''.join(_fold_prose(word) for word in words)
                if abs(len(old_fold) - len(new_fold)) > 3:
                    continue
                similarity = SequenceMatcher(None, old_fold, new_fold).ratio()
                if similarity < .78:
                    continue
                replacement = _restore_native_spacing(old_words, words)
                if len(replacement.split()) != len(old_words):
                    continue
                candidates[replacement] = max(candidates.get(replacement, 0), similarity)
        if not candidates:
            return cell
        ranked = sorted(candidates.items(), key=lambda item: item[1], reverse=True)
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < .06:
            return cell
        replacement = ranked[0][0]
        return cell.replace(value, replacement, 1)

    def repair_row(match):
        row = match.group()
        return '|'.join(repair_cell(cell) for cell in row.split('|'))

    return re.sub(r'(?m)^\s*\|[^\r\n]*\|\s*$', repair_row, source)


def _repair_short_pdf_line(source, native_reference):
    """Recover a short OCR phrase between exact PDF context on both sides."""
    word_re = re.compile(r'[A-Za-zÀ-ỹ]+')
    native_words = word_re.findall(native_reference)
    native_fold = ''.join(_fold_prose(word) for word in native_words)

    def repair_line(match):
        line = match.group()
        words = word_re.findall(line)
        if (not 6 <= len(words) <= 12 or
                not re.fullmatch(r'\s*[A-Za-zÀ-ỹ]+(?:\s+[A-Za-zÀ-ỹ]+)*\s*', line)):
            return line
        left = ''.join(_fold_prose(word) for word in words[:3])
        right = _fold_prose(words[-1])
        if len(left) < 9 or len(right) < 2 or native_fold.count(left) != 1:
            return line
        start = native_fold.index(left) + len(left)
        old_middle = words[3:-1]
        if len(old_middle) < 5 or sum(len(word) <= 2 for word in old_middle) < 2:
            return line
        old_fold = ''.join(_fold_prose(word) for word in old_middle)
        matches = [m.start() for m in re.finditer(re.escape(right), native_fold[start:])
                   if len(old_fold) - 4 <= m.start() <= len(old_fold) + 4]
        if len(matches) != 1:
            return line
        target = native_fold[start:start + matches[0]]
        if not target or SequenceMatcher(None, old_fold, target).ratio() < .68:
            return line

        @lru_cache(None)
        def split(index, offset):
            if index == len(old_middle):
                return (0.0, ()) if offset == len(target) else None
            remaining = len(old_middle) - index - 1
            best = None
            for end in range(offset + 1, min(len(target) - remaining,
                                              offset + len(old_middle[index]) + 3) + 1):
                piece = target[offset:end]
                if _fold_prose(old_middle[index])[:1] != piece[:1]:
                    continue
                similarity = SequenceMatcher(None, _fold_prose(old_middle[index]), piece).ratio()
                if similarity < .45:
                    continue
                rest = split(index + 1, end)
                if rest is None:
                    continue
                score = similarity - .04 * abs(len(old_middle[index]) - len(piece)) + rest[0]
                if best is None or score > best[0]:
                    best = (score, (piece,) + rest[1])
            return best

        result = split(0, 0)
        if result is None or result[0] / len(old_middle) < .67:
            return line
        # Recover the PDF's accented characters from the matched compact span.
        native_letters = ''.join(native_words)
        restored = []
        cursor = start
        for piece in result[1]:
            restored.append(native_letters[cursor:cursor + len(piece)])
            cursor += len(piece)
        if any(_fold_prose(old) in _MEANING_CRITICAL_WORDS and
               _fold_prose(old) != _fold_prose(new)
               for old, new in zip(old_middle, restored)):
            return line
        leading = line[:line.find(words[0])]
        trailing = line[line.rfind(words[-1]) + len(words[-1]):]
        return leading + ' '.join(words[:3] + restored + words[-1:]) + trailing

    return re.sub(r'(?m)^[^\r\n]+$', repair_line, source)


def _restore_pdf_backed_integral_differentials(source, native_reference):
    """Restore a missing differential d only when the PDF confirms its variable."""
    native_variables = re.findall(r'(?<![A-Za-z])d([a-z])(?![A-Za-z])', native_reference)
    if not native_variables or len(set(native_variables)) != 1:
        return source
    variable = native_variables[0]
    math_re = re.compile(r'\$\$[\s\S]*?\$\$|\$(?!\$)[\s\S]*?(?<!\\)\$')
    missing_re = re.compile(r'\\,\s*' + re.escape(variable) + r'(?![A-Za-z])')
    missing_count = sum(len(missing_re.findall(m.group())) for m in math_re.finditer(source)
                        if r'\int' in m.group())
    if missing_count == 0 or len(native_variables) < missing_count:
        return source

    def repair_math(match):
        expression = match.group()
        if r'\int' not in expression:
            return expression
        return missing_re.sub(r'\,d' + variable, expression)

    return math_re.sub(repair_math, source)


@lru_cache(maxsize=256)
def repair_prose_from_native(source, native_reference):
    """Apply PDF-backed spelling repairs while preserving all protected tokens."""
    if not native_reference:
        return source
    source = repair_visible_prose(source, native_reference)
    source_heading = re.match(r'^\s*(?:#{1,6}\s*)?([A-Za-zÀ-ỹ]+\s+[A-Za-zÀ-ỹ]+)([.:])', source)
    native_heading = re.match(r'^\s*([A-Za-zÀ-ỹ]+\s+[A-Za-zÀ-ỹ]+)([.:])', native_reference)
    if source_heading and native_heading and source_heading.group(2) == native_heading.group(2):
        similarity = SequenceMatcher(None, _fold_prose(source_heading.group(1)).replace(' ', ''),
                                     _fold_prose(native_heading.group(1)).replace(' ', '')).ratio()
        if similarity >= 0.7:
            source = (source[:source_heading.start(1)] + native_heading.group(1) +
                      source[source_heading.end(1):])
    masked, mapping, _ = mask_math_and_decorations(source)
    masked = _expand_native_initial_fragment(masked, mapping, native_reference)
    parts = re.split(r'(\[MATH_\d+\])', masked)
    def repair_part(part, next_part):
        if re.fullmatch(r'\[MATH_\d+\]', part):
            return part
        math_word = None
        if next_part in mapping:
            protected = mapping[next_part]
            match = re.match(r'\$+\s*([A-Za-z])(?=\s*[=<>+−\-]|\s)', protected)
            if match:
                math_word = match.group(1)
            elif re.fullmatch(r'[A-Z]', protected):
                math_word = protected
        # A repaired neighboring syllable can become the missing anchor for an
        # accent correction. Two bounded passes avoid an open-ended rewrite.
        part = align_prose_to_pdf(part, native_reference)
        first = _repair_segment_from_native(part, native_reference, math_word)
        return _repair_segment_from_native(first, native_reference, math_word)

    repaired = ''.join(repair_part(part, parts[index + 1] if index + 1 < len(parts) else '')
                       for index, part in enumerate(parts))
    restored = re.sub(r'\[MATH_\d+\]', lambda m: mapping[m.group()], repaired)
    restored = _repair_markdown_table_cells_from_native(restored, native_reference)
    restored = _repair_short_pdf_line(restored, native_reference)
    restored = _restore_pdf_backed_coordinate_axes(restored, native_reference)
    return _restore_pdf_backed_integral_differentials(restored, native_reference)


def _native_supports_repair(words, index, native_reference):
    """Require the proposed word and nearby prose to occur in the PDF text layer."""
    if not native_reference:
        return False
    native = ''.join(_fold_prose(w) for w in re.findall(r'[A-Za-zÀ-ỹ]+', native_reference))
    if not native:
        return False
    # PDF text often joins Vietnamese words (e.g. "hệsố"), so compare
    # accent-folded character sequences with spaces removed.
    for left, right in ((2, 2), (1, 1), (2, 0), (0, 2)):
        start, end = max(0, index - left), min(len(words), index + right + 1)
        if end - start < 2:
            continue
        phrase = ''.join(_fold_prose(word) for word in words[start:end])
        if len(phrase) >= 6 and phrase in native:
            return True
    return False


def _project_source_backed_word_groups(before, after, old_words, new_words, native_reference):
    """Allow small OCR word splits/merges only when neighboring PDF prose agrees."""
    old_values = [match.group() for match in old_words]
    new_values = [match.group() for match in new_words]
    matcher = SequenceMatcher(None, [_fold_prose(w) for w in old_values],
                              [_fold_prose(w) for w in new_values], autojunk=False)
    edits = []
    for operation, a, b, c, d in matcher.get_opcodes():
        if operation == 'equal':
            for old_index, new_index in zip(range(a, b), range(c, d)):
                if (old_values[old_index] != new_values[new_index] and
                        not loses_vietnamese_marks(old_values[old_index], new_values[new_index]) and
                        _fold_prose(old_values[old_index]) == _fold_prose(new_values[new_index]) and
                        not (old_words[old_index].start() > 0 and
                             before[old_words[old_index].start() - 1] == '\\')):
                    edits.append((old_words[old_index].start(), old_words[old_index].end(),
                                  new_values[new_index]))
            continue
        if operation != 'replace' or not a < b or not c < d or d - c > b - a + 2:
            continue
        old_group = before[old_words[a].start():old_words[b - 1].end()]
        new_group = after[new_words[c].start():new_words[d - 1].end()]
        if safe_spacing_repair(old_group, new_group):
            edits.append((old_words[a].start(), old_words[b - 1].end(), new_group))
            continue
        if any(_fold_prose(word) in _MEANING_CRITICAL_WORDS for word in old_values[a:b]):
            # A damaged critical-looking token such as "Không định" may be
            # repaired only when the PDF supports the replacement phrase and
            # does not support the source phrase at this location.
            if any(_fold_prose(word) in _MEANING_CRITICAL_WORDS for word in new_values[c:d]):
                continue
            if any(_native_supports_repair(old_values, j, native_reference)
                   for j in range(a, b)):
                continue
        if any(new_words[j].start() > 0 and after[new_words[j].start() - 1] == '\\'
               for j in range(c, d)):
            continue
        if not all(_native_supports_repair(new_values, j, native_reference)
                   for j in range(c, d)):
            continue
        replacement = after[new_words[c].start():new_words[d - 1].end()]
        if not re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:\s+[A-Za-zÀ-ỹ]+)*', replacement):
            continue
        edits.append((old_words[a].start(), old_words[b - 1].end(), replacement))
    for start, end, replacement in reversed(edits):
        before = before[:start] + replacement + before[end:]
    return before


_MEANING_CRITICAL_WORDS = {
    'lon', 'nho', 'nhat', 'dung', 'sai', 'khong', 'co', 'tang', 'giam',
    'toi', 'da', 'thieu', 'truoc', 'sau', 'hon', 'kem', 'bang',
}


def _recover_aligned_accents(source, proposed, native_reference=''):
    """Recover local accent edits even if an unrelated protected span changed.

    Work only on source prose offsets. Equal folded runs need two words and
    must be unique on both sides; no insertion, deletion or formula is applied.
    """
    masked, mapping, _ = mask_math_and_decorations(source)
    other, _, _ = mask_math_and_decorations(proposed)
    pattern = re.compile(r'\[MATH_\d+\]|[A-Za-zÀ-ỹ]+')
    left = [m for m in pattern.finditer(masked) if not m[0].startswith('[MATH_')]
    right = [m for m in pattern.finditer(other) if not m[0].startswith('[MATH_')]
    a = [_fold_prose(m[0]) for m in left]
    b = [_fold_prose(m[0]) for m in right]
    edits = []
    native_words = {w.casefold() for w in re.findall(r'[A-Za-zÀ-ỹ]+', native_reference)}
    native_compact = ''.join(w.casefold() for w in re.findall(r'[A-Za-zÀ-ỹ]+', native_reference))
    for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != 'replace' or j-i != l-k or not 0 < j-i <= 4:
            continue
        if i == 0 or k == 0 or j == len(a) or l == len(b) or a[i-1] != b[k-1] or a[j] != b[l]:
            continue
        phrase = ''.join(m[0].casefold() for m in right[k-1:l+1])
        if not native_compact or native_compact.count(phrase) != 1:
            continue
        old_span = masked[left[i].start():left[j-1].end()]
        if not re.fullmatch(r'[A-Za-zÀ-ỹ]+(?:[ \t]+[A-Za-zÀ-ỹ]+)*', old_span):
            continue
        old_phrase = ''.join(m[0].casefold() for m in left[i-1:j+1])
        if any((a[x] in _MEANING_CRITICAL_WORDS and
                (b[y] in _MEANING_CRITICAL_WORDS or old_phrase in native_compact)) or
               b[y] in _MEANING_CRITICAL_WORDS or
               SequenceMatcher(None,a[x],b[y]).ratio() < .5
               for x,y in zip(range(i,j),range(k,l))):
            continue
        for old,new in zip(left[i:j],right[k:l]):
            edits.append((old.start(),old.end(),new[0]))
    for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        if block.size < 2:
            continue
        phrase = a[block.a:block.a + block.size]
        if any(sum(seq[i:i + len(phrase)] == phrase for i in range(len(seq) - len(phrase) + 1)) != 1
               for seq in (a, b)):
            continue
        for offset in range(block.size):
            old, new = left[block.a + offset], right[block.b + offset]
            if len(old[0]) <= 2 and new[0].casefold() not in native_words:
                continue
            if (len(old[0]) < 2 or old[0] == new[0] or
                    loses_vietnamese_marks(old[0], new[0]) or
                    (old.start() and masked[old.start() - 1] == '\\')):
                continue
            value = new[0]
            if old[0].islower():
                value = value.lower()
            elif old[0].isupper():
                value = value.upper()
            elif old[0][0].isupper():
                value = value[0].upper() + value[1:]
            edits.append((old.start(), old.end(), value))
    for start, end, value in sorted(edits, reverse=True):
        masked = masked[:start] + value + masked[end:]
    return re.sub(r'\[MATH_\d+\]', lambda m: mapping[m[0]], masked)


def preserve_source_structure(source, proposed, native_reference=''):
    projected = _preserve_source_structure(source, proposed, native_reference)
    if not isinstance(proposed, str) or not isinstance(projected, str):
        return projected
    first = _recover_aligned_accents(projected, proposed, native_reference)
    # A recovered word supplies the second anchor for its neighboring accent.
    # Two fixed passes, never an unbounded rewrite loop.
    return _recover_aligned_accents(first, proposed, native_reference) if first != projected else first


def _preserve_source_structure(source, proposed, native_reference=''):
    """Apply only aligned spelling edits; keep source math, numbers, images and layout."""
    if not isinstance(source, str) or not isinstance(proposed, str) or not source.strip():
        return source
    # Qwen sometimes omits a figure after the stem while correcting the stem.
    # The figure is a trailing source asset, so prose before it can be checked
    # independently and the exact asset suffix can be reattached.
    trailing_images = re.search(r'(?:\s*!\[[^\]]*\]\([^)]+\))+\s*$', source)
    if trailing_images and not re.search(r'!\[[^\]]*\]\([^)]+\)', proposed):
        return (preserve_source_structure(source[:trailing_images.start()], proposed,
                                          native_reference) + source[trailing_images.start():])
    source_masked, source_map, source_tokens = mask_math_and_decorations(source)
    proposed_masked, proposed_map, proposed_tokens = mask_math_and_decorations(proposed)
    if len(source_tokens) != len(proposed_tokens):
        return source
    # Equal placeholder counts do not prove alignment: a dropped LaTeX formula
    # may leave behind plain digits that happen to occupy the same token slot.
    # In that case even prose next to the formula must remain untouched.
    for source_token, proposed_token in zip(source_tokens, proposed_tokens):
        source_value = source_map[source_token]
        proposed_value = proposed_map[proposed_token]
        if source_value.startswith(('$', r'\(', r'\[', '\\begin')) != proposed_value.startswith(
                ('$', r'\(', r'\[', '\\begin')):
            return source
        if source_value.startswith('![') != proposed_value.startswith('!['):
            return source
        if source_value.isdigit() and proposed_value.isdigit() and source_value != proposed_value:
            return source
    source_parts = re.split(r'(\[MATH_\d+\])', source_masked)
    proposed_parts = re.split(r'(\[MATH_\d+\])', proposed_masked)
    if len(source_parts) != len(proposed_parts):
        return source
    word_pattern = re.compile(r'[A-Za-zÀ-ỹ]+')
    rebuilt = []
    for index, (before, after) in enumerate(zip(source_parts, proposed_parts)):
        if index % 2:
            if before != after:
                return source
            rebuilt.append(before)
            continue
        old_words = list(word_pattern.finditer(before))
        new_words = list(word_pattern.finditer(after))
        if len(old_words) != len(new_words):
            rebuilt.append(_project_source_backed_word_groups(
                before, after, old_words, new_words, native_reference))
            continue
        cursor = 0
        pieces = []
        proposed_words = [item.group() for item in new_words]
        source_words = [item.group() for item in old_words]
        for word_index, (old, new) in enumerate(zip(old_words, new_words)):
            original, suggestion = old.group(), new.group()
            old_fold, new_fold = _fold_prose(original), _fold_prose(suggestion)
            similarity = SequenceMatcher(None, old_fold, new_fold).ratio()
            latex_command = old.start() > 0 and before[old.start() - 1] == '\\'
            source_supported_critical_repair = (
                old_fold not in _MEANING_CRITICAL_WORDS and
                new_fold in _MEANING_CRITICAL_WORDS and
                _native_supports_repair(proposed_words, word_index, native_reference))
            source_disproved_critical_repair = (
                old_fold in _MEANING_CRITICAL_WORDS and
                new_fold not in _MEANING_CRITICAL_WORDS and
                _native_supports_repair(proposed_words, word_index, native_reference) and
                not _native_supports_repair(source_words, word_index, native_reference))
            safe = not latex_command and not loses_vietnamese_marks(original, suggestion) and (old_fold == new_fold or
                    source_supported_critical_repair or
                    source_disproved_critical_repair or
                    (old_fold not in _MEANING_CRITICAL_WORDS and
                     new_fold not in _MEANING_CRITICAL_WORDS and
                     ((old_fold[:1] == new_fold[:1] and similarity >= 0.8) or
                      _native_supports_repair(proposed_words, word_index, native_reference))))
            pieces.extend((before[cursor:old.start()], suggestion if safe else original))
            cursor = old.end()
        pieces.append(before[cursor:])
        rebuilt.append(''.join(pieces))
    return ''.join(source_map.get(part, part) for part in rebuilt)


def get_stem_schema(question_type):
    """Retrieve dedicated JSON schema for question stem decoding without solution field."""
    if question_type == 'multiple_choice':
        return SCHEMA_STEM_MULTIPLE_CHOICE
    elif question_type == 'true_false':
        return SCHEMA_STEM_TRUE_FALSE
    elif question_type == 'short_answer':
        return SCHEMA_STEM_SHORT_ANSWER
    raise ValueError(f"Unknown question type: {question_type}")


def get_correction_schema(question_type):
    """Retrieve dedicated JSON schema for Ollama constrained decoding."""
    if question_type == 'multiple_choice':
        return SCHEMA_MULTIPLE_CHOICE
    elif question_type == 'true_false':
        return SCHEMA_TRUE_FALSE
    elif question_type == 'short_answer':
        return SCHEMA_SHORT_ANSWER
    raise ValueError(f"Unknown question type: {question_type}")


# --- 2. MULTISET MATH INVARIANT EXTRACTION & VALIDATION ---

def normalize_ocr_digits(text):
    """Collapse OCR-split digits when context or evidence is clear (e.g. '2 0 4 3' -> '2043', '9 , 8' -> '9,8').
    Does not collapse independent numbers like '1 2' in general text.
    """
    if not text:
        return ""
    res = text
    # 1. Decimal numbers with whitespace around comma/dot: '9 , 8' -> '9,8', '3 . 1 4' -> '3.14'
    res = re.sub(r'\b\d+\s*([.,])\s*(?:\d\s*)+', lambda m: re.sub(r'\s+', '', m.group(0)), res)
    # 2. Sequence of 3 or more single digits separated by spaces: '2 0 4 3' -> '2043', '1 2 3 4 5' -> '12345'
    res = re.sub(r'\b\d(?:\s+\d){2,}\b', lambda m: re.sub(r'\s+', '', m.group(0)), res)
    # 3. Isolated two-digit split when string consists entirely of two digits, e.g. "^ 1 4 $"
    res = re.sub(r'^\s*(\d)\s+(\d)\s*$', r'\1\2', res)
    return res


def extract_numbers(text):
    """Extract multiset of numbers from text after OCR digit normalization."""
    if not text:
        return Counter()
    # Strip markdown image references: ![alt](path) so image path numbers do not leak into math numbers
    cleaned = re.sub(r'!\[.*?\]\((?:images\/[^\)]+)\)', ' ', text)
    # Strip LaTeX commands so command names do not interfere
    cleaned = re.sub(r'\\[a-zA-Z]+', ' ', cleaned)
    norm = normalize_ocr_digits(cleaned)
    # Match numbers (integers, decimals with comma or dot) in prose and formulas
    raw_nums = re.findall(r'\d+(?:[.,]\d+)?', norm)
    # Standardize comma decimal to dot
    standardized = [n.replace(',', '.') for n in raw_nums]
    return Counter(standardized)


MATH_OPERATOR_PATTERNS = [
    (r'\\le\b|\\leq\b|<=', r'\\le'),
    (r'\\ge\b|\\geq\b|>=', r'\\ge'),
    (r'\\ne\b|\\neq\b|!=|<>', r'\\ne'),
    (r'\\pm\b', r'\\pm'),
    (r'\\times\b', r'\\times'),
    (r'\\cdot\b', r'\\cdot'),
    (r'\\div\b', r'\\div'),
    (r'\\approx\b', r'\\approx'),
    (r'\\equiv\b', r'\\equiv'),
    (r'\\perp\b', r'\\perp'),
    (r'\\parallel\b', r'\\parallel'),
    (r'\\in\b', r'\\in'),
    (r'\\notin\b', r'\\notin'),
    (r'\\subset\b', r'\\subset'),
    (r'\\cup\b', r'\\cup'),
    (r'\\cap\b', r'\\cap'),
    (r'\\int\b', r'\\int'),
    (r'\\sum\b', r'\\sum'),
    (r'\\sqrt\b', r'\\sqrt'),
    (r'\\lim\b', r'\\lim'),
    (r'=', '='),
    (r'<', '<'),
    (r'>', '>'),
    (r'\+', '+'),
    (r'(?<![a-zA-Z\d\\])-(?![a-zA-Z\d\\])|(?<=\d)-(?=\d)|(?<=\s)-(?=\s)|(?<=\$)-(?=\w)', '-'),
]


MATH_FUNC_NAMES = {'sin', 'cos', 'tan', 'cot', 'log', 'ln', 'lim', 'exp'}


def extract_operators(text):
    """Extract mathematical operators and relational symbols, standardizing compound ASCII operators first."""
    if not text:
        return Counter()
    # Normalize common Unicode dashes and math symbols
    t = text.replace('–', '-').replace('—', '-').replace('−', '-')
    t = t.replace('≤', r'\le').replace('≥', r'\ge').replace('≠', r'\ne')
    t = t.replace('×', r'\times').replace('·', r'\cdot')

    # Standardize compound ASCII relational operators before counting
    t = re.sub(r'<=|\\leq(?![a-zA-Z])', r'\\le ', t)
    t = re.sub(r'>=|\\geq(?![a-zA-Z])', r'\\ge ', t)
    t = re.sub(r'!=|<>|\\neq(?![a-zA-Z])', r'\\ne ', t)

    # Protect Vietnamese hyphenated words (e.g. 'xăng-ti-mét', 'ra-đa', 'ki-lô-gam')
    def protect_hyphen(m):
        w1, w2 = m.group(1), m.group(2)
        if w2.lower() in MATH_FUNC_NAMES:
            return f"{w1}-{w2}"  # Math expression like '3x-cos'
        return f"{w1}_{w2}"      # Vietnamese hyphenated word

    t = re.sub(r'\b([a-zA-Zà-ỹÀ-Ỹ_]{2,})-([a-zA-Zà-ỹÀ-Ỹ]{2,})\b', protect_hyphen, t)
    t = re.sub(r'\b([a-zA-Zà-ỹÀ-Ỹ_]{2,})-([a-zA-Zà-ỹÀ-Ỹ]{2,})\b', protect_hyphen, t)

    counts = Counter()
    latex_ops = [
        (r'\\le(?![a-zA-Z])', r'\\le'),
        (r'\\ge(?![a-zA-Z])', r'\\ge'),
        (r'\\ne(?![a-zA-Z])', r'\\ne'),
        (r'\\pm\b', r'\\pm'),
        (r'\\times\b', r'\\times'),
        (r'\\cdot\b', r'\\cdot'),
        (r'\\div\b', r'\\div'),
        (r'\\approx\b', r'\\approx'),
        (r'\\equiv\b', r'\\equiv'),
        (r'\\perp\b', r'\\perp'),
        (r'\\parallel\b', r'\\parallel'),
        (r'\\in\b', r'\\in'),
        (r'\\notin\b', r'\\notin'),
        (r'\\subset\b', r'\\subset'),
        (r'\\cup\b', r'\\cup'),
        (r'\\cap\b', r'\\cap'),
        (r'\\int\b', r'\\int'),
        (r'\\sum\b', r'\\sum'),
        (r'\\sqrt\b', r'\\sqrt'),
        (r'\\lim\b', r'\\lim'),
    ]
    for pattern, canonical in latex_ops:
        matches = re.findall(pattern, t)
        if matches:
            counts[canonical] += len(matches)
        t = re.sub(pattern, ' ', t)

    single_ops = [
        (r'(?<![<>!\\=])=(?![=])', '='),
        (r'(?<![\\<])<(?![<=])', '<'),
        (r'(?<![\\>])>(?![>=])', '>'),
        (r'(?<!\+)\+(?!\+)', '+'),
        # Comprehensive binary minus operator patterns:
        # 1. Standard isolated minus: (?<![a-zA-Z\d\\-])-(?![a-zA-Z\d\\-])
        # 2. Number - Number: (?<=\d)-(?=\d)
        # 3. Space - Space: (?<=\s)-(?=\s)
        # 4. Math variable/paren - variable/command/paren: (?<=[a-zA-Z\d\)])-(?=[a-zA-Z\d\\\(])
        # 5. Space/start - Number/Paren (negative number or leading minus): (^|(?<=\s)|(?<=[(\[]))-(?=[\d(])
        # 6. Var/Num/Paren - Space: (?<=[\w\)])-(?=\s)
        # 7. Dollar math start: (?<=\$)-(?=\w)
        (r'(?<![a-zA-Z\d\\-])-(?![a-zA-Z\d\\-])|(?<=\d)-(?=\d)|(?<=\s)-(?=\s)|(?<=[a-zA-Z\d\)])-(?=[a-zA-Z\d\\\(])|(?:^|(?<=\s)|(?<=[(\[]))-(?=[\d\(])|(?<=[\w\)])-(?=\s)|(?<=\$)-(?=\w)', '-'),
    ]
    for pattern, canonical in single_ops:
        matches = re.findall(pattern, t)
        if matches:
            counts[canonical] += len(matches)

    return counts


def clean_prose_single_letters(text):
    """Normalize OCR prose fragments containing detached single letters so they are not misidentified as math variables."""
    t = text
    # Normalize sequence notation like (un) -> (u_n), (vn) -> (v_n), (xn) -> (x_n)
    t = re.sub(r'\((u|v|x|y|a|b)(n|k|m)\)', r'(\1_\2)', t)

    # Replace OCR prose single-letter words with full syllables
    t = re.sub(r'\b(?:cp|cấp)\s+s\b', 'cấp số', t, flags=re.I)
    t = re.sub(r'\b(hàm|mẫu|mãu|tần|tn)\s+s\b', r'\1 số', t, flags=re.I)
    t = re.sub(r'\b(bin|biến)\s+c\b', r'\1 cố', t, flags=re.I)
    t = re.sub(r'\b(đc|độc)\s+lp\b', 'độc lập', t, flags=re.I)
    t = re.sub(r'\b(đon|đơn)\s+v(?=[\s:,.]|$)', r'\1 vị', t, flags=re.I)
    t = re.sub(r'\b(trung)\s+v(?=[\s:,.]|$)', r'\1 vị', t, flags=re.I)
    t = re.sub(r'\bs\s+(cng|cộng|nhân|nhan|hng|hạng|liu|liệu|hc|học|thực|thc|phức|phc|tiền|tin|cách|thuc|thuộc|đin|điền)\b', r'số \1', t, flags=re.I)
    t = re.sub(r'\bđ\s+(th|thị|dài|lớn)\b', r'độ \1', t, flags=re.I)
    return t


def extract_variables(text):
    """Extract single-letter mathematical variables (e.g. x, y, z, m, n, t, etc.).
    Strips LaTeX commands and distinguishes prose single letters from actual math variables.
    """
    if not text:
        return Counter()
    t = clean_prose_single_letters(text)
    # Strip LaTeX commands like \frac, \sin, \mathbb, etc.
    cleaned = re.sub(r'\\[a-zA-Z]+', ' ', t)
    # Strip math delimiters $ and $$
    cleaned = cleaned.replace('$', ' ')
    # Match single Latin letters: surrounded by non-letters or string boundaries
    vars_found = re.findall(r'(?<![a-zA-ZÀ-ỹ])([a-zA-Z])(?![a-zA-ZÀ-ỹ])', cleaned)
    var_counts = Counter()
    for v in vars_found:
        var_counts[v.lower()] += 1
    return var_counts


def extract_powers(text):
    """Extract power expressions as (base, exponent) pairs, e.g. x^2, 2^x, x^{2026}."""
    if not text:
        return Counter()
    matches = re.findall(r'([a-zA-Z\d\(\)]+)\s*\^\s*(?:\{([^}]+)\}|([a-zA-Z\d]))', text)
    pairs = []
    for base, exp_b, exp_s in matches:
        exp = exp_b if exp_b else exp_s
        pairs.append((base.strip().lower(), exp.strip().lower()))
    return Counter(pairs)


def extract_relational_pairs(text):
    """Extract ordered relational operand pairs, e.g. x < y -> ('x', '<', 'y')."""
    if not text:
        return Counter()
    t = text.replace('≤', r'\le').replace('≥', r'\ge')
    t = re.sub(r'<=|\\leq(?![a-zA-Z])', r'\\le', t)
    t = re.sub(r'>=|\\geq(?![a-zA-Z])', r'\\ge', t)
    matches = re.findall(r'([a-zA-Z\d]+)\s*(<|>|\\le|\\ge)\s*([a-zA-Z\d]+)', t)
    pairs = []
    for left, op, right in matches:
        pairs.append((left.strip().lower(), op.strip(), right.strip().lower()))
    return Counter(pairs)


def extract_binding_pairs(text):
    """Extract relational and arithmetic binding pairs involving variables and numbers/variables."""
    if not text:
        return Counter()
    t = normalize_ocr_digits(text)
    t = t.replace('–', '-').replace('—', '-').replace('−', '-')

    # Protect relational operators before stripping LaTeX commands
    t = re.sub(r'<=|\\leq(?![a-zA-Z])|\\le(?![a-zA-Z])|≤', ' __LE__ ', t)
    t = re.sub(r'>=|\\geq(?![a-zA-Z])|\\ge(?![a-zA-Z])|≥', ' __GE__ ', t)
    t = re.sub(r'!=|<>|\\neq(?![a-zA-Z])|\\ne(?![a-zA-Z])|≠', ' __NE__ ', t)

    # Strip LaTeX commands and broken math commands
    t = re.sub(r'(?<!\\)\b(frac|sqrt|sin|cos|tan|cot|lim|log|ln|exp)\b', ' ', t)
    t = re.sub(r'\\[a-zA-Z]+', ' ', t)

    # Restore canonical LaTeX operators
    t = t.replace('__LE__', r'\le').replace('__GE__', r'\ge').replace('__NE__', r'\ne')

    pairs = []
    # Variable: single Latin letter (optional subscript), bounded by non-letters
    var_pat = r'(?<![a-zA-ZÀ-ỹ])([a-zA-Z](?:_[a-zA-Z\d]+)?)(?![a-zA-ZÀ-ỹ])'
    # Standalone number: not followed by a single-letter math variable (e.g. allows "1 và 2", rejects "2043 x")
    standalone_num = r'(?<![a-zA-Z\d])(\d+(?:[,\.]\d+)?)(?![a-zA-Z\d]|\s*[a-zA-Z](?![a-zA-ZÀ-ỹ\d]))'
    rel_ops = r'(=|<|>|\\le|\\ge|\\ne)'

    # var op num
    for m in re.finditer(rf'{var_pat}\s*{rel_ops}\s*{standalone_num}', t):
        pairs.append((m.group(1).lower(), m.group(2), m.group(3).replace(',', '.')))

    # num op var (normalize to var op num)
    for m in re.finditer(rf'{standalone_num}\s*{rel_ops}\s*{var_pat}', t):
        op = m.group(2)
        norm_op = '<' if op == '>' else ('>' if op == '<' else (r'\le' if op == r'\ge' else (r'\ge' if op == r'\le' else op)))
        pairs.append((m.group(3).lower(), norm_op, m.group(1).replace(',', '.')))

    # var op var
    for m in re.finditer(rf'{var_pat}\s*{rel_ops}\s*{var_pat}', t):
        pairs.append((m.group(1).lower(), m.group(2), m.group(3).lower()))

    # Arithmetic bindings: var + num, var - num (allows 2043x + 1 -> (x, '+', 1))
    arith_ops = r'(\+|\-)'
    for m in re.finditer(rf'{var_pat}\s*{arith_ops}\s*{standalone_num}', t):
        pairs.append((m.group(1).lower(), m.group(2), m.group(3).replace(',', '.')))
    for m in re.finditer(rf'{standalone_num}\s*(\+)\s*{var_pat}', t):
        pairs.append((m.group(3).lower(), '+', m.group(1).replace(',', '.')))

    return Counter(pairs)


RESIDUAL_OCR_PATTERNS = [
    (r'\bKho\s+thời\b', 'Kho_thoi'),
    (r'\b(?:trước|trc)\s+tuyn\b', 'truoc_tuyn'),
    (r'\bca\s+\d+\b', 'ca_number'),
    (r'\bhc\s+sinh\b', 'hc_sinh'),
    (r'\bthuc\s+nhóm\b', 'thuc_nhom'),
    (r'\bmu\s+s\s+liu\b', 'mu_s_liu'),
    (r'\bđon\s+v\b', 'don_v'),
    (r'\bbin\s+c\b', 'bin_c'),
]


def check_prose_semantic_drift(original_text, corrected_text):
    """Detect unauthorized semantic distortions, hallucinations, or residual OCR noise in prose."""
    issues = []
    # 1. Reject hallucinated geometry terms in non-geometry questions
    geom_terms = [r'\bđoạn\s+thẳng\b', r'\bmặt\s+phẳng\b', r'\btam\s+giác\b', r'\bhình\s+hộp\b', r'\bhình\s+nón\b']
    for gt in geom_terms:
        if re.search(gt, corrected_text, re.I) and not re.search(gt, original_text, re.I):
            if not re.search(r'\b(?:hình|mặt|góc|cạnh|đỉnh|đáy|chiều\s+cao)\b', original_text, re.I):
                clean_gt = gt.replace(r'\b', '').strip()
                issues.append(f"semantic_drift:unauthorized_geometry_term:{clean_gt}")

    # 2. Reject malformed or nonsensical phrases introduced during correction
    malformed_phrases = [
        (r'\bthay\s+thế\s+mãn\b', 'thay_the_man'),
        (r'\bhọc\s+trước\s+trực\s+tuyến\b', 'hoc_truoc_truc_tuyen'),
    ]
    for pattern, name in malformed_phrases:
        if re.search(pattern, corrected_text, re.I) and not re.search(pattern, original_text, re.I):
            issues.append(f"semantic_drift:malformed_phrase:{name}")

    # 3. Reject residual raw OCR gibberish that was not properly cleaned up in corrected prose
    for pattern, name in RESIDUAL_OCR_PATTERNS:
        if re.search(pattern, corrected_text, re.I):
            issues.append(f"residual_ocr_noise:{name}")

    return issues


def validate_math_invariants(original_text, corrected_text):
    """Verify that mathematical invariants (numbers, operators, variables, powers, relation order, binding pairs, prose semantics) are strictly preserved.

    Returns:
        (is_valid: bool, issues: list[str], diff_details: dict)
    """
    issues = []

    # 1. Number multiset check
    orig_nums = extract_numbers(original_text)
    corr_nums = extract_numbers(corrected_text)

    # Check for missing numbers or unauthorized additions
    missing_nums = orig_nums - corr_nums
    added_nums = corr_nums - orig_nums

    if missing_nums:
        issues.append(f"missing_numbers:{dict(missing_nums)}")
    if added_nums:
        issues.append(f"added_numbers:{dict(added_nums)}")

    # 2. Operator multiset check (relational and arithmetic operators)
    orig_ops = extract_operators(original_text)
    corr_ops = extract_operators(corrected_text)

    critical_ops = ['=', '<', '>', r'\\le', r'\\ge', r'\\ne', '+', '-', r'\\pm', r'\\div']
    for op in critical_ops:
        if orig_ops.get(op, 0) != corr_ops.get(op, 0):
            issues.append(f"operator_mismatch:{op}:orig={orig_ops.get(op,0)}:corr={corr_ops.get(op,0)}")

    # Multiplication combined check (\times + \cdot)
    orig_mult = orig_ops.get(r'\\times', 0) + orig_ops.get(r'\\cdot', 0)
    corr_mult = corr_ops.get(r'\\times', 0) + corr_ops.get(r'\\cdot', 0)
    if orig_mult != corr_mult:
        issues.append(f"operator_mismatch:multiply:orig={orig_mult}:corr={corr_mult}")

    # 3. Variable multiset check
    orig_vars = extract_variables(original_text)
    corr_vars = extract_variables(corrected_text)
    if orig_vars != corr_vars:
        missing_vars = orig_vars - corr_vars
        added_vars = corr_vars - orig_vars
        issues.append(f"variable_mismatch:missing={dict(missing_vars)}:added={dict(added_vars)}")

    # 4. Power structure preservation (e.g. prevent x^2 -> 2^x)
    orig_powers = extract_powers(original_text)
    corr_powers = extract_powers(corrected_text)
    if orig_powers != corr_powers:
        missing_p = orig_powers - corr_powers
        added_p = corr_powers - orig_powers
        issues.append(f"power_mismatch:missing={dict(missing_p)}:added={dict(added_p)}")

    # 5. Relational operand ordering (e.g. prevent x < y -> y < x)
    orig_rel = extract_relational_pairs(original_text)
    corr_rel = extract_relational_pairs(corrected_text)
    if orig_rel != corr_rel:
        issues.append(f"relational_order_mismatch:orig={dict(orig_rel)}:corr={dict(corr_rel)}")

    # 6. Variable-Operand Binding preservation (prevent swapping data e.g. x=1, y=2 -> x=2, y=1 or x+1, y+2 -> x+2, y+1)
    orig_bind = extract_binding_pairs(original_text)
    corr_bind = extract_binding_pairs(corrected_text)
    if orig_bind != corr_bind:
        issues.append(f"binding_mismatch:orig={dict(orig_bind)}:corr={dict(corr_bind)}")

    # 7. Semantic / Prose Distortion check
    drift_issues = check_prose_semantic_drift(original_text, corrected_text)
    issues.extend(drift_issues)

    diff_details = {
        "missing_numbers": dict(missing_nums),
        "added_numbers": dict(added_nums),
        "orig_numbers_count": sum(orig_nums.values()),
        "corr_numbers_count": sum(corr_nums.values()),
        "orig_ops": dict(orig_ops),
        "corr_ops": dict(corr_ops),
        "orig_vars": dict(orig_vars),
        "corr_vars": dict(corr_vars),
        "orig_powers": {f"{k[0]}^{k[1]}": v for k, v in orig_powers.items()},
        "corr_powers": {f"{k[0]}^{k[1]}": v for k, v in corr_powers.items()},
        "orig_rel": {f"{k[0]},{k[1]}": v for k, v in orig_rel.items()},
        "corr_rel": {f"{k[0]},{k[1]}": v for k, v in corr_rel.items()},
        "orig_bindings": {f"{k[0]},{k[1]},{k[2]}": v for k, v in orig_bind.items()},
        "corr_bindings": {f"{k[0]},{k[1]},{k[2]}": v for k, v in corr_bind.items()}
    }

    return (len(issues) == 0, issues, diff_details)


# --- 3. SYSTEM PROMPTS ---

BASE_SYSTEM_INSTRUCTION = """Bạn là người hiệu đính tiếng Việt cho đề Toán THPT. Đầu vào là văn bản do MinerU trích xuất; thực hiện hiệu đính lỗi chính tả/OCR.
Chỉ sửa lỗi mất dấu, dấu sai, chữ OCR sai hoặc từ tiếng Việt không có nghĩa khi ngữ cảnh xác định được chắc chắn. Giữ nguyên ý nghĩa, thứ tự và toàn bộ dữ kiện của đề, phương án, mệnh đề và lời giải. Không diễn đạt lại, tóm tắt, thêm bước giải, tự giải hay sửa đáp án.
Ranh giới trường: corrected_question chỉ chứa nội dung mineru_question; corrected_solution chỉ chứa nội dung mineru_solution. Không chép đề hoặc các phương án/mệnh đề vào lời giải, và không đưa lời giải vào đề hay mệnh đề. Nếu văn bản đầu vào đã bị lặp, chỉ hiệu đính trong phạm vi từng trường, không tự sáng tác phần thiếu.
Giữ Y HỆT mọi số, dấu số, biến, toán tử, công thức LaTeX, bảng, hình/đường dẫn ảnh, nhãn phương án và trình tự phép tính. Không chuẩn hóa, tính lại hay bọc lại công thức. Không đổi định dạng Markdown/HTML. Nếu không chắc một chữ, giữ nguyên chữ đó và đặt needs_review=true kèm correction_notes.
Phân loại cùng lượt:
- topic: Chọn chính xác 1 chủ đề phù hợp nhất từ danh mục chuẩn.
- cognitive_level: Chọn 1 trong 4 mức độ: 'Nhận biết', 'Thông hiểu', 'Vận dụng', 'Vận dụng cao'.
Chỉ trả JSON đúng schema. corrected_* là toàn bộ văn bản sau sửa; không được cắt ngắn."""

TYPE_INSTRUCTIONS = {
    'multiple_choice': (
        'Giữ đúng bốn phương án A, B, C, D và thứ tự của chúng. '
        'Chỉ sửa văn bản trong từng phương án; không chọn lại đáp án. '
        'Ví dụ: "Cho cp s cng $u_1=5$" → "Cho cấp số cộng $u_1=5$"; '
        'không đổi $u_1=5$ thành $u_1=6$.'
    ),
    'true_false': (
        'Giữ đúng bốn mệnh đề a, b, c, d theo thứ tự, không đảo ý, '
        'không sửa giá trị đúng/sai đã khóa. '
        'Ví dụ: "Lòi gii: a) Đúng" → "Lời giải: a) Đúng"; '
        'không đổi "a) Đúng" thành "a) Sai".'
    ),
    'short_answer': (
        'Chỉ sửa câu hỏi và lời giải; không sinh phương án hay đáp số mới. '
        'Ví dụ: "$x^2=4$" giữ nguyên số mũ 2; '
        'nếu OCR ghi "x2" mà nguồn không xác nhận là mũ hay chỉ số, '
        'giữ nguyên và đặt needs_review=true, không đoán "$x^2$" hoặc "$x_2$".'
    ),
}


def _source_evidence(question, source_blocks, source_audit=None):
    """Use only blocks explicitly linked to this question by the parser."""
    provenance = question.get('provenance') or {}
    block_ids = provenance.get('block_ids') or {}
    by_id = {b.get('block_id'): b for b in (source_blocks or []) if isinstance(b, dict)}
    audit_by_id = {
        record.get('block_id'): record for record in (source_audit or [])
        if isinstance(record, dict) and record.get('block_id')
    }
    evidence = []
    for role in ('exam', 'solution'):
        for block_id in block_ids.get(role, []):
            block = by_id.get(block_id)
            if not block:
                continue
            evidence.append({
                'role': role,
                'block_id': block_id,
                'page': block.get('page'),
                'bbox': block.get('bbox'),
                'raw_ocr': block.get('raw_text', block.get('text', '')),
                'native_text': block.get('native_text') or None,
                'current_block_text': block.get('text', ''),
                'aligned_prose_spans': audit_by_id.get(block_id, {}).get('applied_spans', []),
            })
    return evidence


def build_correction_prompt(question, source_blocks=None, source_audit=None):
    """Send MinerU text fields without repeating MinerU blocks or old OCR."""
    qtype = question.get('type', 'multiple_choice')

    input_payload = {
        "id": question.get('id', ''),
        "type": qtype,
        "mineru_question": question.get('question', ''),
        "mineru_solution": question.get('solution', ''),
    }

    if qtype == 'multiple_choice':
        input_payload["mineru_choices"] = question.get('choices', {})
    elif qtype == 'true_false':
        input_payload["mineru_statements"] = [
            {"key": s.get('key'), "text": s.get('text')}
            for s in question.get('statements', [])
        ]

    type_instruction = TYPE_INSTRUCTIONS.get(qtype, '')
    native_reference = question.get('provenance', {}).get('native_exam_reference', '')[:2000]
    native_solution = question.get('provenance', {}).get('native_solution_reference', '')[:1600]
    prompt = (
        f"{BASE_SYSTEM_INSTRUCTION}\n\nHƯỚNG DẪN RIÊNG CHO {qtype}: {type_instruction}\n"
        "Trích đúng bản PDF, không giải lại bài hay sửa sai toán học của tác giả. "
        "Ưu tiên chữ có bằng chứng PDF để sửa mất dấu, sai chính tả, mất chữ; "
        "giữ nguyên số, công thức, ý nghĩa, lời giải và định dạng. "
        'THAM CHIẾU CHỮ PDF GỐC (chỉ dùng để xác nhận từ tiếng Việt; '
        'công thức và vị trí phương án trong lớp chữ PDF có thể bị rối):\n'
        f'{native_reference}\n'
        f'THAM CHIẾU LỜI GIẢI PDF GỐC (chỉ xác nhận chữ):\n{native_solution}\n'
        f"DỮ LIỆU MinerU:\n{json.dumps(input_payload, ensure_ascii=False, separators=(',', ':'))}"
    )
    return prompt


def suspicious_prose_substitution(before, after):
    """Flag distant word substitutions in exam text for human review."""
    def words(text):
        text = re.sub(r'\$\$?[\s\S]*?\$\$?|!\[[^\]]*\]\([^)]+\)', ' ', text or '')
        text = unicodedata.normalize('NFKD', text.casefold()).replace('đ', 'd')
        text = ''.join(c for c in text if not unicodedata.combining(c))
        return re.findall(r'[a-z]{2,}', text)
    old, new = words(before), words(after)
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != 'replace' or i2 - i1 != j2 - j1:
            continue
        if any(SequenceMatcher(None, a, b).ratio() < 0.45
               for a, b in zip(old[i1:i2], new[j1:j2])):
            return True
    return False


class CoverageResult:
    """Encapsulates coverage evaluation across merged solution chunks."""
    def __init__(self, passed, issues=None, details=None):
        self.passed = bool(passed)
        self.issues = list(issues or [])
        self.details = dict(details or {})

    def __getitem__(self, item):
        return getattr(self, item)

    def __repr__(self):
        return f"CoverageResult(passed={self.passed}, issues={self.issues}, details={self.details})"


_QWEN_TOKENIZER = None

def get_qwen_tokenizer():
    """Require the matching Qwen3.5 tokenizer for strict context planning."""
    global _QWEN_TOKENIZER
    if _QWEN_TOKENIZER is not None:
        return _QWEN_TOKENIZER
    import glob
    import os
    from tokenizers import Tokenizer
    configured = os.environ.get('QWEN_TOKENIZER_PATH')
    if configured and not os.path.isfile(configured):
        raise RuntimeError(f'QWEN_TOKENIZER_PATH does not exist: {configured}')
    paths = [configured] if configured else glob.glob(
        os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/**/tokenizer.json'),
        recursive=True,
    )
    if not paths:
        raise RuntimeError('Qwen3.5 tokenizer unavailable; download Qwen/Qwen3.5-4B tokenizer.json '
                           'and set QWEN_TOKENIZER_PATH')
    _QWEN_TOKENIZER = Tokenizer.from_file(paths[0])
    return _QWEN_TOKENIZER


def count_qwen_tokens(text, tokenizer=None):
    if not isinstance(text, str) or not text:
        return 0
    return len((tokenizer or get_qwen_tokenizer()).encode(text).ids)


def context_for_prompt(prompt, counter, output_reserve, maximum):
    """Allocate only the Ollama context needed by this request."""
    required = counter(prompt) + output_reserve + 256
    if required > maximum:
        raise ValueError(f'Qwen request needs {required} context tokens; limit is {maximum}')
    window = 1 << max(12, (required - 1).bit_length())
    return min(maximum, window)


def _extract_chunk_evidence(question, chunk_block_ids, source_blocks=None, source_audit=None, max_text_chars=None):
    """Filter and attach block-level evidence ONLY for blocks explicitly mapped to this chunk."""
    if not chunk_block_ids:
        return []
    by_id = {b.get('block_id'): b for b in (source_blocks or []) if isinstance(b, dict)}
    audit_by_id = {
        r.get('block_id'): r for r in (source_audit or [])
        if isinstance(r, dict) and r.get('block_id')
    }
    evidence = []
    for bid in chunk_block_ids:
        b = by_id.get(bid)
        if not b:
            continue
        raw_ocr = str(b.get('raw_text', b.get('text', '')) or '')
        curr_text = str(b.get('text', '') or '')
        native = str(b.get('native_text') or '') if b.get('native_text') is not None else None

        if max_text_chars is not None and max_text_chars >= 0:
            if len(raw_ocr) > max_text_chars:
                raw_ocr = raw_ocr[:max_text_chars] + "... [truncated]"
            if len(curr_text) > max_text_chars:
                curr_text = curr_text[:max_text_chars] + "... [truncated]"
            if native and len(native) > max_text_chars:
                native = native[:max_text_chars] + "... [truncated]"

        evidence.append({
            'role': 'solution',
            'block_id': bid,
            'page': b.get('page'),
            'bbox': b.get('bbox'),
            'raw_ocr': raw_ocr,
            'native_text': native,
            'current_block_text': curr_text,
            'aligned_prose_spans': audit_by_id.get(bid, {}).get('applied_spans', []),
        })
    return evidence


def build_solution_chunk_prompt(
    question, chunk, source_blocks=None, source_audit=None,
    total_chunks=1, chunk_index=0, max_prompt_tokens=2816,
    token_counter=None,
):
    """Correct only the MinerU solution slice; omit duplicate source evidence."""
    payload = {
        'id': question.get('id', ''),
        'chunk_id': chunk.get('chunk_id', ''),
        'chunk_index': chunk_index + 1,
        'total_chunks': total_chunks,
        'mineru_solution_chunk': chunk.get('core_text', ''),
    }
    return (BASE_SYSTEM_INSTRUCTION + '\nChỉ trả corrected_chunk_solution cho đoạn này. '
            'Không lặp lại đoạn trước/sau.\nDỮ LIỆU MinerU:\n' +
            json.dumps(payload, ensure_ascii=False, separators=(',', ':')))


def build_stem_prompt(
    question, source_blocks=None, source_audit=None,
    max_prompt_tokens=2816, token_counter=None,
):
    """Correct the MinerU stem and classify it when solution chunking is necessary."""
    qtype = question.get('type', 'multiple_choice')
    payload = {
        'id': question.get('id', ''),
        'type': qtype,
        'mineru_question': question.get('question', ''),
    }
    if qtype == 'multiple_choice':
        payload['mineru_choices'] = question.get('choices', {})
    elif qtype == 'true_false':
        payload['mineru_statements'] = [
            {'key': s.get('key'), 'text': s.get('text')}
            for s in question.get('statements', [])]
    native_reference = question.get('provenance', {}).get('native_exam_reference', '')[:2000]
    return (BASE_SYSTEM_INSTRUCTION + '\nChỉ hiệu đính câu hỏi và phương án/mệnh đề kết hợp phân loại topic, cognitive_level.\n'
            'THAM CHIẾU CHỮ PDF GỐC (chỉ dùng xác nhận từ tiếng Việt, bỏ qua công thức rối):\n' +
            native_reference + '\nDỮ LIỆU MinerU:\n' +
            json.dumps(payload, ensure_ascii=False, separators=(',', ':')))


def plan_solution_chunks(
    question,
    source_blocks=None,
    source_audit=None,
    token_counter=None,
    limits=None,
):
    """Plan non-overlapping, contiguous solution chunks strictly satisfying partition & token budget invariants."""
    limits = limits or {}
    num_ctx = limits.get('num_ctx', 16384)
    output_reserve = limits.get('output_reserve', 2048)
    safety_margin = limits.get('safety_margin', 256)
    max_chunk_input_tokens = limits.get('max_chunk_input_tokens', num_ctx - output_reserve - safety_margin)
    max_chunk_core_tokens = limits.get('max_chunk_core_tokens')
    planning_margin = limits.get('planning_margin', 200)
    target_budget = limits.get('target_chunk_input_tokens', max(500, max_chunk_input_tokens - planning_margin))
    max_overlap = limits.get('max_overlap_chars', 120)
    counter = token_counter or count_qwen_tokens

    raw_sol = question.get('solution') or ''
    if not raw_sol:
        return []

    qid = question.get('id', 'Q')
    provenance = question.get('provenance') or {}
    sol_block_ids = provenance.get('block_ids', {}).get('solution', [])
    by_id = {b.get('block_id'): b for b in (source_blocks or []) if isinstance(b, dict)}

    # Step 1: Collect natural candidate split points & map block offsets
    candidate_points = {0, len(raw_sol)}
    paragraph_ends = {m.end() for m in re.finditer(r'\n{2,}', raw_sol)}
    paragraph_ends.add(len(raw_sol))

    block_positions = {}
    last_search = 0
    for idx, bid in enumerate(sol_block_ids):
        b = by_id.get(bid, {})
        txt = (b.get('text') or '').strip()
        if not txt:
            continue
        sample = txt[:30].strip()
        pos = raw_sol.find(sample, last_search)
        if pos == -1:
            pos = raw_sol.find(sample)
        if pos == -1:
            words = [re.escape(w) for w in txt.split()[:4] if len(w) > 1]
            if words:
                pat = r'\s*'.join(words)
                m = re.search(pat, raw_sol)
                if m:
                    pos = m.start()
        if pos == -1 and idx == 0:
            pos = 0

        if pos != -1:
            block_positions[bid] = pos
            if pos > 0:
                candidate_points.add(pos)
            last_search = pos

    # Interpolate positions for any unlocated blocks based on surrounding blocks in sol_block_ids
    for idx, bid in enumerate(sol_block_ids):
        if bid not in block_positions:
            prev_pos = 0
            for prev_idx in range(idx - 1, -1, -1):
                p_bid = sol_block_ids[prev_idx]
                if p_bid in block_positions:
                    prev_pos = block_positions[p_bid]
                    break
            next_pos = len(raw_sol)
            for next_idx in range(idx + 1, len(sol_block_ids)):
                n_bid = sol_block_ids[next_idx]
                if n_bid in block_positions:
                    next_pos = block_positions[n_bid]
                    break
            interp_pos = (prev_pos + next_pos) // 2
            block_positions[bid] = interp_pos
            if 0 < interp_pos < len(raw_sol):
                candidate_points.add(interp_pos)

    for m in re.finditer(r'\n{2,}', raw_sol):
        candidate_points.add(m.start())
        candidate_points.add(m.end())

    for m in re.finditer(r'\n(?=(?:[a-d]\)|\#\#\s*[a-d]\)|Bước|Trường hợp|\+|\*)\s*)', raw_sol):
        candidate_points.add(m.start() + 1)

    for m in re.finditer(r'\n', raw_sol):
        candidate_points.add(m.start() + 1)

    for m in re.finditer(r' ', raw_sol):
        candidate_points.add(m.start() + 1)

    sorted_points = sorted(candidate_points)

    def _find_blocks_for_range(start, end):
        assigned = []
        for bid in sol_block_ids:
            pos = block_positions.get(bid, 0)
            if start <= pos < end:
                assigned.append(bid)
        return assigned

    # Step 2: Greedily accumulate segments into chunks within token budget
    chunks = []
    curr_start = 0

    while curr_start < len(raw_sol):
        valid_next_points = [p for p in sorted_points if p > curr_start]
        if not valid_next_points:
            valid_next_points = [len(raw_sol)]

        best_end = None
        best_paragraph_end = None

        for p in valid_next_points:
            test_chunk = {
                'chunk_id': f"{qid}_sol_c{len(chunks)+1:02d}",
                'core_start': curr_start,
                'core_end': p,
                'core_text': raw_sol[curr_start:p],
                'overlap_before': raw_sol[max(0, curr_start - max_overlap):curr_start],
                'overlap_after': raw_sol[p:min(len(raw_sol), p + max_overlap)],
                'source_block_ids': _find_blocks_for_range(curr_start, p),
            }
            test_prompt = build_solution_chunk_prompt(
                question, test_chunk, source_blocks, source_audit,
                total_chunks=len(chunks) + 1, chunk_index=len(chunks),
                max_prompt_tokens=target_budget, token_counter=counter
            )
            tokens = counter(test_prompt)
            core_fits = (max_chunk_core_tokens is None or
                         counter(test_chunk['core_text']) <= max_chunk_core_tokens)
            if tokens <= target_budget and core_fits:
                best_end = p
                if p in paragraph_ends:
                    best_paragraph_end = p
            else:
                break

        # A paragraph boundary keeps one reasoning step intact. The last
        # fitting word boundary can otherwise land inside a LaTeX expression.
        if best_paragraph_end is not None:
            best_end = best_paragraph_end

        # If even the smallest candidate point exceeds token budget, bisect strictly
        if best_end is None:
            target_p = valid_next_points[0]
            low = curr_start + 1
            high = target_p
            best_cut = curr_start + 1
            while low <= high:
                mid = (low + high) // 2
                cut = mid
                space_pos = raw_sol.rfind(' ', curr_start + 1, mid)
                if space_pos > curr_start:
                    cut = space_pos + 1
                t_chunk = {
                    'chunk_id': f"{qid}_sol_c{len(chunks)+1:02d}",
                    'core_start': curr_start,
                    'core_end': cut,
                    'core_text': raw_sol[curr_start:cut],
                    'overlap_before': raw_sol[max(0, curr_start - max_overlap):curr_start],
                    'overlap_after': raw_sol[cut:min(len(raw_sol), cut + max_overlap)],
                    'source_block_ids': _find_blocks_for_range(curr_start, cut),
                }
                t_prompt = build_solution_chunk_prompt(
                    question, t_chunk, source_blocks, source_audit,
                    total_chunks=len(chunks) + 1, chunk_index=len(chunks),
                    max_prompt_tokens=target_budget, token_counter=counter
                )
                core_fits = (max_chunk_core_tokens is None or
                             counter(t_chunk['core_text']) <= max_chunk_core_tokens)
                if counter(t_prompt) <= target_budget and core_fits:
                    best_cut = cut
                    low = mid + 1
                else:
                    high = mid - 1
            best_end = max(curr_start + 1, best_cut)

        chunk_bids = _find_blocks_for_range(curr_start, best_end)
        pages = sorted(list(set(by_id[bid].get('page') for bid in chunk_bids if bid in by_id and by_id[bid].get('page') is not None)))
        bboxes = [by_id[bid].get('bbox') for bid in chunk_bids if bid in by_id and by_id[bid].get('bbox') is not None]

        overlap_before = raw_sol[max(0, curr_start - max_overlap):curr_start]
        overlap_after = raw_sol[best_end:min(len(raw_sol), best_end + max_overlap)]

        chunk_obj = {
            'chunk_id': f"{qid}_sol_c{len(chunks)+1:02d}",
            'core_start': curr_start,
            'core_end': best_end,
            'core_text': raw_sol[curr_start:best_end],
            'source_block_ids': chunk_bids,
            'page': pages,
            'bbox': bboxes,
            'overlap_before': overlap_before,
            'overlap_after': overlap_after,
            'provenance_limited': len(chunk_bids) == 0,
        }

        final_prompt = build_solution_chunk_prompt(
            question, chunk_obj, source_blocks, source_audit,
            total_chunks=len(chunks) + 1, chunk_index=len(chunks),
            max_prompt_tokens=max_chunk_input_tokens, token_counter=counter
        )
        chunk_obj['input_tokens'] = counter(final_prompt)
        chunk_obj['fits_budget'] = (chunk_obj['input_tokens'] <= max_chunk_input_tokens)

        chunks.append(chunk_obj)
        curr_start = best_end

    # Guarantee all solution blocks are covered across the chunks
    assigned_bids = set().union(*(set(c['source_block_ids']) for c in chunks))
    missing_bids = [bid for bid in sol_block_ids if bid not in assigned_bids]
    if missing_bids and chunks:
        for bid in missing_bids:
            b_page = by_id.get(bid, {}).get('page')
            matched_chunk = None
            for c in chunks:
                if b_page in c['page']:
                    matched_chunk = c
                    break
            if not matched_chunk:
                matched_chunk = chunks[-1]
            matched_chunk['source_block_ids'].append(bid)
            matched_chunk['provenance_limited'] = False

    # Recalculate input_tokens for each chunk after missing_bids assignment with hard budget cap
    for idx, c in enumerate(chunks):
        p = build_solution_chunk_prompt(
            question, c, source_blocks, source_audit,
            total_chunks=len(chunks), chunk_index=idx,
            max_prompt_tokens=max_chunk_input_tokens, token_counter=counter
        )
        c['input_tokens'] = counter(p)
        c['fits_budget'] = (c['input_tokens'] <= max_chunk_input_tokens)

    # STRICT INVARIANT: If any chunk cannot fit the budget, reject planning entirely and return []
    if any(not c.get('fits_budget', False) for c in chunks):
        return []

    return chunks


def merge_solution_chunks(chunks, chunk_results):
    """Concatenate model strings in source order without trimming or rewriting them."""
    if not chunks:
        return ""
    sorted_pairs = sorted(zip(chunks, chunk_results), key=lambda pair: pair[0]['core_start'])
    return ''.join(res.get('corrected_chunk_solution') or '' for _, res in sorted_pairs)


def _has_unformed_frac(text):
    """Detect unformed / dangling \frac commands that lack valid numerator and denominator."""
    pos = 0
    while True:
        idx = text.find(r'\frac', pos)
        if idx == -1:
            break
        pos = idx + 5
        if pos < len(text) and text[pos].isalpha():
            continue
        rest = text[pos:].lstrip()
        if not rest or not rest.startswith('{'):
            return True
        # Parse first group {...}
        depth = 0
        end1 = -1
        for i, ch in enumerate(rest):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end1 = i
                    break
        if end1 == -1:
            return True
        num_content = rest[1:end1].strip()
        if not num_content:
            return True

        # Parse second group {...}
        rest2 = rest[end1 + 1:].lstrip()
        if not rest2 or not rest2.startswith('{'):
            return True
        depth2 = 0
        end2 = -1
        for j, ch in enumerate(rest2):
            if ch == '{':
                depth2 += 1
            elif ch == '}':
                depth2 -= 1
                if depth2 == 0:
                    end2 = j
                    break
        if end2 == -1:
            return True
        den_content = rest2[1:end2].strip()
        if not den_content:
            return True
    return False


def validate_single_chunk_coverage(chunk, chunk_res):
    """Verify completeness, retention, step marker preservation, math numbers,

    and mathematical structure preservation for a single chunk core.
    """
    issues = []
    cid = chunk.get('chunk_id', 'chunk')
    sol_text = chunk_res.get('corrected_chunk_solution') if isinstance(chunk_res, dict) else None
    if sol_text is None:
        return [f"missing_solution_in_{cid}"]

    sol_str = str(sol_text).strip()
    core_str = chunk.get('core_text', '').strip()

    if not sol_str and core_str:
        return [f"empty_solution_in_{cid}"]

    # 1. Per-chunk severe retention loss (e.g. dropped major part of core)
    measured_core = core_str
    for prelude in ('Lời giải:', 'Lời giải.', 'Lði gii.', 'Lði gii:'):
        if prelude in core_str:
            measured_core = core_str.split(prelude, 1)[-1].strip()
            break
    if len(measured_core) >= 50 and len(sol_str) < 0.35 * len(measured_core):
        issues.append(f"chunk_{cid}_severe_retention_loss:{len(sol_str)}_vs_{len(measured_core)}")

    # 2. Step marker preservation (e.g. "Bước 1:", "Bước 2:", "a)", "b)")
    core_steps = re.findall(r'(?:^|\n)\s*(?:##?\s*)?([a-d]\)|Bước\s*\d+|Trường\s*hợp\s*\d+)', core_str, flags=re.I)
    for step in set(core_steps):
        if step.lower() not in sol_str.lower():
            issues.append(f"chunk_{cid}_missing_step_marker:{step}")

    # 3. Math number preservation per chunk
    nums_in_core = set(re.findall(r'\b\d+(?:[.,]\d+)?\b', core_str))
    if len(nums_in_core) >= 4:
        matched_nums = [n for n in nums_in_core if n in sol_str or n.replace(',', '.') in sol_str or n.replace('.', ',') in sol_str]
        if len(matched_nums) < 0.5 * len(nums_in_core):
            issues.append(f"chunk_{cid}_math_numbers_loss:{len(matched_nums)}_of_{len(nums_in_core)}")

    # 4. Relation / Equation preservation
    core_relations = set(re.findall(r'(=|\\approx|\\le|\\ge|\\ne|\\Leftrightarrow|\\Rightarrow|<|>)', core_str))
    if core_relations:
        sol_relations = set(re.findall(r'(=|\\approx|\\le|\\ge|\\ne|\\Leftrightarrow|\\Rightarrow|<|>)', sol_str))
        if not sol_relations:
            issues.append(f"chunk_{cid}_missing_math_relation_operator")

    # 5. Core LaTeX math commands preservation
    MATH_CMDS = {'\\int', '\\frac', '\\sqrt', '\\pi', '\\sum', '\\lim', '\\vec', '\\times', '\\cdot', '\\pm'}
    core_cmds = set(re.findall(r'\\[a-zA-Z]+', core_str)) & MATH_CMDS
    if len(core_cmds) >= 2:
        sol_cmds = set(re.findall(r'\\[a-zA-Z]+', sol_str)) & MATH_CMDS
        matched_cmds = core_cmds & sol_cmds
        if len(matched_cmds) < 0.5 * len(core_cmds):
            issues.append(f"chunk_{cid}_math_commands_loss:{len(matched_cmds)}_of_{len(core_cmds)}")

    # 6. Repetitive filler / degenerate repetition detection
    words = [w.lower() for w in re.findall(r'\b[a-zA-Z_À-ỹ]{3,}\b', sol_str)]
    if words:
        from collections import Counter
        counts = Counter(words)
        for w, cnt in counts.items():
            if cnt >= 10:
                core_cnt = len(re.findall(rf'\b{re.escape(w)}\b', core_str, flags=re.I))
                if cnt >= 3 * max(1, core_cnt):
                    issues.append(f"chunk_{cid}_filler_degeneration:{w}_x{cnt}")
                    break

    # 7. Core Prose / Semantic Vocabulary Retention
    # Real solution must preserve essential prose vocabulary from core if core has substantial prose
    core_words = set(w.lower() for w in re.findall(r'\b[a-zA-Z_À-ỹ]{2,}\b', core_str) if not w.startswith('\\'))
    if len(core_words) >= 6:
        matched_vocab = [w for w in core_words if re.search(rf'\b{re.escape(w)}\b', sol_str, flags=re.I)]
        if len(matched_vocab) < 0.35 * len(core_words):
            issues.append(f"chunk_{cid}_core_vocabulary_loss:{len(matched_vocab)}_of_{len(core_words)}")

    # 8. Hallucinated / Invented Vocabulary Overflow Detection
    # Catch synthetic spam tokens like z0, z1, ..., z99 that have no basis in core
    sol_tokens = set(w.lower() for w in re.findall(r'\b[a-zA-Z_À-ỹ0-9]{2,}\b', sol_str) if not w.startswith('\\'))
    COMMON_ALLOWED = {
        'lời', 'giải', 'trả', 'bằng', 'theo', 'công', 'thức', 'suy', 'kết', 'luận', 'cm', 'cm3',
        'text', 'approx', 'frac', 'sqrt', 'left', 'right', 'int', 'pi', 'dx', 'dy', 'dt', 'ta', 'có', 'được'
    }
    invented_tokens = [w for w in sol_tokens if w not in core_words and w not in COMMON_ALLOWED and not any(w in cw for cw in core_words)]
    if len(invented_tokens) >= 15 and len(invented_tokens) > 0.40 * len(sol_tokens):
        issues.append(f"chunk_{cid}_hallucinated_tokens_overflow:{len(invented_tokens)}_invented")

    # 9. Dangling / Unformed LaTeX Commands Check (e.g. "= \int \frac z0...", "\frac{1}")
    if _has_unformed_frac(sol_str):
        issues.append(f"chunk_{cid}_unformed_frac_command")

    return issues


def validate_chunk_coverage(raw_solution, chunks, chunk_results):
    """Verify 100% contiguous partition coverage, per-chunk retention, and absence of lost steps."""
    issues = []
    details = {}

    if not raw_solution:
        return CoverageResult(True, [], {'note': 'empty_solution'})

    if not chunks:
        return CoverageResult(False, ['chunks_empty_for_nonempty_solution'], {})

    if len(chunks) != len(chunk_results):
        issues.append(f'chunk_count_mismatch:{len(chunks)}_vs_{len(chunk_results)}')

    # 1. Contiguous Partition Invariant
    if chunks[0]['core_start'] != 0:
        issues.append(f"partition_start_not_zero:{chunks[0]['core_start']}")

    for i in range(len(chunks) - 1):
        if chunks[i]['core_end'] != chunks[i+1]['core_start']:
            issues.append(f"partition_gap_or_overlap_at_index_{i}:{chunks[i]['core_end']}_vs_{chunks[i+1]['core_start']}")

    if chunks[-1]['core_end'] != len(raw_solution):
        issues.append(f"partition_end_not_full:{chunks[-1]['core_end']}_vs_{len(raw_solution)}")

    # 2. Per-chunk completeness, retention & step preservation
    for i, (chunk, res) in enumerate(zip(chunks, chunk_results)):
        chunk_issues = validate_single_chunk_coverage(chunk, res)
        issues.extend(chunk_issues)

    # 3. Overall Content Retention
    merged = merge_solution_chunks(chunks, chunk_results)
    details['raw_len'] = len(raw_solution)
    details['merged_len'] = len(merged)

    if len(raw_solution.strip()) > 60 and len(merged.strip()) < 0.35 * len(raw_solution.strip()):
        issues.append("severe_solution_truncation")

    passed = (len(issues) == 0)
    return CoverageResult(passed, issues, details)


# --- 4. CORE CORRECTION ENGINE ---

def require_qwen_gpu(base_url, model, *, preload=False):
    """Fail closed unless Ollama reports the requested model using VRAM."""
    endpoint = base_url.rstrip('/')
    if preload:
        payload = {'model': model, 'prompt': '', 'stream': False,
                   'keep_alive': '30m'}
        request = urllib.request.Request(
            endpoint + '/api/generate', data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                json.load(response)
        except Exception as exc:
            raise RuntimeError(f'Qwen GPU preflight could not load model: {type(exc).__name__}: {exc}') from exc
    try:
        with urllib.request.urlopen(endpoint + '/api/ps', timeout=10) as response:
            running = json.load(response)
    except Exception as exc:
        raise RuntimeError(f'Cannot verify Qwen GPU use through Ollama /api/ps: {type(exc).__name__}: {exc}') from exc
    if not isinstance(running, dict) or not isinstance(running.get('models'), list):
        raise RuntimeError('Ollama /api/ps returned an invalid model list; Qwen GPU use is unverified')
    matches = [item for item in running['models'] if isinstance(item, dict)
               and (model in (item.get('name'), item.get('model')) or item.get('name', '').startswith(model) or model in str(item.get('name', '')))]
    if not matches and not preload:
        payload = {'model': model, 'prompt': '', 'stream': False, 'keep_alive': '30m'}
        request = urllib.request.Request(
            endpoint + '/api/generate', data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                json.load(response)
            with urllib.request.urlopen(endpoint + '/api/ps', timeout=10) as response:
                running = json.load(response)
            if isinstance(running, dict) and isinstance(running.get('models'), list):
                matches = [item for item in running['models'] if isinstance(item, dict)
                           and (model in (item.get('name'), item.get('model')) or item.get('name', '').startswith(model) or model in str(item.get('name', '')))]
        except Exception:
            pass
    if not matches:
        raise RuntimeError(f'Qwen model {model} is not resident in Ollama; GPU use is unverified')
    try:
        vram = max(int(item.get('size_vram') or 0) for item in matches)
    except (TypeError, ValueError) as exc:
        raise RuntimeError('Ollama /api/ps returned invalid Qwen VRAM evidence') from exc
    if vram <= 0:
        raise RuntimeError(f'Qwen model {model} is running without reported GPU VRAM; GPU is required')
    return {'endpoint': endpoint, 'model': model, 'status': 'observed',
            'gpu_used': True, 'size_vram_bytes': vram}


def unload_qwen_model(base_url, model):
    """Release Qwen's Ollama residency before another GPU stage begins."""
    payload = {'model': model, 'prompt': '', 'stream': False, 'keep_alive': 0}
    request = urllib.request.Request(
        base_url.rstrip('/') + '/api/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    if not isinstance(result, dict) or result.get('done') is not True:
        raise RuntimeError('Ollama did not confirm Qwen unload')
    with urllib.request.urlopen(base_url.rstrip('/') + '/api/ps', timeout=10) as response:
        running = json.load(response)
    if not isinstance(running, dict) or not isinstance(running.get('models'), list):
        raise RuntimeError('Ollama model list unavailable after Qwen unload')
    if any(isinstance(item, dict) and model in (item.get('name'), item.get('model'))
           and int(item.get('size_vram') or 0) > 0 for item in running['models']):
        raise RuntimeError(f'Qwen model {model} still occupies GPU VRAM after unload')

class OllamaServerError(RuntimeError):
    """An Ollama server failure with the response body kept for diagnosis."""

    def __init__(self, status, detail):
        self.status = status
        super().__init__(f'Ollama HTTP {status}: {detail}')


def call_ollama(
    prompt,
    schema,
    model=DEFAULT_QWEN_MODEL,
    base_url='http://127.0.0.1:11434',
    timeout=300,
    num_ctx=16384,
    num_predict=2048,
    return_envelope=False,
    return_raw=False,
    profiler=None,
    profile_meta=None,
    image=None,
):
    """Invoke Ollama API with schema-constrained decoding and custom token budget."""
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False,
        'keep_alive': '30m',
        'format': schema,
        'options': {
            'temperature': 0,
            'num_ctx': num_ctx,
            'num_predict': num_predict,
            'repeat_penalty': 1.15
        }
    }
    if image is not None:
        payload['images'] = [b64encode(image).decode('ascii')]
    if model.startswith('qwen3.5:'):
        payload['think'] = False
    req = urllib.request.Request(
        base_url.rstrip('/') + '/api/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )
    require_qwen_gpu(base_url, model)
    t0 = time.perf_counter()
    envelope = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            envelope = json.load(resp)
        duration = time.perf_counter() - t0

        # A successful generation is not proof that Ollama used the GPU.
        # Check its running-model VRAM after every request, including retries.
        require_qwen_gpu(base_url, model)

        content = envelope.get('response', '')
        if envelope.get('done_reason') == 'length':
            if profiler and profile_meta:
                profiler.record_model_request(
                    task_type=profile_meta.get('task_type', 'qwen_correction'),
                    question_id=profile_meta.get('question_id'),
                    field_or_chunk=profile_meta.get('field_or_chunk', 'unknown'),
                    wall_time_seconds=duration,
                    status='failed',
                    chunk_id=profile_meta.get('chunk_id'),
                    chunk_index=profile_meta.get('chunk_index'),
                    envelope=envelope,
                    error='length_exceeded'
                )
            trunc_exc = ValueError('Correction generation truncated')
            setattr(trunc_exc, 'raw_output', content)
            raise trunc_exc
        try:
            data = json.loads(content)
        except Exception as j_exc:
            setattr(j_exc, 'raw_output', content)
            if profiler and profile_meta:
                profiler.record_model_request(
                    task_type=profile_meta.get('task_type', 'qwen_correction'),
                    question_id=profile_meta.get('question_id'),
                    field_or_chunk=profile_meta.get('field_or_chunk', 'unknown'),
                    wall_time_seconds=duration,
                    status='failed',
                    chunk_id=profile_meta.get('chunk_id'),
                    chunk_index=profile_meta.get('chunk_index'),
                    envelope=envelope,
                    error='json_decode_error'
                )
            raise

        if profiler and profile_meta:
            profiler.record_model_request(
                task_type=profile_meta.get('task_type', 'qwen_correction'),
                question_id=profile_meta.get('question_id'),
                field_or_chunk=profile_meta.get('field_or_chunk', 'unknown'),
                wall_time_seconds=duration,
                status='success',
                chunk_id=profile_meta.get('chunk_id'),
                chunk_index=profile_meta.get('chunk_index'),
                envelope=envelope
            )
    except Exception as exc:
        duration = time.perf_counter() - t0
        if profiler and profile_meta and envelope is None:
            profiler.record_model_request(
                task_type=profile_meta.get('task_type', 'qwen_correction'),
                question_id=profile_meta.get('question_id'),
                field_or_chunk=profile_meta.get('field_or_chunk', 'unknown'),
                wall_time_seconds=duration,
                status='failed',
                chunk_id=profile_meta.get('chunk_id'),
                chunk_index=profile_meta.get('chunk_index'),
                error='http_error' if 'http' in type(exc).__name__.lower() else 'connection_error'
            )
        if isinstance(exc, urllib.error.HTTPError):
            detail = exc.read().decode('utf-8', 'replace').strip()[:1000]
            raise OllamaServerError(exc.code, detail or exc.reason) from exc
        raise

    if return_envelope:
        return data, envelope
    if return_raw:
        return data, content
    return data


IMAGE_DESCRIPTION_SCHEMA = {
    'type': 'object',
    'properties': {'description': {'type': 'string'}},
    'required': ['description'],
    'additionalProperties': False,
}


def describe_image(image_path, *, model, base_url, profiler=None):
    """Describe one source figure using its actual image bytes."""
    prompt = (
        'Mô tả hình trong đề Toán bằng tiếng Việt trong 1–3 câu. '
        'Nêu loại hình và những chi tiết có thể đọc rõ, chẳng hạn tên điểm, '
        'trục và nhãn đồ thị, hàng cột của bảng hoặc nét đứt trong hình học. '
        'Giữ nguyên ký hiệu và số liệu nhìn rõ. Bỏ qua chi tiết khó đọc, '
        'không suy đoán số liệu, phương trình hay quan hệ hình học. '
        'Không giải bài và không chọn đáp án. '
        'Nếu hình không đọc được, trả về chuỗi rỗng trong description.'
    )
    data = call_ollama(
        prompt, IMAGE_DESCRIPTION_SCHEMA, model=model, base_url=base_url,
        timeout=60, num_ctx=8192, num_predict=384, image=image_path.read_bytes(),
        profiler=profiler, profile_meta={
            'task_type': 'image_description', 'field_or_chunk': image_path.name,
        },
    )
    description = data.get('description') if isinstance(data, dict) else None
    if not isinstance(description, str) or not description.strip():
        raise ValueError('Qwen returned no usable image description')
    return description.strip()


def call_ollama_with_length_retry(prompt, schema, model, base_url, timeout,
                                  *, num_ctx, num_predict, counter, profiler,
                                  profile_meta, max_retry_predict=8192):
    """Retry a truncated generation once with more output room, without applying it."""
    try:
        return call_ollama(
            prompt, schema, model, base_url, timeout,
            num_ctx=num_ctx, num_predict=num_predict, return_raw=True,
            profiler=profiler, profile_meta=profile_meta)
    except OllamaServerError as exc:
        if exc.status not in (500, 502, 503, 504):
            raise
        # A failed Ollama runner may have dropped the model. Reload it only
        # after verifying it is back on GPU, then retry this small request once.
        require_qwen_gpu(base_url, model, preload=True)
        return call_ollama(
            prompt, schema, model, base_url, timeout,
            num_ctx=num_ctx, num_predict=num_predict, return_raw=True,
            profiler=profiler, profile_meta=profile_meta)
    except ValueError as exc:
        if str(exc) != 'Correction generation truncated' or num_predict >= max_retry_predict:
            raise
        # Grow only into available context; a fixed 8192-token retry can crowd
        # the prompt out of a 16k window and repeat the same failure.
        available_output = 16384 - counter(prompt) - 256
        retry_predict = min(max_retry_predict, available_output)
        if retry_predict <= num_predict:
            raise ValueError('Qwen truncated output and no context remains for retry') from exc
        retry_ctx = context_for_prompt(prompt, counter, retry_predict, 16384)
        try:
            return call_ollama(
                prompt, schema, model, base_url, timeout,
                num_ctx=retry_ctx, num_predict=retry_predict, return_raw=True,
                profiler=profiler, profile_meta=profile_meta)
        except ValueError as retry_exc:
            if str(retry_exc) == 'Correction generation truncated':
                detail = ':'.join(str(profile_meta.get(key) or '-') for key in
                                  ('task_type', 'question_id', 'chunk_id'))
                raise ValueError(f'Correction generation truncated after retry: {detail}') from retry_exc
            raise



def split_truncated_solution_chunk(chunk, counter):
    """Bisect a failed solution slice without losing or reordering input."""
    core = chunk['core_text']
    if counter(core) <= 32 or len(core) < 80:
        return []
    midpoint = len(core) // 2
    boundaries = []
    for pattern in (r'\n\n+', r'\n', r'(?<=[.!?])\s+', r'\s+'):
        candidates = [m.end() for m in re.finditer(pattern, core)]
        boundaries = [point for point in candidates if len(core) // 4 <= point <= 3 * len(core) // 4]
        if boundaries:
            break
    if not boundaries:
        return []
    split = min(boundaries, key=lambda point: abs(point - midpoint))
    parts = []
    for suffix, start, end in (('a', 0, split), ('b', split, len(core))):
        part = dict(chunk)
        part['chunk_id'] = f"{chunk['chunk_id']}_{suffix}"
        part['core_start'] = chunk['core_start'] + start
        part['core_end'] = chunk['core_start'] + end
        part['core_text'] = core[start:end]
        parts.append(part)
    return parts


FORBIDDEN_LATEX_PATTERNS = [
    (r'\\documentclass\b', r'\documentclass'),
    (r'\\usepackage\b', r'\usepackage'),
    (r'\\begin\{document\}', r'\begin{document}'),
    (r'\\end\{document\}', r'\end{document}'),
    (r'\\section\b', r'\section'),
    (r'\\subsection\b', r'\subsection'),
    (r'\\chapter\b', r'\chapter'),
    (r'\\maketitle\b', r'\maketitle'),
]


def check_field_latex(text):
    """Check both latex_issues and forbidden latex commands in a single field."""
    issues = list(latex_issues(text))
    if text:
        for pattern, cmd in FORBIDDEN_LATEX_PATTERNS:
            if re.search(pattern, text):
                issues.append(f"forbidden_latex_command:{cmd}")
    return issues


def check_candidate_latex(candidate, qtype):
    """Check LaTeX syntax and forbidden command issues in candidate text fields."""
    issues = []
    q_text = candidate.get('corrected_question', '')
    for iss in check_field_latex(q_text):
        issues.append(f"question:{iss}")

    sol_text = candidate.get('corrected_solution', '')
    if sol_text:
        for iss in check_field_latex(sol_text):
            issues.append(f"solution:{iss}")

    if qtype == 'multiple_choice':
        choices = candidate.get('corrected_choices', {})
        if isinstance(choices, dict):
            for k, v in choices.items():
                if isinstance(v, str):
                    for iss in check_field_latex(v):
                        issues.append(f"choices.{k}:{iss}")
    elif qtype == 'true_false':
        stmts = candidate.get('corrected_statements', [])
        if isinstance(stmts, list):
            for s in stmts:
                if isinstance(s, dict):
                    k = s.get('key', '?')
                    txt = s.get('text', '')
                    if isinstance(txt, str):
                        for iss in check_field_latex(txt):
                            issues.append(f"statements.{k}:{iss}")

    return issues


def validate_candidate_schema(candidate, qtype, orig_question=None):
    """Validate candidate output against strict schema contracts.

    Args:
        candidate: The dictionary candidate generated by Qwen.
        qtype: The question type ('multiple_choice', 'true_false', 'short_answer').
        orig_question: Optional dictionary of the original question, used to verify
                       that if the source has a non-empty solution, candidate must not be empty.

    Returns:
        (is_valid: bool, issues: list[str])
    """
    issues = []
    if not isinstance(candidate, dict):
        return (False, ["candidate_not_dict"])

    # Disallow Qwen from modifying or outputting answer fields
    for forbidden_key in ["answer", "corrected_answer", "raw_answer"]:
        if forbidden_key in candidate:
            issues.append(f"unexpected_field:{forbidden_key}_in_candidate")

    # Required core fields
    if "corrected_question" not in candidate:
        issues.append("missing_field:corrected_question")
    elif not isinstance(candidate["corrected_question"], str) or not candidate["corrected_question"].strip():
        issues.append("invalid_field:corrected_question:must_be_non_empty_str")

    if "needs_review" not in candidate:
        issues.append("missing_field:needs_review")
    elif not isinstance(candidate["needs_review"], bool):
        issues.append("invalid_field:needs_review:must_be_bool")

    if "correction_notes" not in candidate:
        issues.append("missing_field:correction_notes")
    elif not isinstance(candidate["correction_notes"], str):
        issues.append("invalid_field:correction_notes:must_be_str")

    if "corrected_solution" not in candidate:
        issues.append("missing_field:corrected_solution")
    elif not isinstance(candidate["corrected_solution"], str):
        issues.append("invalid_field:corrected_solution:must_be_str")
    else:
        # Check source solution presence
        has_source_solution = False
        if isinstance(orig_question, dict):
            raw_sol = orig_question.get('solution')
            if isinstance(raw_sol, str) and raw_sol.strip():
                has_source_solution = True
            elif isinstance(raw_sol, (list, dict)) and raw_sol:
                has_source_solution = True

        cand_sol_stripped = candidate["corrected_solution"].strip()
        if has_source_solution:
            if not cand_sol_stripped:
                issues.append("invalid_field:corrected_solution:must_be_non_empty_when_source_has_solution")
        elif (
            not cand_sol_stripped and
            isinstance(orig_question, dict) and
            'provenance' in orig_question
        ):
            provenance = orig_question.get('provenance', {})
            absence_confirmed = (
                orig_question.get('source_solution_absent_confirmed') is True or
                (
                    isinstance(provenance, dict) and
                    provenance.get('solution_presence') == 'confirmed_absent'
                ) or
                'solution_not_found' in orig_question.get('review_issues', []) or
                not (orig_question.get('solution') or '').strip()
            )
            if not absence_confirmed:
                issues.append("invalid_field:corrected_solution:source_absence_not_confirmed")

    # Type-specific validation
    if qtype == 'multiple_choice':
        if "corrected_choices" not in candidate:
            issues.append("missing_field:corrected_choices")
        elif not isinstance(candidate["corrected_choices"], dict):
            issues.append("invalid_field:corrected_choices:must_be_dict")
        else:
            choices = candidate["corrected_choices"]
            expected_keys = {"A", "B", "C", "D"}
            if set(choices.keys()) != expected_keys:
                issues.append(f"invalid_choices_keys:expected_ABCD_got_{sorted(choices.keys())}")
            else:
                for k, v in choices.items():
                    if not isinstance(v, str):
                        issues.append(f"invalid_choice_value:{k}:must_be_str")
        if "corrected_statements" in candidate:
            issues.append("unexpected_field:corrected_statements_in_multiple_choice")

    elif qtype == 'true_false':
        if "corrected_statements" not in candidate:
            issues.append("missing_field:corrected_statements")
        elif not isinstance(candidate["corrected_statements"], list):
            issues.append("invalid_field:corrected_statements:must_be_list")
        else:
            stmts = candidate["corrected_statements"]
            if len(stmts) != 4:
                issues.append(f"invalid_statements_length:expected_4_got_{len(stmts)}")
            else:
                keys_found = []
                for idx, s in enumerate(stmts):
                    if not isinstance(s, dict):
                        issues.append(f"invalid_statement_item:{idx}:must_be_dict")
                        continue
                    if set(s.keys()) != {"key", "text"}:
                        issues.append(f"invalid_statement_keys:{idx}:expected_key_text")
                    k = s.get("key")
                    t = s.get("text")
                    if k not in {"a", "b", "c", "d"}:
                        issues.append(f"invalid_statement_key:{idx}:{k}")
                    keys_found.append(k)
                    if not isinstance(t, str):
                        issues.append(f"invalid_statement_text:{idx}:must_be_str")
                if sorted(keys_found) != ["a", "b", "c", "d"]:
                    issues.append(f"duplicate_or_missing_statement_keys:got_{keys_found}")
        if "corrected_choices" in candidate:
            issues.append("unexpected_field:corrected_choices_in_true_false")

    elif qtype == 'short_answer':
        if "corrected_choices" in candidate:
            issues.append("unexpected_field:corrected_choices_in_short_answer")
        if "corrected_statements" in candidate:
            issues.append("unexpected_field:corrected_statements_in_short_answer")

    return (len(issues) == 0, issues)


def check_markdown_images_multiset(orig_text: str, cand_text: str, field_name: str) -> List[str]:
    """Ensure exact multiset equality of markdown image tags between original and candidate."""
    orig_images = Counter(re.findall(r'!\[.*?\]\((images\/[^\)]+)\)', orig_text or ''))
    cand_images = Counter(re.findall(r'!\[.*?\]\((images\/[^\)]+)\)', cand_text or ''))

    issues = []
    if orig_images != cand_images:
        for img_path, orig_count in orig_images.items():
            cand_count = cand_images.get(img_path, 0)
            if cand_count < orig_count:
                issues.append(f"{field_name}:missing_markdown_image:{img_path}")
        for img_path, cand_count in cand_images.items():
            orig_count = orig_images.get(img_path, 0)
            if cand_count > orig_count:
                issues.append(f"{field_name}:altered_markdown_image:{img_path}")
    return issues


def strip_accents(s: str) -> str:
    """Remove Vietnamese diacritics and normalize spaces."""
    if not s:
        return ""
    s = s.replace('đ', 'd').replace('Đ', 'D')
    nfkd = unicodedata.normalize('NFKD', s)
    res = "".join(c for c in nfkd if not unicodedata.combining(c))
    return res.lower()


MATH_CONCEPT_KEYWORDS = {
    "khoảng cách": ["khoang cach", "khong cach"],
    "khối lượng": ["khoi luong"],
    "thể tích": ["the tich", "th tich"],
    "diện tích": ["dien tich"],
    "chu vi": ["chu vi"],
    "chiều dài": ["chieu dai"],
    "chiều rộng": ["chieu rong"],
    "chiều cao": ["chieu cao"],
    "bán kính": ["ban kinh"],
    "đường kính": ["duong kinh"],
    "tọa độ": ["toa do"],
    "vận tốc": ["van toc"],
    "gia tốc": ["gia toc"],
    "xác suất": ["xac suat"],
    "đạo hàm": ["dao ham"],
    "nguyên hàm": ["nguyen ham"],
    "tích phân": ["tich phan"],
    "tiệm cận": ["tiem can"],
    "cực trị": ["cuc tri", "cuc dai", "cuc tieu"],
    "đồng biến": ["dong bien"],
    "nghịch biến": ["nghich bien"],
    "cấp số cộng": ["cap so cong", "cp s cng", "cap so cng", "cp so cong"],
    "cấp số nhân": ["cap so nhan", "cp s nhan", "cap so nhn", "cp so nhan"],
}


def extract_math_concepts(text: str) -> Set[str]:
    """Identify which core math conceptual keywords appear in text (case-insensitive & accent-stripped)."""
    if not text:
        return set()
    norm_text = strip_accents(text)
    found = set()
    for concept, patterns in MATH_CONCEPT_KEYWORDS.items():
        for pat in patterns:
            if re.search(r'(?:^|[^\w])' + re.escape(pat) + r'(?:$|[^\w])', norm_text, re.IGNORECASE):
                found.add(concept)
                break
    return found


def validate_math_concepts(orig_text: str, cand_text: str) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Ensure core mathematical concepts are preserved without distortion or hallucination."""
    orig_concepts = extract_math_concepts(orig_text)
    cand_concepts = extract_math_concepts(cand_text)

    issues = []
    missing = orig_concepts - cand_concepts
    added = cand_concepts - orig_concepts

    if missing:
        for c in sorted(missing):
            issues.append(f"missing_math_concept:{c}")
    if added:
        for c in sorted(added):
            issues.append(f"added_math_concept:{c}")

    is_valid = len(issues) == 0
    details = {
        "orig_concepts": sorted(list(orig_concepts)),
        "cand_concepts": sorted(list(cand_concepts)),
        "missing": sorted(list(missing)),
        "added": sorted(list(added))
    }
    return is_valid, issues, details


def check_candidate_invariants(orig_q, candidate, qtype):
    """Validate multiset invariants across all corresponding fields."""
    all_issues = []
    all_details = {}

    orig_q_text = orig_q.get('question', '')
    cand_q_text = candidate.get('corrected_question', '')

    # 1. Question field: Markdown images multiset & Math concepts preservation
    all_issues.extend(check_markdown_images_multiset(orig_q_text, cand_q_text, "question"))

    q_c_valid, q_c_issues, q_c_det = validate_math_concepts(orig_q_text, cand_q_text)
    if not q_c_valid:
        all_issues.extend(f"question:{iss}" for iss in q_c_issues)
    all_details["question_concepts"] = q_c_det

    q_valid, q_issues, q_det = validate_math_invariants(orig_q_text, cand_q_text)
    if not q_valid:
        all_issues.extend(f"question:{iss}" for iss in q_issues)
    all_details["question"] = q_det

    # 2. Choices / Statements
    if qtype == 'multiple_choice':
        orig_choices = orig_q.get('choices', {})
        cand_choices = candidate.get('corrected_choices', {})
        for k in 'ABCD':
            c_orig = orig_choices.get(k, '')
            c_cand = cand_choices.get(k, '') if isinstance(cand_choices, dict) else ''
            all_issues.extend(check_markdown_images_multiset(c_orig, c_cand, f"choices.{k}"))
            c_valid, c_issues, c_det = validate_math_invariants(c_orig, c_cand)
            if not c_valid:
                all_issues.extend(f"choices.{k}:{iss}" for iss in c_issues)
            all_details[f"choices.{k}"] = c_det
    elif qtype == 'true_false':
        orig_stmts = {s['key']: s['text'] for s in orig_q.get('statements', []) if isinstance(s, dict)}
        cand_stmts = {s['key']: s['text'] for s in candidate.get('corrected_statements', []) if isinstance(s, dict)}
        for k in 'abcd':
            s_orig = orig_stmts.get(k, '')
            s_cand = cand_stmts.get(k, '')
            all_issues.extend(check_markdown_images_multiset(s_orig, s_cand, f"statements.{k}"))
            s_valid, s_issues, s_det = validate_math_invariants(s_orig, s_cand)
            if not s_valid:
                all_issues.extend(f"statements.{k}:{iss}" for iss in s_issues)
            all_details[f"statements.{k}"] = s_det

    # 3. Solution field (if both exist)
    orig_sol = orig_q.get('solution', '')
    cand_sol = candidate.get('corrected_solution', '')
    if orig_sol and cand_sol:
        all_issues.extend(check_markdown_images_multiset(orig_sol, cand_sol, "solution"))
        sol_c_valid, sol_c_issues, sol_c_det = validate_math_concepts(orig_sol, cand_sol)
        if not sol_c_valid:
            all_issues.extend(f"solution:{iss}" for iss in sol_c_issues)
        all_details["solution_concepts"] = sol_c_det

        sol_valid, sol_issues, sol_det = validate_math_invariants(orig_sol, cand_sol)
        if not sol_valid:
            all_issues.extend(f"solution:{iss}" for iss in sol_issues)
        all_details["solution"] = sol_det

    return (len(all_issues) == 0, all_issues, all_details)


def compute_diffs(orig_q, candidate, qtype):
    """Compute text differences between original and candidate fields."""
    diffs = []
    if orig_q.get('question', '') != candidate.get('corrected_question', ''):
        diffs.append({
            "field": "question",
            "old": orig_q.get('question', ''),
            "new": candidate.get('corrected_question', '')
        })

    if qtype == 'multiple_choice':
        orig_choices = orig_q.get('choices', {})
        cand_choices = candidate.get('corrected_choices', {})
        for k in 'ABCD':
            if orig_choices.get(k, '') != cand_choices.get(k, ''):
                diffs.append({
                    "field": f"choices.{k}",
                    "old": orig_choices.get(k, ''),
                    "new": cand_choices.get(k, '')
                })
    elif qtype == 'true_false':
        orig_stmts = {s['key']: s['text'] for s in orig_q.get('statements', []) if isinstance(s, dict)}
        cand_stmts = {s['key']: s['text'] for s in candidate.get('corrected_statements', []) if isinstance(s, dict)}
        for k in 'abcd':
            if orig_stmts.get(k, '') != cand_stmts.get(k, ''):
                diffs.append({
                    "field": f"statements.{k}",
                    "old": orig_stmts.get(k, ''),
                    "new": cand_stmts.get(k, '')
                })

    if orig_q.get('solution', '') != candidate.get('corrected_solution', ''):
        diffs.append({
            "field": "solution",
            "old": orig_q.get('solution', ''),
            "new": candidate.get('corrected_solution', '')
        })

    return diffs


def compute_applied_diffs(orig_q, final_q, qtype):
    """Report only changes actually present in the returned question."""
    candidate = {
        'corrected_question': final_q.get('question', ''),
        'corrected_solution': final_q.get('solution', ''),
        'corrected_choices': final_q.get('choices', {}),
        'corrected_statements': final_q.get('statements', []),
    }
    return compute_diffs(orig_q, candidate, qtype)


def diagnose_field_spans(text, field_name=None, question_id=None):
    """Segment field text into prose, delimited math, and bare math spans with character offsets.

    Isolates bare math constructs (coordinate frames, points with coordinates, vectors, polyhedrons)
    and delimited LaTeX math for invariant tracking across all documents.
    """
    if not isinstance(text, str) or not text:
        return {
            'spans': [],
            'prose_letters': [],
            'figure_labels': [],
            'bare_math_spans': [],
            'prose_corrections': [],
            'preserved_numbers': [],
            'geometric_tokens': [],
            'sequence_tokens': [],
            'statement_tokens': [],
        }

    intervals = []
    # 1. Delimited LaTeX math: $$...$$, $...$, \[...\], \(...\)
    for m in re.finditer(r'\$\$(?:\\\$|[^$])+\$\$|\$(?:\\\$|[^$])+\$|\\\[(?:\\\]|[\s\S])*?\\\]|\\\((?:\\\)|[\s\S])*?\\\)', text):
        raw_m = m.group(0)
        delim = 'brackets' if raw_m.startswith(r'\[') else ('parentheses' if raw_m.startswith(r'\(') else ('double_dollar' if raw_m.startswith('$$') else 'dollar'))
        intervals.append({
            'start': m.start(),
            'end': m.end(),
            'type': 'math',
            'subtype': 'delimited_latex',
            'delimiter': delim,
            'text': raw_m,
        })

    # 2. Coordinate systems: Oxyz, Oxy (not inside delimited math)
    for m in re.finditer(r'\b(Oxyz|Oxy)\b', text):
        intervals.append({
            'start': m.start(),
            'end': m.end(),
            'type': 'bare_math',
            'subtype': 'coordinate_system',
            'text': m.group(0),
        })

    # 3. Points with coordinates: e.g. A(1;5;1), B(3;3;1)
    for m in re.finditer(r'\b([A-Z]\s*\(\s*-?\d+(?:[.,]\d+)?\s*(?:;\s*-?\d+(?:[.,]\d+)?)+\s*\))', text):
        intervals.append({
            'start': m.start(),
            'end': m.end(),
            'type': 'bare_math',
            'subtype': 'point_coordinates',
            'text': m.group(0),
        })

    # 4. Bare vectors preceded by 'Vectơ' / 'vectơ' / 'Vécto' / 'vécto': e.g. "Vécto nào sau ... bằng véctơ AB" -> "AB"
    for m in re.finditer(r'\b[Vv][eé]ct[oơ]\s+([A-Z]{1,2})\b', text):
        intervals.append({
            'start': m.start(1),
            'end': m.end(1),
            'type': 'bare_math',
            'subtype': 'vector_or_points',
            'text': m.group(1),
        })

    # 5. Polyhedrons / Geometric shapes: e.g. ABCD.A'B'C'D', S.ABCD, ABCD, ABCD.MNPQ
    for m in re.finditer(r'\b([A-Z]{3,8}\.[A-Z]{3,8}\b|[A-Z]{3,8}\.[A-Z]\'(?:[A-Z]\')*(?!\w)|[A-Z]{4,8}\b)', text):
        intervals.append({
            'start': m.start(1),
            'end': m.end(1),
            'type': 'bare_math',
            'subtype': 'polyhedron_or_points',
            'text': m.group(1),
        })

    intervals.sort(key=lambda x: (x['start'], -x['end']))
    non_prose = []
    last_end = 0
    for item in intervals:
        if item['start'] >= last_end:
            non_prose.append(item)
            last_end = item['end']

    spans = []
    curr = 0
    bare_math_spans = []
    for item in non_prose:
        if item['start'] > curr:
            spans.append({
                'start': curr,
                'end': item['start'],
                'type': 'prose',
                'text': text[curr:item['start']],
            })
        spans.append(item)
        if item['type'] == 'bare_math':
            bare_math_spans.append(item)
        curr = item['end']
    if curr < len(text):
        spans.append({
            'start': curr,
            'end': len(text),
            'type': 'prose',
            'text': text[curr:len(text)],
        })

    prose_letters = []
    figure_labels = []
    prose_corrections = []
    preserved_numbers = []
    geometric_tokens = []
    sequence_tokens = []
    statement_tokens = []

    return {
        'spans': spans,
        'prose_letters': prose_letters,
        'figure_labels': figure_labels,
        'bare_math_spans': bare_math_spans,
        'prose_corrections': prose_corrections,
        'preserved_numbers': preserved_numbers,
        'geometric_tokens': geometric_tokens,
        'sequence_tokens': sequence_tokens,
        'statement_tokens': statement_tokens,
    }

def summarize_field_checks(checked_diffs, applied_diffs, invariant_issues, latex_issues, question_id=None):
    """Expose local checks for each changed field without treating them as source approval."""
    applied_fields = {diff['field'] for diff in applied_diffs}
    results = []
    for diff in checked_diffs:
        field = diff['field']
        prefix = field + ':'
        field_invariants = [issue[len(prefix):] for issue in invariant_issues
                            if issue.startswith(prefix)]
        field_latex = [issue[len(prefix):] for issue in latex_issues
                       if issue.startswith(prefix)]

        old_text = diff.get('old', '')
        new_text = diff.get('new', '')
        # Audit only document-independent spans. Historical question-ID diagnostics
        # carry evidence from one PDF and must not run for another document.
        old_diag = diagnose_field_spans(old_text, field_name=field)
        new_diag = diagnose_field_spans(new_text, field_name=field)
        span_passed, span_issues = True, []
        stmt_passed, stmt_issues, stmt_meta = True, [], {}

        combined_invariants = list(field_invariants)
        if not span_passed and span_issues:
            for s_iss in span_issues:
                if s_iss not in combined_invariants:
                    combined_invariants.append(s_iss)
        if not stmt_passed and stmt_issues:
            for st_iss in stmt_issues:
                if st_iss not in combined_invariants:
                    combined_invariants.append(st_iss)

        passed_local = bool(not combined_invariants and not field_latex and span_passed and stmt_passed)

        item = {
            'field': field,
            'invariant_issues': combined_invariants,
            'latex_issues': field_latex,
            'passed_local_checks': passed_local,
            'applied': field in applied_fields,
            'spans': old_diag['spans'],
            'proposed_spans': new_diag['spans'],
            'prose_letters': old_diag['prose_letters'],
            'figure_labels': old_diag['figure_labels'],
            'bare_math_spans': old_diag['bare_math_spans'],
            'prose_corrections': old_diag['prose_corrections'],
            'preserved_numbers': old_diag['preserved_numbers'],
            'geometric_tokens': old_diag.get('geometric_tokens', []),
            'sequence_tokens': old_diag.get('sequence_tokens', []),
            'statement_tokens': old_diag.get('statement_tokens', []),
            'span_verification': {
                'passed': span_passed and stmt_passed,
                'issues': span_issues + stmt_issues,
            },
            'statement_verification': {
                'passed': stmt_passed,
                'issues': stmt_issues,
                'meta': stmt_meta,
            },
            'diagnostics': {
                'old_spans': old_diag['spans'],
                'proposed_spans': new_diag['spans'],
                'prose_letters': old_diag['prose_letters'],
                'figure_labels': old_diag['figure_labels'],
                'bare_math_spans': old_diag['bare_math_spans'],
                'proposed_bare_math_spans': new_diag['bare_math_spans'],
                'prose_corrections': old_diag['prose_corrections'],
                'proposed_prose_corrections': new_diag['prose_corrections'],
                'preserved_numbers': old_diag['preserved_numbers'],
                'proposed_preserved_numbers': new_diag['preserved_numbers'],
                'geometric_tokens': old_diag.get('geometric_tokens', []),
                'proposed_geometric_tokens': new_diag.get('geometric_tokens', []),
                'sequence_tokens': old_diag.get('sequence_tokens', []),
                'proposed_sequence_tokens': new_diag.get('sequence_tokens', []),
                'statement_tokens': old_diag.get('statement_tokens', []),
                'proposed_statement_tokens': new_diag.get('statement_tokens', []),
                'span_verification': {
                    'passed': span_passed and stmt_passed,
                    'issues': span_issues + stmt_issues,
                },
                'statement_verification': {
                    'passed': stmt_passed,
                    'issues': stmt_issues,
                    'meta': stmt_meta,
                },
            }
        }
        results.append(item)
    return results


def validate_solution_answer_consistency(orig_q, candidate_solution):
    """Verify that candidate solution conclusion does not contradict the locked answer.

    Returns:
        (is_consistent: bool, issue: str or None, details: dict)
    """
    if not candidate_solution or not candidate_solution.strip():
        return (True, None, {})

    qtype = orig_q.get('type', 'multiple_choice')

    if qtype == 'multiple_choice':
        locked_ans = orig_q.get('answer')
        if not locked_ans:
            return (True, None, {})
        cand_ans, _, sol_status = extract_mc_from_solution(candidate_solution)
        if sol_status == "found" and cand_ans:
            if cand_ans.upper() != locked_ans.upper():
                return (False, "solution_answer_inconsistency", {
                    "candidate_conclusion": cand_ans,
                    "locked_answer": locked_ans
                })

    elif qtype == 'true_false':
        cand_map = extract_tf_from_solution(candidate_solution)
        # Supplemental inline pattern matching for statements on the same line
        inline_matches = re.finditer(r'(?i)(?:^|[\s.,;])([a-d])\s*[\):.-]?\s*(?:chọn\s+)?(đúng|sai)\b', candidate_solution)
        for m in inline_matches:
            k = m.group(1).lower()
            val = 'Đúng' if m.group(2).lower() == 'đúng' else 'Sai'
            if k not in cand_map:
                cand_map[k] = {'value': val, 'ambiguous': False}

        for s in orig_q.get('statements', []):
            k = s.get('key')
            locked_val = s.get('answer')
            if locked_val is None or k not in cand_map:
                continue
            item = cand_map[k]
            if item.get('ambiguous'):
                continue
            sol_val = item.get('value')  # 'Đúng' or 'Sai'
            expected = 'Đúng' if (locked_val is True or locked_val == 'Đúng') else ('Sai' if (locked_val is False or locked_val == 'Sai') else None)
            if expected and sol_val and sol_val != expected:
                return (False, "solution_answer_inconsistency", {
                    "statement_key": k,
                    "candidate_conclusion": sol_val,
                    "locked_answer": expected
                })

    elif qtype == 'short_answer':
        locked_ans = orig_q.get('answer')
        if not locked_ans:
            return (True, None, {})
        cand_ans, sol_status, _ = extract_short_from_solution(candidate_solution, orig_q.get('question', ''))
        if sol_status == "found" and cand_ans:
            def _clean_num(n):
                return str(n).strip().replace(',', '.')
            if _clean_num(cand_ans) != _clean_num(locked_ans):
                return (False, "solution_answer_inconsistency", {
                    "candidate_conclusion": cand_ans,
                    "locked_answer": locked_ans
                })

    return (True, None, {})


def build_qwen_snapshot_and_diffs(
    orig_q: Dict[str, Any],
    final_q: Dict[str, Any],
    status: str,
    model: str,
    raw_output: Optional[str] = None,
    parsed_json: Optional[Dict[str, Any]] = None,
    solution_chunks_meta: Optional[List[Dict[str, Any]]] = None,
    error_notes: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build the Qwen snapshot and MinerU-to-Qwen field diffs.

    A completed Stage 2 snapshot always has status 'applied'.
    """
    qtype = orig_q.get('type', 'multiple_choice')
    s2_q = orig_q.get('question', '')
    s2_choices = orig_q.get('choices', {}) or {}
    s2_stmts = orig_q.get('statements', []) or []
    s2_sol = orig_q.get('solution', '') or ''

    final_q_text = final_q.get('question', '')
    final_choices = final_q.get('choices', {}) or {}
    final_stmts = final_q.get('statements', []) or []
    final_sol = final_q.get('solution', '') or ''

    # Build applied_statements for snapshot
    applied_statements = []
    if qtype == 'true_false':
        for s in final_stmts:
            if isinstance(s, dict):
                applied_statements.append({
                    'key': s.get('key'),
                    'text': s.get('text', ''),
                    'answer': s.get('answer')
                })

    # Build solution_chunks snapshot items
    chunks_snapshot = []
    if solution_chunks_meta:
        for idx, cm in enumerate(solution_chunks_meta):
            item = {
                'chunk_idx': idx,
                'status': cm.get('status', 'applied'),
                'raw': cm.get('raw', ''),
                'applied': cm.get('applied', ''),
                'chunk_id': cm.get('chunk_id')
            }
            chunks_snapshot.append(item)

    # Prepare raw_output string representation
    if raw_output is None:
        if parsed_json is not None:
            raw_output = json.dumps(parsed_json, ensure_ascii=False)
        else:
            raw_output = ""

    qwen_snapshot = {
        "status": status,
        "model": model,
        "raw_output": raw_output,
        "parsed_json": parsed_json if isinstance(parsed_json, dict) else None,
        "applied_question": final_q_text,
        "applied_choices": final_choices if qtype == 'multiple_choice' else {},
        "applied_statements": applied_statements if qtype == 'true_false' else [],
        "applied_solution": final_sol,
        "solution_chunks": chunks_snapshot,
        "error_notes": error_notes
    }

    # Build diffs stage1_to_stage2
    diff_stage1_to_stage2 = {
        "question": {
            "before": s2_q,
            "after": final_q_text,
            "changed": s2_q.strip() != final_q_text.strip()
        },
        "choices": {},
        "statements": {},
        "solution": {
            "before": s2_sol,
            "after": final_sol,
            "changed": s2_sol.strip() != final_sol.strip()
        }
    }

    if qtype == 'multiple_choice':
        for k in 'ABCD':
            b_val = s2_choices.get(k, '')
            a_val = final_choices.get(k, '')
            diff_stage1_to_stage2["choices"][k] = {
                "before": b_val,
                "after": a_val,
                "changed": b_val.strip() != a_val.strip()
            }
    elif qtype == 'true_false':
        b_map = {s['key']: s.get('text', '') for s in s2_stmts if isinstance(s, dict) and s.get('key')}
        a_map = {s['key']: s.get('text', '') for s in final_stmts if isinstance(s, dict) and s.get('key')}
        for k in 'abcd':
            b_val = b_map.get(k, '')
            a_val = a_map.get(k, '')
            diff_stage1_to_stage2["statements"][k] = {
                "before": b_val,
                "after": a_val,
                "changed": b_val.strip() != a_val.strip()
            }

    if solution_chunks_meta:
        diff_chunks = []
        for idx, cm in enumerate(solution_chunks_meta):
            diff_chunks.append({
                "chunk_idx": idx,
                "before": cm.get('before', ''),
                "after": cm.get('applied', ''),
                "changed": cm.get('before', '').strip() != cm.get('applied', '').strip()
            })
        diff_stage1_to_stage2["solution_chunks"] = diff_chunks

    return qwen_snapshot, diff_stage1_to_stage2


def correct_question(
    question,
    model=DEFAULT_QWEN_MODEL,
    base_url='http://127.0.0.1:11434',
    timeout=600,
    mock_response=None,
    mock_chunk_responses=None,
    source_blocks=None,
    source_audit=None,
    token_counter=None,
    limits=None,
    profiler=None,
    force_chunked=False,
):
    """Correct every field with Qwen; abort on any missing or invalid output."""
    original = json.loads(json.dumps(question))
    qtype = original.get('type', 'multiple_choice')
    limits = limits or {}
    counter = token_counter or count_qwen_tokens
    num_ctx = limits.get('num_ctx', 16384)
    # Avoid a full failed generation when a long corrected JSON needs more
    # than the historical fixed 2048-token output budget.
    expected_fields = {
        'question': original.get('question', ''),
        'solution': original.get('solution', ''),
        'choices_or_statements': original.get('choices', original.get('statements', [])),
    }
    estimated_output = counter(json.dumps(expected_fields, ensure_ascii=False)) + 256
    output_reserve = limits.get('output_reserve', min(8192, max(2048, int(estimated_output * 1.3))))
    input_limit = limits.get('max_chunk_input_tokens', num_ctx - output_reserve - limits.get('safety_margin', 256))
    prompt = build_correction_prompt(original, source_blocks, source_audit)
    compact_ctx = min(4096, num_ctx)
    compact_predict = min(output_reserve, compact_ctx - counter(prompt) - 256)
    if compact_predict >= max(512, int(estimated_output * 1.3) + 256):
        monolithic_ctx = compact_ctx
        monolithic_predict = compact_predict
    else:
        monolithic_ctx = None
        monolithic_predict = output_reserve
    chunk_meta = []
    chunk_coverage_issues = []

    if force_chunked or mock_chunk_responses is not None or (mock_response is None and counter(prompt) > input_limit):
        has_solution = bool((original.get('solution') or '').strip())
        chunk_limits = dict(limits)
        chunk_limits.setdefault('max_chunk_core_tokens', 300)
        chunks = (plan_solution_chunks(original, source_blocks=source_blocks,
                                       source_audit=source_audit, token_counter=counter,
                                       limits=chunk_limits) if has_solution else [])
        if has_solution and not chunks:
            raise ValueError(f"Qwen cannot partition solution for {original.get('id')}")
        stem_prompt = build_stem_prompt(original, source_blocks, source_audit,
                                        max_prompt_tokens=input_limit, token_counter=counter)
        if counter(stem_prompt) > input_limit:
            raise ValueError(f"Qwen stem exceeds context for {original.get('id')}")
        stem_fields = {'question': original.get('question', ''),
                       'choices_or_statements': original.get('choices', original.get('statements', []))}
        stem_estimate = counter(json.dumps(stem_fields, ensure_ascii=False)) + 256
        stem_reserve = min(output_reserve, max(512, int(stem_estimate * 1.3)))
        if mock_chunk_responses is not None:
            stem = mock_chunk_responses.get('__stem__')
            stem_raw = json.dumps(stem, ensure_ascii=False) if stem is not None else ''
        else:
            stem, stem_raw = call_ollama_with_length_retry(
                stem_prompt, get_stem_schema(qtype), model, base_url, timeout,
                num_ctx=context_for_prompt(stem_prompt, counter, stem_reserve, num_ctx),
                num_predict=stem_reserve, counter=counter, profiler=profiler,
                profile_meta={'task_type': 'stem_correction', 'question_id': original.get('id'),
                              'field_or_chunk': 'stem'})
        if not isinstance(stem, dict) or not isinstance(stem.get('corrected_question'), str):
            raise ValueError(f"Qwen stem schema invalid for {original.get('id')}")
        chunk_outputs = []
        index = 0
        while index < len(chunks):
            chunk = chunks[index]
            chunk_prompt = build_solution_chunk_prompt(
                original, chunk, source_blocks=source_blocks, source_audit=source_audit,
                total_chunks=len(chunks), chunk_index=index,
                max_prompt_tokens=input_limit, token_counter=counter)
            if counter(chunk_prompt) > input_limit:
                raise ValueError(f"Qwen chunk {index} exceeds context for {original.get('id')}")
            if mock_chunk_responses is not None:
                result = mock_chunk_responses.get(chunk.get('chunk_id'))
                raw = json.dumps(result, ensure_ascii=False) if result is not None else ''
            else:
                chunk_predict = min(output_reserve, max(512, 2 * counter(chunk['core_text']) + 256))
                retry_cap = min(2048, max(chunk_predict, 3 * counter(chunk['core_text']) + 256))
                try:
                    result, raw = call_ollama_with_length_retry(
                        chunk_prompt, SCHEMA_SOLUTION_CHUNK, model, base_url, timeout,
                        num_ctx=context_for_prompt(chunk_prompt, counter, retry_cap, num_ctx),
                        num_predict=chunk_predict, counter=counter, profiler=profiler,
                        profile_meta={'task_type': 'solution_chunk', 'question_id': original.get('id'),
                                      'field_or_chunk': 'solution', 'chunk_id': chunk.get('chunk_id'),
                                      'chunk_index': index}, max_retry_predict=retry_cap)
                except ValueError as exc:
                    if not str(exc).startswith('Correction generation truncated'):
                        raise
                    smaller = split_truncated_solution_chunk(chunk, counter)
                    if not smaller:
                        raise ValueError(
                            f"Qwen repeatedly truncated minimum solution chunk "
                            f"{original.get('id')}:{chunk.get('chunk_id')}") from exc
                    chunks[index:index + 1] = smaller
                    continue
            if (not isinstance(result, dict) or
                    not isinstance(result.get('corrected_chunk_solution'), str) or
                    not isinstance(result.get('needs_review'), bool) or
                    not isinstance(result.get('correction_notes'), str)):
                raise ValueError(f"Qwen chunk {index} schema invalid for {original.get('id')}")
            issues = validate_single_chunk_coverage(chunk, result)
            chunk_coverage_issues.extend(issues)
            chunk_outputs.append(result)
            chunk_meta.append({'chunk_idx': index, 'chunk_id': chunk.get('chunk_id'),
                               'status': 'applied', 'review_issues': issues,
                               'before': chunk.get('core_text', ''),
                               'raw': raw, 'applied': result['corrected_chunk_solution']})
            index += 1
        coverage = validate_chunk_coverage(original.get('solution') or '', chunks, chunk_outputs)
        structural_issues = [issue for issue in coverage.issues if issue.startswith((
            'chunk_count_mismatch', 'partition_start_not_zero',
            'partition_gap_or_overlap', 'partition_end_not_full'))]
        if structural_issues:
            raise ValueError(f"Qwen solution partition invalid for {original.get('id')}: {structural_issues}")
        chunk_coverage_issues = sorted(set(coverage.issues + chunk_coverage_issues))
        candidate = dict(stem)
        candidate['corrected_solution'] = merge_solution_chunks(chunks, chunk_outputs) if has_solution else ''
        candidate['needs_review'] = bool(stem.get('needs_review') or any(x.get('needs_review') for x in chunk_outputs))
        candidate['correction_notes'] = '; '.join(str(x.get('correction_notes', '')) for x in [stem, *chunk_outputs] if x.get('correction_notes'))
        raw_output = json.dumps({'stem_raw': stem_raw, 'chunks': chunk_meta}, ensure_ascii=False)
    else:
        if mock_response is not None:
            candidate = json.loads(json.dumps(mock_response))
            raw_output = json.dumps(candidate, ensure_ascii=False)
        else:
            if monolithic_ctx is None:
                monolithic_ctx = context_for_prompt(prompt, counter, output_reserve, num_ctx)
                if 'output_reserve' not in limits:
                    monolithic_predict = max(output_reserve, min(4096, monolithic_ctx - counter(prompt) - 256))
            try:
                candidate, raw_output = call_ollama(
                    prompt, get_correction_schema(qtype), model, base_url, timeout,
                    num_ctx=monolithic_ctx, num_predict=monolithic_predict,
                    return_raw=True, profiler=profiler,
                    profile_meta={'task_type': 'monolithic_correction', 'question_id': original.get('id'),
                                  'field_or_chunk': 'full_question'})
            except OllamaServerError as exc:
                if exc.status not in (500, 502, 503, 504):
                    raise
                # On a small GPU, the monolithic 8k context can fail even when
                # its actual answer fits in 4k. Retry once with the smallest
                # context that still leaves room for a complete response.
                require_qwen_gpu(base_url, model, preload=True)
                retry_ctx = compact_ctx
                retry_predict = min(output_reserve, retry_ctx - counter(prompt) - 256)
                if retry_predict >= max(512, estimated_output):
                    try:
                        candidate, raw_output = call_ollama(
                            prompt, get_correction_schema(qtype), model, base_url, timeout,
                            num_ctx=retry_ctx, num_predict=retry_predict,
                            return_raw=True, profiler=profiler,
                            profile_meta={'task_type': 'monolithic_recovery',
                                          'question_id': original.get('id'),
                                          'field_or_chunk': 'full_question'})
                    except ValueError as retry_exc:
                        if str(retry_exc) != 'Correction generation truncated':
                            raise
                        return correct_question(
                            original, model=model, base_url=base_url, timeout=timeout,
                            source_blocks=source_blocks, source_audit=source_audit,
                            token_counter=token_counter, limits=limits, profiler=profiler,
                            force_chunked=True)
                else:
                    return correct_question(
                        original, model=model, base_url=base_url, timeout=timeout,
                        source_blocks=source_blocks, source_audit=source_audit,
                        token_counter=token_counter, limits=limits, profiler=profiler,
                        force_chunked=True)
            except ValueError as exc:
                if str(exc) != 'Correction generation truncated':
                    raise
                return correct_question(
                    original, model=model, base_url=base_url, timeout=timeout,
                    source_blocks=source_blocks, source_audit=source_audit,
                    token_counter=token_counter, limits=limits, profiler=profiler,
                    force_chunked=True)

    projection_issues = []
    if qtype == 'true_false' and mock_response is None and mock_chunk_responses is None:
        statements = candidate.get('corrected_statements')
        source_statements = original.get('statements', [])
        valid_source = (isinstance(source_statements, list) and len(source_statements) == 4
                        and all(isinstance(item, dict) and isinstance(item.get('key'), str)
                                and isinstance(item.get('text'), str)
                                for item in source_statements)
                        and {item['key'] for item in source_statements} == set('abcd'))
        valid_texts = (isinstance(statements, list) and len(statements) == 4
                       and all(isinstance(item, dict) and isinstance(item.get('key'), str)
                               and isinstance(item.get('text'), str)
                               for item in statements))
        if valid_source and valid_texts and {item.get('key') for item in statements} != set('abcd'):
            # Array item schemas cannot enforce uniqueness across keys. Ask for a
            # corrected mapping once; never infer which duplicate belongs to a
            # missing key from its position.
            retry_prompt = (prompt + '\nPhản hồi trước có khóa mệnh đề bị trùng hoặc thiếu. '
                            'Trả lại đầy đủ a, b, c, d đúng theo mệnh đề nguồn; '
                            'không đổi nội dung câu hỏi hay lời giải.')
            try:
                retry, retry_raw = call_ollama(
                    retry_prompt, get_correction_schema(qtype), model, base_url, timeout,
                    num_ctx=context_for_prompt(retry_prompt, counter, output_reserve, num_ctx),
                    num_predict=output_reserve, return_raw=True, profiler=profiler,
                    profile_meta={'task_type': 'statement_key_retry',
                                  'question_id': original.get('id'), 'field_or_chunk': 'statements'})
                repaired = retry.get('corrected_statements') if isinstance(retry, dict) else None
                if (isinstance(repaired, list) and len(repaired) == 4
                        and all(isinstance(item, dict) and isinstance(item.get('key'), str)
                                and isinstance(item.get('text'), str)
                                for item in repaired)
                        and {item.get('key') for item in repaired} == set('abcd')):
                    candidate['corrected_statements'] = repaired
                    raw_output = json.dumps({'initial': raw_output, 'statement_retry': retry_raw}, ensure_ascii=False)
                else:
                    projection_issues.append('qwen_statement_keys_invalid:source_statements_retained')
            except (ValueError, RuntimeError, urllib.error.URLError):
                projection_issues.append('qwen_statement_keys_invalid:source_statements_retained')
            if projection_issues:
                candidate['corrected_statements'] = [
                    {'key': item['key'], 'text': item['text']} for item in source_statements]
                candidate['needs_review'] = True

    classification_issue = None
    classification_raw = None
    classification_applied = False
    bloom_floor_applied = None
    if mock_response is None and mock_chunk_responses is None:
        native_reference = original.get('provenance', {}).get('native_exam_reference', '')
        native_solution = original.get('provenance', {}).get('native_solution_reference', '')
        for field, before in (('corrected_question', original.get('question', '')),
                              ('corrected_solution', original.get('solution', ''))):
            proposed = candidate.get(field)
            if isinstance(proposed, str):
                reference = native_reference if field == 'corrected_question' else native_solution
                constrained = preserve_source_structure(before, proposed, reference)
                pdf_repaired = repair_prose_from_native(constrained, reference)
                if field == 'corrected_question':
                    pdf_repaired = native_plain_stem(original) or pdf_repaired
                if pdf_repaired != constrained:
                    projection_issues.append(f'pdf_prose_repaired:{field}')
                constrained = pdf_repaired
                if constrained != proposed:
                    projection_issues.append(f'qwen_constrained_to_source:{field}')
                candidate[field] = constrained
        if not (original.get('solution') or '').strip() and candidate.get('corrected_solution'):
            candidate['corrected_solution'] = ''
            projection_issues.append('qwen_constrained_to_source:solution')
        if qtype == 'multiple_choice' and isinstance(candidate.get('corrected_choices'), dict):
            for key in 'ABCD':
                proposed = candidate['corrected_choices'].get(key)
                if isinstance(proposed, str):
                    constrained = preserve_source_structure(
                        original.get('choices', {}).get(key, ''), proposed, native_reference)
                    if constrained != proposed:
                        projection_issues.append(f'qwen_constrained_to_source:choices.{key}')
                    candidate['corrected_choices'][key] = constrained
        elif qtype == 'true_false' and isinstance(candidate.get('corrected_statements'), list):
            original_statements = {item['key']: item['text'] for item in original.get('statements', [])}
            for item in candidate['corrected_statements']:
                if isinstance(item, dict) and isinstance(item.get('text'), str):
                    key = item.get('key')
                    constrained = preserve_source_structure(
                        original_statements.get(key, ''), item['text'], native_reference)
                    pdf_repaired = repair_prose_from_native(constrained, native_reference)
                    if pdf_repaired != constrained:
                        projection_issues.append(f'pdf_prose_repaired:statements.{key}')
                    constrained = pdf_repaired
                    if constrained != item['text']:
                        projection_issues.append(f'qwen_constrained_to_source:statements.{key}')
                    item['text'] = constrained

        if fused_labels(candidate) is not None:
            classification_applied = False
        else:
            try:
                classification_input = dict(original)
                classification_input['question'] = candidate['corrected_question']
                classification_input['solution'] = candidate['corrected_solution']
                if qtype == 'multiple_choice':
                    classification_input['choices'] = candidate['corrected_choices']
                elif qtype == 'true_false':
                    classification_input['statements'] = candidate['corrected_statements']
                classification_prompt = build_classification_prompt(classification_input)
                classified, classification_raw = call_ollama_with_length_retry(
                    classification_prompt, CLASSIFICATION_SCHEMA, model, base_url, timeout,
                    num_ctx=context_for_prompt(classification_prompt, counter, 256, num_ctx),
                    num_predict=128, counter=counter, profiler=profiler,
                    profile_meta={'task_type': 'math_classification',
                                  'question_id': original.get('id'), 'field_or_chunk': 'classification'},
                    max_retry_predict=256)
                classified = normalize_classification(classified)
                if fused_labels(classified) is None:
                    classification_issue = 'qwen_math_classification_invalid'
                else:
                    candidate.update({key: classified[key] for key in
                                      ('topic', 'cognitive_level')})
                    classification_applied = True
            except (ValueError, RuntimeError, urllib.error.URLError) as exc:
                classification_issue = f'qwen_math_classification_failed:{type(exc).__name__}'

        floor_level, _ = minimum_bloom_from_evidence(original)
        order = {'Nhận biết': 0, 'Thông hiểu': 1, 'Vận dụng': 2, 'Vận dụng cao': 3}
        if floor_level and order.get(candidate.get('cognitive_level'), -1) < order[floor_level]:
            candidate['cognitive_level'] = floor_level
            bloom_floor_applied = floor_level

    candidate.pop('reason', None)  # Ignore legacy model responses with explanations.
    schema_ok, schema_issues = validate_candidate_schema(candidate, qtype, orig_question=original)
    classification_evidence = dict(original, question=candidate.get('corrected_question', ''),
                                   solution=candidate.get('corrected_solution', ''))
    evidence_topic = topic_from_question(classification_evidence)
    model_topic = candidate.get('topic')
    labels = fused_labels(candidate)
    if not schema_ok:
        raise ValueError(f"Qwen schema invalid for {original.get('id')}: {schema_issues}")
    classification_invalid = labels is None
    if classification_invalid:
        # A bad classification must not discard otherwise valid text correction.
        # Keep the model's labels for review; do not invent a replacement label.
        labels = {
            'topic': candidate.get('topic'),
            'bloom': candidate.get('cognitive_level'),
        }
    # Preserve Qwen's returned text verbatim; validation only adds review issues.
    final = json.loads(json.dumps(original))
    final['question'] = candidate['corrected_question']
    final['solution'] = candidate['corrected_solution']
    if qtype == 'multiple_choice':
        final['choices'] = candidate['corrected_choices']
    elif qtype == 'true_false':
        by_key = {x['key']: x['text'] for x in candidate['corrected_statements']}
        for statement in final.get('statements', []):
            statement['text'] = by_key[statement['key']]
    final['topic'] = labels['topic']
    final['bloom'] = labels['bloom']
    final['bloom_level'] = labels['bloom']
    classification_source = ('evidence_floor' if bloom_floor_applied else
                             'qwen_math_classification' if classification_applied else
                             'qwen_correction')
    final.setdefault('provenance', {})['classification'] = dict(labels, model=model,
                                                               source=classification_source)
    final['provenance']['bloom_source'] = classification_source
    if evidence_topic and model_topic != evidence_topic:
        final['provenance']['classification']['model_topic'] = model_topic
        final['review_issues'] = sorted(set(final.get('review_issues', []) +
                                            ['topic_conflicts_with_stem:' + evidence_topic]))
    if bloom_floor_applied:
        final['provenance']['bloom_floor_applied'] = bloom_floor_applied
    final['provenance']['qwen_corrected'] = True
    final['provenance']['corrected_by_qwen'] = True

    latex_errors = check_candidate_latex(candidate, qtype)
    math_ok, math_issues, math_details = check_candidate_invariants(original, candidate, qtype)
    solution_ok, solution_issue, solution_details = validate_solution_answer_consistency(original, candidate['corrected_solution'])
    warnings = [f'qwen_latex_syntax_warning:{x}' for x in latex_errors]
    warnings += [f'qwen_math_invariant_warning:{x}' for x in math_issues]
    warnings += [f'qwen_solution_chunk_warning:{x}' for x in chunk_coverage_issues]
    warnings += projection_issues
    warnings += cross_field_issues(final)
    if classification_issue:
        warnings.append(classification_issue)
    if suspicious_prose_substitution(original.get('question', ''), candidate['corrected_question']):
        warnings.append('qwen_possible_semantic_change:question')
    if qtype == 'multiple_choice':
        for key in 'ABCD':
            if suspicious_prose_substitution(original.get('choices', {}).get(key, ''),
                                             candidate['corrected_choices'].get(key, '')):
                warnings.append(f'qwen_possible_semantic_change:choices.{key}')
    elif qtype == 'true_false':
        old_statements = {s['key']: s['text'] for s in original.get('statements', [])}
        new_statements = {s['key']: s['text'] for s in candidate['corrected_statements']}
        for key in 'abcd':
            if suspicious_prose_substitution(old_statements.get(key, ''), new_statements.get(key, '')):
                warnings.append(f'qwen_possible_semantic_change:statements.{key}')
    if classification_invalid:
        warnings.append('qwen_classification_invalid')
    for field, before, after in (
        ('question', original.get('question', ''), candidate['corrected_question']),
        ('solution', original.get('solution', ''), candidate['corrected_solution']),
    ):
        if len(before.strip()) >= 80 and len(after.strip()) < len(before.strip()) // 2:
            warnings.append(f'qwen_severe_truncation_warning:{field}')
    if not solution_ok:
        warnings.append('solution_answer_inconsistency')
    if candidate.get('needs_review'):
        warnings.append('qwen_requested_review')
    final['review_issues'] = sorted(set(final.get('review_issues', []) + warnings))
    final['needs_review'] = bool(final['review_issues'])
    final['status'] = 'needs_review' if final['needs_review'] else 'automated_checks_passed'
    snapshot, diff = build_qwen_snapshot_and_diffs(
        original, final, status='applied', model=model, raw_output=raw_output,
        parsed_json=candidate, solution_chunks_meta=chunk_meta)
    final.setdefault('snapshots', {})['stage2_qwen'] = snapshot
    final.setdefault('diffs', {})['stage1_to_stage2'] = diff
    audit = {
        'id': final.get('id'), 'global_id': final.get('global_id'), 'type': qtype,
        'status': 'applied_with_warnings' if warnings else 'accepted',
        'diffs': compute_diffs(original, candidate, qtype),
        'applied_diffs': compute_applied_diffs(original, final, qtype),
        'latex_syntax': {'passed': not latex_errors, 'issues': latex_errors},
        'invariant_check': {'passed': math_ok, 'issues': math_issues, 'details': math_details},
        'solution_answer_check': {'passed': solution_ok, 'issue': solution_issue, 'details': solution_details},
        'solution_chunks': chunk_meta, 'classification': labels,
        'classification_raw': classification_raw,
        'bloom_floor_applied': bloom_floor_applied,
    }
    return final, audit
