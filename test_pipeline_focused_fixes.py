"""Small regressions for source backed answer parsing and fast mode choice."""

from Extraction_pipeline.answer_resolver import extract_mc_from_solution, extract_short_from_solution
from Extraction_pipeline.qwen_corrector import suspicious_prose_substitution
from Extraction_pipeline.vietnamese_corrector import (
    align_and_inject_words, mask_math_and_decorations,
    unmask_math_and_decorations,
)


def test_spaced_digits_in_final_equation():
    value, status, _ = extract_short_from_solution(
        r'Chi phí nhỏ nhất khi $x^2=1 0 0 0 0 \Rightarrow x=1 0 0$.',
        'Hỏi mỗi đợt nên vận chuyển bao nhiêu máy tính?'
    )
    assert (value, status) == ('100', 'found')


def test_final_conclusion_beats_intermediate_base_unit():
    value, status, candidates = extract_short_from_solution(
        'L(D)=5400 (triệu đồng)\n\nVy tổng lợi nhuận lớn nhất là 5, 4 t đồng.',
        'Tính tổng lợi nhuận theo tỷ đồng.'
    )
    assert (value, status) == ('5,4', 'found')
    assert candidates[0]['match_type'] == 'final_conclusion'


def test_multiple_final_alternatives_are_not_silently_collapsed():
    value, status, _ = extract_short_from_solution('Vậy x=2 hoặc x=3.', 'Tìm x.')
    assert (value, status) == (None, 'ambiguous')


def test_bare_geometry_symbols_are_protected():
    source = 'Cho hình chóp SA với SA vuông góc BC.'
    masked, mapping, _ = mask_math_and_decorations(source)
    assert 'SA' not in masked and 'BC' not in masked
    assert unmask_math_and_decorations(masked, mapping)[1] == source


def test_ocr_damaged_choose_label_still_counts_as_explicit_answer():
    answer, _, status = extract_mc_from_solution('Ta tính được 4. Chn đáp án A')
    assert (answer, status) == ('A', 'found')


def test_vit5_cannot_swap_distant_content_words():
    valid, applied, _ = align_and_inject_words(
        'Diện tích cao su gấp đôi hồ tiêu.',
        'Diện tích cao su gấp đôi cà phê.'
    )
    assert valid
    assert applied == 'Diện tích cao su gấp đôi hồ tiêu.'


def test_qwen_semantic_warning_detects_changed_entity():
    assert suspicious_prose_substitution(
        'Diện tích cao su gấp đôi hồ tiêu.',
        'Diện tích cao su gấp đôi cà phê.'
    )
    assert not suspicious_prose_substitution('Mot trang trai co loi nhuan.',
                                             'Một trang trại có lợi nhuận.')


