"""Parser recovery when MinerU changes line breaks or loses a part heading."""

from Extraction_pipeline.chunker import parse_document, render_tables_for_question
from Extraction_pipeline.extraction import effective_mineru_tier
from Extraction_pipeline.run_pipeline import stage1_structure_errors
import pytest


def test_collapsed_math_table_uses_its_source_crop():
    table = ('<table><tr><td>x</td><td>-∞ -2 0 2 +∞</td></tr>'
             '<tr><td>f′(x)</td><td>- 0 + 0 - 0 +</td></tr></table>')
    blocks = [{'block_id': 'b1', 'type': 'table', 'text': table,
               'asset': 'images/variation.jpg'}]
    assert render_tables_for_question(table, ['b1'], blocks).strip() == \
        '![](images/variation.jpg)'


def test_missing_part_heading_inferred_from_short_answer_format():
    text = (
        'PHẦN I. TRẮC NGHIỆM NHIỀU PHƯƠNG ÁN\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n\n'
        'PHẦN II. TRẮC NGHIỆM ĐÚNG SAI\n'
        'Câu 1. Xét các mệnh đề.\n\na) Một cộng một bằng hai.\n\n'
        'b) Hai cộng hai bằng ba.\n\nc) Ba cộng ba bằng sáu.\n\n'
        'd) Bốn cộng bốn bằng tám.\n\n'
        'Câu 1. Tính tổng chi phí nhỏ nhất là bao nhiêu? KQ:\n\n'
        'Câu 2. Tính diện tích hình vuông là bao nhiêu? KQ:\n\n'
        'PHẦN I. ĐÁP ÁN VÀ LỜI GIẢI\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n\nLời giải. Chọn đáp án B.'
    )
    questions, issues = parse_document(text)
    assert [(q['part'], q['question_number']) for q in questions] == [
        (1, 1), (2, 1), (3, 1), (3, 2)
    ]
    assert 'part_boundary_inferred:short_answer' in issues


def test_question_after_end_symbol_is_not_lost():
    text = (
        'PHẦN I. TRẮC NGHIỆM\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        'Chọn đáp án B . . . □ Câu 2. Tính $2+2$. A. 1 B. 2 C. 3 D. 4\n'
    )
    questions, issues = parse_document(text)
    assert [q['question_number'] for q in questions] == [1, 2]
    assert not any(issue.startswith('unparsed_question_marker') for issue in issues)


def test_unparsed_inline_question_is_audited():
    text = 'PHẦN I. TRẮC NGHIỆM\nCâu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\nĐoạn lỗi Câu 2. Tính $2+2$.'
    _, issues = parse_document(text)
    assert any(issue.startswith('unparsed_question_marker:') for issue in issues)


def test_mineru_quality_tier_defaults_and_override():
    assert effective_mineru_tier('ocr') == 'basic'
    assert effective_mineru_tier('txt') == 'flash'
    assert effective_mineru_tier('auto') == 'standard'
    assert effective_mineru_tier('ocr', 'standard') == 'standard'
    with pytest.raises(ValueError):
        effective_mineru_tier('ocr', 'unknown')


def test_incomplete_question_coverage_stops_before_models():
    issues = ['part_boundary_inferred:short_answer',
              'question_number_gaps:part1',
              'unparsed_question_marker:page2:offset110']
    assert stage1_structure_errors(issues) == issues[1:]


def test_mineru_page_metadata_is_not_silently_assigned_to_first_page():
    from Extraction_pipeline.extraction import source_page_index
    assert source_page_index({'page_idx': 2}) == 2
    assert source_page_index({'page': 3}) == 2
    with pytest.raises(ValueError, match='missing valid page index'):
        source_page_index({})


