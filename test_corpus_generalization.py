"""Regression checks for corpus-independent identification and section parsing."""

from Extraction_pipeline.chunker import parse_document
from Extraction_pipeline.run_pipeline import (
    get_document_id, extract_native_question_excerpt, stage1_structure_errors,
    apply_publication_gate,
)


def test_document_id_uses_bytes_not_year_folder_or_filename(tmp_path):
    first = tmp_path / '2025' / 'OfficialTestPaper' / 'TestCode_101.pdf'
    second = tmp_path / '2026' / 'Other' / 'renamed.pdf'
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b'same PDF bytes')
    second.write_bytes(b'same PDF bytes')
    assert get_document_id(first) == get_document_id(second)
    second.write_bytes(b'different PDF bytes')
    assert get_document_id(first) != get_document_id(second)


def test_decorated_questions_and_prefixed_part_headings():
    source = (
        'I PHẦN I: Trắc nghiệm nhiều lựa chọn\n'
        '» Câu 1. Chọn số đúng. A. 1 B. 2 C. 3 D. 4\n'
        'Công thức trôi » Câu 2. Chọn số khác. A. 1 B. 2 C. 3 D. 4\n'
        'II PHẦN II: Trắc nghiệm đúng sai\n'
        '» Câu 1. Xét các mệnh đề.\na) Một.\nb) Hai.\nc) Ba.\nd) Bốn.\n'
        'III PHẦN III: Trả lời ngắn\n'
        '» Câu 1. Tính giá trị.\n'
    )
    questions, issues = parse_document(source)
    assert [(q['part'], q['question_number']) for q in questions] == [
        (1, 1), (1, 2), (2, 1), (3, 1)
    ]
    assert not any(issue.startswith('unparsed_question_marker') for issue in issues)


def test_native_reference_accepts_decorated_question():
    page = '» Câu 1. Một.\n» Câu 2. Hai.'
    assert extract_native_question_excerpt(page, 1) == '» Câu 1. Một.'
    glued = 'f(x)=1.Câu 2. Hai.\nCâu 3. Ba.'
    assert extract_native_question_excerpt(glued, 2) == 'Câu 2. Hai.'


def test_question_label_glued_to_formula_is_parsed():
    source = (
        'PHẦN I. Trắc nghiệm\n'
        'Câu 1. Một. A. 1 B. 2 C. 3 D. 4\n'
        'f(x)=1.Câu 2. Hai. A. 1 B. 2 C. 3 D. 4\n'
    )
    questions, issues = parse_document(source)
    assert [q['question_number'] for q in questions] == [1, 2]
    assert not any(issue.startswith('unparsed_question_marker') for issue in issues)


def test_continuous_numbering_comes_from_section_range():
    source = (
        'PHẦN I. Thí sinh trả lời từ câu 1 đến câu 12.\n'
        'Câu 1. Một. A. 1 B. 2 C. 3 D. 4\n'
        'PHẦN II. Thí sinh trả lời từ câu 13 đến câu 16.\n'
        'Câu 13. Hai.\na) Một.\nb) Hai.\nc) Ba.\nd) Bốn.\n'
        'CHỮ CUỐI TRANGPHẦN III. Câu trắc nghiệm trả lời ngắn. '
        'Thí sinh trả lời từ câu 17 đến 22\n'
        'Câu 17. Ba.\n'
    )
    questions, _ = parse_document(source)
    assert [(q['part'], q['question_number'], q['source_question_number']) for q in questions] == [
        (1, 1, 1), (2, 1, 13), (3, 1, 17)
    ]


def test_exam_without_solution_can_continue_as_review_candidate():
    assert stage1_structure_errors(['missing_solution_section']) == []


def test_matrix_heading_before_exam_does_not_turn_exam_into_solution():
    source = (
        'PHẦN I. Câu trắc nghiệm nhiều phương án\nMa trận nội dung\n'
        'PHẦN II. Câu trắc nghiệm đúng sai\nMa trận nội dung\n'
        'PHẦN I. Câu trắc nghiệm nhiều phương án\n'
        'Câu 1. Một. A. 1 B. 2 C. 3 D. 4\n'
    )
    questions, _ = parse_document(source)
    assert [(q['part'], q['question_number']) for q in questions] == [(1, 1)]


def test_question_label_after_separated_formula_is_parsed():
    source = (
        'PHẦN I. Trắc nghiệm\n'
        'Câu 1. Một. A. 1 B. 2 C. 3 D. 4\n'
        '             x 2 + 1 Câu 2. Hai. A. 1 B. 2 C. 3 D. 4\n'
    )
    questions, _ = parse_document(source)
    assert [q['question_number'] for q in questions] == [1, 2]


def test_ocr_collapsed_question_after_question_mark_is_parsed():
    source = (
        'PHẦN I. Trắc nghiệm\n'
        'Câu 1. Tính bao nhiêu? Câu 2. Tính tiếp. A. 1 B. 2 C. 3 D. 4\n'
    )
    questions, _ = parse_document(source)
    assert [q['question_number'] for q in questions] == [1, 2]


def test_declared_range_catches_missing_last_question():
    source = (
        'PHẦN I. Thí sinh trả lời từ câu 1 đến câu 2.\n'
        'Câu 1. Một. A. 1 B. 2 C. 3 D. 4\n'
    )
    _, issues = parse_document(source)
    assert 'questions_missing_from_declared_range:part1:2' in issues
    assert stage1_structure_errors(issues) == ['questions_missing_from_declared_range:part1:2']


def test_publication_gate_never_invents_source_review():
    base = {'questions_needing_review': 0, 'latex_fields_with_issues': 0}
    quality = apply_publication_gate(base.copy(), [{}], [], False)
    assert quality['automated_gate_passed'] is True
    assert quality['source_review_complete'] is False
    assert quality['publication_ready'] is False
    quality = apply_publication_gate(base.copy(), [{}], [], True)
    assert quality['publication_ready'] is True
    quality = apply_publication_gate(base.copy(), [{}], ['questions_missing_from_declared_range:part1:2'], True)
    assert quality['publication_ready'] is False
