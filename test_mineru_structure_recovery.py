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


def test_inline_question_after_previous_solution_sentence_with_options():
    text = (
        'PHẦN I. TRẮC NGHIỆM\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        'Lời giải: Chọn B. Câu 2. Tính $2+2$. A. 1 B. 2 C. 3 D. 4\n'
    )
    questions, issues = parse_document(text)
    assert [q['question_number'] for q in questions] == [1, 2]
    assert not any(issue.startswith('unparsed_question_marker') for issue in issues)


def test_bulleted_question_markers_are_parsed():
    text = (
        'A. Câu hỏi – Trả lời trắc nghiệm\n'
        '» Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        '» Câu 2. Tính $2+2$. A. 1 B. 2 C. 3 D. 4\n'
        'LỜI GIẢI CHI TIẾT\n'
        '» Câu 1. Chọn B.\n» Câu 2. Chọn D.\n'
    )
    questions, issues = parse_document(text)
    assert [q['question_number'] for q in questions] == [1, 2]
    assert not stage1_structure_errors(issues)


def test_answer_table_bare_markers_do_not_hide_detailed_solutions():
    text = (
        'PHẦN I. TRẮC NGHIỆM\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        'Câu 2. Tính $2+2$. A. 1 B. 2 C. 3 D. 4\n'
        'ĐÁP ÁN THAM KHẢO\nPHẦN I.\nCâu 1\nB\nCâu 2\nD\n'
        'LỜI GIẢI THAM KHẢO\nPHẦN I.\n'
        'Câu 1\nLời giải: 1 + 1 = 2.\n'
        'Câu 2\nLời giải: 2 + 2 = 4.\n'
    )
    questions, issues = parse_document(text)
    assert len(questions) == 2
    assert all(q['solution'] for q in questions)
    assert not stage1_structure_errors(issues)


def test_bare_solution_markers_with_edition_tag():
    text = (
        'PHẦN I. TRẮC NGHIỆM\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        'HƯỚNG DẪN GIẢI CHI TIẾT\nPHẦN I. TRẮC NGHIỆM\n'
        'Câu 1 (0-0)\nPhương pháp: cộng hai số. Cách giải: $1+1=2$.\n'
    )
    questions, issues = parse_document(text)
    assert len(questions) == 1
    assert questions[0]['solution']
    assert not stage1_structure_errors(issues)


def test_stray_pdf_dollars_do_not_mask_question_boundaries():
    text = (
        'PHẦN I. TRẮC NGHIỆM\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        '$\n! =\nKý tự lỗi từ PDF\nCâu 2. Tính 2+2. A. 1 B. 2 C. 3 D. 4\n'
        'Câu 3. Tính 3+3. A. 1 B. 2 C. 3 D. 4\n$\n'
    )
    questions, issues = parse_document(text)
    assert [q['question_number'] for q in questions] == [1, 2, 3]
    assert not any(issue.startswith('question_number_gaps:') for issue in issues)


def test_specification_matrix_before_exam_is_skipped():
    text = (
        'MA TRẬN ĐỀ THI\nPhần I. Câu trắc nghiệm\nCâu 1\nỨng dụng đạo hàm\n'
        'Phần II. Câu đúng sai\nCâu 1\nHình học\n'
        'ĐỀ THI THEO CẤU TRÚC 2025\n'
        'Phần I. Câu trắc nghiệm\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        'LỜI GIẢI CHI TIẾT\nCâu 1. Chọn B.\n'
    )
    questions, issues = parse_document(text)
    assert [(q['part'], q['question_number']) for q in questions] == [(1, 1)]
    assert not stage1_structure_errors(issues)


def test_unparsed_inline_question_is_audited():
    text = 'PHẦN I. TRẮC NGHIỆM\nCâu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\nĐoạn lỗi Câu 2. Tính $2+2$.'
    _, issues = parse_document(text)
    assert any(issue.startswith('unparsed_question_marker:') for issue in issues)


def test_instruction_marker_with_den_cau_is_not_flagged():
    text = (
        'PHẦN I. TRẮC NGHIỆM NHIỀU PHƯƠNG ÁN\n'
        'Thí sinh trả lời từ câu 1 đến câu 12.\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
    )
    questions, issues = parse_document(text)
    assert not any(issue.startswith('unparsed_question_marker') for issue in issues)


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


def test_stage_one_detects_missing_final_question_without_number_gap():
    questions = ([{'part': 1, 'question_number': n} for n in range(1, 13)]
                 + [{'part': 2, 'question_number': n} for n in range(1, 5)]
                 + [{'part': 3, 'question_number': n} for n in range(1, 6)])
    assert stage1_structure_errors([], questions) == [
        'question_coverage:part3:expected1-6:actual[1, 2, 3, 4, 5]']


def test_extra_solution_numbers_remain_review_issue_without_losing_exam():
    from Extraction_pipeline.run_pipeline import apply_publication_gate
    issues = ['orphan_solution:P2_Q5']
    assert stage1_structure_errors(issues) == []
    quality = apply_publication_gate({'questions_needing_review': 0,
                                      'latex_fields_with_issues': 0},
                                     [{'id': 'P1_Q01'}], issues, False)
    assert quality['automated_gate_passed'] is False


def test_omitted_text_page_is_recovered_and_audited(tmp_path):
    import pymupdf
    from Extraction_pipeline.extraction import recover_omitted_text_pages, inspect_pdf_pages
    pdf = tmp_path / 'two_pages.pdf'
    with pymupdf.open() as doc:
        first = doc.new_page()
        first.insert_text((40, 40), 'Câu 1. Chọn đáp án A.')
        second = doc.new_page()
        second.insert_text((40, 40),
                           'Câu 2. Lời giải gồm nhiều bước và dữ kiện quan trọng. ' * 3)
        doc.save(pdf)
    blocks = [{'type': 'text', 'page_idx': 0, 'text': 'Câu 1. Chọn đáp án A.'}]
    events = recover_omitted_text_pages(blocks, pdf, tmp_path)
    assert [event['page'] for event in events] == [2]
    assert blocks[-1]['source_engine'] == 'pdf_text_fallback'
    assert blocks[-1]['needs_review_source_recovery'] is True
    assert inspect_pdf_pages(blocks, pdf, tmp_path)[0] == []


def test_mineru_page_metadata_is_not_silently_assigned_to_first_page():
    from Extraction_pipeline.extraction import source_page_index
    assert source_page_index({'page_idx': 2}) == 2
    assert source_page_index({'page': 3}) == 2
    with pytest.raises(ValueError, match='missing valid page index'):
        source_page_index({})


def test_unheaded_solution_stream_and_displaced_part_heading():
    text = (
        'PHẦN I. TRẮC NGHIỆM\n'
        'Câu 1. Tính $1+1$. A. 1 B. 2 C. 3 D. 4\n'
        'Câu 2. Tính $2+2$. A. 1 B. 2 C. 3 D. 4\n\n'
        'PHẦN II. ĐÚNG SAI\n'
        'Câu 1. Mệnh đề sau:\na) Đúng.\nb) Sai.\nc) Đúng.\nd) Sai.\n\n'
        'Câu 1. Tính diện tích hình tròn.\n'
        'Câu 2. Tính thể tích khối cầu.\n\n'
        'PHẦN III. CÂU TRẮC NGHIỆM TRẢ LỜI NGẮN\n'
        'Câu 3. Tính độ dài đoạn thẳng.\n\n'
        'HƯỚNG DẪN GIẢI CHI TIẾT\n'
        'Câu 1 (NB). Lời giải câu 1 phần 1: Chọn đáp án B.\n'
        'Câu 2 (NB). Lời giải câu 2 phần 1: Chọn đáp án D.\n'
        'Câu 1 (TH). Lời giải phần 2: a đúng, b sai, c đúng, d sai.\n'
        'Câu 1 (VD). Kết quả là 12.\n'
        'Câu 2 (VD). Kết quả là 24.\n'
        'Câu 3 (VDC). Kết quả là 36.\n'
    )
    questions, issues = parse_document(text)
    assert [(q['part'], q['question_number']) for q in questions] == [
        (1, 1), (1, 2), (2, 1), (3, 1), (3, 2), (3, 3)
    ]
    assert not any(iss.startswith('orphan_solution') for iss in issues)


def test_unheaded_solution_restart_after_twelve_questions_is_not_part_two():
    exam = ''.join(
        f'Câu {n}. Tính {n} + 1. A. 1 B. 2 C. 3 D. 4\n'
        for n in range(1, 13)
    )
    solutions = ''.join(
        f'Câu {n}. Lời giải: Kết quả của câu {n} là {n + 1}.\n'
        for n in range(1, 13)
    )
    questions, issues = parse_document('PHẦN I. TRẮC NGHIỆM\n' + exam + solutions)
    assert len(questions) == 12
    assert all(q['part'] == 1 and q['solution'] for q in questions)
    assert not any(issue.startswith('orphan_solution:') for issue in issues)


@pytest.mark.parametrize('part_heading', ['', 'PHẦN II. TRẮC NGHIỆM ĐÚNG SAI\n'])
def test_true_false_part_continues_numbering_after_twelve(part_heading):
    exam = ''.join(f'Câu {n}. Tính {n}. A. 1 B. 2 C. 3 D. 4\n'
                   for n in range(1, 13))
    true_false = ''.join(
        f'Câu {n}. Xét tính đúng sai của các mệnh đề sau:\n'
        'a) Đúng.\nb) Sai.\nc) Đúng.\nd) Sai.\n'
        for n in range(13, 17)
    )
    short = ''.join(f'Câu {n}. Tính {n} + 1.\n' for n in range(1, 7))
    questions, issues = parse_document(exam + part_heading + true_false + short)
    assert [(part, sum(q['part'] == part for q in questions))
            for part in (1, 2, 3)] == [(1, 12), (2, 4), (3, 6)]
    assert not any(issue.startswith(('orphan_solution:', 'question_number_gaps:'))
                   for issue in issues)


def test_short_answer_part_continues_numbering_at_seventeen():
    exam = ''.join(f'Câu {n}. Tính {n}. A. 1 B. 2 C. 3 D. 4\n'
                   for n in range(1, 13))
    true_false = ''.join(
        f'Câu {n}. Xét tính đúng sai:\na) Đúng.\nb) Sai.\nc) Đúng.\nd) Sai.\n'
        for n in range(13, 17)
    )
    short = ''.join(f'Câu {n}. Tính {n} + 1.\n' for n in range(17, 23))
    questions, issues = parse_document(
        exam + 'PHẦN II. ĐÚNG SAI\n' + true_false
        + 'PHẦN III. TRẢ LỜI NGẮN\n' + short)
    assert [(q['part'], q['question_number']) for q in questions if q['part'] == 3] == [
        (3, n) for n in range(1, 7)]
    assert not any(issue.startswith('question_number_gaps:') for issue in issues)


def test_compilation_first_part_starts_at_question_forty_nine():
    exam = ''.join(f'Câu {n}. Tính {n}. A. 1 B. 2 C. 3 D. 4\n'
                   for n in range(49, 61))
    solutions = ''.join(f'Câu {n}. Chọn B.\n' for n in range(1, 13))
    questions, issues = parse_document(
        'PHẦN I. TRẮC NGHIỆM\n' + exam + 'LỜI GIẢI CHI TIẾT\n' + solutions)
    assert [q['question_number'] for q in questions] == list(range(1, 13))
    assert not stage1_structure_errors(issues)


def test_batch_continues_after_one_pdf_fails(tmp_path, monkeypatch):
    import json
    import sys
    from Extraction_pipeline import run_pipeline

    source = tmp_path / 'data'
    source.mkdir()
    (source / 'a.pdf').write_bytes(b'a')
    (source / 'b.pdf').write_bytes(b'b')
    output = tmp_path / 'output'
    visited = []

    def fake_process(pdf, dest, **kwargs):
        visited.append(pdf.name)
        dest.mkdir(parents=True, exist_ok=True)
        if pdf.name == 'a.pdf':
            raise ValueError('incomplete question coverage')
        return {'quality': {'source_file': pdf.name, 'publication_ready': True}}

    monkeypatch.setattr(run_pipeline, 'process_single_pdf', fake_process)
    monkeypatch.setattr(run_pipeline, 'write_json_atomic',
                        lambda path, data: path.write_text(
                            json.dumps(data), encoding='utf-8'))
    monkeypatch.setattr(sys, 'argv', ['run_pipeline', str(source), '--output', str(output)])
    assert run_pipeline.main() == 1
    assert visited == ['a.pdf', 'b.pdf']
    summary = json.loads((output / 'batch_summary.json').read_text(encoding='utf-8'))
    assert len(summary) == 2
    assert summary[0]['status'] == 'failed'
    assert summary[1]['source_file'] == 'b.pdf'


