"""Answer-only sources must preserve empty solutions and scoped key evidence."""

from Extraction_pipeline.chunker import parse_document


EXAM = (
    'PHẦN I. Trắc nghiệm\n'
    'Câu 1. Chọn số. A. 1 B. 2 C. 3 D. 4\n'
    'PHẦN II. Đúng sai\n'
    'Câu 1. Xét mệnh đề.\na) Một.\nb) Hai.\nc) Ba.\nd) Bốn.\n'
    'PHẦN III. Trả lời ngắn\n'
    'Câu 1. Tính giá trị.\n'
)


def test_answer_only_appendix_uses_all_three_parts_and_no_solution():
    source = EXAM + (
        'ĐÁP ÁN\n'
        'PHẦN I\nCâu\n1\nĐáp án\nB\n'
        'PHẦN II\nCâu\nCâu 1\nĐáp án\na)\nĐ\nb)\nS\nc)\nĐ\nd)\nS\n'
        'PHẦN III\nCâu\nCâu 1\nKết quả\n-12\n'
    )
    questions, issues = parse_document(source)
    assert issues == []
    assert len(questions) == 3
    assert [q['answer'] for q in questions] == [
        'B', {'a': 'Đúng', 'b': 'Sai', 'c': 'Đúng', 'd': 'Sai'}, '-12'
    ]
    assert all(q['solution'] == '' for q in questions)
    assert all(q['provenance']['answer_source'] == 'answer_table' for q in questions)
    assert all(q['provenance']['solution_presence'] == 'confirmed_absent' for q in questions)
    assert all('solution_not_found' not in q['review_issues'] for q in questions)


def test_multiple_code_key_does_not_guess_without_matching_exam_code():
    source = EXAM.split('PHẦN II')[0] + (
        'ĐÁP ÁN\nMã đề 101\nPHẦN I\nCâu\n1\nĐáp án\nA\n'
        'Mã đề 102\nPHẦN I\nCâu\n1\nĐáp án\nD\n'
    )
    questions, _ = parse_document(source)
    assert questions[0]['answer'] is None
    assert 'answer_missing_or_conflicting' in questions[0]['review_issues']


def test_matching_exam_code_selects_only_its_key():
    source = 'Mã đề 102\n' + EXAM.split('PHẦN II')[0] + (
        'ĐÁP ÁN\nMã đề 101\nPHẦN I\nCâu\n1\nĐáp án\nA\n'
        'Mã đề 102\nPHẦN I\nCâu\n1\nĐáp án\nD\n'
    )
    questions, _ = parse_document(source)
    assert questions[0]['answer'] == 'D'


def test_solution_remains_primary_when_table_disagrees():
    source = (EXAM.split('PHẦN II')[0] +
              'LỜI GIẢI CHI TIẾT\nCâu 1. Chọn B.\n'
              'PHẦN I\nCâu\n1\nĐáp án\nA\n')
    questions, _ = parse_document(source)
    assert questions[0]['answer'] == 'B'
