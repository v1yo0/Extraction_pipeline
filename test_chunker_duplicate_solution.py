"""Focused checks for repeated exam text in an answer section."""

from Extraction_pipeline.chunker import strip_duplicated_exam_from_solution, strip_duplicated_prose_from_solution


EXAM = (
    "Cho hàm số $f(x)=x^2$. Giá trị tại $x=2$ là "
    "A. 2 B. 3 C. 4 D. 5"
)


def test_ocr_damaged_heading_still_separates_repeated_exam():
    source = (
        "Cho hàm s $f(x)=x^2$. Giá trị tại $x=2$ là "
        "A. 2 B. 3 C. 4 D. 5\n\nLði gii.\n\n"
        "Thay $x=2$ vào hàm số, ta được $4$."
    )
    cleaned, status = strip_duplicated_exam_from_solution(EXAM, source)
    assert status == 'duplicate_removed'
    assert cleaned.startswith('Lði gii.')
    assert cleaned.endswith('ta được $4$.')
    assert 'A. 2 B. 3 C. 4 D. 5' not in cleaned


def test_option_boundary_without_solution_heading():
    source = (
        "Cho hàm số $f(x)=x^2$. Giá trị tại $x=2$ là "
        "A. 2 B. 3 C. 4 D. 5\n\n"
        "Thay $x=2$ vào hàm số, ta được $4$."
    )
    cleaned, status = strip_duplicated_exam_from_solution(EXAM, source)
    assert status == 'duplicate_removed'
    assert cleaned == 'Thay $x=2$ vào hàm số, ta được $4$.'


def test_unlabelled_options_are_removed_only_when_all_match():
    exam = "Tập nghiệm của phương trình $x=2$ là A. $1$ B. $2$ C. $3$ D. $4$"
    source = (
        "Tập nghiệm của phương trình $x=2$ là\n\n"
        "$1$\n\n$2$\n\n$3$\n\n$4$\n\n"
        "Ta có $x=2$, nên chọn B."
    )
    cleaned, status = strip_duplicated_exam_from_solution(exam, source)
    assert status == 'duplicate_removed'
    assert cleaned == 'Ta có $x=2$, nên chọn B.'


def test_unrelated_solution_is_preserved():
    source = "Lời giải. Thay $x=2$ vào hàm số, ta được $4$."
    assert strip_duplicated_exam_from_solution(EXAM, source) == (source, 'unchanged')


def test_ambiguous_option_boundary_is_preserved():
    source = (
        "Cho hàm số $f(x)=x^2$. Giá trị tại $x=2$ là "
        "A. 2 B. 3 C. 4 D. 50\n\n"
        "Thay $x=2$ vào hàm số, ta được $4$."
    )
    assert strip_duplicated_exam_from_solution(EXAM, source) == (source, 'unchanged')


def test_reordered_ocr_options_with_confirmed_copy():
    exam = "Cho hình hộp ABCD. Mệnh đề nào đúng? A. $x=1$ C. $x=3$"
    source = (
        "Cho hình hộp ABCD. Mệnh đề nào đúng? "
        "A. $x=1$ C. $x=3$ B. $x=2$ D. $x=4$\n\n"
        "Theo định nghĩa, ta chọn A."
    )
    cleaned, status = strip_duplicated_exam_from_solution(exam, source)
    assert status == 'duplicate_removed'
    assert cleaned == 'Theo định nghĩa, ta chọn A.'


def test_duplicate_only_without_reasoning_is_not_invented():
    source = "Cho hàm số $f(x)=x^2$. Giá trị tại $x=2$ là A. 2 B. 3 C. 4 D. 5"
    assert strip_duplicated_exam_from_solution(EXAM, source) == ('', 'duplicate_only')


def test_true_false_second_statement_cycle_is_reasoning_boundary():
    exam = ('Một lớp có 40 học sinh chọn câu đúng.\n\n'
            'a) Có 10 học sinh nữ.\n\nb) Có 20 học sinh nam.\n\n'
            'c) Xác suất là 1/4.\n\nd) Xác suất là 1/2.')
    sol = (exam + '\n\na) Có 10 học sinh nữ nên xác suất là 1/4.\n\n'
           'b) Mệnh đề này sai vì có 30 học sinh nam.')
    cleaned, status = strip_duplicated_prose_from_solution(exam, sol, 2)
    assert status == 'duplicate_removed'
    assert cleaned.startswith('a) Có 10 học sinh nữ nên')
    assert 'Một lớp có 40' not in cleaned


def test_short_answer_copy_removed_without_losing_first_reasoning_paragraph():
    exam = 'Một cửa hàng cần mua 2500 chiếc máy tính. Mỗi đợt nên mua bao nhiêu chiếc?'
    sol = exam + '\n\nSố đợt nhập hàng là $2500/x$.\n\nLời giải.\n\n$x=100$.'
    cleaned, status = strip_duplicated_prose_from_solution(exam, sol, 3)
    assert status == 'duplicate_removed'
    assert cleaned.startswith('Số đợt nhập hàng')
    assert '$x=100$' in cleaned


def test_short_answer_similar_but_changed_number_is_preserved():
    exam = 'Một cửa hàng cần mua 2500 chiếc máy tính. Mỗi đợt nên mua bao nhiêu chiếc?'
    sol = 'Một cửa hàng cần mua 2000 chiếc máy tính. Mỗi đợt nên mua bao nhiêu chiếc?\n\n$x=100$.'
    assert strip_duplicated_prose_from_solution(exam, sol, 3) == (sol, 'unchanged')
