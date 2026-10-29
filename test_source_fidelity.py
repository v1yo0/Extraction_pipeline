import pytest
from Extraction_pipeline.source_fidelity import (
    spaced_page_text, repair_visible_prose, native_plain_stem,
    prepare_question_from_pdf, short_native_solution,
)
from Extraction_pipeline.qwen_corrector import build_classification_prompt, minimum_bloom_from_evidence


class GlyphPage:
    def get_text(self, *args, **kwargs):
        return {'blocks': [{'lines': [{'dir': (1, 0), 'spans': [{'size': 10,
            'chars': [{'c': 'a', 'bbox': (0, 0, 5, 10)},
                      {'c': 'b', 'bbox': (8, 0, 13, 10)},
                      {'c': 'c', 'bbox': (13, 0, 18, 10)}]}]}]}]}


def test_native_spaces_follow_glyph_gaps_not_dictionary():
    assert spaced_page_text(GlyphPage()) == 'a bc'


def test_pdf_prose_repairs_preserve_equations_and_images():
    source = 'Tính thẻ tích khối tròn xoay là $x=7$ ![](images/a.png)'
    result = repair_visible_prose(source, 'Tính thể tích khối tròn xoay là x=9')
    assert result == 'Tính thể tích khối tròn xoay là $x=7$ ![](images/a.png)'


def test_unrelated_reference_cannot_rewrite_content():
    source = 'Khoảng cách nhỏ nhất giữa hai điểm là $a=2$.'
    assert repair_visible_prose(source, 'Khoảng cách lớn nhất giữa hai điểm là a=8.') == source


def test_glued_prose_spaces_require_same_letters():
    assert repair_visible_prose('Đây là đồthịcủa hàm số', 'Đây là đồ thị của hàm số') == 'Đây là đồ thị của hàm số'


def plain_question():
    return {'type': 'short_answer',
            'question': 'Một hộp có 12 viên bi xanh và 8 viên bi đỏ. Lấy một viên bi từ hộp. Tính xác suất lấy được viên bi xanh. KQ:',
            'provenance': {'native_exam_reference': 'Câu 7. Một hộp có 12 viên bi xanh và 8 viên bi đỏ. Lấy một viên bi từ hộp. Tính xác suất lấy được viên bi xanh.\nKQ:'}}


def test_plain_stem_uses_source_not_generated_paraphrase():
    q = plain_question()
    q['question'] = q['question'].replace('xác suất', 'xác sut')
    assert 'xác suất' in native_plain_stem(q)
    q['question'] = q['question'].replace('12', '13')
    assert native_plain_stem(q) is None


@pytest.mark.parametrize('suffix', ['$x^2$', '![](a.png)', ' x=2', ' x²'])
def test_plain_stem_abstains_on_math_and_assets(suffix):
    q = plain_question()
    q['question'] += suffix
    assert native_plain_stem(q) is None


def test_native_short_solution_never_invents_missing_equation():
    ref = 'Lời giải.\nv4 = v1 + 3d = 11.\nChọn đáp án C ... □'
    assert short_native_solution(ref, {}) == ''
    assert short_native_solution(ref, {'v4=v1+3d=11.': '$v_{4}=v_{1}+3d=11$.'}) == '$v_{4}=v_{1}+3d=11$.\n\nChọn đáp án C.'


def test_source_recovery_is_audited_and_does_not_replace_real_solution():
    q = plain_question()
    q['solution'] = q['question']
    q['provenance']['native_simple_solution'] = '$p=3/5$.'
    changes = prepare_question_from_pdf(q)
    assert q['solution'] == '$p=3/5$.'
    assert any(c['field'] == 'solution' for c in changes)
    q['solution'] = 'Lời giải có nội dung riêng và hình ![](a.png).'
    prepare_question_from_pdf(q)
    assert '![](a.png)' in q['solution']


def test_bloom_prompt_uses_operations_not_counts():
    q = {'type': 'short_answer', 'question': 'Tính số hạng thứ ba.', 'solution': '$u_3=u_1+2d=9$'}
    prompt = build_classification_prompt(q)
    assert '34 lệnh hỏi' in prompt and 'ĐỦ a,b,c,d' in prompt
    assert minimum_bloom_from_evidence(q) == (None, None)


def test_routine_bloom_patterns_abstain_on_parameter_tasks():
    from Extraction_pipeline.content_evidence import direct_reading_bloom
    q = {'type': 'multiple_choice', 'question': 'Tập nghiệm của phương trình sin t = 1 là'}
    assert direct_reading_bloom(q) == 'Nhận biết'
    q['question'] = 'Tìm tham số để phương trình sin t = 1 có nghiệm trên khoảng đã cho.'
    assert direct_reading_bloom(q) is None


def test_source_constraints_are_not_judged_against_the_stem():
    from Extraction_pipeline.content_evidence import cross_field_issues
    q = {'question': 'Có 80 ha đất.', 'solution': 'Diện tích không được vượt quá 15 ha.',
         'provenance': {'native_solution_reference': 'Diện tích không được vượt quá 15 ha.'}}
    assert 'solution_unverified_numeric_constraint' not in cross_field_issues(q)
