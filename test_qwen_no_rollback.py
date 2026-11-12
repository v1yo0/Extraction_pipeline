"""Offline contracts for verbatim Qwen output and MinerU handoff."""
import copy
import pytest


@pytest.fixture(autouse=True)
def offline_token_counter(monkeypatch):
    """These mocked Qwen tests must not depend on a cached model tokenizer."""
    import Extraction_pipeline.qwen_corrector as module
    monkeypatch.setattr(module, 'count_qwen_tokens',
                        lambda value: max(1, len(value.encode('utf-8')) // 4) if value else 0)

from Extraction_pipeline.qwen_corrector import (
    build_correction_prompt, context_for_prompt, correct_question, merge_solution_chunks,
    plan_solution_chunks,
    call_ollama_with_length_retry, call_ollama, require_qwen_gpu, unload_qwen_model,
)
from Extraction_pipeline.run_pipeline import (
    prepare_mineru_questions_for_qwen, refresh_missing_mc_answers_from_source, topic_evidence_issues,
    extract_native_question_excerpt, extract_native_question_across_pages,
)


def sample_question():
    return {
        'id': 'P1_Q01', 'type': 'multiple_choice', 'part': 1, 'question_number': 1,
        'question': 'Cho ham so $x=2$.',
        'choices': {'A': '$x=2$', 'B': '$x=3$', 'C': '$x=4$', 'D': '$x=5$'},
        'solution': 'Loi giai. Chọn đáp án A', 'answer': None,
        'statements': [], 'review_issues': ['answer_missing_or_conflicting'],
        'snapshots': {'stage1_mineru': {'question': 'Cho ham so $x=2$.'}},
        'diffs': {}, 'provenance': {
            'pages': {'solution': [1]}, 'block_ids': {'solution': ['p1_b1']},
            'answer_candidates': [], 'answer_decision': {'needs_review': True},
        },
    }


def response(q, **overrides):
    result = {
        'corrected_question': q['question'], 'corrected_choices': copy.deepcopy(q['choices']),
        'corrected_solution': q['solution'], 'needs_review': False,
        'correction_notes': '', 'topic': 'Hàm số mũ, logarit',
        'cognitive_level': 'Vận dụng',
    }
    result.update(overrides)
    return result


def test_mineru_handoff_freezes_raw_text_before_qwen():
    q = sample_question()
    q['snapshots'] = {}
    q['provenance']['native_exam_reference'] = 'Cho hàm số $x=2$.'
    prepare_mineru_questions_for_qwen([q])
    assert q['snapshots']['stage1_mineru']['question'] == 'Cho ham so $x=2$.'
    assert set(q['snapshots']) == {'stage1_mineru'}
    corrected, _ = correct_question(q, mock_response=response(q))
    assert corrected['snapshots']['stage2_qwen']['status'] == 'applied'
    assert 'stage1_to_stage2' in corrected['diffs']
    assert set(corrected['snapshots']) == {'stage1_mineru', 'stage2_qwen'}


def test_prompt_uses_only_mineru_fields():
    q = sample_question()
    prompt = build_correction_prompt(q, source_blocks=[{'block_id': 'p1_b1', 'text': 'OLD_OCR_SECRET'}])
    assert 'mineru_question' in prompt and q['question'] in prompt
    assert 'OLD_OCR_SECRET' not in prompt
    assert 'locked_answer_reference' not in prompt
    assert 'Giữ Y HỆT mọi số' in prompt


def test_native_pdf_excerpt_stays_inside_one_question():
    page = ('Câu 1. Đọc bảng biến thiên.\nA. 1\n'
            'Câu 2. Khi đoạn MN đạt giá trị lớn nhất.\n'
            'a) Đúng\nb) Sai\nCâu 3. Tính xác suất.')
    excerpt = extract_native_question_excerpt(page, 2)
    assert 'giá trị lớn nhất' in excerpt
    assert 'Câu 1' not in excerpt and 'Câu 3' not in excerpt


def test_native_pdf_solution_continues_across_page_boundary():
    pages = ['Câu 4. Đề bài.\nLời giải.\nBước đầu',
             'Bước cuối. Chọn đáp án C.\nCâu 5. Đề khác.']
    excerpt = extract_native_question_across_pages(pages, 0, 4)
    assert 'Chọn đáp án C' in excerpt
    assert 'Câu 5' not in excerpt


def test_source_projection_preserves_pdf_facts_and_repairs_accents():
    from Extraction_pipeline.qwen_corrector import preserve_source_structure

    source = ('Khi đoạn MN đạt giá trị lớn nhất, ta có $x=10$. '
              '![](images/figure.jpg) Mt phng đi qua A.')
    proposed = ('Khi đoạn MN đạt giá trị nhỏ nhất, ta có $x=20$. '
                'Mặt phẳng đi qua A.')
    result = preserve_source_structure(source, proposed)
    assert 'lớn nhất' in result and 'nhỏ nhất' not in result
    assert '$x=10$' in result and '$x=20$' not in result
    assert '![](images/figure.jpg)' in result
    assert preserve_source_structure('', 'Qwen tự thêm phương án') == ''


def test_source_projection_keeps_latex_and_allows_local_prose_repair():
    from Extraction_pipeline.qwen_corrector import preserve_source_structure

    source = 'Mt phng $(P):x+1=0$ và mt cu $(S)$. '
    proposed = 'Mặt phẳng \\(P):x+2=0\\) và mặt cầu \\(S\\).'
    result = preserve_source_structure(source, proposed)
    assert '$(P):x+1=0$' in result
    assert '$(S)$' in result
    assert 'Mặt phẳng' in result


def test_pdf_prose_supports_critical_ocr_repair_without_reversing_meaning():
    from Extraction_pipeline.qwen_corrector import preserve_source_structure

    source = 'Khi đoạn MN đạt giá trị ln nht.'
    reference = 'Khi đoạn MN đạt giá trị lớn nhất.'
    assert preserve_source_structure(source, reference, reference) == reference
    wrong = 'Khi đoạn MN đạt giá trị nhỏ nhất.'
    assert 'nhỏ' not in preserve_source_structure(source, wrong, reference)


def test_pdf_prose_repairs_split_words_without_changing_math_or_meaning():
    from Extraction_pipeline.qwen_corrector import preserve_source_structure

    source = 'Đó là một phần $(P):x=2$, giá trị lớn nhất.'
    proposed = 'Đó là một mặt phẳng $(P):x=9$, giá trị nhỏ nhất.'
    reference = 'Đó là một mặt phẳng (P): x=2, giá trị lớn nhất.'
    result = preserve_source_structure(source, proposed, reference)
    assert 'một mặt phẳng' in result
    assert '$(P):x=2$' in result
    assert 'lớn nhất' in result
    assert 'nhỏ nhất' not in result


def test_projection_rejects_dropped_latex_with_coincident_token_count():
    from Extraction_pipeline.qwen_corrector import preserve_source_structure
    source = 'Đồ thị hàm số $y=x^2-4x+4$ và đường thẳng $x=3$.'
    proposed = 'Đồ thị hàm số y=x2-4x+4 và đường thẳng x=3.'
    assert preserve_source_structure(source, proposed, proposed) == source


def test_projection_keeps_trailing_image_while_repairing_pdf_backed_prose():
    from Extraction_pipeline.qwen_corrector import preserve_source_structure
    source = 'Không định nào đúng?\n\n![](images/figure.jpg)'
    proposed = 'Khẳng định nào đúng?'
    reference = 'Khẳng định nào đúng?'
    result = preserve_source_structure(source, proposed, reference)
    assert result == 'Khẳng định nào đúng?\n\n![](images/figure.jpg)'
    assert preserve_source_structure('Không được chọn.', 'Khẳng được chọn.',
                                     'Không được chọn.') == 'Không được chọn.'


def test_projection_repairs_accents_when_another_word_is_split():
    from Extraction_pipeline.qwen_corrector import preserve_source_structure
    assert preserve_source_structure('mặt phăng, góc phăng nh din',
                                     'mặt phẳng, góc phẳng nhị diện',
                                     'mặt phẳng, góc phẳng nhị diện') == \
        'mặt phẳng, góc phẳng nhị diện'


def test_native_pdf_repairs_ocr_syllables_without_touching_math():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native
    stem = 'Cho cp s cng $u_n$ có s hong đu $u_1=3$.'
    reference = 'Câu 4. Cho cấp sốcộng (un) có sốhạng đầu u1 = 3.'
    corrected = repair_prose_from_native(stem, reference)
    assert corrected == 'Cho cấp số cộng $u_n$ có số hạng đầu $u_1=3$.'
    assert repair_prose_from_native('Cho s thi a > 0.',
                                    'Câu 2. Cho sốthực a > 0.') == \
        'Cho số thực a > 0.'


def test_native_pdf_repairs_short_heading_and_bounded_phrase():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native
    assert repair_prose_from_native('L gii.\nPhương trình mt png là $x=2$.',
                                    'Lời giải.\nPhương trình mặt phẳng là x=2.') == \
        'Lời giải.\nPhương trình mặt phẳng là $x=2$.'
    assert repair_prose_from_native('Hàm sự đã cho có điểm cố đi là',
                                    'Hàm sốđã cho có điểm cực đại là') == \
        'Hàm số đã cho có điểm cực đại là'


def test_native_pdf_repair_keeps_semantic_words_and_existing_assets():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native
    source = 'Giá trị lớn nhất là $10$.\n![](images/chart.jpg)'
    reference = 'Giá trị nhỏ nhất là 20.'
    assert repair_prose_from_native(source, reference) == source


def test_native_pdf_repair_does_not_split_correct_words_to_insert_missing_prose():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    source = 'phép chia đa thức tử cho mẫu số'
    reference = 'phép chia đa thức ởtửcho mẫu số'
    assert repair_prose_from_native(source, reference) == source


def test_native_pdf_repair_fixes_accents_only_with_context():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    assert repair_prose_from_native('năm cůa cấp số cộng là',
                                    'thứnăm của cấp sốcộng là') == \
        'năm của cấp số cộng là'
    assert repair_prose_from_native('giá trị lớn là',
                                    'giá trị lỡn là') == 'giá trị lớn là'


def test_native_pdf_rejoins_broken_initial_only_with_nearby_pdf_words():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    source = 'S hàng th năm cůa cấp số cộng là'
    reference = 'Sốhạng thứnăm của cấp sốcộng là'
    assert repair_prose_from_native(source, reference) == \
        'Số hạng thứ năm của cấp số cộng là'
    assert repair_prose_from_native('S hàng thứ năm là',
                                    'S hàng thứ năm là') == 'S hàng thứ năm là'


def test_native_pdf_repairs_clause_ending_at_protected_math():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    source = 'Dựa vào bảng biến thiên, hàm số đt cc đi từ $x = 0$.'
    reference = 'Dựa vào bảng biến thiên, hàm sốđạt cực đại tại x = 0.'
    assert repair_prose_from_native(source, reference) == (
        'Dựa vào bảng biến thiên, hàm số đạt cực đại tại $x = 0$.')
    assert repair_prose_from_native(source, 'Dựa vào bảng biến thiên, hàm sốđạt cực đại tại y = 0.') == source


def test_native_pdf_keeps_protected_math_and_unrelated_prose():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    source = 'Giá trị lớn nhất là $x = 2$ và lời giải ở dưới.'
    reference = 'Giá trị nhỏ nhất là x = 3 và lời giải ở dưới.'
    assert repair_prose_from_native(source, reference) == source


def test_coordinate_axes_are_protected_and_pdf_grounded():
    from Extraction_pipeline.qwen_corrector import (
        preserve_source_structure, repair_prose_from_native)
    from Extraction_pipeline.text_protection import mask_math_and_decorations

    source = 'Đồ thị cắt trục Oy tại M(-2; 0), cắt trc Ox ti $N(0; -2)$.'
    reference = 'Đồ thị cắt trục Ox tại M(-2; 0), cắt trục\nOy tại N(0; -2).'
    masked, mapping, _ = mask_math_and_decorations(source)
    assert 'Oy' not in masked and 'Ox' not in masked
    assert 'Oy' in mapping.values() and 'Ox' in mapping.values()
    assert preserve_source_structure('Đồ thị cắt trục Ox tại M.',
                                     'Đồ thị cắt trục Oy tại M.') == 'Đồ thị cắt trục Ox tại M.'
    assert repair_prose_from_native(source, reference) == (
        'Đồ thị cắt trục Ox tại M(-2; 0), cắt trục Oy tại $N(0; -2)$.')
    assert repair_prose_from_native(source, reference.replace('M(-2; 0)', 'M(-3; 0)')).startswith(
        'Đồ thị cắt trục Oy tại M(-2; 0)')


def test_coordinate_axis_stays_unchanged_when_pdf_evidence_conflicts():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    source = 'Đồ thị cắt trục Ox tại M(-2; 0).'
    reference = ('Đồ thị cắt trục Ox tại M(-2; 0). '
                 'Hình khác cắt trục Oy tại M(-2; 0).')
    assert repair_prose_from_native(source, reference) == source


def test_native_pdf_repairs_accents_in_solution_and_table_cells():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    assert repair_prose_from_native('Chon đáp án B', 'Chọn đáp án B') == 'Chọn đáp án B'
    source = ('| Tui tho | $[3; 5)$ |\n| --- | --- |\n'
              '| Só bóng đèn | 11 |')
    reference = 'Tuổi thọ [3; 5)\nSốbóng đèn 11'
    assert repair_prose_from_native(source, reference) == (
        '| Tuổi thọ | $[3; 5)$ |\n| --- | --- |\n'
        '| Số bóng đèn | 11 |')
    assert repair_prose_from_native('Giá trị của tạ phân và th nhất là',
                                    'Giá trịcủa tứphân vịthứnhất là') == (
        'Giá trị của tứ phân vị thứ nhất là')
    assert repair_prose_from_native('Giá trị của tạ phân và th nhất là',
                                    'Giá trịcủa tứphân vịthứhai là') == (
        'Giá trị của tạ phân và th nhất là')


def test_native_pdf_uses_protected_point_as_right_context():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    source = 'Câu lạc bộ của trưng X.'
    reference = 'Câu lạc bộ của trường X.'
    assert repair_prose_from_native(source, reference) == 'Câu lạc bộ của trường X.'


def test_integral_differential_requires_matching_pdf_evidence():
    from Extraction_pipeline.qwen_corrector import repair_prose_from_native

    source = r'Nếu $\int_0^1 f(x)\,x=5$ thì $\int_0^1 4f(x)\,x$ bằng'
    assert repair_prose_from_native(source, 'Nếu f(x)dx=5 thì 4f(x)dx bằng') == (
        r'Nếu $\int_0^1 f(x)\,dx=5$ thì $\int_0^1 4f(x)\,dx$ bằng')
    assert repair_prose_from_native(source, 'Nếu f(x)dy=5 thì 4f(x)dy bằng') == source
    assert repair_prose_from_native(source, 'Nếu f(x)dx=5 và f(y)dy=2') == source


def test_missing_answer_can_use_explicit_native_pdf_solution():
    from Extraction_pipeline.run_pipeline import refresh_missing_mc_answers_from_source
    q = sample_question()
    q['solution'] = 'L gii. Chn dp n.'
    q['provenance']['native_solution_reference'] = 'Lời giải. Chọn đáp án C.'
    refresh_missing_mc_answers_from_source([q])
    assert q['answer'] == 'C'
    assert q['provenance']['answer_source'] == 'native_pdf_solution'


def test_separate_math_classification_replaces_proofreading_label(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module

    q = sample_question()
    calls = []

    def fake_call(prompt, schema, *args, **kwargs):
        calls.append(schema)
        if schema is module.CLASSIFICATION_SCHEMA:
            assert 'không hiệu đính OCR' in prompt
            return {'topic': 'Phương pháp tọa độ trong không gian',
                    'cognitive_level': 'Vận dụng'}, '{}'
        correction = response(q)
        for field in ('topic', 'cognitive_level'):
            correction.pop(field)
        return correction, '{}'

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    result, audit = correct_question(q)
    assert result['bloom'] == 'Vận dụng'
    assert result['topic'] == 'Phương pháp tọa độ trong không gian'
    assert 'reason' not in audit['classification']
    assert 'reason' not in module.CLASSIFICATION_SCHEMA['properties']
    assert 'reason' not in result['provenance']['classification']
    assert calls[-1] is module.CLASSIFICATION_SCHEMA


def test_bloom_is_not_forced_by_calculation_syntax():
    from Extraction_pipeline.qwen_corrector import minimum_bloom_from_evidence

    applied = {'type': 'short_answer', 'question': 'Tính chi phí nhỏ nhất.',
               'solution': 'C(x)=20x+3. C(2)=43.'}
    direct = {'type': 'multiple_choice',
              'question': 'Vectơ nào là pháp tuyến của mặt phẳng?',
              'solution': 'Chọn đáp án A.'}
    table = {'type': 'multiple_choice', 'question': 'Đọc bảng biến thiên của hàm số.',
             'solution': 'Điểm cực đại đọc trên bảng.'}
    combined = {'type': 'short_answer',
                'question': 'Tính đại lượng cần tìm trong bài toán nhiều bước.',
                'solution': r'Lập phương trình rồi tính \int_0^8 f(x) dx.'}
    assert minimum_bloom_from_evidence(applied)[0] is None
    assert minimum_bloom_from_evidence(direct)[0] is None
    assert minimum_bloom_from_evidence(table)[0] is None
    assert minimum_bloom_from_evidence(combined)[0] is None


def test_qwen_text_is_saved_verbatim_even_with_warnings():
    q = sample_question()
    candidate = response(q, corrected_question='<p>Cho $x=999$</p>',
                         corrected_solution='Loi giai. Chọn đáp án B')
    result, audit = correct_question(q, mock_response=candidate)
    assert result['question'] == candidate['corrected_question']
    assert result['solution'] == candidate['corrected_solution']
    assert result['choices'] == candidate['corrected_choices']
    assert result['snapshots']['stage2_qwen']['applied_question'] == candidate['corrected_question']
    assert audit['status'] == 'applied_with_warnings'
    assert any('math_invariant' in issue for issue in result['review_issues'])


def test_qwen_output_is_not_sanitized():
    q = sample_question()
    candidate = response(q, corrected_choices={**q['choices'], 'A': '<sub>x</sub>'})
    result, _ = correct_question(q, mock_response=candidate)
    assert result['choices']['A'] == '<sub>x</sub>'


def test_schema_failure_stops_stage_without_substitution():
    q = sample_question()
    candidate = response(q)
    candidate.pop('corrected_question')
    with pytest.raises(ValueError, match='schema invalid'):
        correct_question(q, mock_response=candidate)


def test_invalid_classification_keeps_corrected_text_for_review():
    q = sample_question()
    candidate = response(q, topic='Nhãn ngoài danh mục',
                         corrected_question='Cho hàm số $x=2$.')
    result, audit = correct_question(q, mock_response=candidate)
    assert result['question'] == candidate['corrected_question']
    assert result['topic'] == 'Nhãn ngoài danh mục'
    assert 'qwen_classification_invalid' in result['review_issues']
    assert audit['status'] == 'applied_with_warnings'


def test_source_answer_reconciliation_preserves_text():
    q = sample_question()
    before = (q['question'], q['solution'], copy.deepcopy(q['choices']))
    refresh_missing_mc_answers_from_source([q])
    assert q['answer'] == 'A'
    assert q['provenance']['answer_source'] == 'mineru_solution'
    assert (q['question'], q['solution'], q['choices']) == before
    assert 'answer_missing_or_conflicting' not in q['review_issues']


def test_context_is_bounded_by_prompt_size():
    counter = lambda text: 900
    assert context_for_prompt('short', counter, 2048, 16384) == 4096
    assert context_for_prompt('long', lambda text: 5000, 2048, 16384) == 8192
    with pytest.raises(ValueError, match='needs .* context tokens'):
        context_for_prompt('oversized', lambda text: 15000, 2048, 16384)


def test_qwen_gpu_preflight_requires_reported_vram(monkeypatch):
    import json
    import Extraction_pipeline.qwen_corrector as module
    requests = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *args):
            return json.dumps(self.payload).encode('utf-8')

    vram = {'bytes': 0}

    def fake_urlopen(request, timeout):
        url = request.full_url if hasattr(request, 'full_url') else request
        requests.append(request)
        if url.endswith('/api/generate'):
            return Response({'response': '', 'done': True})
        return Response({'models': [{'name': 'qwen:test', 'size_vram': vram['bytes']}]})

    monkeypatch.setattr(module.urllib.request, 'urlopen', fake_urlopen)
    with pytest.raises(RuntimeError, match='GPU is required'):
        require_qwen_gpu('http://localhost:11434', 'qwen:test', preload=True)
    assert json.loads(requests[0].data)['prompt'] == ''
    vram['bytes'] = 2048
    assert require_qwen_gpu('http://localhost:11434', 'qwen:test')['gpu_used'] is True


def test_ollama_http_500_keeps_server_detail(monkeypatch):
    import io
    import urllib.error
    import Extraction_pipeline.qwen_corrector as module

    monkeypatch.setattr(module, 'require_qwen_gpu', lambda *args, **kwargs: {})

    def fail(_request, timeout):
        raise urllib.error.HTTPError('http://localhost:11434/api/generate', 500,
                                     'Internal Server Error', {},
                                     io.BytesIO(b'{"error":"runner out of memory"}'))

    monkeypatch.setattr(module.urllib.request, 'urlopen', fail)
    with pytest.raises(module.OllamaServerError, match='runner out of memory') as error:
        call_ollama('prompt', {}, model='qwen:test', base_url='http://localhost:11434')
    assert error.value.status == 500


def test_ollama_500_retries_monolithic_with_smaller_context(monkeypatch):
    import json
    import Extraction_pipeline.qwen_corrector as module

    seen = []
    monkeypatch.setattr(module, 'require_qwen_gpu',
                        lambda *args, **kwargs: {'gpu_used': True})

    q = sample_question()

    def fail_once(*args, **kwargs):
        seen.append((kwargs['num_ctx'], kwargs['num_predict']))
        if len(seen) == 1:
            raise module.OllamaServerError(500, 'runner failed')
        candidate = response(q)
        return candidate, json.dumps(candidate)

    monkeypatch.setattr(module, 'call_ollama', fail_once)
    counter = lambda text: 2544 if text.startswith('{') else 1000
    corrected, _ = correct_question(q, token_counter=counter,
                                    limits={'output_reserve': 3500})
    assert corrected['question'] == q['question']
    assert seen == [(8192, 3500), (4096, 2840)]


def test_short_qwen_output_uses_compact_context(monkeypatch):
    import json
    import Extraction_pipeline.qwen_corrector as module

    q = sample_question()
    seen = []

    def fake_call(*args, **kwargs):
        seen.append((kwargs['num_ctx'], kwargs['num_predict']))
        candidate = response(q)
        return candidate, json.dumps(candidate)

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    correct_question(q, token_counter=lambda text: 1000,
                     limits={'output_reserve': 3500})
    assert seen == [(4096, 2840)]


def test_each_qwen_generation_checks_gpu_residency(monkeypatch):
    import json
    import Extraction_pipeline.qwen_corrector as module
    seen = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *args):
            return json.dumps(self.payload).encode('utf-8')

    def fake_urlopen(request, timeout):
        url = request.full_url if hasattr(request, 'full_url') else request
        seen.append(url)
        if url.endswith('/api/generate'):
            assert json.loads(request.data)['keep_alive'] == '30m'
            return Response({'response': '{}', 'done': True})
        return Response({'models': [{'name': 'qwen:test', 'size_vram': 4096}]})

    monkeypatch.setattr(module.urllib.request, 'urlopen', fake_urlopen)
    assert call_ollama('prompt', {}, model='qwen:test', base_url='http://localhost:11434') == {}
    assert seen == ['http://localhost:11434/api/ps',
                    'http://localhost:11434/api/generate',
                    'http://localhost:11434/api/ps']


def test_qwen_unload_releases_vram(monkeypatch):
    import json
    import Extraction_pipeline.qwen_corrector as module
    seen = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *args):
            return json.dumps(self.payload).encode('utf-8')

    def fake_urlopen(request, timeout):
        url = request.full_url if hasattr(request, 'full_url') else request
        seen.append(url)
        if url.endswith('/api/generate'):
            assert json.loads(request.data)['keep_alive'] == 0
            return Response({'done': True})
        return Response({'models': []})

    monkeypatch.setattr(module.urllib.request, 'urlopen', fake_urlopen)
    unload_qwen_model('http://localhost:11434', 'qwen:test')
    assert seen == ['http://localhost:11434/api/generate',
                    'http://localhost:11434/api/ps']


def test_chunk_merge_keeps_exact_model_whitespace():
    chunks = [{'core_start': 3}, {'core_start': 0}]
    outputs = [{'corrected_chunk_solution': ' sau\n'},
               {'corrected_chunk_solution': 'Trước  '}]
    assert merge_solution_chunks(chunks, outputs) == 'Trước   sau\n'


def test_solution_chunk_core_limit_prefers_paragraph_boundaries():
    paragraph = 'Ta có $x=1$ nên tính tiếp theo đề. ' * 4
    solution = (paragraph + '\n\n') * 4
    question = {'id': 'P2_Q02', 'type': 'true_false', 'question': 'Xét các mệnh đề.',
                'statements': [], 'solution': solution}
    chunks = plan_solution_chunks(
        question, token_counter=lambda value: len(value.split()),
        limits={'max_chunk_core_tokens': 35})
    assert len(chunks) >= 2
    assert ''.join(chunk['core_text'] for chunk in chunks) == solution
    assert all(len(chunk['core_text'].split()) <= 35 for chunk in chunks)
    assert all(chunk['core_text'].endswith('\n\n') for chunk in chunks[:-1])


def test_length_retry_uses_larger_output_budget(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module
    calls = []

    def fake_call(*args, **kwargs):
        calls.append(kwargs['num_predict'])
        if len(calls) == 1:
            raise ValueError('Correction generation truncated')
        return {'corrected_question': 'đủ'}, '{}'

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    data, _ = call_ollama_with_length_retry(
        'prompt', {}, 'model', 'http://localhost', 300,
        num_ctx=8192, num_predict=4096, counter=lambda text: 100,
        profiler=None, profile_meta={})
    assert data['corrected_question'] == 'đủ'
    assert calls == [4096, 8192]


def test_length_retry_respects_remaining_context(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module
    calls = []

    def fake_call(*args, **kwargs):
        calls.append(kwargs['num_predict'])
        if len(calls) == 1:
            raise ValueError('Correction generation truncated')
        return {'corrected_question': 'đủ'}, '{}'

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    call_ollama_with_length_retry(
        'prompt', {}, 'model', 'http://localhost', 300,
        num_ctx=8192, num_predict=2048, counter=lambda text: 12000,
        profiler=None, profile_meta={})
    assert calls == [2048, 4128]


def test_length_retry_reports_the_failing_chunk(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module

    def always_truncated(*args, **kwargs):
        raise ValueError('Correction generation truncated')

    monkeypatch.setattr(module, 'call_ollama', always_truncated)
    with pytest.raises(ValueError, match='solution_chunk:P2_Q02:P2_Q02_sol_c02'):
        call_ollama_with_length_retry(
            'prompt', {}, 'model', 'http://localhost', 300,
            num_ctx=4096, num_predict=2048, counter=lambda text: 100,
            profiler=None, profile_meta={'task_type': 'solution_chunk',
                                         'question_id': 'P2_Q02',
                                         'chunk_id': 'P2_Q02_sol_c02'})


def test_truncated_chunk_is_split_without_losing_input():
    from Extraction_pipeline.qwen_corrector import split_truncated_solution_chunk

    core = ('a) Ta có kết quả từ công thức đã cho.\n\n'
            'b) Suy ra giá trị cần tìm theo điều kiện.\n\n')
    chunk = {'chunk_id': 'P2_Q02_sol_c02', 'core_start': 75,
             'core_end': 75 + len(core), 'core_text': core}
    parts = split_truncated_solution_chunk(chunk, len)
    assert len(parts) == 2
    assert ''.join(part['core_text'] for part in parts) == core
    assert parts[0]['core_start'] == 75
    assert parts[0]['core_end'] == parts[1]['core_start']
    assert parts[1]['core_end'] == chunk['core_end']


def test_solution_chunk_retry_cap_avoids_unbounded_growth(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module
    calls = []

    def fake_call(*args, **kwargs):
        calls.append(kwargs['num_predict'])
        raise ValueError('Correction generation truncated')

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    with pytest.raises(ValueError, match='Correction generation truncated'):
        call_ollama_with_length_retry(
            'prompt', {}, 'model', 'http://localhost', 300,
            num_ctx=4096, num_predict=512, counter=lambda text: 100,
            profiler=None, profile_meta={'task_type': 'solution_chunk'},
            max_retry_predict=1024)
    assert calls == [512, 1024]


def test_truncated_solution_request_replans_only_that_slice(monkeypatch):
    import json
    import Extraction_pipeline.qwen_corrector as module

    q = sample_question()
    q['solution'] = 'Ta có kết quả theo công thức đã cho. ' * 15
    failed = []

    def fake_call(prompt, schema, *args, **kwargs):
        if schema is module.CLASSIFICATION_SCHEMA:
            return {'topic': 'Hàm số mũ, logarit', 'cognitive_level': 'Vận dụng',
                    'reason': 'Áp dụng quy tắc.'}, '{}'
        payload = json.loads(prompt.split('DỮ LIỆU MinerU:\n', 1)[1])
        if 'corrected_chunk_solution' in schema['properties']:
            core = payload['mineru_solution_chunk']
            if len(core) > 300:
                failed.append(kwargs['num_predict'])
                raise ValueError('Correction generation truncated')
            return {'corrected_chunk_solution': core, 'needs_review': False,
                    'correction_notes': ''}, '{}'
        return {'corrected_question': q['question'],
                'corrected_choices': q['choices'], 'needs_review': False,
                'correction_notes': '', 'topic': 'Hàm số mũ, logarit',
                'cognitive_level': 'Vận dụng', }, '{}'

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    result, audit = correct_question(q, token_counter=lambda text: len(text.split()),
                                     force_chunked=True)
    assert result['solution'] == q['solution']
    assert len(audit['solution_chunks']) >= 2
    assert failed and max(failed) <= 2048


def test_chunk_math_change_is_preserved_and_flagged():
    q = sample_question()
    q['solution'] = 'Ta có $x=2$ nên chọn A.'
    chunks = plan_solution_chunks(q, token_counter=lambda text: len(text.split()))
    stem = response(q)
    stem.pop('corrected_solution')
    mock = {'__stem__': stem}
    for chunk in chunks:
        mock[chunk['chunk_id']] = {
            'corrected_chunk_solution': 'Ta có x hai nên chọn A.',
            'needs_review': False, 'correction_notes': ''}

    result, audit = correct_question(
        q, mock_chunk_responses=mock,
        token_counter=lambda text: len(text.split()))
    assert result['solution'] == 'Ta có x hai nên chọn A.'
    assert any('missing_math_relation_operator' in issue
               for issue in result['review_issues'])
    assert audit['status'] == 'applied_with_warnings'


def test_chunk_missing_solution_field_still_fails_schema():
    q = sample_question()
    chunks = plan_solution_chunks(q, token_counter=lambda text: len(text.split()))
    stem = response(q)
    stem.pop('corrected_solution')
    mock = {'__stem__': stem}
    for chunk in chunks:
        mock[chunk['chunk_id']] = {'needs_review': False, 'correction_notes': ''}
    with pytest.raises(ValueError, match='schema invalid'):
        correct_question(q, mock_chunk_responses=mock,
                         token_counter=lambda text: len(text.split()))


def test_monolithic_truncation_uses_split_requests(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module
    q = sample_question()
    seen = []

    def fake_call(prompt, schema, *args, **kwargs):
        seen.append(schema)
        if len(seen) == 1:
            raise ValueError('Correction generation truncated')
        if 'corrected_chunk_solution' in schema['properties']:
            return {'corrected_chunk_solution': q['solution'],
                    'needs_review': False, 'correction_notes': ''}, '{}'
        return {'corrected_question': q['question'],
                'corrected_choices': q['choices'], 'needs_review': False,
                'correction_notes': '', 'topic': 'Hình học không gian',
                'cognitive_level': 'Nhận biết'}, '{}'

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    result, audit = correct_question(q)
    assert result['solution'] == q['solution']
    assert audit['solution_chunks']
    assert len(seen) == 3


def test_no_solution_truncation_recovers_with_stem_only(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module

    q = sample_question()
    q['solution'] = ''
    seen = []

    def fake_call(prompt, schema, *args, **kwargs):
        seen.append((schema, kwargs['num_predict']))
        if len(seen) == 1:
            raise ValueError('Correction generation truncated')
        if schema is module.CLASSIFICATION_SCHEMA:
            return {'topic': 'Hình học không gian', 'required_skill': 'recall'}, '{}'
        assert schema is module.SCHEMA_STEM_MULTIPLE_CHOICE
        return {'corrected_question': q['question'], 'corrected_choices': q['choices'],
                'needs_review': False, 'correction_notes': ''}, '{}'

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    result, audit = correct_question(q, token_counter=lambda text: len(text.split()))
    assert result['solution'] == ''
    assert audit['status'] == 'accepted'
    assert len(seen) == 3
    assert seen[1][1] < 2048


def test_no_solution_forced_split_uses_stem_request(monkeypatch):
    import Extraction_pipeline.qwen_corrector as module

    q = sample_question()
    q['solution'] = ''
    calls = []

    def fake_call(prompt, schema, *args, **kwargs):
        calls.append(schema)
        if schema is module.CLASSIFICATION_SCHEMA:
            return {'topic': 'Hình học không gian', 'required_skill': 'recall'}, '{}'
        assert schema is module.SCHEMA_STEM_MULTIPLE_CHOICE
        return {'corrected_question': q['question'], 'corrected_choices': q['choices'],
                'needs_review': False, 'correction_notes': ''}, '{}'

    monkeypatch.setattr(module, 'call_ollama', fake_call)
    result, _ = correct_question(q, token_counter=lambda text: len(text.split()),
                                 force_chunked=True)
    assert result['solution'] == ''
    assert calls == [module.SCHEMA_STEM_MULTIPLE_CHOICE, module.CLASSIFICATION_SCHEMA]


def test_obvious_topic_conflict_is_flagged_without_relabeling():
    issues = topic_evidence_issues('Tính $\\int_0^1 f(x)\\,dx$.', 'Hàm số mũ, logarit')
    assert issues == ['topic_conflicts_with_stem:Nguyên hàm và tích phân']


def test_model_classification_is_reviewed_instead_of_keyword_overwritten():
    q = sample_question()
    q['question'] = 'Tính $\\int_0^1 f(x)\\,dx$.'
    candidate = response(q, topic='Hàm số mũ, logarit', cognitive_level='Vận dụng')
    result, _ = correct_question(q, mock_response=candidate)
    assert result['topic'] == 'Hàm số mũ, logarit'
    assert result['bloom'] == 'Vận dụng'
    assert 'topic_conflicts_with_stem:Nguyên hàm và tích phân' in result['review_issues']
