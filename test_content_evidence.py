import pytest
from Extraction_pipeline.content_evidence import explicit_topic, cross_field_issues
from Extraction_pipeline.qwen_corrector import repair_prose_from_native, build_classification_prompt

@pytest.mark.parametrize('stem,topic', [
 ('Tính log(7a).','Hàm số mũ, logarit'),
 (r'Tính $\int_0^3 f(x)dx$.','Nguyên hàm và tích phân'),
 ('Tìm nghiệm phương trình sin x = 1.','Lượng giác'),
 ('Tính tứ phân vị thứ ba.',None),
 ('Tính tích phân của hàm logarit.',None),
 ('Cho điểm trong không gian.',None),
])
def test_topic_evidence(stem,topic):
 assert explicit_topic(stem)==topic

def test_pdf_backed_compound_term_repair():
 source='làm vectơ chủ thường có phương trình tham số'
 reference='làm vectơ chỉphương có phương trình tham số'
 assert 'chỉ phương' in repair_prose_from_native(source,reference)

def test_new_solution_givens_are_reviewed_not_solved():
 q={'question':'Có 90 ha đất.', 'solution':'Diện tích không được vượt quá 25 ha nên $x < 25$.'}
 assert 'solution_unverified_numeric_constraint' in cross_field_issues(q)
 assert not cross_field_issues({'question':'Có 90 ha đất.', 'solution':'Tính được $x=25$.'})

def test_classifier_receives_domain_definitions():
 prompt = build_classification_prompt({'question':'Một bài toán chưa xác định chủ đề'})
 assert 'Quy hoạch tuyến tính' in prompt
 assert 'Thống kê mô tả' in prompt
 assert 'không theo kỹ thuật phụ' in prompt

def test_spatial_setting_overrides_incidental_system():
 from Extraction_pipeline.content_evidence import topic_from_question
 assert topic_from_question({'question':'Trong Oxyz cho mặt cầu x^2+y^2+z^2=9.', 'solution':'Giải hệ phương trình.'}) == 'Phương pháp tọa độ trong không gian'
 assert topic_from_question({'question':'Giải hệ phương trình theo x và y.'}) is None

def test_integral_application_requires_both_signals():
 from Extraction_pipeline.content_evidence import topic_from_question
 assert topic_from_question({'question':'Tính diện tích miền phẳng.', 'solution':r'$\int_1^4 f(x)dx$'}) == 'Nguyên hàm và tích phân'
 assert topic_from_question({'question':'Tính diện tích tam giác.', 'solution':'Dùng công thức Heron.'}) is None

def test_direct_reading_is_not_all_graph_tasks():
 from Extraction_pipeline.content_evidence import direct_reading_bloom
 q={'type':'multiple_choice','question':'Cho bảng biến thiên. Điểm cực đại là?', 'solution':'Dựa vào bảng biến thiên, cực đại tại x=2.'}
 assert direct_reading_bloom(q)=='Thông hiểu'
 q['question']='Cho bảng biến thiên. Tính tổng hai điểm cực đại.'
 assert direct_reading_bloom(q) is None


def test_grouped_statistics_requires_grouped_data():
 from Extraction_pipeline.content_evidence import explicit_topic
 assert explicit_topic('Tính trung vị của mẫu số liệu ghép nhóm.') == 'Các số đặc trưng của mẫu số liệu ghép nhóm'
 assert explicit_topic('Tính trung vị của mẫu số liệu chưa ghép nhóm.') is None


def test_research_taxonomy_has_all_24_topics():
 from Extraction_pipeline.classification_rules import TOPIC_DEFINITIONS, COGNITIVE_LEVEL_RULES
 from Extraction_pipeline.latex_sanitizer import PROJECT_METADATA_TOPICS
 assert len(TOPIC_DEFINITIONS) == 24
 assert PROJECT_METADATA_TOPICS == list(TOPIC_DEFINITIONS)
 assert set(COGNITIVE_LEVEL_RULES) == {'Nhận biết', 'Thông hiểu', 'Vận dụng', 'Vận dụng cao'}

def test_grounded_phrase_repair_survives_changed_math_layout():
 from Extraction_pipeline.qwen_corrector import preserve_source_structure
 source='Dùng bất đựng thức cho hai số $x=2$.'
 proposed='Dùng bất đẳng thức cho hai số.'
 reference='Dùng bất đẳng thức cho hai số.'
 assert preserve_source_structure(source,proposed,reference)=='Dùng bất đẳng thức cho hai số $x=2$.'
 assert 'đựng' in preserve_source_structure(source,proposed,'Không có chứng cứ phù hợp.')
