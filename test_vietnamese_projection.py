import pytest
from Extraction_pipeline.vietnamese_corrector import align_and_inject_words
from Extraction_pipeline.qwen_corrector import preserve_source_structure

@pytest.mark.parametrize('source,proposal,expected', [
    ('Diện tích hình tròn.', 'Dien tich hinh tron.', 'Diện tích hình tròn.'),
    ('Dientich hình tròn.', 'Diện tích hình tròn.', 'Diện tích hình tròn.'),
    ('Một hìnhchóp đều.', 'Một hình chóp đều.', 'Một hình chóp đều.'),
    ('Tính xác su ất.', 'Tính xác suất.', 'Tính xác suất.'),
    ('Tính diện tích.', 'Tính thể tích.', 'Tính diện tích.'),
    ('Một hình\nchóp đều.', 'Một hìnhchóp đều.', 'Một hình\nchóp đều.'),
])
def test_prose_projection(source, proposal, expected):
    assert align_and_inject_words(source, proposal)[1] == expected
    assert preserve_source_structure(source, proposal) == expected

def test_math_and_assets_stay_exact():
    source = 'Dientich $x^2=4$ và ![h](images/a.png)'
    proposed = 'Diện tích $x^2=4$ và ![h](images/a.png)'
    assert preserve_source_structure(source, proposed) == proposed

def test_missing_negation_not_invented():
    assert preserve_source_structure('Hàm số tăng.', 'Hàm số không tăng.') == 'Hàm số tăng.'

def test_local_accents_survive_unrelated_formula_reformatting():
    source = 'Tìm lợi nhuận lón nhất (đon vi: tỷ đồng). KQ: $x=2$'
    proposed = 'Tìm lợi nhuận lớn nhất (đơn vị: tỷ đồng).'
    result = preserve_source_structure(source, proposed, 'Tìm lợi nhuận lớn nhất (đơn vị: tỷ đồng).')
    assert result == 'Tìm lợi nhuận lớn nhất (đơn vị: tỷ đồng). KQ: $x=2$'

def test_short_ambiguous_accent_requires_source_support():
    source = 'V trí cůa ta phân và $x=2$'
    proposed = 'Vị trí của tạ phân và'
    result = preserve_source_structure(source, proposed)
    assert 'của ta' in result
    assert 'tạ' not in result
    assert '$x=2$' in result

def test_local_accent_recovery_never_changes_numbers_or_negation():
    source = 'Không chọn giá trị lón nhất $x=2$ và số 30.'
    proposed = 'Chọn giá trị lớn nhất $x=9$ và số 40.'
    result = preserve_source_structure(source, proposed)
    assert result.startswith('Không chọn')
    assert '$x=2$' in result and '30' in result
    assert '40' not in result
