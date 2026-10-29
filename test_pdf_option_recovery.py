import pymupdf

from Extraction_pipeline.pdf_option_recovery import option_rectangles, recover_incomplete_choices


def _page_with_choices():
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)
    page.insert_text((45, 100), 'Câu 5. Which expression is correct?')
    # Diagram labels above the actual options should not be mistaken for A-D.
    for key, x, y in [('A', 230, 145), ('B', 270, 175), ('C', 330, 145)]:
        page.insert_text((x, y), key)
    for key, x, y in [('A', 60, 230), ('B', 310, 230),
                      ('C', 60, 255), ('D', 310, 255)]:
        page.insert_text((x, y), f'{key}  123 + 456 = 579')
    page.insert_text((45, 300), 'Câu 6. Next question')
    return document


def test_option_crop_uses_complete_pdf_grid_and_preserves_original_choices(tmp_path):
    with _page_with_choices() as document:
        rects = option_rectangles(document[0], 5)
        assert set(rects) == set('ABCD')
        assert rects['A'].y0 > 200
        assert rects['B'].x0 > rects['A'].x1 - 10
        question = {'id': 'P1_Q05', 'part': 1, 'question_number': 5,
                    'type': 'multiple_choice', 'choices': {'A': '123', 'B': '', 'C': 'bad', 'D': ''},
                    'review_issues': ['choices_incomplete_or_empty'],
                    'provenance': {'pages': {'exam': [1]}}}
        recover_incomplete_choices([question], document, tmp_path)
    assert all(question['choices'][key].startswith('![](images/') for key in 'ABCD')
    assert all((tmp_path / question['choices'][key][4:-1]).is_file() for key in 'ABCD')
    assert len(question['question_images']) == 4
    assert question['provenance']['option_crop_evidence']['original_choices']['C'] == 'bad'
    assert 'choices_recovered_from_pdf_crops' in question['review_issues']


def test_option_crop_requires_all_four_labels():
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((45, 100), 'Câu 1. Question')
        for key, x in [('A', 60), ('B', 180), ('C', 300)]:
            page.insert_text((x, 150), f'{key} 123')
        assert option_rectangles(page, 1) == {}
