import json

from Extraction_pipeline.run_pipeline import separate_source_images, serialize_final


def test_images_contains_only_assets_used_by_questions(tmp_path):
    folder = tmp_path / 'images'
    folder.mkdir()
    for name in ('figure.png', 'figure_copy.png', 'option.png', 'answer_key.png',
                 'solution_only.png', 'option_p1_q01_A.png'):
        (folder / name).write_bytes(
            b'same figure' if name.startswith('figure') else name.encode())
    source = 'Câu 1 ![](images/figure.png)\n![](images/answer_key.png)'
    (tmp_path / 'source.md').write_text(source, encoding='utf-8')
    (tmp_path / 'blocks.json').write_text(json.dumps([
        {'asset': 'images/figure.png', 'text': '![](images/figure.png)'},
        {'asset': 'images/answer_key.png', 'text': '![](images/answer_key.png)'},
    ]), encoding='utf-8')
    questions = [{
        'id': 'P1_Q01', 'type': 'multiple_choice',
        'question': 'Xem ![](images/figure.png)',
        'choices': {'A': '![](images/option_p1_q01_A.png)',
                    'B': '![](images/option.png)'},
        'solution': 'Xem ![](images/solution_only.png)',
        'question_images': [], 'solution_images': [],
        'bloom': 'nhận biết',
    }, {
        'id': 'P1_Q02', 'type': 'multiple_choice',
        'question': 'Xem ![](images/figure_copy.png)',
        'choices': {}, 'solution': '', 'question_images': [], 'solution_images': [],
        'bloom': 'nhận biết',
    }]

    separate_source_images(tmp_path, questions)

    assert sorted(p.name for p in folder.iterdir()) == [
        'figure.png', 'option.png', 'solution_only.png'
    ]
    assert sorted(p.name for p in (tmp_path / 'rawimg').iterdir()) == [
        'answer_key.png', 'figure.png', 'figure_copy.png', 'option.png',
        'option_p1_q01_A.png', 'solution_only.png'
    ]
    assert sorted(serialize_final(questions[0], directory=tmp_path)['images'],
                  key=lambda image: image['img_url']) == [
        {'img_url': 'images/figure.png', 'description': 'Hình minh họa trong câu hỏi.'},
        {'img_url': 'images/option.png', 'description': 'Hình minh họa trong câu hỏi.'},
        {'img_url': 'images/solution_only.png', 'description': 'Hình minh họa trong lời giải.'},
    ]
    assert questions[1]['question'] == 'Xem ![](images/figure.png)'
    assert serialize_final(questions[1], directory=tmp_path)['images'] == [
        {'img_url': 'images/figure.png', 'description': 'Hình minh họa trong câu hỏi.'}]
    assert serialize_final(questions[0], directory=tmp_path)['solution'] == [
        'Xem ![](images/solution_only.png)']
    assert serialize_final(questions[1], directory=tmp_path)['solution'] == []
    assert '![](rawimg/option_p1_q01_A.png)' in questions[0]['choices']['A']
    assert '![](images/solution_only.png)' in questions[0]['solution']
    assert '![](rawimg/answer_key.png)' in (tmp_path / 'source.md').read_text(encoding='utf-8')
    assert json.loads((tmp_path / 'blocks.json').read_text(encoding='utf-8'))[1]['asset'] == 'rawimg/answer_key.png'
