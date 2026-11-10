"""Math and asset guards used by the MinerU to Qwen handoff."""

from Extraction_pipeline.text_protection import (
    mask_math_and_decorations, unmask_math_and_decorations,
)


def test_math_and_asset_masking_round_trip():
    source = 'Câu 1: Cho $x=2$ và 3 học sinh.\n\n![hình](images/a.jpg)'
    masked, mapping, tokens = mask_math_and_decorations(source)
    assert tokens and '$x=2$' not in masked
    assert unmask_math_and_decorations(masked, mapping) == (True, source, None)


def test_parenthesized_latex_is_protected():
    source = r'Cho \(x^2+1=0\) và tìm nghiệm.'
    masked, mapping, _ = mask_math_and_decorations(source)
    assert r'\(x^2+1=0\)' in mapping.values()
    assert unmask_math_and_decorations(masked, mapping)[1] == source


def test_missing_placeholder_is_rejected():
    _, mapping, _ = mask_math_and_decorations('Cho $x=2$.')
    ok, _, error = unmask_math_and_decorations('Cho thiếu công thức.', mapping)
    assert not ok and error
