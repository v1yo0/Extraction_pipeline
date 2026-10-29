"""Offline checks for the current strict Stage 2 contract."""
from Extraction_pipeline.vietnamese_corrector import (
    mask_math_and_decorations,
    unmask_math_and_decorations,
    align_and_inject_words,
    numeric_token_positions,
    retry_prose_between_placeholders,
    split_for_model_limit,
)


def test_math_and_number_masking_round_trip():
    source = "Câu 1:  Cho $x=2$ và 3 học sinh.\n\n![hình](images/a.jpg)"
    masked, mapping, tokens = mask_math_and_decorations(source)
    assert tokens
    assert "$x=2$" not in masked
    ok, restored, error = unmask_math_and_decorations(masked, mapping)
    assert ok and error is None
    assert restored == source


def test_parenthesized_latex_is_protected():
    source = r'Cho \(x^2+1=0\) và tìm nghiệm.'
    masked, mapping, _ = mask_math_and_decorations(source)
    assert r'\(x^2+1=0\)' not in masked
    assert r'\(x^2+1=0\)' in mapping.values()
    assert unmask_math_and_decorations(masked, mapping)[1] == source


def test_missing_placeholder_is_rejected():
    masked, mapping, _ = mask_math_and_decorations("Cho $x=2$.")
    ok, _, error = unmask_math_and_decorations("Cho thiếu công thức.", mapping)
    assert not ok
    assert error


def test_alignment_keeps_number_order_and_layout():
    source = "Cho  hai\tnghiệm $x=2$.\n\nTính 3."
    masked, mapping, _ = mask_math_and_decorations(source)
    candidate = masked.replace("hai", "hai").replace("nghiệm", "nghiệm")
    ok, aligned, error = align_and_inject_words(masked, candidate)
    assert ok and error is None
    ok, restored, error = unmask_math_and_decorations(aligned, mapping)
    assert ok and error is None
    assert restored == source
    assert numeric_token_positions(restored) == numeric_token_positions(source)


def test_prose_retry_keeps_every_protected_token_out_of_model_input():
    source = 'Cho $x=2$ và 3 học sinh tìm $y=4$.'
    masked, mapping, tokens = mask_math_and_decorations(source)
    seen = []

    def infer(segment):
        seen.append(segment)
        return segment.replace('học sinh', 'học sinh')

    candidate = retry_prose_between_placeholders(masked, infer)
    assert all('[MATH_' not in segment for segment in seen)
    assert all(candidate.count(token) == 1 for token in tokens)
    ok, aligned, error = align_and_inject_words(masked, candidate)
    assert ok and error is None
    ok, restored, error = unmask_math_and_decorations(aligned, mapping)
    assert ok and error is None and restored == source


def test_long_stage2_input_splits_without_changing_math_or_layout():
    class CharacterTokenizer:
        def encode(self, value, add_special_tokens=True):
            return list(value)

    source = ('Cho nhiều nghiệm và tìm kết quả. ' * 8) + '$x=2$' + ('\nGiải tiếp bài toán. ' * 8)
    chunks = split_for_model_limit(source, CharacterTokenizer(), 80)
    assert len(chunks) > 1
    assert ''.join(chunks) == source
    assert sum(chunk.count('$x=2$') for chunk in chunks) == 1
    for chunk in chunks:
        masked, _, _ = mask_math_and_decorations(chunk)
        assert len(masked.replace('[MATH_', 'MATHX')) <= 80


def test_stage2_batch_keeps_original_layout_and_records_model_output():
    import torch
    from Extraction_pipeline.vietnamese_corrector import VietnameseCorrector

    class EchoTokenizer:
        def encode(self, value, add_special_tokens=True):
            return [ord(char) for char in value]

        def __call__(self, values, **kwargs):
            encoded = [self.encode(value) for value in values]
            width = max(map(len, encoded))
            return {'input_ids': torch.tensor([row + [0] * (width - len(row)) for row in encoded])}

        def decode(self, values, skip_special_tokens=True):
            return ''.join(chr(int(value)) for value in values if int(value))

    class EchoModel:
        def generate(self, **kwargs):
            return kwargs['input_ids']

    corrector = VietnameseCorrector.__new__(VietnameseCorrector)
    corrector.available = True
    corrector.device = 'cpu'
    corrector.tokenizer = EchoTokenizer()
    corrector.model = EchoModel()
    source = ('Cho nhiều nghiệm và tìm kết quả. ' * 8) + '$x=2$'
    results = corrector.correct_batch([source, 'Chọn đáp án A.'], batch_size=2, max_length=80)
    assert results[0] == (source, True, None)
    assert results[1][0] == 'Chọn đáp án A.'
    assert len(corrector.last_raw_outputs[0]) > 1
    assert all(item['initial'] for item in corrector.last_raw_outputs[0] if item)
