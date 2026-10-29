import pytest
from Extraction_pipeline.latex_sanitizer import sanitize_latex, wrap_math_outside, latex_issues

@pytest.mark.parametrize('variable', ['x', 't', 'u'])
def test_differential_preserves_d(variable):
    result = sanitize_latex(r'$\int f(x)\mathrm{d}' + variable + '$')
    assert r'\,d' + variable in result
    assert sanitize_latex(result) == result

@pytest.mark.parametrize('formula', [r'\log ( 1 0 0 0 a ) = \log ( 1 0 0 0 ) + \log a = 3 + \log a .', r'\frac{a}{b} = c', r'\sqrt{x} = y'])
def test_complete_formula_line_recovered(formula):
    result = wrap_math_outside(formula)
    assert result == '$' + formula + '$'
    assert 'math_outside_delimiters' not in latex_issues(result)
    assert wrap_math_outside(result) == result

@pytest.mark.parametrize('source', [r'Ta co \log x = y', r'\frac{a}{b', '$$\n\\log x = y\n$$', r'![image](images/log_1.png)'])
def test_uncertain_or_protected_lines_unchanged(source):
    assert wrap_math_outside(source) == source
