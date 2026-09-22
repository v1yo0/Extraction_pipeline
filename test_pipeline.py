import unittest
from pipeline.chunker import parse_document, clean_tables
from pipeline.latex_sanitizer import sanitize_latex, latex_issues
from pipeline.answer_resolver import resolve_multiple_choice, resolve_true_false, resolve_short_answer

class RegressionTests(unittest.TestCase):
    def test_unicode_notation_with_explicit_grouping(self):
        value = sanitize_latex(r'logₐb = 3; log_{a²} $\frac{a}{\sqrt{b}}$ và đồng/m²')
        self.assertIn(r'$\log_{a} b = 3$', value)
        self.assertIn(r'$\log_{a^{2}} \frac{a}{\sqrt{b}}$', value)
        self.assertIn(r'$m^{2}$', value)
        self.assertEqual(sanitize_latex(value), value)
        self.assertEqual(sanitize_latex('$x=logₐb=3$').count('$'), 2)
        self.assertIn('math_outside_delimiters', latex_issues(sanitize_latex('logₐ²')))

    def test_unwrapped_unicode_math_is_reported(self):
        self.assertIn('math_outside_delimiters', latex_issues('logₐb = 3'))

    def test_source_topic_is_not_position_based(self):
        from pipeline.llm_structurer import source_topic
        self.assertEqual(source_topic({'question': 'Trong hệ tọa độ Oxyz, cho điểm A.'})['topic'], 'Phương pháp tọa độ trong không gian')
        self.assertIsNone(source_topic({'question': 'Cho số phức z.'}))

    def test_protected_source_output_rejected(self):
        import tempfile
        from pathlib import Path
        from pipeline.run_pipeline import process_single_pdf
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.pdf'
            source.write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'read-only'):
                process_single_pdf(source, Path(__file__).resolve().parent.parent / 'Data')

    def test_existing_output_not_overwritten(self):
        import tempfile
        from pathlib import Path
        from pipeline.run_pipeline import process_single_pdf
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.pdf'
            source.write_bytes(b'')
            output = Path(temporary) / 'result'
            output.mkdir()
            (output / 'keep.txt').write_text('keep')
            with self.assertRaisesRegex(ValueError, 'empty'):
                process_single_pdf(source, output)
            self.assertEqual((output / 'keep.txt').read_text(), 'keep')

    def test_formula_option_not_eaten_by_masking(self):
        qs, _ = parse_document('Câu 1: Nội dung\nA. $1$ B. $2$ C. $3$ D. $4$')
        self.assertEqual(qs[0]['choices'], dict(zip('ABCD', ['$1$', '$2$', '$3$', '$4$'])))

    def test_partial_true_false_evidence_merges(self):
        text = 'PHẦN II\nCâu 1: Đề\na) a\nb) b\nc) c\nd) d\nPHẦN II\n<table><tr><td>Câu</td><td>1</td></tr><tr><td>Đáp án</td><td>ĐSĐS</td></tr></table>\nCâu 1 (VD):\na) Đúng\nb) Sai'
        qs, _ = parse_document(text)
        self.assertEqual(qs[0]['answer'], {'a': 'Đúng', 'b': 'Sai', 'c': 'Đúng', 'd': 'Sai'})

    def test_no_invented_signs_roots_or_digits(self):
        for text in [r'$3.14$', r'$1 2$', r'$x^2-1=0 \\Rightarrow x=1$', 'A(1;2;3)-', r'$\\overline{AB}$']:
            self.assertEqual(sanitize_latex(text), text)

    def test_delimiters_and_idempotence(self):
        value = sanitize_latex(r'Giá trị \\[\\frac { a } { b }\\] và \\(x^2\\)'.replace('\\\\', '\\'))
        self.assertEqual(value, r'Giá trị $\frac{a} {b}$ và $x^2$')
        self.assertEqual(sanitize_latex(value), value)

    def test_missing_numbers_not_dropped(self):
        qs, issues = parse_document('PHẦN I\nCâu 1: A. 1 B. 2 C. 3 D. 4\nCâu 3: A. 5 B. 6 C. 7 D. 8')
        self.assertEqual([q['question_number'] for q in qs], [1, 3])
        self.assertIn('question_number_gaps:part1', issues)

    def test_legacy_fifty_questions(self):
        qs, _ = parse_document('\n'.join(f'Câu {i}: Nội dung\nA. 1 B. 2 C. 3 D. 4' for i in range(1, 51)))
        self.assertEqual(len(qs), 50)

    def test_conflicting_answer_solution_priority(self):
        """Solution-first policy: Lời giải B, Bảng C -> Chọn B, ghi nhận bất đồng."""
        text = 'PHẦN I\nCâu 1: Nội dung\nA. 1 B. 2 C. 3 D. 4\nPHẦN I\n<table><tr><td>1.C</td></tr></table>\nCâu 1 (VD):\nChọn B.'
        qs, _ = parse_document(text)
        self.assertEqual(qs[0]['answer'], 'B')
        self.assertIn('answer_table_disagreement', qs[0]['review_issues'])
        self.assertEqual(qs[0]['bloom'], 'Vận dụng')

    def test_true_false_unknown_not_default_true(self):
        qs, _ = parse_document('PHẦN II\nCâu 1: Nội dung\na) một\nb) hai\nc) ba\nd) bốn')
        self.assertTrue(all(s['answer'] is None for s in qs[0]['statements']))
        self.assertEqual(qs[0]['solution'], '')

    def test_complex_table_preserved(self):
        t = '<table><tr><td colspan="2">A</td></tr></table>'
        self.assertEqual(clean_tables(t), t)

    def test_bad_formula_flagged_not_repaired(self):
        self.assertIn('unbalanced_math_braces', latex_issues(r'$\frac{1}{2$'))
        self.assertIn('unclosed_math_delimiter', latex_issues('Giá trị $x+1'))

    def test_math_label_is_not_option(self):
        qs, _ = parse_document('Câu 1: Cho $A. B$\nA. 1 B. 2 C. 3 D. 4')
        self.assertEqual(qs[0]['question'], 'Cho $A. B$')

    def test_short_answer_count_not_six(self):
        text = 'PHẦN III\nCâu 1: Một\nCâu 2: Hai\nPHẦN III\n<table><tr><td>Câu</td><td>1</td><td>2</td></tr><tr><td>Đáp án</td><td>2,5</td><td>7</td></tr></table>\nCâu 1 (VD):\nLời giải\nĐáp số: 2,5.\nCâu 2 (VD):\nLời giải\nVậy kết quả là 7.'
        qs, _ = parse_document(text)
        self.assertEqual([q['answer'] for q in qs], ['2,5', '7'])
        self.assertEqual([q['bloom'] for q in qs], ['Vận dụng', 'Vận dụng'])

    def test_letter_based_section_anchors(self):
        """Test section anchors with letters A, B, C (Ministry official exams)."""
        text = '''A. Câu hỏi – Trả lời trắc nghiệm
Câu 1: Câu một
A. 1 B. 2 C. 3 D. 4
B. Câu hỏi – Trả lời đúng/sai
Câu 1: Câu đúng sai
a) Đúng một
b) Sai hai
c) Đúng ba
d) Sai bốn
C. Câu hỏi – Trả lời ngắn
Câu 1: Tính diện tích
LỜI GIẢI CHI TIẾT
A. Câu hỏi – Trả lời trắc nghiệm
Câu 1:
Chọn A.
B. Câu hỏi – Trả lời đúng/sai
Câu 1:
a) Đúng
b) Sai
c) Đúng
d) Sai
C. Câu hỏi – Trả lời ngắn
Câu 1:
Đáp án: 45
'''
        qs, _ = parse_document(text)
        self.assertEqual(len(qs), 3)
        self.assertEqual(qs[0]['part'], 1)
        self.assertEqual(qs[0]['answer'], 'A')
        self.assertEqual(qs[1]['part'], 2)
        self.assertEqual(qs[1]['answer'], {'a': 'Đúng', 'b': 'Sai', 'c': 'Đúng', 'd': 'Sai'})
        self.assertEqual(qs[2]['part'], 3)
        self.assertEqual(qs[2]['answer'], '45')

    def test_prime_count_preserved(self):
        """f''(x) and A''' must preserve their prime counts, never collapse to single prime."""
        val = sanitize_latex(r"$f''(x) + A''' + A'C$")
        self.assertIn("f''(x)", val)
        self.assertIn("A'''", val)
        self.assertIn("A'", val)

    def test_resolver_no_table_promotion(self):
        """Solution concludes 42, intermediate 36, table 36 -> returns 42 with notice, never promote table."""
        sol = "Ta có kết quả trung gian là 36. Vậy kết luận cuối cùng a + b = 42."
        res = resolve_short_answer(sol, ["36"])
        self.assertEqual(res["answer"], "42")
        self.assertTrue(res["disagreement"])
        self.assertEqual(res["source"], "solution")

    def test_resolver_fraction_preserved(self):
        """Short answer fraction 3/4 is preserved, not truncated to 3."""
        sol = "Đáp số: 3/4"
        res = resolve_short_answer(sol, [])
        self.assertEqual(res["answer"], "3/4")

    def test_latex_auto_wraps_naked_math(self):
        r"""Naked LaTeX commands in prose like \perp and \Delta must be wrapped in $...$."""
        val = sanitize_latex(r"Đường thẳng \Delta vuông góc với mặt phẳng: AM \perp mp(P)")
        self.assertIn(r"$\Delta$", val)
        self.assertIn(r"$\perp$", val)
        self.assertEqual(latex_issues(val), [])

    def test_vietnamese_false_math_recovered(self):
        r"""OCR false math artifacts like \mathtt{d}\dot{\hat{\mathbf{o}}} must be cleaned."""
        val = sanitize_latex(r"Khảo sát $\mathtt{d} \dot{\hat{\mathbf{o}}}$ thị hàm $\mathrm{s} \acute{\mathrm{o}}$ phân thức")
        self.assertIn("đồ", val)
        self.assertIn("số", val)
        self.assertNotIn(r"\mathtt", val)
        self.assertNotIn(r"\acute", val)

    def test_topic_heuristic_rational_function(self):
        """Rational function with asymptotes and extrema must map to Calculus."""
        from pipeline.llm_structurer import source_topic
        q = {
            'question': r'Cho hàm số $y = \frac{x^2-2x-3}{x-1}$',
            'statements': [
                {'key': 'a', 'text': 'Đồ thị hàm số nhận tiệm cận xiên là y = x + 1.'},
                {'key': 'b', 'text': 'Hàm số có 2 điểm cực trị.'}
            ]
        }
        res = source_topic(q)
        self.assertIsNotNone(res)
        self.assertEqual(res['topic'], 'Ứng dụng đạo hàm khảo sát hàm số')

    def test_provenance_contract_solution_first(self):
        """Provenance must record answer_source and answer_policy."""
        text = 'PHẦN I\nCâu 1: Nội dung\nA. 1 B. 2 C. 3 D. 4\nPHẦN I\n<table><tr><td>1.B</td></tr></table>\nCâu 1 (VD):\nChọn B.'
        qs, _ = parse_document(text)
        self.assertEqual(qs[0]['provenance']['answer_source'], 'solution')
        self.assertEqual(qs[0]['provenance']['answer_policy'], 'solution_first_v1')

    def test_tf_item_sources_tracked(self):
        """Statements in true/false questions must track their individual answer_source."""
        text = 'PHẦN II\nCâu 1: Đề\na) a\nb) b\nc) c\nd) d\nPHẦN II\n<table><tr><td>Câu</td><td>1</td></tr><tr><td>Đáp án</td><td>ĐSĐS</td></tr></table>\nCâu 1 (VD):\na) Đúng\nb) Sai'
        qs, _ = parse_document(text)
        self.assertEqual(qs[0]['statements'][0]['answer_source'], 'solution')
        self.assertEqual(qs[0]['statements'][1]['answer_source'], 'solution')
        self.assertEqual(qs[0]['statements'][2]['answer_source'], 'answer_table')
        self.assertEqual(qs[0]['statements'][3]['answer_source'], 'answer_table')
        self.assertEqual(qs[0]['provenance']['answer_source'], 'mixed')

    def test_symbol_pua_mapping_extended(self):
        """Private Use symbols \uf0d7 and \uf0ba must be mapped to valid LaTeX/plain text."""
        val = sanitize_latex("ABCD\uf0d7 A'B'C'D' và K \uf0ba P")
        self.assertIn("ABCD. A'B'C'D'", val)
        self.assertIn(r"\equiv", val)

    def test_prose_equals_no_math_outside_issue(self):
        """Prose containing quotation marks with equals like 'Dấu \"=\" xảy ra khi' must not trigger math_outside_delimiters."""
        val = sanitize_latex('Dấu "=" xảy ra khi $x = 1$.')
        self.assertNotIn('math_outside_delimiters', latex_issues(val))

    def test_mc_solution_contradiction_is_ambiguous(self):
        """Solution saying 'Chọn A. Chọn B.' must return answer None and status ambiguous."""
        sol = "Chọn A. Chọn B."
        res = resolve_multiple_choice(sol, ["C"])
        self.assertIsNone(res["answer"])
        self.assertEqual(res["status"], "ambiguous")

    def test_tf_solution_contradiction_per_item(self):
        """Solution with contradictory conclusions for statement a must yield None for a."""
        sol = "a) Đúng. Nhưng mệnh đề a sai. b) Sai."
        res = resolve_true_false(sol, ["ĐSĐS"])
        self.assertIsNone(res["answer"]["a"])
        self.assertEqual(res["answer"]["b"], "Sai")

    def test_negative_sign_pulled_into_fraction(self):
        """Negative sign preceding fraction math span must be pulled into math."""
        val = sanitize_latex(r"Giá trị -$ \frac{32}{27}$ và - $\frac{16}{27}$")
        self.assertIn(r"$- \frac{32}{27}$", val)
        self.assertIn(r"$- \frac{16}{27}$", val)
        self.assertNotIn(r"-$", val)

    def test_display_mode_detection_for_systems(self):
        """Systems with array or cases must be rendered as display mode ($$)."""
        val = sanitize_latex(r"Ta có hệ: $\left\{\begin{array}{l} x=1 \\ y=2 \end{array}\right.$")
        self.assertIn("$$", val)

    def test_short_answer_ignores_image_numbers(self):
        """Image filename numbers like images/a123.jpg must never be captured as answer."""
        sol = "Lời giải chi tiết minh họa:\n\n![](images/ecc662580798be19be55d045d9472304fdce6a45.jpg)\n\nKết thúc."
        res = resolve_short_answer(sol, [])
        self.assertIsNone(res["answer"])

    def test_export_schema_clean_13_fields(self):
        """Exported questions must contain exactly the 13 required clean fields."""
        from pipeline.run_pipeline import clean_question_for_export
        raw_q = {
            'id': 'P1_Q01', 'part': 1, 'question_number': 1, 'type': 'multiple_choice',
            'question': 'Đề', 'choices': {'A': '1'}, 'statements': [], 'answer': 'A',
            'solution': 'Giải', 'topic': 'Hàm số', 'bloom': 'Nhận biết',
            'question_images': ['q.jpg'], 'solution_images': ['s.jpg'],
            'provenance': {'foo': 'bar'}, 'review_issues': ['issue'], 'status': 'pass',
            'bloom_level': 'Nhận biết'
        }
        cleaned = clean_question_for_export(raw_q)
        expected_keys = {
            'id', 'part', 'question_number', 'type', 'question', 'choices',
            'statements', 'answer', 'solution', 'topic', 'bloom',
            'question_images', 'solution_images'
        }
        self.assertEqual(set(cleaned.keys()), expected_keys)
        self.assertNotIn('provenance', cleaned)
        self.assertNotIn('review_issues', cleaned)
        self.assertNotIn('status', cleaned)

    def test_vietnamese_false_math_preserves_delimiters(self):
        """False math replacement must NEVER consume or unbalance delimiters, and extract Vietnamese to prose."""
        # Case I.6: 'bằng' at the end of a math span
        val_i6 = sanitize_latex(r"Giá trị tích phân $\int _ { 1 } ^ { 2 } ( g ( x ) + 2 f ( x ) ) \mathrm { d } x \ \mathrm { b } \dot { \mathrm { a n g } }$")
        self.assertIn("bằng", val_i6)
        self.assertEqual(val_i6.count("$") % 2, 0)
        self.assertNotIn("unclosed_math_delimiter", latex_issues(val_i6))

        # Case III.1: 'Có' at the beginning of a math span
        val_iii1 = sanitize_latex(r"$\mathrm{C}\dot{0} \colon MH \perp CN$")
        self.assertIn("Có", val_iii1)
        self.assertEqual(val_iii1.count("$") % 2, 0)
        self.assertNotIn("unclosed_math_delimiter", latex_issues(val_iii1))

        # Case I.4: Vietnamese connector 'và' inside math span
        val_i4 = sanitize_latex(r"Ta có $n_P \cdot u_d = 0 và 2( - 1 ) \neq 0.$")
        self.assertIn("và", val_i4)
        self.assertEqual(val_i4.count("$") % 2, 0)
        self.assertNotIn("unclosed_math_delimiter", latex_issues(val_i4))

    def test_short_answer_negative_fraction_and_explicit_priority(self):
        """Short answer resolver must capture negative fraction signs and prioritize explicit conclusions over intermediate checks."""
        # 1. Negative fraction
        res_neg = resolve_short_answer(r"Đáp số: $-\frac{3}{4}$", [])
        self.assertEqual(res_neg["answer"], "-3/4")

        # 2. Explicit conclusion vs intermediate calculation
        sol_mixed = "Cách giải: Ta có t = 3/4.\n\nĐáp số: 42.\nKiểm tra phụ: t = 3/4."
        res_mixed = resolve_short_answer(sol_mixed, ["42"])
        self.assertEqual(res_mixed["answer"], "42")

    def test_unreadable_and_ambiguous_policies(self):
        """Unreadable or ambiguous conclusions must return None without silently falling back to tables."""
        # Short answer unreadable
        res_unreadable = resolve_short_answer("Đáp số: [không đọc được]", ["42"])
        self.assertIsNone(res_unreadable["answer"])
        self.assertEqual(res_unreadable["status"], "unreadable")

        # Short answer ambiguous (contradictory explicit answers)
        res_ambiguous = resolve_short_answer("Đáp số: 1.\nĐáp số: 2.", ["1"])
        self.assertIsNone(res_ambiguous["answer"])
        self.assertEqual(res_ambiguous["status"], "ambiguous")

        # MC unreadable
        res_mc_unreadable = resolve_multiple_choice("Đáp án: [không đọc được]", ["B"])
        self.assertIsNone(res_mc_unreadable["answer"])
        self.assertEqual(res_mc_unreadable["status"], "unreadable")

    def test_vector_normalization_idempotence(self):
        """Vector normalization must be strictly idempotent: f(f(x)) == f(x)."""
        val = sanitize_latex(r"Ta có: $\stackrel{} {A B} + \stackrel { } { B ^ { \prime } C ^ { \prime } } = \stackrel{} { A C ^ { \prime } }.$")
        self.assertIn(r"\overrightarrow{AB}", val)
        self.assertTrue(r"\overrightarrow{AC'}" in val or r"\overrightarrow{AC^{\prime}}" in val)
        self.assertEqual(sanitize_latex(val), val)

    def test_native_alignment_reconstruct_branches(self):
        """Native alignment must recover missing root branches like x = -1 for Question I.2."""
        from pipeline.native_alignment import reconstruct_multiline_branches
        raw = r"$\operatorname { X e t } \ f ( x ) = 0 \Longrightarrow - 1 + 2 x + 3 x ^ { 2 } = 0 \Longrightarrow { \Bigg [ } x = { \frac { 1 } { 3 } } \cdot$"
        page_native = "x = -1\nx = 1/3"
        reconstructed, before, after = reconstruct_multiline_branches(raw, page_native)
        self.assertIsNotNone(before)
        self.assertIn("x = - 1", reconstructed)
        self.assertIn(r"\frac{1}{3}", reconstructed)
        self.assertIn(r"\begin{array}{l}", reconstructed)

    def test_native_alignment_reconstruct_limits(self):
        """Native alignment must reconstruct fragmented multiline limits for Question II.1."""
        from pipeline.native_alignment import reconstruct_multiline_limits
        raw = "Vì lim y -(x -1) = lim x -1- 4 -(x -1) = 0\n   \nx+ x+  x -1 "
        page_native = "lim [y-(x-1)] = lim [x-1 - 4/(x-1) - (x-1)] = 0"
        reconstructed, before, after = reconstruct_multiline_limits(raw, page_native)
        self.assertIsNotNone(before)
        self.assertIn(r"\lim_{x \to +\infty}", reconstructed)
        self.assertIn(r"\frac{4}{x - 1}", reconstructed)

    def test_native_alignment_reconstruct_geometry_conditions(self):
        """Native alignment must separate angle conditions and similarity ratios for Question III.3."""
        from pipeline.native_alignment import reconstruct_geometry_conditions
        raw = r"$\begin{array} {l} {E O M { \frac { O G } { O M } } = { \frac { O M } { O E } } = { \frac { 1 } { 2 } }} \end{array}$"
        page_native = "EOM chung\nOG/OM = OM/OE = 1/2"
        reconstructed, before, after = reconstruct_geometry_conditions(raw, page_native)
        self.assertIsNotNone(before)
        self.assertIn(r"\widehat{EOM}", reconstructed)
        self.assertIn(r"\frac{OG}{OM}", reconstructed)

    def test_native_alignment_recover_pua_symbols(self):
        """Native alignment must recover ? into Delta in geometric line context."""
        from pipeline.native_alignment import recover_pua_symbols
        raw = "góc tạo bởi đường thẳng d và đường thẳng ? bằng góc"
        page_native = "đường thẳng Δ"
        recovered, changes = recover_pua_symbols(raw, page_native)
        self.assertIn(r"$\Delta$", recovered)
        self.assertTrue(len(changes) > 0)
    def test_native_alignment_reconstruct_integral_tall_bounds(self):
        """Native alignment must recover tall integral bounds from broken array structures."""
        from pipeline.native_alignment import reconstruct_integral_tall_bounds
        raw = r"$S_{2} = 2 \left( \begin{array} {l} {{\frac{\sqrt{495}}{8}}} \\ {{\displaystyle \int_{0}^{} \sqrt{9 - x^{2}} dx} - \frac{1}{2} \cdot \frac{\sqrt{495}}{8} \cdot \frac{9}{8}} \end{array} \right)$"
        page_native = "S_2 = 2(\\int_0^{\\frac{\\sqrt{495}}{8}} ...)"
        reconstructed, before, after = reconstruct_integral_tall_bounds(raw, page_native)
        self.assertIsNotNone(before)
        self.assertIn(r"\int_{0}^{\frac{\sqrt{495}}{8}}", reconstructed)
        self.assertNotIn("begin{array}", reconstructed)

    def test_generic_branch_recovery_arbitrary_equation(self):
        """Native alignment must dynamically recover roots for arbitrary equations and variables."""
        from pipeline.native_alignment import reconstruct_multiline_branches
        raw = r"$f'(t) = 0 \Longrightarrow t^{2} - 7 t + 12 = 0 \Longrightarrow [ t = 4$"
        page_native = "Xét phương trình f'(t) = 0\n[ t = 3\n[ t = 4"
        reconstructed, before, after = reconstruct_multiline_branches(raw, page_native)
        self.assertIsNotNone(before)
        self.assertIn("t = 3", reconstructed)
        self.assertIn("t = 4", reconstructed)
        self.assertIn(r"\begin{array}{l}", reconstructed)

    def test_generic_tall_bound_arbitrary_integral(self):
        """Native alignment must dynamically recover arbitrary tall bounds without hardcoding."""
        from pipeline.native_alignment import reconstruct_integral_tall_bounds
        raw = r"$I = \begin{array}{c} { \frac{\sqrt{3}}{2} } \\ { \int_{1}^{ } \frac{1}{\sqrt{1-x^2}} dx } \end{array}$"
        reconstructed, before, after = reconstruct_integral_tall_bounds(raw, "I = int_1^{\\frac{\\sqrt{3}}{2}} ...")
        self.assertIsNotNone(before)
        self.assertIn(r"\int_{1}^{\frac{\sqrt{3}}{2}}", reconstructed)
        self.assertNotIn("begin{array}", reconstructed)

    def test_branch_recovery_ignores_prose_sentences(self):
        """Root branch recovery must never capture Vietnamese prose or corrupted lines."""
        from pipeline.native_alignment import reconstruct_multiline_branches
        raw = r"$f(x) = 0 \Longrightarrow - 1 + 2 x + 3 x ^ { 2 } = 0 \Longrightarrow [ x = { \frac { 1 } { 3 } } \cdot$"
        # Native text has prose with dx = -3 and x = -2. T, and a real bracketed branch [x=-1
        page_native = (
            "Dựa vào bảng biến thiên, hàm số đạt cực đại tại x=-2. T\n"
            "Cho hàm số f(x) dx=-3 và tích phân bằng 4.\n"
            "Xét f(x)=0 => [x=-1\n[ 1\n[ x=\n[ 3"
        )
        reconstructed, before, after = reconstruct_multiline_branches(raw, page_native)
        self.assertIsNotNone(before)
        self.assertIn("x = - 1", reconstructed)
        self.assertIn(r"\frac{1}{3}", reconstructed)
        self.assertNotIn("-3", reconstructed)
        self.assertNotIn("-2", reconstructed)
        self.assertNotIn("tích phân", reconstructed)

    def test_align_native_with_pdf_records_exact_pages(self):
        """align_native_with_pdf must attribute reconstructions to their true PDF pages via spans."""
        from pipeline.native_alignment import align_native_with_pdf
        # Mock markdown with 2 formulas on different pages
        md = (
            "Page 1 intro.\n\n"
            "$f(x) = 0 \\Longrightarrow - 1 + 2 x + 3 x ^ { 2 } = 0 \\Longrightarrow [ x = { \\frac { 1 } { 3 } }$\n\n"
            "Page 2 content.\n"
        )
        # spans: math starts at offset 15
        spans = [[0, 15, 1], [15, 120, 6], [120, 150, 7]]
        # We need a mock pdf or we can mock get_native_pages
        import unittest.mock as mock
        with mock.patch('pipeline.native_alignment.get_native_pages') as mock_pages:
            mock_pages.return_value = {
                1: "Intro text with dx = -3 prose",
                6: "Xét f(x)=0 => [x=-1"
            }
            enriched, audit = align_native_with_pdf(md, spans, 'dummy.pdf')
            self.assertEqual(len(audit), 1)
            self.assertEqual(audit[0]['page'], 6)
            self.assertIn("x = - 1", audit[0]['after'])

if __name__ == '__main__':
    unittest.main()
