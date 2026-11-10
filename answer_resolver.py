"""Unified answer resolution implementing STRICT solution-first policy.

Reference: HUONG_DAN_PHOI_HOP_VA_MUC_TIEU_PIPELINE.md, PLAN_CAI_TIEN_EXTRACTION_PIPELINE.md
"""
import re
import unicodedata


UNIT_PATTERN = re.compile(
    r'(?i)\b(triệu\s*đồng|nghìn\s*đồng|tỷ\s*đồng|đồng|km/h|m/s|km|dm|cm|mm|m|lít|hạt|sản\s*phẩm|phút|giây|giờ|độ|%|gam|kg|tạ|tấn)\b'
)

ROUNDING_PATTERN = re.compile(
    r'(?i)\b(làm\s*tròn\s*kết\s*quả\s*đến\s*(?:hàng\s*)?[^\)\.,\n]+|làm\s*tròn\s*đến\s*(?:hàng\s*)?[^\)\.,\n]+|không\s*làm\s*tròn[^\)\.,\n]*)'
)


def clean_text(text):
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return text


def normalize_option_answer(val):
    if not val:
        return None
    val = str(val).strip().upper()
    m = re.search(r"\b([ABCD])\b", val)
    return m.group(1) if m else None


def normalize_true_false_val(val):
    if not val:
        return None
    val = str(val).strip().lower()
    if val in ('đúng', 'dung', 'đ', 'd', 't', 'true'):
        return 'Đúng'
    if val in ('sai', 's', 'f', 'false'):
        return 'Sai'
    return None


def normalize_short_answer_val(val):
    if not val:
        return None
    val = str(val).strip()
    val = re.sub(r'[*$]', '', val)
    val = re.sub(r'(?i)\b(?:triệu\s*đồng|nghìn\s*đồng|đồng|km/h|km|m/s|m|cm|dm|lít|hạt|sản\s*phẩm|phút|giây|giờ|độ|%)\b.*', '', val).strip()
    return val if val else None


def normalize_math_compare_val(val):
    """Normalize mathematical expression for choice/value matching."""
    if not val:
        return ""
    val = str(val).strip()
    val = re.sub(r'[*$]', '', val)
    val = re.sub(r'\\mathbf\{([^}]+)\}', r'\1', val)
    val = re.sub(r'\\text\{([^}]+)\}', r'\1', val)
    val = re.sub(r'\\mathrm\{([^}]+)\}', r'\1', val)
    val = val.rstrip('.').strip()
    val = val.replace(' ', '')
    return val


def make_candidate(
    source,
    raw_text,
    normalized_value,
    confidence="explicit",
    match_type="explicit_label",
    page=None,
    block_id=None,
    unit=None,
    rounding_note=None,
    statement_key=None,
    note=None
):
    """Create a standardized answer candidate record separating evidence from decision."""
    cand = {
        "source": source,
        "raw_text": raw_text,
        "normalized_value": normalized_value,
        "confidence": confidence,
        "match_type": match_type,
        "page": page,
        "block_id": block_id
    }
    if unit:
        cand["unit"] = unit
    if rounding_note:
        cand["rounding_note"] = rounding_note
    if statement_key:
        cand["statement_key"] = statement_key
    if note:
        cand["note"] = note
    return cand


def extract_unit_and_rounding(text):
    """Extract measurement unit and rounding instruction from context."""
    if not text:
        return None, None
    # The requested answer unit is normally near the end of the question;
    # earlier units often describe inputs (for example a side length in m).
    units = list(UNIT_PATTERN.finditer(text))
    unit = units[-1].group(0).strip() if units else None
    rnd_m = ROUNDING_PATTERN.search(text)
    rounding = rnd_m.group(0).strip() if rnd_m else None
    return unit, rounding


def is_in_verification_scope(pos, text):
    """Check if character offset pos is located inside a verification/check section."""
    prefix = text[:pos]
    v_markers = list(re.finditer(r'(?i)\b(?:Kiểm\s*tra\s*(?:lại)?|Thử\s*lại)\s*[:：]?', prefix))
    if not v_markers:
        return False
    last_v = v_markers[-1]
    segment = prefix[last_v.start():]
    if not re.search(r'(?i)\b(?:Tóm\s*lại|Kết\s*luận\s*chung)\b', segment):
        return True
    return False


def match_solution_value_to_choices(solution_text, choices):
    """Match final conclusion calculation to multiple-choice options ONLY when strictly in conclusion context.

    Intermediate calculations ('Ta có x = 4') or subsequent checks ('Kiểm tra lại: y = 5') are ignored.
    """
    if not solution_text or not choices or not isinstance(choices, dict):
        return None, None, None, False

    text = clean_text(solution_text)

    # Normalize choices mapping
    norm_choices = {}
    for k in "ABCD":
        raw_c = choices.get(k, "")
        if raw_c:
            norm_c = normalize_math_compare_val(raw_c)
            if norm_c:
                norm_choices[k] = norm_c

    if len(norm_choices) < 2:
        return None, None, None, False

    # Strict conclusion patterns: ONLY keywords denoting final synthesis.
    # Excludes 'Ta có' (which denotes intermediate derivation).
    conclusion_patterns = [
        r"(?im)^\s*(?:Do\s*đó|Vậy|Suy\s*ra|Kết\s*luận)\s*[,:]?\s*(?:giá\s*trị\s*(?:cần\s*tìm|của\s*[a-zA-Z_0-9\(\)\{\}\^\\]+)?\s*(?:là|bằng)\s*|ta\s*được\s*|phương\s*trình\s*có\s*nghiệm\s*)?([a-zA-Z_0-9\(\)\{\}\^\\]+\s*=\s*([^\n\.,;]+))",
        r"(?im)\b(?:Do\s*đó|Vậy|Suy\s*ra|Kết\s*luận)\s*[,:]?\s*(?:giá\s*trị\s*(?:cần\s*tìm|của\s*[a-zA-Z_0-9\(\)\{\}\^\\]+)?\s*(?:là|bằng)\s*)([^\n\.,;]+)",
        r"(?im)\b(?:Do\s*đó|Vậy|Suy\s*ra|Kết\s*luận)\s*[,:]?\s*([a-zA-Z_0-9\(\)\{\}\^\\]+\s*=\s*[-+]?\$?\d+(?:[,\.]\d+)?(?:/[+-]?\d+)?\$?)"
    ]

    extracted_candidates = []
    for pat in conclusion_patterns:
        for m in re.finditer(pat, text):
            full_quote = m.group(0).strip()
            # If line is inside a verification/check section, ignore
            if is_in_verification_scope(m.start(), text):
                continue

            val_part = m.group(2) if len(m.groups()) >= 2 and m.group(2) else m.group(1)
            if "=" in val_part:
                val_part = val_part.split("=")[-1].strip()
            norm_val = normalize_math_compare_val(val_part)
            if norm_val:
                extracted_candidates.append({
                    "norm_val": norm_val,
                    "quote": full_quote,
                    "pos": m.start()
                })

    if not extracted_candidates:
        return None, None, None, False

    # Check the latest valid conclusion candidate
    extracted_candidates.sort(key=lambda x: x["pos"])

    valid_candidates = [c for c in extracted_candidates if not is_in_verification_scope(c["pos"], text)]

    if not valid_candidates:
        return None, None, None, False

    latest = valid_candidates[-1]
    target_val = latest["norm_val"]

    matched_keys = [k for k, v in norm_choices.items() if v == target_val]

    if len(matched_keys) == 1:
        return matched_keys[0], target_val, latest["quote"], True

    return None, None, None, False


def extract_mc_from_solution(solution_text, page=None, block_id=None):
    """Extract multiple choice conclusion from solution.

    Returns: (answer_or_none, candidates_list, status_str)
    status_str can be: "found", "ambiguous", "unreadable", "absent"
    """
    if not solution_text:
        return None, [], "absent"

    text = clean_text(solution_text)
    candidates = []

    # Check for unreadable indicators in answer conclusion
    if re.search(r'(?i)(?:đáp\s*án|chọn)\s*[:：]?\s*(?:\[?\s*không\s+đọc\s+được\s*\]?|mờ|không\s+rõ|unreadable)', text):
        candidates.append(make_candidate(
            source="solution",
            raw_text="Đáp án không đọc được / unreadable",
            normalized_value=None,
            confidence="unreadable",
            match_type="explicit_unreadable",
            page=page,
            block_id=block_id,
            note="solution_answer_unreadable"
        ))
        return None, candidates, "unreadable"

    positive_patterns = [
        # MinerU may drop only the vowel/diacritic in "Chọn" while retaining
        # the explicit answer label. The surrounding phrase keeps this strict.
        r"(?i)\bCh(?:ọ|o)?n\s+đáp\s*án\s*[:：]?\s*(?:\*\*)?\$?([A-D])(?:\.|\$|\b)",
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Chọn|Đáp\s*án|Đáp\s*số)\s*[:：]?\s*(?:\*\*)?\$?\\mathbf\{([A-D])\}\$?",
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Chọn|Đáp\s*án|Đáp\s*số)\s*[:：]?\s*(?:\*\*)?\$?([A-D])(?:\.|\$|\b)",
        r"(?i)\b(?:Do\s*đó|Vậy|Suy\s*ra)\s*[,:]?\s*(?:ta\s*)?chọn\s*(?:đáp\s*án\s+|phương\s*án\s+)?(?:\$?\\mathbf\{([A-D])\}\$?|([A-D]))\b",
        r"(?i)\bchọn\s+(?:đáp\s*án|phương\s*án)\s+([A-D])\b",
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?([A-D])\s+đúng\b",
        r"(?i)\bchọn\s+([A-D])\b\.?"
    ]

    negative_patterns = [
        r"(?i)\b(?:loại|không\s+chọn|bỏ)\s*(?:phương\s*án\s*)?([A-D])\b",
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?([A-D])\s+sai\b"
    ]

    negative_hits = set()
    for neg in negative_patterns:
        for m in re.finditer(neg, text):
            match_val = m.group(1).upper()
            negative_hits.add((match_val, m.start()))

    found_candidates = []
    for pattern in positive_patterns:
        for m in re.finditer(pattern, text):
            choice = (m.group(1) or (m.group(2) if len(m.groups()) > 1 else None))
            if not choice:
                continue
            choice = choice.upper()
            start_pos = m.start()
            is_neg = any(choice == neg_c and abs(start_pos - neg_p) < 20 for neg_c, neg_p in negative_hits)
            if not is_neg:
                found_candidates.append({
                    "value": choice,
                    "quote": m.group(0).strip(),
                    "pos": start_pos
                })

    if not found_candidates:
        return None, [], "absent"

    found_candidates.sort(key=lambda x: x["pos"])
    unique_values = list(dict.fromkeys(c["value"] for c in found_candidates))
    for c in found_candidates:
        candidates.append(make_candidate(
            source="solution",
            raw_text=c["quote"],
            normalized_value=c["value"],
            confidence="explicit",
            match_type="explicit_label",
            page=page,
            block_id=block_id
        ))

    if len(unique_values) == 1:
        return unique_values[0], candidates, "found"
    else:
        # Multiple differing positive conclusions without explicit correction -> ambiguous
        return None, candidates, "ambiguous"


def resolve_multiple_choice(solution_text, table_values, choices=None, pages=None, block_ids=None):
    """Resolve multiple choice answer with solution-first priority, unique value matching, and ambiguity isolation."""
    sol_ans, sol_candidates, sol_status = extract_mc_from_solution(solution_text, page=pages, block_id=block_ids)

    table_candidates = []
    for tv in table_values:
        norm = normalize_option_answer(tv)
        if norm:
            cand = make_candidate(
                source="answer_table",
                raw_text=str(tv),
                normalized_value=norm,
                confidence="table_lookup",
                match_type="table_exact"
            )
            table_candidates.append(cand)

    table_values_found = {c["normalized_value"] for c in table_candidates}
    table_ans = next(iter(table_values_found)) if len(table_values_found) == 1 else None

    candidates = list(sol_candidates)
    candidates.extend(table_candidates)

    evidence = []
    audit_flags = []
    needs_review = False

    # A unique answer-table value can supply the answer when no solution exists.
    if sol_status == "found":
        evidence.append({
            "source": "solution",
            "value": sol_ans,
            "selected": True,
            "evidence": [{"quote": c["raw_text"], "value": c["normalized_value"]} for c in sol_candidates]
        })
    elif sol_status in ("ambiguous", "unreadable"):
        evidence.append({
            "source": "solution",
            "value": None,
            "selected": False,
            "evidence": [{"quote": c["raw_text"], "value": c["normalized_value"]} for c in sol_candidates],
            "note": f"solution_answer_{sol_status}"
        })
        audit_flags.append(f"solution_answer_{sol_status}")

    if table_ans:
        evidence.append({
            "source": "answer_table",
            "value": table_ans,
            "selected": sol_status == "absent"
        })

    disagreement = False
    if sol_ans and table_ans and sol_ans != table_ans:
        disagreement = True
        audit_flags.append("answer_table_disagreement")
        needs_review = True

    if sol_status == "found":
        final_answer = sol_ans
        source = "solution"
        status = "found"
        needs_review = disagreement
    elif sol_status == "ambiguous":
        final_answer = None
        source = "solution"
        status = "ambiguous"
        needs_review = True
    elif sol_status == "unreadable":
        final_answer = None
        source = "solution"
        status = "unreadable"
        needs_review = True
    elif table_ans:
        final_answer = table_ans
        source = "answer_table"
        status = "found"
        needs_review = False
    else:
        final_answer = None
        source = None
        status = "missing"
        needs_review = True

    return {
        "answer": final_answer,
        "status": status,
        "source": source,
        "disagreement": disagreement,
        "evidence": evidence,
        "candidates": candidates,
        "decision": {
            "selected_value": final_answer,
            "selected_source": source,
            "status": status,
            "needs_review": needs_review,
            "audit_flags": audit_flags,
            "confidence": "explicit" if sol_status == "found" else None
        },
        "audit_flags": audit_flags
    }


def extract_tf_from_solution(solution_text, page=None, block_id=None):
    """Extract true/false conclusions for each statement a, b, c, d with internal contradiction detection."""
    if not solution_text:
        return {}

    text = clean_text(solution_text)
    candidates_by_key = {k: [] for k in "abcd"}

    patterns = [
        r"(?im)(?:^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*|(?<!\w))([a-d])\)\s*(?:\*\*)?\s*(?:Mệnh\s+đề\s+)?(?:\*\*)?(Đúng|Sai)\b",
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*([a-d])\)\s*.*?[-–—:]\s*(?:chọn\s+)?(?:\*\*)?(Đúng|Sai)\b",
        r"(?im)(?:mệnh\s+đề|ý|khẳng\s+định)\s*\(?([a-d])\)?\s*(?:là|thì)?\s*(đúng|sai)\b",
        r"(?im)\b([a-d])\s+(đúng|sai)\b\.?",
    ]

    for pat in patterns:
        for m in re.finditer(pat, text):
            key = m.group(1).lower()
            val = normalize_true_false_val(m.group(2))
            if key in candidates_by_key and val:
                candidates_by_key[key].append({
                    "value": val,
                    "quote": m.group(0).strip(),
                    "pos": m.start()
                })

    summary_line = re.search(
        r"(?i)\ba\)\s*(đúng|sai)\b[ \t]*b\)\s*(đúng|sai)\b[ \t]*c\)\s*(đúng|sai)\b[ \t]*d\)\s*(đúng|sai)\b",
        text
    )
    if summary_line:
        for idx, k in enumerate("abcd", 1):
            val = normalize_true_false_val(summary_line.group(idx))
            if val:
                candidates_by_key[k].append({
                    "value": val,
                    "quote": f"{k}) {val} from {summary_line.group(0)}",
                    "pos": summary_line.start()
                })

    summary_match = re.search(r"(?i)(?:Đáp\s+án|Kết\s+quả|Kết\s+luận)\s*[:：]?\s*([ĐDSTF]{4})\b", text)
    if summary_match:
        chars = summary_match.group(1).upper()
        for k, c in zip("abcd", chars):
            val = "Đúng" if c in "ĐDT" else "Sai"
            candidates_by_key[k].append({
                "value": val,
                "quote": f"{k}: {val} from {summary_match.group(0)}",
                "pos": summary_match.start()
            })

    results = {}
    for k, items in candidates_by_key.items():
        if not items:
            continue
        vals = set(it["value"] for it in items)
        if len(vals) == 1:
            results[k] = items[0]
            results[k]["ambiguous"] = False
            results[k]["items"] = items
        else:
            # Internal contradiction: both Đúng and Sai detected in solution for statement k
            results[k] = {
                "value": None,
                "quote": " | ".join(it["quote"] for it in items),
                "pos": items[0]["pos"],
                "ambiguous": True,
                "items": items
            }
    return results


def parse_tf_table_value(tv):
    """Parse table value which could be 'ĐSĐS' or dict or list."""
    if isinstance(tv, dict):
        return {k: normalize_true_false_val(v) for k, v in tv.items()}
    if isinstance(tv, str):
        cleaned = re.sub(r"[^ĐDSTFđdstf]", "", tv).upper()
        if len(cleaned) == 4:
            return {k: ("Đúng" if c in "ĐDT" else "Sai") for k, c in zip("abcd", cleaned)}
    return {}


def resolve_true_false(solution_text, table_values, statements=None, pages=None, block_ids=None):
    """Resolve True/False statements adhering strictly to solution-first policy with statement isolation."""
    sol_map = extract_tf_from_solution(solution_text, page=pages, block_id=block_ids)

    table_map = {}
    raw_tbl_map = {}
    conflicting_table_keys = set()
    for tv in table_values:
        parsed = parse_tf_table_value(tv)
        if parsed:
            for k, val in parsed.items():
                if k not in table_map:
                    table_map[k] = val
                    if isinstance(tv, dict):
                        raw_tbl_map[k] = tv.get(k)
                    else:
                        raw_tbl_map[k] = tv
                elif table_map[k] != val:
                    conflicting_table_keys.add(k)
    for k in conflicting_table_keys:
        table_map[k] = None

    final_answers = {}
    item_sources = {}
    disagreements = []
    evidence = []
    candidates = []
    audit_flags = []
    if conflicting_table_keys:
        audit_flags.append('answer_table_conflict')
    has_internal_contradiction = False

    for k in "abcd":
        sol_item = sol_map.get(k)
        tbl_val = table_map.get(k)

        if sol_item:
            # If ambiguous due to internal conflict, keep separate candidate for each opposing assertion
            if sol_item.get("ambiguous") and sol_item.get("items"):
                for it in sol_item["items"]:
                    cand_sol = make_candidate(
                        source="solution",
                        raw_text=it.get("quote", ""),
                        normalized_value=it.get("value"),
                        confidence="contradictory",
                        match_type="statement_internal_contradiction",
                        page=pages,
                        block_id=block_ids,
                        statement_key=k,
                        note="internal_contradiction_in_solution"
                    )
                    candidates.append(cand_sol)
            else:
                cand_sol = make_candidate(
                    source="solution",
                    raw_text=sol_item.get("quote", ""),
                    normalized_value=sol_item.get("value"),
                    confidence="explicit" if not sol_item.get("ambiguous") else "ambiguous",
                    match_type="statement_label",
                    page=pages,
                    block_id=block_ids,
                    statement_key=k,
                    note="ambiguous_in_solution" if sol_item.get("ambiguous") else None
                )
                candidates.append(cand_sol)

        if tbl_val:
            raw_k = raw_tbl_map.get(k)
            cand_tbl = make_candidate(
                source="answer_table",
                raw_text=str(raw_k) if raw_k is not None else str(tbl_val),
                normalized_value=tbl_val,
                confidence="table_lookup",
                match_type="table_exact",
                statement_key=k
            )
            candidates.append(cand_tbl)

        if sol_item and sol_item.get("ambiguous"):
            final_answers[k] = None
            item_sources[k] = "solution"
            has_internal_contradiction = True
            disagreements.append(k)
            audit_flags.append(f"internal_contradiction_in_solution_{k}")
            evidence.append({"item": k, "source": "solution", "value": None, "note": "ambiguous_in_solution", "quote": sol_item.get("quote")})
            continue

        sol_val = sol_item["value"] if sol_item else None

        if sol_val:
            final_answers[k] = sol_val
            item_sources[k] = "solution"
            evidence.append({"item": k, "source": "solution", "value": sol_val, "quote": sol_item.get("quote")})
            if tbl_val and sol_val != tbl_val:
                disagreements.append(k)
                audit_flags.append(f"statement_disagreement_{k}")
        else:
            final_answers[k] = tbl_val
            item_sources[k] = "answer_table" if tbl_val else None
            if tbl_val:
                evidence.append({"item": k, "source": "answer_table", "value": tbl_val,
                                 "quote": str(raw_tbl_map.get(k, tbl_val))})

    has_solution = any(source == "solution" for source in item_sources.values())
    if has_internal_contradiction:
        source = "solution"
        status = "ambiguous"
        needs_review = True
    elif has_solution:
        source = "solution"
        status = "found" if all(final_answers.get(k) is not None for k in "abcd") else "incomplete"
        needs_review = bool(disagreements or status == "incomplete" or conflicting_table_keys)
    elif all(final_answers.get(k) is not None for k in "abcd"):
        source = "answer_table"
        status = "found"
        needs_review = False
    else:
        source = None
        status = "missing"
        needs_review = True

    return {
        "answer": final_answers,
        "answers": final_answers,
        "status": status,
        "source": source,
        "item_sources": item_sources,
        "disagreements": sorted(set(disagreements)),
        "evidence": evidence,
        "candidates": candidates,
        "decision": {
            "selected_value": final_answers,
            "selected_source": source,
            "status": status,
            "item_sources": item_sources,
            "needs_review": needs_review,
            "disagreements": sorted(set(disagreements)),
            "audit_flags": audit_flags
        },
        "audit_flags": audit_flags
    }


def extract_answer_value_and_unit_from_explicit_line(raw_val, default_unit=None, default_rounding=None):
    """Extract numerical/fractional answer value and its bound unit from an explicit conclusion line.

    Handles natural language conclusion lines like:
    - 'Sau 2 giờ, quãng đường ô tô đi được là 7,35 km' -> value='7,35', unit='km'
    - 'Lợi nhuận lớn nhất của công ty là 1990 triệu đồng' -> value='1990', unit='triệu đồng'
    - '7,35' -> value='7,35', unit=None
    - '-\\frac{3}{4}' -> value='-3/4', unit=None
    """
    clean_val = clean_text(raw_val).strip()
    clean_val = re.sub(r'[*$]', '', clean_val)

    # 1. LaTeX fraction: \frac{a}{b} with optional bound unit
    frac_m = re.search(r'([+-]?)\s*\\frac\{\s*([+-]?\d+)\s*\}\{\s*(\d+)\s*\}\s*([a-zA-Z_À-ỹ/%]+(?:\s+[a-zA-Z_À-ỹ/%]+)*)?', clean_val)
    if frac_m:
        s1 = frac_m.group(1)
        num = frac_m.group(2)
        den = frac_m.group(3)
        is_neg = (s1 == '-') ^ (num.startswith('-'))
        abs_num = num.lstrip('+-')
        val = f"-{abs_num}/{den}" if is_neg else f"{abs_num}/{den}"
        unit_text = frac_m.group(4)
        cand_unit = None
        if unit_text:
            um = UNIT_PATTERN.search(unit_text)
            if um:
                cand_unit = um.group(0).strip()
        return val, cand_unit or default_unit, default_rounding

    # 2. Standard fraction: a/b
    slash_m = re.search(r'([-+]?\d+\s*/\s*\d+)\s*([a-zA-Z_À-ỹ/%]+(?:\s+[a-zA-Z_À-ỹ/%]+)*)?', clean_val)
    if slash_m:
        val = slash_m.group(1).replace(' ', '')
        unit_text = slash_m.group(2)
        cand_unit = None
        if unit_text:
            um = UNIT_PATTERN.search(unit_text)
            if um:
                cand_unit = um.group(0).strip()
        return val, cand_unit or default_unit, default_rounding

    # 3. Square root: \sqrt{a}
    sqrt_m = re.search(r'([-+]?\\sqrt\{\s*\d+\s*\}|[-+]?\\sqrt\d+)\s*([a-zA-Z_À-ỹ/%]+(?:\s+[a-zA-Z_À-ỹ/%]+)*)?', clean_val)
    if sqrt_m:
        val = sqrt_m.group(1).replace(' ', '')
        unit_text = sqrt_m.group(2)
        cand_unit = None
        if unit_text:
            um = UNIT_PATTERN.search(unit_text)
            if um:
                cand_unit = um.group(0).strip()
        return val, cand_unit or default_unit, default_rounding

    # 4. Contextual predicate pattern: '(là|bằng|=|đạt|xấp xỉ) <number> [unit]'
    # Matches: 'là 7,35 km', 'đạt 1990 triệu đồng', '= 1152', 'bằng 5,91'
    context_m = re.search(
        r'(?i)(?:là|bằng|=|đạt|xấp\s*xỉ|\approx|được)\s*[:：]?\s*([+-]?\d+(?:[,\.]\d+)?)\s*([a-zA-Z_À-ỹ/%]+(?:\s+[a-zA-Z_À-ỹ/%]+)*)?',
        clean_val
    )
    if context_m:
        val = context_m.group(1)
        unit_candidate = context_m.group(2)
        bound_unit = None
        if unit_candidate:
            um = UNIT_PATTERN.search(unit_candidate)
            if um:
                bound_unit = um.group(0).strip()
        return val, bound_unit or default_unit, default_rounding

    # 5. Clean number at line start or exact match
    exact_m = re.match(r'^\s*([+-]?\d+(?:[,\.]\d+)?)\s*([a-zA-Z_À-ỹ/%]+(?:\s+[a-zA-Z_À-ỹ/%]+)*)?\s*\.?\s*$', clean_val)
    if exact_m:
        val = exact_m.group(1)
        unit_candidate = exact_m.group(2)
        bound_unit = None
        if unit_candidate:
            um = UNIT_PATTERN.search(unit_candidate)
            if um:
                bound_unit = um.group(0).strip()
        return val, bound_unit or default_unit, default_rounding

    return None, default_unit, default_rounding


def extract_short_from_solution(solution_text, question_text="", page=None, block_id=None):
    """Extract short answer numerical conclusion from solution, filtering out image filenames, URLs, etc.

    Returns: (value_or_none, status_str, candidates_list)
    status_str can be: "found", "ambiguous", "unreadable", "absent"
    """
    if not solution_text:
        return None, "absent", []

    text = clean_text(solution_text)

    # Strip markdown image references and URLs so their numbers/hashes are never candidates
    text_clean = re.sub(r'!\[[^\]]*\]\([^)]+\)', '', text)
    text_clean = re.sub(r'https?://\S+', '', text_clean)
    text_clean = re.sub(r'(?i)\bimages/[a-z0-9_\-\.]+\b', '', text_clean)

    # OCR often inserts spaces inside a single number, including the final
    # answer ("x = 1 0 0", "\\approx 9 5"). This is answer parsing only;
    # the source and exported solution remain unchanged.
    text_clean = re.sub(
        r'(?<!\d)\d(?:[ \t]+\d){1,}(?!\d)',
        lambda m: re.sub(r'[ \t]+', '', m.group()), text_clean
    )

    # Normalize separated digits around decimal separators: e.g. "62 , 5" -> "62,5", "4 .$ 44" -> "4,44"
    text_clean = re.sub(r'(\d+)\s*([,\.])\s*[$]?\s*(\d+)', r'\1\2\3', text_clean)
    text_clean = re.sub(r'(\d+)\s+([,\.])\s+(\d+)', r'\1\2\3', text_clean)

    # Check for context unit and rounding requirement
    unit, rounding = extract_unit_and_rounding(question_text)

    # 1. Check for explicit unreadable in conclusion lines
    if re.search(r'(?im)^\s*(?:Đáp\s*(?:án|số)|Kết\s*quả|Trả\s*lời|ĐS)\s*[:：]?\s*(?:\[?\s*không\s+đọc\s+được\s*\]?|mờ|không\s+rõ|unreadable)', text_clean):
        cand = make_candidate(
            source="solution",
            raw_text="unreadable",
            normalized_value=None,
            confidence="unreadable",
            match_type="explicit_unreadable",
            page=page,
            block_id=block_id,
            unit=unit,
            rounding_note=rounding
        )
        return None, "unreadable", [cand]

    explicit_candidates = []

    # 2. Explicit answer tags: "Đáp án: 12", "Đáp số: 352", "Trả lời: Sau 2 giờ... là 7,35 km", "ĐS: 338"
    explicit_patterns = [
        r"(?im)^\s*(?:Đáp\s*(?:án|số)|Kết\s*quả|Trả\s*lời|ĐS)\s*[:：]?\s*([^\n]+)",
        r"(?i)\b(?:Đáp\s*(?:án|số)|Kết\s*quả|Trả\s*lời|ĐS)\s*[:：]\s*([^\n]+)"
    ]
    for pat in explicit_patterns:
        for m in re.finditer(pat, text_clean):
            raw_line = m.group(1).strip()
            parsed_val, bound_unit, bound_rnd = extract_answer_value_and_unit_from_explicit_line(
                raw_line,
                default_unit=unit,
                default_rounding=rounding
            )
            if parsed_val:
                cand = make_candidate(
                    source="solution",
                    raw_text=raw_line,
                    normalized_value=parsed_val,
                    confidence="explicit",
                    match_type="explicit_tag",
                    page=page,
                    block_id=block_id,
                    unit=bound_unit,
                    rounding_note=bound_rnd
                )
                cand["pos"] = m.start()
                explicit_candidates.append(cand)

    if explicit_candidates:
        explicit_candidates.sort(key=lambda x: x.get("pos", 0))
        distinct_values = list(dict.fromkeys(c["normalized_value"] for c in explicit_candidates if c["normalized_value"] is not None))
        if len(distinct_values) == 1:
            return distinct_values[0], "found", explicit_candidates
        elif len(distinct_values) > 1:
            return None, "ambiguous", explicit_candidates

    # A final prose conclusion is stronger evidence than an earlier equality.
    # This also handles answers converted from base units in the last sentence.
    conclusion_markers = list(re.finditer(
        r'(?i)\b(?:vậy|vy|do\s+đó|suy\s+ra|kết\s+luận)\b', text_clean
    ))
    for marker in reversed(conclusion_markers):
        conclusion = text_clean[marker.end():].split('\n\n', 1)[0]
        numbers = list(re.finditer(r'(?<![\w])[-+]?\d+(?:[,\.]\d+)?(?![\w])', conclusion))
        if not numbers:
            continue
        if re.search(r'(?i)\bhoặc\b', conclusion) and len({m.group(0) for m in numbers}) > 1:
            ambiguous = [make_candidate(
                source='solution', raw_text=conclusion.strip(),
                normalized_value=m.group(0), confidence='ambiguous',
                match_type='alternative_conclusions', page=page, block_id=block_id,
                unit=unit, rounding_note=rounding
            ) for m in numbers]
            return None, 'ambiguous', ambiguous
        last = numbers[-1]
        value = last.group(0)
        candidate = make_candidate(
            source='solution', raw_text=conclusion.strip(),
            normalized_value=value, confidence='conclusion',
            match_type='final_conclusion', page=page, block_id=block_id,
            unit=unit, rounding_note=rounding
        )
        candidate['pos'] = marker.start() + last.start()
        return value, 'found', [candidate]

    # 3. If NO explicit tags exist, look for calculation equality and approximation conclusion expressions
    calc_candidates = []

    # Match LaTeX fractions: \frac{a}{b} with optional leading sign
    frac_eq = re.finditer(r'(?:=|\approx|\\approx|xấp\s+xỉ|\\Rightarrow|\\Longrightarrow)\s*[$]?\s*([+-]?)\s*\\frac\{\s*([+-]?\d+)\s*\}\{\s*(\d+)\s*\}', text_clean)
    for m in frac_eq:
        s1 = m.group(1)
        num = m.group(2)
        den = m.group(3)
        is_neg = (s1 == '-') ^ (num.startswith('-'))
        abs_num = num.lstrip('+-')
        val = f"-{abs_num}/{den}" if is_neg else f"{abs_num}/{den}"
        cand = make_candidate(
            source="solution",
            raw_text=m.group(0).strip(),
            normalized_value=val,
            confidence="calculation",
            match_type="calculation_fraction",
            page=page,
            block_id=block_id,
            unit=unit,
            rounding_note=rounding
        )
        cand["pos"] = m.start()
        calc_candidates.append(cand)

    # Match standard fractions: a/b
    slash_eq = re.finditer(r'(?:=|\approx|\\approx|xấp\s+xỉ|\\Rightarrow|\\Longrightarrow)\s*[$]?\s*([-+]?\d+\s*/\s*\d+)', text_clean)
    for m in slash_eq:
        cand = make_candidate(
            source="solution",
            raw_text=m.group(0).strip(),
            normalized_value=m.group(1).replace(' ', ''),
            confidence="calculation",
            match_type="calculation_fraction",
            page=page,
            block_id=block_id,
            unit=unit,
            rounding_note=rounding
        )
        cand["pos"] = m.start()
        calc_candidates.append(cand)

    # Match numbers (including decimals, negatives, and % values)
    eq_patterns = r'(?:=|\approx|\\approx|xấp\s+xỉ|\\Rightarrow|\\Longrightarrow)\s*([$]?[-+]?\d+(?:[,\.]\d+)?(?:%|[$])?)'
    for m in re.finditer(eq_patterns, text_clean):
        raw = m.group(1).strip().strip("$").rstrip("%").strip()
        num_m = re.search(r'[-+]?\d+(?:[,\.]\d+)?', raw)
        if num_m:
            cand = make_candidate(
                source="solution",
                raw_text=m.group(0).strip(),
                normalized_value=num_m.group(0),
                confidence="calculation",
                match_type="calculation_number",
                page=page,
                block_id=block_id,
                unit=unit,
                rounding_note=rounding
            )
            cand["pos"] = m.start()
            calc_candidates.append(cand)

    if not calc_candidates:
        return None, "absent", []

    calc_candidates.sort(key=lambda x: x.get("pos", 0))
    best = calc_candidates[-1]
    return best["normalized_value"], "found", calc_candidates


def resolve_short_answer(solution_text, table_values, question_text="", pages=None, block_ids=None):
    """Resolve short answer with STRICT solution-first policy, preserving unit and rounding metadata."""
    sol_val, sol_status, sol_candidates = extract_short_from_solution(
        solution_text,
        question_text=question_text,
        page=pages,
        block_id=block_ids
    )

    table_candidates = []
    for tv in table_values:
        norm = normalize_short_answer_val(tv)
        if norm:
            m_frac_tex = re.search(r'([+-]?)\s*\\frac\{\s*([+-]?\d+)\s*\}\{\s*(\d+)\s*\}', norm)
            if m_frac_tex:
                s1 = m_frac_tex.group(1)
                num = m_frac_tex.group(2)
                den = m_frac_tex.group(3)
                is_neg = (s1 == '-') ^ (num.startswith('-'))
                abs_num = num.lstrip('+-')
                val = f"-{abs_num}/{den}" if is_neg else f"{abs_num}/{den}"
                cand = make_candidate(
                    source="answer_table",
                    raw_text=str(tv),
                    normalized_value=val,
                    confidence="table_lookup",
                    match_type="table_fraction"
                )
                table_candidates.append(cand)
                continue
            m_frac = re.search(r'[-+]?\d+\s*/\s*\d+', norm)
            if m_frac:
                cand = make_candidate(
                    source="answer_table",
                    raw_text=str(tv),
                    normalized_value=m_frac.group(0).replace(' ', ''),
                    confidence="table_lookup",
                    match_type="table_fraction"
                )
                table_candidates.append(cand)
                continue
            m = re.search(r'[-+]?\d+(?:[,\.]\d+)?', norm)
            if m:
                cand = make_candidate(
                    source="answer_table",
                    raw_text=str(tv),
                    normalized_value=m.group(0),
                    confidence="table_lookup",
                    match_type="table_number"
                )
                table_candidates.append(cand)
            else:
                cand = make_candidate(
                    source="answer_table",
                    raw_text=str(tv),
                    normalized_value=norm,
                    confidence="table_lookup",
                    match_type="table_raw"
                )
                table_candidates.append(cand)

    table_values_found = {c["normalized_value"] for c in table_candidates}
    table_ans = next(iter(table_values_found)) if len(table_values_found) == 1 else None

    def to_float(s):
        try:
            if "/" in str(s):
                parts = str(s).split("/")
                return float(parts[0]) / float(parts[1])
            return float(str(s).replace(",", "."))
        except Exception:
            return None

    candidates = list(sol_candidates)
    candidates.extend(table_candidates)

    evidence = []
    audit_flags = []
    needs_review = False

    if sol_status == "found" and sol_val:
        evidence.append({
            "source": "solution",
            "value": sol_val,
            "selected": True,
            "evidence": [{"quote": c["raw_text"], "value": c["normalized_value"]} for c in sol_candidates]
        })
    elif sol_status in ("ambiguous", "unreadable"):
        evidence.append({
            "source": "solution",
            "value": None,
            "selected": False,
            "evidence": [{"quote": c["raw_text"], "value": c["normalized_value"]} for c in sol_candidates],
            "note": f"solution_answer_{sol_status}"
        })
        audit_flags.append(f"solution_answer_{sol_status}")
        needs_review = True

    if table_ans:
        evidence.append({
            "source": "answer_table",
            "value": table_ans,
            "selected": sol_status == "absent"
        })

    disagreement = False
    if sol_val and table_ans:
        f_sol, f_tbl = to_float(sol_val), to_float(table_ans)
        if f_sol is not None and f_tbl is not None:
            disagreement = abs(f_sol - f_tbl) > 1e-4
        else:
            disagreement = (sol_val != table_ans)
        if disagreement:
            audit_flags.append("answer_table_disagreement")
            needs_review = True

    if sol_status == "found":
        final_answer = sol_val
        source = "solution"
        status = "found"
        needs_review = disagreement
    elif sol_status == "ambiguous":
        final_answer = None
        source = "solution"
        status = "ambiguous"
        needs_review = True
    elif sol_status == "unreadable":
        final_answer = None
        source = "solution"
        status = "unreadable"
        needs_review = True
    elif table_ans:
        final_answer = table_ans
        source = "answer_table"
        status = "found"
        needs_review = False
    else:
        final_answer = None
        source = None
        status = "missing"
        needs_review = True

    # Identify metadata if available
    selected_unit = None
    selected_rounding = None
    if sol_candidates:
        selected_unit = sol_candidates[0].get("unit")
        selected_rounding = sol_candidates[0].get("rounding_note")

    return {
        "answer": final_answer,
        "status": status,
        "source": source,
        "disagreement": disagreement,
        "evidence": evidence,
        "candidates": candidates,
        "unit": selected_unit,
        "rounding_note": selected_rounding,
        "decision": {
            "selected_value": final_answer,
            "selected_source": source,
            "status": status,
            "needs_review": needs_review,
            "unit": selected_unit,
            "rounding_note": selected_rounding,
            "audit_flags": audit_flags
        },
        "audit_flags": audit_flags
    }
