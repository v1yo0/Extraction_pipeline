"""Unified answer resolution implementing STRICT solution-first policy.

Reference: HUONG_DAN_CAI_TIEN_TOAN_BO_DATA.md (Section 5.1, 15, 20.6)
"""
import re
import unicodedata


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


def extract_mc_from_solution(solution_text):
    """Extract multiple choice conclusion from solution.
    
    Returns: (answer_or_none, evidence_list, status_str)
    status_str can be: "found", "ambiguous", "unreadable", "absent"
    """
    if not solution_text:
        return None, [], "absent"
        
    text = clean_text(solution_text)
    evidence = []
    
    # Check for unreadable indicators in answer conclusion
    if re.search(r'(?i)(?:đáp\s*án|chọn)\s*[:：]?\s*(?:\[?\s*không\s+đọc\s+được\s*\]?|mờ|không\s+rõ|unreadable)', text):
        evidence.append({
            "source": "solution",
            "value": None,
            "quote": "Đáp án không đọc được / unreadable",
            "note": "solution_answer_unreadable"
        })
        return None, evidence, "unreadable"
        
    positive_patterns = [
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Chọn|Đáp\s*án|Đáp\s*số)\s*[:：]?\s*(?:\*\*)?\$?\\mathbf\{([A-D])\}\$?",
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Chọn|Đáp\s*án|Đáp\s*số)\s*[:：]?\s*(?:\*\*)?\$?([A-D])(?:\.|\$|\b)",
        r"(?i)\b(?:Do\s*đó|Vậy|Suy\s*ra)\s*[,:]?\s*(?:ta\s*)?chọn\s*(?:\$?\\mathbf\{([A-D])\}\$?|([A-D]))\b",
        r"(?i)\bchọn\s+phương\s+án\s+([A-D])\b",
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
        evidence.append({
            "source": "solution",
            "value": c["value"],
            "quote": c["quote"]
        })
        
    if len(unique_values) == 1:
        return unique_values[0], evidence, "found"
    else:
        # Multiple differing positive conclusions without explicit correction -> ambiguous
        return None, evidence, "ambiguous"


def resolve_multiple_choice(solution_text, table_values, choices=None):
    """Resolve multiple choice answer with solution-first priority and ambiguity isolation."""
    sol_ans, sol_ev, sol_status = extract_mc_from_solution(solution_text)
    
    table_candidates = []
    for tv in table_values:
        norm = normalize_option_answer(tv)
        if norm:
            table_candidates.append(norm)
    table_ans = table_candidates[0] if table_candidates else None
    
    evidence = []
    if sol_status == "found":
        evidence.append({
            "source": "solution",
            "value": sol_ans,
            "selected": True,
            "evidence": sol_ev
        })
    elif sol_status in ("ambiguous", "unreadable"):
        evidence.append({
            "source": "solution",
            "value": None,
            "selected": False,
            "evidence": sol_ev,
            "note": f"solution_answer_{sol_status}"
        })
        
    if table_ans:
        evidence.append({
            "source": "answer_table",
            "value": table_ans,
            "selected": (sol_status == "absent")
        })
        
    disagreement = bool(sol_ans and table_ans and sol_ans != table_ans)
    
    if sol_status == "found":
        final_answer = sol_ans
        source = "solution"
        status = "found"
    elif sol_status == "ambiguous":
        # Section 20.6: Ambiguous MC answers must be nullified in public export
        final_answer = None
        source = "solution"
        status = "ambiguous"
    elif sol_status == "unreadable":
        # Section 20.6: Unreadable answers must NOT fallback to table to hide OCR flaws
        final_answer = None
        source = "solution"
        status = "unreadable"
    elif table_ans:
        # Fallback only permitted when answer is genuinely absent in solution
        final_answer = table_ans
        source = "answer_table"
        status = "found_fallback"
    else:
        final_answer = None
        source = None
        status = "missing"
        
    return {
        "answer": final_answer,
        "status": status,
        "source": source,
        "disagreement": disagreement,
        "evidence": evidence
    }


def extract_tf_from_solution(solution_text):
    """Extract true/false conclusions for each statement a, b, c, d with internal contradiction detection."""
    if not solution_text:
        return {}
        
    text = clean_text(solution_text)
    candidates_by_key = {k: [] for k in "abcd"}
    
    patterns = [
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*([a-d])\)\s*(?:\*\*)?\s*(?:Mệnh\s+đề\s+)?(?:\*\*)?(Đúng|Sai)\b",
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
        else:
            # Internal contradiction: both Đúng and Sai detected in solution for statement k
            results[k] = {
                "value": None,
                "quote": " | ".join(it["quote"] for it in items),
                "pos": items[0]["pos"],
                "ambiguous": True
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


def resolve_true_false(solution_text, table_values, statements=None):
    """Resolve True/False statements adhering strictly to solution-first policy."""
    sol_map = extract_tf_from_solution(solution_text)
    
    table_map = {}
    for tv in table_values:
        parsed = parse_tf_table_value(tv)
        if parsed:
            table_map = parsed
            break
            
    final_answers = {}
    item_sources = {}
    disagreements = []
    evidence = []
    
    for k in "abcd":
        sol_item = sol_map.get(k)
        tbl_val = table_map.get(k)
        
        if sol_item and sol_item.get("ambiguous"):
            final_answers[k] = None
            item_sources[k] = "solution"
            evidence.append({"item": k, "source": "solution", "value": None, "note": "ambiguous_in_solution", "quote": sol_item.get("quote")})
            continue
            
        sol_val = sol_item["value"] if sol_item else None
        
        if sol_val:
            final_answers[k] = sol_val
            item_sources[k] = "solution"
            evidence.append({"item": k, "source": "solution", "value": sol_val, "quote": sol_item.get("quote")})
            if tbl_val and sol_val != tbl_val:
                disagreements.append(k)
        elif tbl_val:
            final_answers[k] = tbl_val
            item_sources[k] = "answer_table"
            evidence.append({"item": k, "source": "answer_table", "value": tbl_val})
        else:
            final_answers[k] = None
            item_sources[k] = None
            
    has_solution = any(s == "solution" for s in item_sources.values())
    has_table = any(s == "answer_table" for s in item_sources.values())
    
    if has_solution and has_table:
        source = "mixed"
        status = "found_partial_fallback"
    elif has_solution:
        source = "solution"
        status = "found"
    elif has_table:
        source = "answer_table"
        status = "found_fallback"
    else:
        source = None
        status = "missing"
        
    return {
        "answer": final_answers,
        "answers": final_answers,
        "status": status,
        "source": source,
        "item_sources": item_sources,
        "disagreements": disagreements,
        "evidence": evidence
    }


def extract_short_from_solution(solution_text, question_text=""):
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
    
    # Normalize separated digits around decimal separators: e.g. "62 , 5" -> "62,5", "4 .$ 44" -> "4,44"
    text_clean = re.sub(r'(\d+)\s*([,\.])\s*[$]?\s*(\d+)', r'\1\2\3', text_clean)
    text_clean = re.sub(r'(\d+)\s+([,\.])\s+(\d+)', r'\1\2\3', text_clean)
    
    # 1. Check for explicit unreadable in conclusion lines
    if re.search(r'(?im)^\s*(?:Đáp\s*(?:án|số)|Kết\s*quả|Trả\s*lời|ĐS)\s*[:：]?\s*(?:\[?\s*không\s+đọc\s+được\s*\]?|mờ|không\s+rõ|unreadable)', text_clean):
        return None, "unreadable", [{"value": None, "raw": "unreadable", "confidence": "explicit_unreadable", "pos": 0}]
        
    explicit_candidates = []
    
    # 2. Explicit answer tags: "Đáp án: 12", "Đáp số: 352", "Trả lời: 4,5", "ĐS: 338", "Đáp số: -3/4"
    explicit_patterns = [
        r"(?im)^\s*(?:Đáp\s*(?:án|số)|Kết\s*quả|Trả\s*lời|ĐS)\s*[:：]?\s*([^\n]+)",
        r"(?i)\b(?:Đáp\s*(?:án|số)|Kết\s*quả|Trả\s*lời|ĐS)\s*[:：]\s*([^\n]+)"
    ]
    for pat in explicit_patterns:
        for m in re.finditer(pat, text_clean):
            raw_val = m.group(1).strip()
            clean_val = re.sub(r'[*$]', '', raw_val)
            clean_val = re.sub(r'(?i)\b(?:triệu\s*đồng|nghìn\s*đồng|đồng|km/h|km|m/s|m|cm|dm|lít|hạt|sản\s*phẩm|phút|giây|giờ|độ|%)\b.*', '', clean_val).strip()
            
            # Check for LaTeX fraction \frac{a}{b} with optional leading sign
            frac_tex = re.search(r'([+-]?)\s*\\frac\{\s*([+-]?\d+)\s*\}\{\s*(\d+)\s*\}', clean_val)
            if frac_tex:
                s1 = frac_tex.group(1)
                num = frac_tex.group(2)
                den = frac_tex.group(3)
                is_neg = (s1 == '-') ^ (num.startswith('-'))
                abs_num = num.lstrip('+-')
                val = f"-{abs_num}/{den}" if is_neg else f"{abs_num}/{den}"
                explicit_candidates.append({"value": val, "raw": raw_val, "confidence": "explicit", "pos": m.start()})
                continue
                
            frac_match = re.search(r'[-+]?\d+\s*/\s*\d+', clean_val)
            if frac_match:
                explicit_candidates.append({"value": frac_match.group(0).replace(' ', ''), "raw": raw_val, "confidence": "explicit", "pos": m.start()})
                continue
                
            sqrt_match = re.search(r'[-+]?\\sqrt\{\s*(\d+)\s*\}|[-+]?\\sqrt(\d+)', clean_val)
            if sqrt_match:
                val = sqrt_match.group(0).replace(" ", "")
                explicit_candidates.append({"value": val, "raw": raw_val, "confidence": "explicit", "pos": m.start()})
                continue

            num_match = re.search(r'[-+]?\d+(?:[,\.]\d+)?', clean_val)
            if num_match:
                explicit_candidates.append({"value": num_match.group(0), "raw": raw_val, "confidence": "explicit", "pos": m.start()})
                
    if explicit_candidates:
        # Check for ambiguity among explicit candidates
        explicit_candidates.sort(key=lambda x: x["pos"])
        distinct_values = list(dict.fromkeys(c["value"] for c in explicit_candidates if c["value"] is not None))
        if len(distinct_values) == 1:
            return distinct_values[0], "found", explicit_candidates
        elif len(distinct_values) > 1:
            return None, "ambiguous", explicit_candidates
            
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
        calc_candidates.append({
            "value": val,
            "raw": m.group(0).strip(),
            "confidence": "calculation",
            "pos": m.start()
        })
        
    # Match standard fractions: a/b
    slash_eq = re.finditer(r'(?:=|\approx|\\approx|xấp\s+xỉ|\\Rightarrow|\\Longrightarrow)\s*[$]?\s*([-+]?\d+\s*/\s*\d+)', text_clean)
    for m in slash_eq:
        calc_candidates.append({
            "value": m.group(1).replace(' ', ''),
            "raw": m.group(0).strip(),
            "confidence": "calculation",
            "pos": m.start()
        })
        
    # Match numbers (including decimals, negatives, and % values)
    eq_patterns = r'(?:=|\approx|\\approx|xấp\s+xỉ|\\Rightarrow|\\Longrightarrow)\s*([$]?[-+]?\d+(?:[,\.]\d+)?(?:%|[$])?)'
    for m in re.finditer(eq_patterns, text_clean):
        raw = m.group(1).strip().strip("$").rstrip("%").strip()
        num_m = re.search(r'[-+]?\d+(?:[,\.]\d+)?', raw)
        if num_m:
            calc_candidates.append({
                "value": num_m.group(0),
                "raw": m.group(0).strip(),
                "confidence": "calculation",
                "pos": m.start()
            })
            
    if not calc_candidates:
        return None, "absent", []
        
    calc_candidates.sort(key=lambda x: x["pos"])
    best = calc_candidates[-1]
    return best["value"], "found", calc_candidates


def resolve_short_answer(solution_text, table_values, question_text=""):
    """Resolve short answer with STRICT solution-first policy. Never promote table matches."""
    sol_val, sol_status, sol_ev = extract_short_from_solution(solution_text, question_text)
    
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
                table_candidates.append(f"-{abs_num}/{den}" if is_neg else f"{abs_num}/{den}")
                continue
            m_frac = re.search(r'[-+]?\d+\s*/\s*\d+', norm)
            if m_frac:
                table_candidates.append(m_frac.group(0).replace(' ', ''))
                continue
            m = re.search(r'[-+]?\d+(?:[,\.]\d+)?', norm)
            if m:
                table_candidates.append(m.group(0))
            else:
                table_candidates.append(norm)
    table_ans = table_candidates[0] if table_candidates else None
    
    def to_float(s):
        try:
            if "/" in str(s):
                parts = str(s).split("/")
                return float(parts[0]) / float(parts[1])
            return float(str(s).replace(",", "."))
        except Exception:
            return None
            
    evidence = []
    if sol_status == "found" and sol_val:
        evidence.append({"source": "solution", "value": sol_val, "selected": True, "evidence": sol_ev})
    elif sol_status in ("ambiguous", "unreadable"):
        evidence.append({"source": "solution", "value": None, "selected": False, "evidence": sol_ev, "note": f"solution_answer_{sol_status}"})
        
    if table_ans:
        evidence.append({"source": "answer_table", "value": table_ans, "selected": (sol_status == "absent")})
        
    disagreement = False
    if sol_val and table_ans:
        f_sol, f_tbl = to_float(sol_val), to_float(table_ans)
        if f_sol is not None and f_tbl is not None:
            disagreement = abs(f_sol - f_tbl) > 1e-4
        else:
            disagreement = sol_val != table_ans
            
    if sol_status == "found":
        final_answer = sol_val
        source = "solution"
        status = "found"
    elif sol_status == "ambiguous":
        final_answer = None
        source = "solution"
        status = "ambiguous"
    elif sol_status == "unreadable":
        final_answer = None
        source = "solution"
        status = "unreadable"
    elif table_ans:
        # Fallback only permitted when solution has no answer candidate at all
        final_answer = table_ans
        source = "answer_table"
        status = "found_fallback"
    else:
        final_answer = None
        source = None
        status = "missing"
        
    return {
        "answer": final_answer,
        "status": status,
        "source": source,
        "disagreement": disagreement,
        "evidence": evidence
    }
