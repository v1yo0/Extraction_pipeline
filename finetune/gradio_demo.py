"""Temporary Gradio UI for PDF extraction and Qwen math inference."""

from __future__ import annotations

import json
import base64
import html
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import uuid
from pathlib import Path

import gradio as gr


ROOT = Path(os.environ.get("KHOALUAN_PIPELINE_ROOT", Path(__file__).resolve().parents[1])).resolve()
SYSTEM_PROMPT = (
    "Bạn là trợ lý chuyên gia giải Toán THPT Việt Nam. "
    "Hãy trình bày lời giải chi tiết, chính xác từng bước và đặt đáp án cuối cùng trong \\boxed{}."
)
TYPE_LABELS = {
    "multiple_choice": "Trắc nghiệm",
    "true_false": "Đúng/Sai",
    "short_answer": "Trả lời ngắn",
}
BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
STANDARD_MAX_TOKENS = 4096
M0_DEMO_MAX_TOKENS = 1024
_model_cache = {}

DEMO_CSS = """
.gradio-container {max-width: 1380px !important; margin: auto !important;
  background: #f5f7f8; color: #172a38; font-family: Inter, ui-sans-serif, system-ui, sans-serif;}
body {background: #f5f7f8 !important;}
#app-header {background: #112d3c; color: #f7fbfc; border-radius: 18px;
  padding: 25px 30px 23px; margin: 14px 0 22px; box-shadow: 0 12px 28px #12344416;}
#app-header .eyebrow {color: #70d7c5; text-transform: uppercase; letter-spacing: .14em;
  font-size: 11px; font-weight: 750; margin: 0 0 9px;}
#app-header h1 {font-size: clamp(22px, 2.8vw, 32px); font-weight: 750; line-height: 1.16;
  letter-spacing: -.035em; color: #fff; margin: 0 0 9px;}
#app-header p {font-size: 14px; color: #bdd0d7; margin: 0;}
#workspace {gap: 18px; align-items: stretch;}
#source-panel, #result-panel {background: #fff; color: #172a38 !important;
  --body-text-color: #172a38; --body-text-color-subdued: #627a86;
  --background-fill-primary: #fff; --background-fill-secondary: #f5f8fa;
  --block-background-fill: #fff; --block-label-background-fill: #e9f0f6;
  --block-label-text-color: #173648; --input-background-fill: #fff;
  --input-background-fill-focus: #fff; --input-text-color: #172a38;
  border: 1px solid #dee7e9;
  border-radius: 16px; padding: 18px 20px 20px; box-shadow: 0 7px 25px #1c445208;}
#source-panel {min-width: 0;} #result-panel {min-width: 0;}
#source-panel .tab-nav button {color: #415968 !important; opacity: 1 !important;}
#source-panel .tab-nav button.selected {color: #315cf5 !important;}
#source-panel .tab-nav button:hover {color: #17454b !important;}
.section-title {display: flex; align-items: baseline; justify-content: space-between;
  gap: 10px; border-bottom: 1px solid #e6ecee; padding: 0 0 11px; margin: 0 0 14px;}
.section-title strong {font-size: 16px; color: #173648; letter-spacing: -.01em;}
.section-title span {font-size: 11px; color: #758c95; font-weight: 650; letter-spacing: .08em;}
#status-box {background: #e9f6f2; border-left: 3px solid #178e79; border-radius: 8px;
  padding: 11px 14px; color: #1d5248; font-size: 13px; margin: 12px 0 16px;}
#status-box p {margin: 0; color: #1d5248 !important;}
#status-box strong, #status-box code {color: #164c43 !important;}
#extract-btn, #solve-btn, #import-btn {border-radius: 10px !important; min-height: 46px; font-weight: 700;}
#extract-btn, #solve-btn {background: #116f65 !important; border-color: #116f65 !important;
  color: #fff !important; box-shadow: 0 6px 16px #116f6524;}
#extract-btn:hover, #solve-btn:hover {background: #0c5d55 !important; transform: translateY(-1px);}
#import-btn {background: #e5f2ef !important; border: 1px solid #a9cdc5 !important; color: #165d55 !important;}
#reference-note {font-size: 12px; color: #536c78 !important; margin-top: 9px;}
#reference-note p {color: #536c78 !important;}
#result-panel .exam-summary {background: #e9f6f2; border: 1px solid #aedbd0;
  border-radius: 12px; padding: 16px 18px; color: #16463e !important; margin: 12px 0 18px;}
#result-panel .exam-summary strong {font-size: 28px; color: #0d6459 !important;}
#result-panel .exam-summary p {color: #31594f !important; margin: 5px 0 0;}
#result-panel .exam-list {display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px;}
#result-panel .exam-card {background: #fff; border: 1px solid #d7e4e8; border-radius: 12px;
  padding: 13px 15px; color: #173648 !important; min-width: 0;}
#result-panel .exam-card-top {display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
  margin-bottom: 10px; color: #173648 !important;}
#result-panel .exam-card-top strong {font-size: 16px; color: #173648 !important;}
#result-panel .exam-card-top span {font-size: 12px; color: #516a77 !important;}
#result-panel .exam-badge {margin-left: auto; border-radius: 999px; padding: 3px 8px;
  font-size: 12px; font-weight: 700; background: #e8f6ef; color: #176046 !important;}
#result-panel .exam-badge.wrong {background: #fff0ec; color: #a33a2d !important;}
#result-panel .exam-answers {display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
  color: #173648 !important;}
#result-panel .exam-answers small {display: block; color: #5c7280 !important; font-size: 11px;}
#result-panel .exam-answers b {display: block; overflow-wrap: anywhere; color: #173648 !important;}
#result-panel .exam-card details {margin-top: 10px; border-top: 1px solid #e4edf0; padding-top: 9px;}
#result-panel .exam-card summary {cursor: pointer; color: #136e64 !important; font-weight: 650;}
#result-panel .exam-card pre {white-space: pre-wrap; overflow-wrap: anywhere; max-height: 320px;
  overflow: auto; background: #f5f8fa; color: #173648 !important; padding: 10px; border-radius: 8px;}
#result-panel .exam-download {background: #edf4ff; color: #173648 !important;
  border: 1px solid #c8daf4; border-radius: 12px; padding: 14px 16px; margin-top: 16px;}
#result-panel .exam-download button {background: #2458c8 !important; color: #fff !important;
  border: 0; border-radius: 8px; padding: 10px 15px; font-weight: 700; cursor: pointer;}
#result-panel .exam-download button:disabled {opacity: .5; cursor: default;}
#result-panel .exam-download p {color: #40576c !important; margin: 8px 0 0; overflow-wrap: anywhere;}
#question-view textarea {font-size: 14px !important; line-height: 1.65 !important;}
#answer-view textarea {font-size: 14px !important; line-height: 1.65 !important;}
#score-view textarea {font-weight: 700 !important; color: #135e56 !important;}
@media (max-width: 760px) {#app-header {padding: 21px 20px; margin-top: 4px;}
  #source-panel, #result-panel {padding: 16px 14px;} #workspace {gap: 12px;}}
"""


def load_questions(path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    elif path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(rows, dict) and isinstance(rows.get("questions"), list):
            rows = rows["questions"]
    else:
        raise ValueError("Hãy tải tệp .json hoặc .jsonl.")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Tệp phải chứa một danh sách câu hỏi.")
    for row in rows:
        if row.get("type") not in TYPE_LABELS:
            raise ValueError(f"Loại câu hỏi không hợp lệ: {row.get('type')}")
        if not row.get("question") and not any(message.get("role") == "user" for message in row.get("messages", [])):
            raise ValueError("Câu hỏi thiếu nội dung hoặc messages của người dùng.")
        row["source_exam"] = row.get("source_exam") or path.stem
    return rows


def choices(rows):
    return [(f"{i + 1}. {TYPE_LABELS.get(row.get('type'), row.get('type', '?'))} — {row.get('id', '')}", i)
            for i, row in enumerate(rows)]


def exam_choices(rows):
    exams = list(dict.fromkeys(row.get("source_exam") or "Đề chưa đặt tên" for row in rows))
    return [(f"{exam} ({sum((row.get('source_exam') or 'Đề chưa đặt tên') == exam for row in rows)} câu)", exam)
            for exam in exams]


def exam_question_choices(rows, exam):
    selected = [(index, row) for index, row in enumerate(rows)
                if (row.get("source_exam") or "Đề chưa đặt tên") == exam]
    return [(f"{number}. {TYPE_LABELS.get(row.get('type'), '?')} — {row.get('id', '')}", index)
            for number, (index, row) in enumerate(selected, 1)]


def reference_answer(row):
    return row.get("ground_truth", row.get("answer"))


def model_messages(row):
    if row.get("messages"):
        return [message for message in row["messages"] if message.get("role") in ("system", "user")]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(row)}]


def question_text(row):
    if not row.get("question") and row.get("messages"):
        return "\n".join(message.get("content", "") for message in row["messages"] if message.get("role") == "user")
    parts = [row.get("question", "")]
    for image in row.get("images") or []:
        description = image.get("description", "") if isinstance(image, dict) else ""
        if description:
            parts.append(f"[Mô tả hình ảnh: {description}]")
    parts.extend(row.get("options") or [])
    return "\n".join(p for p in parts if p)


def user_prompt(row):
    ending = {
        "multiple_choice": "Hãy suy luận từng bước và đặt chữ cái đáp án đúng vào trong \\boxed{}.",
        "true_false": "Hãy xét từng mệnh đề a, b, c, d và đặt kết luận vào \\boxed{} theo dạng a) Đúng, b) Sai, c) Đúng, d) Sai.",
        "short_answer": "Hãy suy luận từng bước và đặt giá trị đáp án cuối cùng vào trong \\boxed{}.",
    }.get(row.get("type"), "Hãy giải bài toán và đặt đáp án cuối cùng vào trong \\boxed{}.")
    return question_text(row) + "\n\n" + ending


def write_eval_jsonl(rows, output_path, source_exam):
    """Export held-out inference records in the original notebook's eval schema."""
    output_path = Path(output_path)
    records = []
    for row in rows:
        answer = reference_answer(row)
        if answer is None or answer == "" or answer == {}:
            continue
        records.append({
            "id": row.get("id"),
            "source_exam": row.get("source_exam") or source_exam,
            "type": row.get("type"),
            "topic": row.get("topic"),
            "cognitive_level": row.get("cognitive_level"),
            "has_question_image": row.get("has_question_image", bool(row.get("images"))),
            "messages": model_messages(row),
            "ground_truth": answer,
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)


def final_box(text):
    matches = list(re.finditer(r"\\boxed\s*\{", text or ""))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index].strip()
    return None


def parse_answer(value, question_type):
    if value is None:
        return None
    if question_type == "multiple_choice":
        match = re.fullmatch(r"(?:PHƯƠNG\s*ÁN\s*|ĐÁP\s*ÁN\s*|CHỌN\s*)?([ABCD])\.?", str(value).strip().upper())
        return match.group(1) if match else None
    if question_type == "true_false":
        if isinstance(value, dict):
            return {k: str(value[k]).strip().lower() in ("đúng", "đ", "true") for k in "abcd"} if all(k in value for k in "abcd") else None
        pairs = re.findall(r"([a-dA-D])\s*[\)\:\.\-]?\s*(Đúng|Sai|Đ|S|True|False)\b", str(value), re.I)
        result = {key.lower(): label.lower() in ("đúng", "đ", "true") for key, label in pairs}
        return result if len(result) == 4 else None
    if question_type == "short_answer":
        value = str(value).strip().replace("{,}", ".").replace(",", ".").replace(" ", "")
        value = value.replace("−", "-").replace("–", "-")
        fraction = re.fullmatch(r"(-?)\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", value)
        if fraction:
            denominator = float(fraction.group(3))
            return (-1 if fraction.group(1) else 1) * float(fraction.group(2)) / denominator if denominator else None
        slash = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", value)
        if slash:
            denominator = float(slash.group(2))
            return float(slash.group(1)) / denominator if denominator else None
        return float(value) if re.fullmatch(r"-?\d+(?:\.\d+)?", value) else None
    return None


def grade(row, output):
    kind = row.get("type")
    prediction = parse_answer(final_box(output), kind)
    truth = parse_answer(row.get("answer"), kind)
    if truth is None:
        return "Không có đáp án tham chiếu hợp lệ; chỉ hiển thị lời giải."
    if prediction is None:
        return f"Không đọc được đáp án trong \\boxed{{}}. Đáp án tham chiếu: {row.get('answer')}"
    if kind == "true_false":
        correct = sum(prediction[k] == truth[k] for k in "abcd")
        points = {0: 0, 1: 0.1, 2: 0.25, 3: 0.5, 4: 1}[correct]
        return f"Đúng {correct}/4 mệnh đề; {points}/1 điểm. Dự đoán: {prediction}. Đáp án: {row.get('answer')}"
    correct = abs(prediction - truth) <= 1e-3 if kind == "short_answer" else prediction == truth
    points = (0.5 if kind == "short_answer" else 0.25) if correct else 0
    return f"{'Đúng' if correct else 'Sai'}; {points} điểm. Dự đoán: {prediction}. Đáp án: {row.get('answer')}"


def score_result(row, output):
    kind = row["type"]
    prediction = parse_answer(final_box(output), kind)
    truth = parse_answer(reference_answer(row), kind)
    if truth is None:
        raise ValueError(f"Câu {row.get('id', '?')} thiếu đáp án tham chiếu hợp lệ.")
    if kind == "true_false":
        correct_parts = sum(prediction[k] == truth[k] for k in "abcd") if prediction else 0
        points = {0: 0, 1: 0.1, 2: 0.25, 3: 0.5, 4: 1}[correct_parts]
        correct = correct_parts == 4
    else:
        correct = (abs(prediction - truth) <= 1e-3 if kind == "short_answer" else prediction == truth) if prediction is not None else False
        points = (0.5 if kind == "short_answer" else 0.25) if correct else 0
        correct_parts = None
    return {"prediction": prediction, "ground_truth": reference_answer(row),
            "correct": correct, "correct_parts": correct_parts, "points": points,
            "model_output": output}


def display_answer(value):
    if value is None:
        return "Không đọc được"
    if isinstance(value, dict):
        return ", ".join(f"{key}) {'Đúng' if value[key] in (True, 'Đúng', 'đúng') else 'Sai'}"
                         for key in "abcd" if key in value)
    return str(value)


def render_exam_results(results, total, correct, model_name):
    cards = []
    for number, item in enumerate(results, 1):
        badge = "Đúng" if item["correct"] else "Sai/chưa đọc được"
        badge_class = "" if item["correct"] else " wrong"
        prediction = html.escape(display_answer(item["prediction"]))
        truth = html.escape(display_answer(item["ground_truth"]))
        solution = html.escape(item["model_output"])
        cards.append(
            f'<article class="exam-card"><div class="exam-card-top"><strong>Câu {number:02d}</strong>'
            f'<span>{html.escape(TYPE_LABELS[item["type"]])}</span>'
            f'<span class="exam-badge{badge_class}">{badge} · {item["points"]:g} điểm</span></div>'
            f'<div class="exam-answers"><div><small>Mô hình trả lời</small><b>{prediction}</b></div>'
            f'<div><small>Đáp án tham chiếu</small><b>{truth}</b></div></div>'
            f'<details><summary>Xem lời giải</summary><pre>{solution}</pre></details></article>'
        )
    return (f'<div class="exam-summary"><strong>{total:.2f}/10 điểm</strong>'
            f'<p>Mô hình: {html.escape(model_name)}. Đúng hoàn toàn {correct}/22 câu. '
            'Câu đúng/sai được tính điểm từng mệnh đề.</p></div>'
            '<div class="exam-list">' + "".join(cards) + '</div>')


def run_pipeline(pdf_path, qwen_model, endpoint):
    if not (ROOT / "Extraction_pipeline" / "run_pipeline.py").is_file():
        raise gr.Error("Không tìm thấy Extraction_pipeline. Hãy tải thư mục này lên Drive và chạy lại ô cấu hình notebook.")
    if not pdf_path:
        raise gr.Error("Hãy tải lên một tệp PDF.")
    if Path(pdf_path).suffix.lower() != ".pdf":
        raise gr.Error("Tệp đầu vào phải là PDF.")
    mineru = os.environ.get("MINERU_EXE") or next(
        (shutil.which(name) for name in ("mineru-kit", "mineru", "magic-pdf") if shutil.which(name)), None
    )
    if not mineru:
        return [], gr.update(choices=[], value=None), "**Chưa có MinerU trong phiên Colab.** Cần cài MinerU trước khi trích xuất PDF.", None
    try:
        with urllib.request.urlopen(endpoint.strip().rstrip("/") + "/api/tags", timeout=5) as response:
            available_models = [item.get("name") for item in json.load(response).get("models", [])]
    except Exception as exc:
        return [], gr.update(choices=[], value=None), f"**Không kết nối được Ollama tại `{endpoint}`.** Chi tiết: `{exc}`", None
    if qwen_model.strip() not in available_models:
        return [], gr.update(choices=[], value=None), (
            f"**Ollama chưa có model `{qwen_model}`.** Các model hiện có: {available_models}."
        ), None
    runs_root = Path("/content/gradio_pipeline_runs") if Path("/content").is_dir() else ROOT / "finetune" / "demo_runs"
    run_dir = runs_root / uuid.uuid4().hex
    attempts = []
    # PDF có lớp chữ thường được MinerU xử lý tốt hơn ở auto/txt; OCR được giữ làm phương án cuối.
    for mode in ("auto", "txt", "ocr"):
        output = run_dir / mode
        command = [sys.executable, "-B", "-m", "Extraction_pipeline.run_pipeline", str(pdf_path),
                   "--output", str(output), "--mode", mode, "--qwen-model", qwen_model.strip(),
                   "--qwen-endpoint", endpoint.strip()]
        try:
            completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
        except OSError as exc:
            raise gr.Error(f"Không khởi động được pipeline: {exc}") from exc
        details = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
        if completed.returncode:
            attempts.append((mode, details))
            if "MinerU question coverage incomplete:" in details and mode != "ocr":
                continue
            break
        file = output / "questions.json"
        if not file.is_file():
            attempts.append((mode, "Pipeline không tạo questions.json. " + details))
            break
        rows = load_questions(file)
        if not rows:
            attempts.append((mode, "Pipeline không trích xuất được câu hỏi. " + details))
            break
        for row in rows:
            if row.get("source_exam") == file.stem:
                row["source_exam"] = Path(pdf_path).stem
        eval_path = output / "eval_data.jsonl"
        eval_count = write_eval_jsonl(rows, eval_path, Path(pdf_path).stem)
        exams = exam_choices(rows)
        return rows, gr.update(choices=exams, value=exams[0][1]), (
            f"Đã trích xuất **{len(rows)} câu** bằng chế độ **{mode}**; "
            f"đã chuyển **{eval_count} câu của 1 đề** sang cấu trúc eval (`messages`, `ground_truth`). "
            "Hãy rà soát đề và đáp án trước khi dùng để đánh giá."
        ), str(eval_path)
    summary = "\n".join(f"- `{mode}`: {log.splitlines()[-1] if log else 'Không có log'}" for mode, log in attempts)
    last_log = attempts[-1][1] if attempts else "Không có log từ pipeline."
    return [], gr.update(choices=[], value=None), (
        "**Chưa thể trích xuất đủ câu hỏi từ PDF này.** Pipeline đã dừng trước khi test để tránh dùng đề thiếu.\n\n"
        f"{summary}\n\n<details><summary>Log lần thử cuối</summary>\n\n```text\n{last_log[-3500:]}\n```\n</details>"
    ), None


def import_json(file_path):
    if not file_path:
        raise gr.Error("Hãy chọn tệp .json hoặc .jsonl.")
    try:
        rows = load_questions(file_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise gr.Error(str(exc)) from exc
    if not rows:
        raise gr.Error("Tệp không có câu hỏi.")
    eval_path = Path("/content/gradio_pipeline_runs") / uuid.uuid4().hex / "eval_data.jsonl" if Path("/content").is_dir() else ROOT / "finetune" / "demo_runs" / uuid.uuid4().hex / "eval_data.jsonl"
    eval_count = write_eval_jsonl(rows, eval_path, Path(file_path).stem)
    exams = exam_choices(rows)
    return rows, gr.update(choices=exams, value=exams[0][1]), (
        f"Đã nạp **{len(rows)} câu** thuộc **{len(exams)} đề**; "
        f"**{eval_count} câu có đáp án** sẵn sàng chấm. Đã tạo bản dữ liệu theo cấu trúc eval."
    ), str(eval_path)


def show_question(index, rows):
    if index is None or not rows:
        return "", ""
    row = rows[int(index)]
    return question_text(row), f"Loại: {TYPE_LABELS.get(row.get('type'), '?')} | Chủ đề: {row.get('topic', '?')} | Mức độ: {row.get('cognitive_level', '?')}"


def select_exam(exam, rows):
    selected = exam_question_choices(rows, exam) if exam else []
    return gr.update(choices=selected, value=selected[0][1] if selected else None)


def resolve_model_source(model_name, model_source):
    if model_name == "M0":
        return BASE_MODEL_ID
    if model_name not in ("M1", "M1-Aug"):
        raise gr.Error(f"Cấu hình mô hình không hợp lệ: {model_name}")
    model_path = Path(str(model_source).strip()).expanduser()
    if not str(model_source).strip() or not model_path.is_dir():
        raise gr.Error(f"Không tìm thấy thư mục merged_model của {model_name}: {model_path}.")
    return str(model_path.resolve())


def load_model(model_name, model_source, gpu_fraction=None):
    """Keep the tokenizer and vLLM engine available for later Gradio requests."""
    model_key = resolve_model_source(model_name, model_source)
    if model_key in _model_cache:
        return model_key
    if _model_cache:
        raise gr.Error("Phiên này đã nạp một mô hình khác. Hãy khởi động lại Runtime trước khi đổi M0/M1-Aug.")
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM

    if not torch.cuda.is_available():
        raise gr.Error("Colab chưa bật GPU. Hãy chọn Runtime > Change runtime type > GPU.")
    capability = torch.cuda.get_device_capability()
    inference_dtype = "bfloat16" if capability[0] >= 8 else "float16"
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_gb = free_bytes / 1024**3
    fraction = gpu_fraction if gpu_fraction is not None else min(0.8, free_bytes / total_bytes - 0.05)
    if free_bytes < fraction * total_bytes + 512 * 1024**2:
        raise gr.Error(
            f"GPU chỉ còn {free_gb:.1f} GB VRAM trống; không đủ để nạp {model_name} "
            f"với gpu_memory_utilization={fraction:.2f}."
        )
    print(
        f"Loading {model_name} ({model_key}) on {torch.cuda.get_device_name()}: dtype={inference_dtype}, "
        f"free_vram={free_gb:.1f} GB, gpu_memory_utilization={fraction:.2f}",
        flush=True,
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_key, trust_remote_code=True)
        model = LLM(model=model_key, trust_remote_code=True, dtype=inference_dtype,
                    max_model_len=5120, gpu_memory_utilization=fraction,
                    enforce_eager=True, disable_log_stats=True)
        _model_cache[model_key] = (tokenizer, model)
    except Exception as exc:
        raise gr.Error(
            f"Không khởi tạo được {model_name} trên {torch.cuda.get_device_name()} "
            f"(compute {capability[0]}.{capability[1]}, {inference_dtype}, "
            f"VRAM trống {free_gb:.1f} GB): {exc}"
        ) from exc
    return model_key


def preload_model(model_name, model_source):
    """Load only the selected model before launching Gradio."""
    if len(_model_cache) > 1:
        raise gr.Error("Phiên hiện tại còn giữ nhiều mô hình. Hãy khởi động lại Runtime để chỉ nạp một mô hình.")
    model_key = load_model(model_name, model_source)
    print(f"Đã nạp sẵn {model_name} lên GPU; giao diện chỉ còn chờ suy luận khi chấm đề.", flush=True)
    return model_key


def solve_exam(exam, rows, model_name, model_source):
    selected = [row for row in rows if row.get("source_exam") == exam]
    if not selected:
        raise gr.Error("Hãy nạp dữ liệu và chọn một đề.")
    counts = {kind: sum(row["type"] == kind for row in selected) for kind in TYPE_LABELS}
    if counts != {"multiple_choice": 12, "true_false": 4, "short_answer": 6}:
        raise gr.Error(f"Đề chưa đủ 22 câu theo cấu trúc 12 trắc nghiệm, 4 đúng/sai, 6 trả lời ngắn. Hiện có: {counts}.")
    for row in selected:
        if parse_answer(reference_answer(row), row["type"]) is None:
            raise gr.Error(f"Câu {row.get('id', '?')} thiếu đáp án tham chiếu hợp lệ. Hãy rà soát tệp dữ liệu.")
    from vllm import SamplingParams

    model_key = load_model(model_name, model_source)
    tokenizer, model = _model_cache[model_key]
    prompts = [tokenizer.apply_chat_template(model_messages(row), tokenize=False, add_generation_prompt=True)
               for row in selected]
    max_tokens = M0_DEMO_MAX_TOKENS if model_name == "M0" else STANDARD_MAX_TOKENS
    outputs = model.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens))
    results = []
    for row, generated in zip(selected, outputs):
        results.append({"id": row.get("id"), "source_exam": exam, "type": row["type"],
                        **score_result(row, generated.outputs[0].text)})
    total = round(sum(item["points"] for item in results), 2)
    correct = sum(item["correct"] for item in results)
    report_bytes = json.dumps({"source_exam": exam, "model_name": model_name,
                               "model_source": model_key, "generation_max_tokens": max_tokens,
                               "score": total, "max_score": 10,
                               "correct_questions": correct, "results": results},
                              ensure_ascii=False, indent=2).encode("utf-8")
    download_data = {"base64": base64.b64encode(report_bytes).decode("ascii"),
                     "filename": "exam_results.json"}
    return render_exam_results(results, total, correct, model_name), download_data


def launch_demo(model_name="M1-Aug", model_source="", share=False):
    if model_name == "M1":
        model_name = "M1-Aug"
    # Tự nhận đường dẫn mới nếu notebook trên Colab vẫn đang giữ tên thư mục M1_Clean cũ.
    old_model_path = Path(str(model_source).strip())
    if model_name == "M1-Aug" and model_source and not old_model_path.is_dir():
        corrected_path = Path(str(old_model_path).replace(
            "M1_Clean_Qwen25_3B_LoRA_BF16", "M1_Qwen25_3B_LoRA_BF16"))
        if corrected_path != old_model_path and corrected_path.is_dir():
            model_source = str(corrected_path)
    model_source = resolve_model_source(model_name, model_source)
    with gr.Blocks(title="Thử nghiệm giải Toán THPT") as demo:
        gr.HTML("""<header id="app-header">
          <p class="eyebrow">Math reasoning lab · THPT Việt Nam</p>
          <h1>Thử nghiệm mô hình giải Toán</h1>
          <p>Trích xuất hoặc tải dữ liệu · giải và chấm toàn bộ đề thi</p>
        </header>""")
        rows = gr.State([])
        with gr.Row(elem_id="workspace"):
            with gr.Column(scale=5, elem_id="source-panel"):
                gr.HTML('<div class="section-title"><strong>01 · Nguồn đề thi</strong><span>INPUT</span></div>')
                with gr.Tab("Tải PDF mới"):
                    pdf = gr.File(label="Đề Toán PDF", file_types=[".pdf"], type="filepath")
                    with gr.Accordion("Cấu hình trích xuất", open=False):
                        qwen = gr.Textbox(label="Model trên Ollama", value="qwen3.5:4b")
                        endpoint = gr.Textbox(label="Ollama endpoint", value="http://127.0.0.1:11434")
                    extract = gr.Button("Trích xuất câu hỏi", elem_id="extract-btn")
                with gr.Tab("Tải dữ liệu đã có"):
                    json_file = gr.File(label="Dữ liệu câu hỏi hoặc dữ liệu eval (JSON/JSONL)", file_types=[".json", ".jsonl"], type="filepath")
                    import_button = gr.Button("Nạp để chấm, bỏ qua trích xuất", elem_id="import-btn")
                status = gr.Markdown("Chưa nạp dữ liệu.", elem_id="status-box")
                eval_file = gr.File(label="Tải dữ liệu đã định dạng theo cấu trúc eval", interactive=False)
                gr.HTML('<div class="section-title"><strong>02 · Câu hỏi</strong><span>REVIEW</span></div>')
                exam = gr.Dropdown(label="Chọn mã đề để chấm", choices=[])
                selection = gr.Dropdown(label="Chọn câu hỏi", choices=[])
                meta = gr.Textbox(label="Thông tin câu hỏi", interactive=False)
                question = gr.Textbox(label="Nội dung đề bài", lines=12, interactive=False, elem_id="question-view")
            with gr.Column(scale=6, elem_id="result-panel"):
                gr.HTML('<div class="section-title"><strong>03 · Mô hình & kết quả</strong><span>INFERENCE</span></div>')
                gr.Markdown(f"**Cấu hình đang kiểm tra: {model_name}**")
                model_dir = gr.Textbox(label="Nguồn mô hình (ID M0 hoặc thư mục merged_model)",
                                       value=model_source, interactive=False)
                selected_model = gr.State(model_name)
                solve_button = gr.Button("Giải và chấm toàn bộ đề", variant="primary", elem_id="solve-btn")
                results_view = gr.HTML('<div class="exam-summary"><p>Chưa chấm đề.</p></div>',
                                       apply_default_css=False)
                download_view = gr.HTML(
                    value={},
                    html_template="""<div class="exam-download">
                      <button class="export-json" ${value?.base64 ? '' : 'disabled'}>Tải báo cáo và lời giải JSON</button>
                      <p>${value?.base64 ? 'Bấm nút để tải báo cáo về máy.' : 'Chấm xong đề để tải báo cáo.'}</p>
                    </div>""",
                    js_on_load="""
                      element.addEventListener('click', (event) => {
                        const button = event.target.closest('.export-json');
                        if (!button || !props.value?.base64) return;
                        const bytes = Uint8Array.from(atob(props.value.base64), c => c.charCodeAt(0));
                        const blob = new Blob([bytes], {type: 'application/json;charset=utf-8'});
                        const url = URL.createObjectURL(blob);
                        const link = document.createElement('a');
                        link.href = url;
                        link.download = props.value.filename || 'exam_results.json';
                        document.body.appendChild(link);
                        link.click();
                        link.remove();
                        setTimeout(() => URL.revokeObjectURL(url), 1000);
                      });
                    """,
                    apply_default_css=False,
                )
                gr.Markdown("Điểm được tính theo đáp án trong tệp trích xuất. Hãy rà soát nguồn PDF trước khi dùng kết quả.", elem_id="reference-note")

        extract.click(run_pipeline, [pdf, qwen, endpoint], [rows, exam, status, eval_file]).then(select_exam, [exam, rows], [selection])
        import_button.click(import_json, [json_file], [rows, exam, status, eval_file]).then(select_exam, [exam, rows], [selection])
        exam.change(select_exam, [exam, rows], [selection])
        selection.change(show_question, [selection, rows], [question, meta])
        def solve_with_status(exam_name, exam_rows, name, source):
            yield (
                f'<div class="exam-summary"><strong>Đang giải và chấm đề...</strong>'
                f'<p>Mô hình {html.escape(name)} đang xử lý, vui lòng chờ.</p></div>',
                {},
            )
            result_html, download_data = solve_exam(exam_name, exam_rows, name, source)
            yield result_html, download_data

        solve_button.click(solve_with_status, [exam, rows, selected_model, model_dir],
                           [results_view, download_view], show_progress="hidden")
    demo.queue().launch(share=share, show_error=True, debug=False, theme=gr.themes.Soft(), css=DEMO_CSS)
    return demo
