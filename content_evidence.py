"""Source-visible metadata evidence and cross-field consistency diagnostics."""
import re
from .vietnamese_corrector import fold_vietnamese

# Domain definitions apply to every document, not question IDs or answers.
TOPIC_DEFINITIONS = {
 'Logic, sơ đồ cây': 'Mệnh đề logic, phép suy luận hoặc sơ đồ cây; không phải nhãn mặc định.',
 'Hàm số mũ, logarit': 'Lũy thừa, hàm mũ, logarit và các phương trình tương ứng.',
 'Hình học không gian': 'Quan hệ hình học, góc, khoảng cách trong không gian.',
 'Cấp số cộng, cấp số nhân': 'Dãy số có công sai hoặc công bội.',
 'Các số đặc trưng của mẫu số liệu ghép nhóm': 'Bảng tần số, phân vị, trung bình, phương sai của mẫu.',
 'Ứng dụng đạo hàm khảo sát hàm số': 'Đạo hàm, cực trị, tiệm cận, đồ thị và tối ưu hàm số.',
 'Nguyên hàm và tích phân': 'Nguyên hàm, tích phân, diện tích và thể tích qua tích phân.',
 'Vecto trong không gian': 'Các phép toán và tính chất vectơ.',
 'Phương pháp tọa độ trong không gian': 'Điểm, đường thẳng, mặt phẳng, mặt cầu trong hệ tọa độ ba chiều; không phải mọi bài có đồ thị hoặc tọa độ.',
 'Xác suất có điều kiện': 'Xác suất dưới điều kiện, Bayes, xác suất toàn phần.',
 'Xác suất': 'Biến cố và xác suất.',
 'Lượng giác': 'Hàm lượng giác và phương trình lượng giác.',
 'Hệ phương trình bậc nhất nhiều ẩn': 'Hệ tuyến tính và mô hình nhiều ẩn.',
}

def explicit_topic(stem):
    text = fold_vietnamese(stem)
    matches = set()
    rules = [
      (r'\\int(?![a-z])|tich phan|nguyen ham', 'Nguyên hàm và tích phân'),
      (r'cap so cong|cap so nhan', 'Cấp số cộng, cấp số nhân'),
      (r'tu phan vi|trung vi|mau so lieu', 'Các số đặc trưng của mẫu số liệu ghép nhóm'),
      (r'tiem can|bang bien thien', 'Ứng dụng đạo hàm khảo sát hàm số'),
      (r'\blog\b|\\log\b|logarit', 'Hàm số mũ, logarit'),
    ]
    for pattern, topic in rules:
        if re.search(pattern,text): matches.add(topic)
    if 'phuong trinh' in text and re.search(r'\b(?:cos|sin|tan|cot)\b',text):
        matches.add('Lượng giác')
    return next(iter(matches)) if len(matches)==1 else None

def topic_from_question(question):
    """Use the mathematical setting before incidental solution techniques."""
    stem = question.get('question', '')
    text = fold_vietnamese(stem)
    solution = question.get('solution', '')
    if re.search(r'\boxyz\b', text) and (
            re.search(r'\b[xyz]\s*(?:\^|[+\-=])', text) or
            re.search(r'\([^()]*;[^()]*;[^()]*\)', text)):
        return 'Phương pháp tọa độ trong không gian'
    # An area/volume task whose supplied solution integrates is an application
    # of integration, even when it also solves a linear system for coefficients.
    if (re.search(r'dien tich|the tich|tron xoay|be boi', text) and
            re.search(r'\\int(?![a-z])', solution)):
        return 'Nguyên hàm và tích phân'
    return explicit_topic(stem)


def direct_reading_bloom(question):
    """Only bound a narrow direct graph-reading task, not every graph problem."""
    text = fold_vietnamese(question.get('question', ''))
    solution = fold_vietnamese(question.get('solution', ''))
    if question.get('type') == 'multiple_choice':
        # Narrow operation patterns, independent of source, IDs and values.
        complex_task = re.search(r'tham so|toi da|nho nhat|lon nhat|bao nhieu|dieu kien|tren khoang', text)
        if not complex_task:
            if ('phuong trinh tham so' in text and 'di qua' in text
                    and 'vecto chi phuong' in text and len(text) < 400):
                return 'Nhận biết'
            if ('bieu thuc' in text and text.count('log') == 1
                    and not re.search(r'\\frac|\^', text) and len(text) < 180):
                return 'Nhận biết'
            if (re.search(r'phuong trinh\s+(?:sin|cos)\s*[a-z]\s*=\s*(?:-?1|0)\b', text)
                    and len(text) < 100):
                return 'Nhận biết'
        if 'do thi' in text and 'ham so nao' in text and not complex_task:
            return 'Thông hiểu'
    if (question.get('type') == 'multiple_choice' and 'bang bien thien' in text
            and re.search(r'diem cuc dai|diem cuc tieu', text)
            and 'dua vao bang bien thien' in solution
            and not re.search(r'\\(?:frac|int|sum)|tham so|bao nhieu|tong|hieu', text + solution)):
        return 'Thông hiểu'
    return None


def cross_field_issues(question):
    stem, solution = question.get('question',''), question.get('solution','')
    native = question.get('provenance', {}).get('native_solution_reference', '')
    issues = []
    # Flag new numeric givens in prose; derived equations are deliberately excluded.
    numbers = set(re.findall(r'\d+(?:[.,]\d+)?',stem))
    for sentence in re.split(r'[\n;]',solution):
        folded = fold_vietnamese(sentence)
        if re.search(r'khong (?:duoc )?vuot qua|khong qua|it nhat|toi da',folded):
            prose = re.sub(r'\$.*?\$', '',sentence)
            added = set(re.findall(r'\d+(?:[.,]\d+)?',prose)) - numbers
            if added and not added.issubset(set(re.findall(r'\d+(?:[.,]\d+)?', native))):
                issues.append('solution_unverified_numeric_constraint')
    if solution and fold_vietnamese(stem).strip() in fold_vietnamese(solution):
        issues.append('solution_repeats_stem')
    if (not native and re.search(r'the tich[^\n]{0,100}m\s*\}\s*\^\{?2',fold_vietnamese(solution))):
        issues.append('solution_volume_area_unit_conflict')
    return sorted(set(issues))
