"""
Module đo lường mức độ xé vụn (fragmentation) của công thức toán học trong văn bản lời giải.
Chuẩn hóa theo kế hoạch cải tiến Extraction Pipeline (Vòng 7A).
"""

from typing import Dict, List, Tuple, Any

VALID_LABELS = {
    'a)', 'b)', 'c)', 'd)',
    'A.', 'B.', 'C.', 'D.',
    'a.', 'b.', 'c.', 'd.'
}

VALID_UNITS = {
    'm', 'cm', 'dm', 'km', 'kg', 'g', 'h', 's', 'p', 'kW', 'ha', 'l'
}

def is_math_micro_fragment(line: str) -> bool:
    """
    Kiểm tra xem một dòng có phải là dòng toán cực ngắn (micro-fragment) hay không.
    Quy tắc:
    1. Độ dài sau khi strip khoảng trắng từ 1 đến 2 ký tự (1 <= len <= 2).
    2. Không phải là nhãn phương án / mệnh đề hợp lệ (ví dụ: 'a)', 'B.').
    3. Không phải là ký hiệu đơn vị đo lường đơn lẻ hợp lệ (ví dụ: 'm', 'km', 'kg').
    """
    s = line.strip()
    if not (1 <= len(s) <= 2):
        return False
    if s in VALID_LABELS or s in VALID_UNITS:
        return False
    return True


def measure_fragmented_math_lines(text: str) -> Dict[str, Any]:
    """
    Đo lường số dòng và các cụm toán bị xé vụn trên chuỗi văn bản lời giải.
    
    Trả về dict gồm:
    - total_lines: tổng số dòng
    - micro_lines_count: tổng số dòng 1-2 ký tự (đã loại nhãn và đơn vị)
    - micro_lines: danh sách tuple (line_no, line_content)
    - clusters_count: số lượng cụm phân mảnh liên tiếp (>= 2 dòng micro-fragment liền nhau)
    - consecutive_fragment_lines_count: tổng số dòng nằm trong các cụm liên tiếp
    - clusters: chi tiết các cụm
    """
    if not text:
        return {
            'total_lines': 0,
            'micro_lines_count': 0,
            'micro_lines': [],
            'clusters_count': 0,
            'consecutive_fragment_lines_count': 0,
            'clusters': []
        }
        
    lines = [l.strip() for l in text.split('\n')]
    
    micro_lines: List[Tuple[int, str]] = []
    clusters: List[List[Tuple[int, str]]] = []
    current_cluster: List[Tuple[int, str]] = []
    
    for idx, l in enumerate(lines):
        line_num = idx + 1
        if is_math_micro_fragment(l):
            micro_lines.append((line_num, l))
            current_cluster.append((line_num, l))
        else:
            if len(current_cluster) >= 2:
                clusters.append(current_cluster)
            current_cluster = []
            
    if len(current_cluster) >= 2:
        clusters.append(current_cluster)
        
    consecutive_count = sum(len(c) for c in clusters)
    
    return {
        'total_lines': len(lines),
        'micro_lines_count': len(micro_lines),
        'micro_lines': micro_lines,
        'clusters_count': len(clusters),
        'consecutive_fragment_lines_count': consecutive_count,
        'clusters': clusters
    }
