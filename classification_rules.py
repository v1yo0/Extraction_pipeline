"""Research taxonomy from 'Các bảng quy định về topc và cognitive_level.docx'.

Topic describes the main mathematical subject. Cognitive level describes the
work required by the question, not keywords, operation count, or exam position.
"""

TOPIC_DEFINITIONS = {
    'Mệnh đề và tập hợp': 'Mệnh đề, tập hợp, phép toán tập hợp và điều kiện logic.',
    'Hàm số và đồ thị': 'Hàm bậc nhất, bậc hai, parabol và đồ thị không cần đạo hàm.',
    'Phương trình và bất phương trình đại số': 'Phương trình, bất phương trình đại số và điều kiện nghiệm không thuộc chuyên đề cụ thể khác.',
    'Hệ phương trình bậc nhất nhiều ẩn': 'Lập và giải hệ phương trình bậc nhất nhiều ẩn.',
    'Hệ bất phương trình bậc nhất hai ẩn': 'Hệ bất phương trình bậc nhất hai ẩn và miền nghiệm.',
    'Quy hoạch tuyến tính': 'Tối ưu hàm mục tiêu tuyến tính dưới các ràng buộc tuyến tính.',
    'Lượng giác': 'Góc, công thức, hàm số và phương trình lượng giác.',
    'Cấp số cộng, cấp số nhân': 'Dãy số, số hạng và tổng của cấp số cộng hoặc cấp số nhân.',
    'Giới hạn và tính liên tục': 'Giới hạn dãy số, giới hạn hàm số và tính liên tục.',
    'Hàm số mũ, logarit': 'Hàm mũ, logarit, phương trình hoặc bất phương trình mũ–logarit và tăng trưởng mũ.',
    'Đạo hàm và ứng dụng khảo sát hàm số': 'Đạo hàm, đơn điệu, cực trị, giá trị lớn nhất/nhỏ nhất, tiệm cận, bảng biến thiên và tối ưu bằng đạo hàm.',
    'Nguyên hàm và tích phân': 'Nguyên hàm, tích phân, diện tích, thể tích khối tròn xoay và đại lượng tích lũy bằng tích phân.',
    'Hình học phẳng và đo lường': 'Hệ thức lượng tam giác, đường tròn và tính toán hình học phẳng.',
    'Vectơ trong mặt phẳng': 'Phép toán vectơ phẳng, tích vô hướng và biểu diễn vectơ phẳng.',
    'Phương pháp tọa độ trong mặt phẳng': 'Phương trình đường thẳng, đường tròn, conic và tọa độ Oxy.',
    'Hình học không gian': 'Hình chóp, lăng trụ, hình hộp, quan hệ không gian, góc, khoảng cách và thể tích.',
    'Vectơ trong không gian': 'Vectơ không gian, phép toán vectơ và tọa độ vectơ.',
    'Phương pháp tọa độ trong không gian': 'Hệ Oxyz, phương trình mặt phẳng, đường thẳng, mặt cầu, góc và khoảng cách bằng tọa độ.',
    'Thống kê mô tả': 'Đọc và phân tích số liệu chưa ghép nhóm, các đại lượng thống kê mô tả.',
    'Các số đặc trưng của mẫu số liệu ghép nhóm': 'Trung bình, trung vị, tứ phân vị, mốt và đặc trưng của mẫu số liệu ghép nhóm.',
    'Quy tắc đếm và tổ hợp': 'Đếm, hoán vị, chỉnh hợp, tổ hợp, chọn và sắp xếp.',
    'Xác suất': 'Xác suất thông thường, biến cố hợp/giao, độc lập và quy tắc không điều kiện.',
    'Xác suất có điều kiện': 'Xác suất khi biết biến cố, xác suất toàn phần và Bayes.',
    'Lý thuyết đồ thị': 'Đỉnh, cạnh, đường đi Euler/Hamilton và mạng lưới đồ thị.',
}

COGNITIVE_LEVEL_RULES = {
    'Nhận biết': 'Nhớ hoặc nhận diện khái niệm/tính chất/công thức; thay trực tiếp dữ kiện vào công thức cơ bản; đọc trực tiếp dữ kiện rõ trên bảng, đồ thị hoặc hình.',
    'Thông hiểu': 'Giải thích tính chất trong tình huống quen thuộc; biến đổi biểu thức hoặc kết hợp quan hệ quen thuộc; diễn giải và liên hệ dữ kiện từ bảng, đồ thị, bảng biến thiên.',
    'Vận dụng': 'Chọn và dùng kiến thức trong bối cảnh cụ thể với phương pháp quen thuộc; lập mô hình từ dữ kiện thực tế; phối hợp kiến thức và nhiều bước lập luận.',
    'Vận dụng cao': 'Xây dựng chiến lược không trực tiếp cho tình huống lạ; xử lý nhiều ràng buộc hoặc trường hợp đặc biệt; phát hiện cấu trúc ẩn trong tối ưu, đếm, xác suất hoặc hình học.',
}
