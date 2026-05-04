1. Giới thiệu đề tài
Bối cảnh

Tiểu đường (Diabetes Mellitus) là một trong những bệnh mãn tính phổ biến nhất trên thế giới, đặc biệt đang gia tăng nhanh tại các quốc gia đang phát triển như Việt Nam. Bệnh xảy ra khi cơ thể không thể sản xuất đủ insulin hoặc không sử dụng insulin hiệu quả, dẫn đến tăng đường huyết kéo dài.

Nếu không được phát hiện và kiểm soát kịp thời, tiểu đường có thể gây ra nhiều biến chứng nghiêm trọng như bệnh tim mạch, suy thận, tổn thương thần kinh và mù lòa. Tuy nhiên, trong giai đoạn đầu, bệnh thường tiến triển âm thầm và khó nhận biết.

Do đó, việc ứng dụng khai phá dữ liệu và học máy để dự đoán sớm nguy cơ mắc tiểu đường dựa trên các chỉ số sức khỏe là một hướng tiếp cận quan trọng, giúp hỗ trợ sàng lọc và phòng ngừa bệnh hiệu quả.

Mục tiêu

Nghiên cứu này hướng đến xây dựng một hệ thống phân tích dữ liệu nhằm:

Tiền xử lý dữ liệu y tế (xử lý dữ liệu thiếu, ngoại lệ, chuẩn hóa),
Phân tích và lựa chọn các đặc trưng quan trọng (feature selection),
Phân cụm người dùng theo nhóm nguy cơ (risk groups),
Xây dựng mô hình dự đoán khả năng mắc tiểu đường,
So sánh hiệu quả các mô hình học máy (Logistic Regression, SVM, Random Forest, XGBoost,...),
Đảm bảo mô hình có khả năng giải thích (ví dụ: sử dụng SHAP hoặc feature importance),
Đề xuất khả năng cập nhật mô hình khi có dữ liệu mới.

Dữ liệu có thể sử dụng từ các nguồn công khai như Pima Indians Diabetes Dataset (Kaggle/UCI) hoặc các bộ dữ liệu tương tự.

Câu hỏi nghiên cứu

Nghiên cứu tập trung trả lời các câu hỏi chính sau:

Những yếu tố nào (BMI, glucose, tuổi, huyết áp, insulin,…) ảnh hưởng mạnh nhất đến nguy cơ mắc tiểu đường?
Có thể phân nhóm người dùng thành các cụm nguy cơ cao – trung bình – thấp dựa trên dữ liệu sức khỏe hay không?
Mô hình học máy nào cho kết quả dự đoán chính xác nhất trên tập dữ liệu này?
Làm thế nào để giải thích kết quả dự đoán nhằm hỗ trợ người dùng và bác sĩ hiểu rõ nguy cơ bệnh?