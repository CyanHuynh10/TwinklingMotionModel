# TwinklingMotionModel

Dự án môn Machine Learning xây dựng mô hình nhận diện từ vựng ngôn ngữ ký hiệu tiếng Việt để tích hợp với TwinklingMotion. Phạm vi dự kiến gồm 10–20 lớp, mỗi video chứa một từ vựng. Phase 01 thiết lập môi trường Python và công cụ notebook.

## Môi trường local

Dùng Python 3.14.5 trên Windows. Mở PowerShell tại thư mục dự án và chạy các lệnh sau.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Giữ video, dữ liệu, mô hình xuất và môi trường ảo trên máy local.
