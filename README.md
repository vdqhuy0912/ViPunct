# ViPunct

Mô hình PyTorch dự đoán dấu chấm, dấu phẩy hoặc không dấu sau từng tiếng. Cấu hình [Small](configs/small.yaml) dùng Transformer hai chiều 4 lớp và phân loại ranh giới giữa hai tiếng. Xem [kế hoạch](PLAN.md).

## Các phiên bản mô hình

ViPunct-Small có checkpoint baseline. ViPunct-Medium có cấu hình huấn luyện. ViPunct-Large là hướng mở rộng dự kiến. Các phiên bản có thể dùng chung tokenizer, mã huấn luyện và công cụ đánh giá. Mỗi kích thước dùng một tệp YAML trong [configs](configs/) và một thư mục checkpoint riêng.

## Huấn luyện trên server

Sau khi clone, [tạo lại corpus](data/README.md) hoặc chép tệp corpus.jsonl vào data/wiki_vi/. Bộ mẫu nhỏ trong repo đủ cho các lệnh chạy thử bên dưới.

Xem [SERVER.md](SERVER.md) để chạy train.sh, theo dõi TensorBoard và resume. Mỗi lần train mới dùng một thư mục đầu ra riêng.

## Chạy thử từ thư mục dự án

Cần uv. Phiên bản Python được ghim trong .python-version.

```sh
uv sync --locked
uv run pytest -q
uv run vipunct train --epochs 60
uv run vipunct predict "Nếu trời mưa. tôi sẽ, ở nhà"
uv run vipunct export
uv run vipunct predict --backend int8 "Nếu trời mưa. tôi sẽ, ở nhà"
uv run vipunct evaluate --backend fp32 --split dev
uv run vipunct evaluate --backend int8 --split dev
uv run vipunct benchmark --backend int8 --runs 100 --warmup 10
```

Mặc định lưu model.pt, meta.json, model.onnx và model.int8.onnx trong artifacts/demo. Hãy dùng cùng `--out` cho các lệnh của một lần thử và xuất lại ONNX sau mỗi lần huấn luyện. Lệnh export đối chiếu logits PyTorch với ONNX FP32 ở ba độ dài trước khi lượng tử hóa động MatMul. Embedding vẫn ở FP32.

## Bộ dữ liệu Wikipedia tiếng Việt

Xem [nguồn, thống kê và cách tái tạo](data/README.md). Dùng `--data data/wiki_vi/corpus.jsonl --out artifacts/wiki_small` khi train và evaluate, giữ seed mặc định 42. Các lệnh chạy thử ở trên vẫn dùng bộ mẫu nhỏ.

## Thay dữ liệu mẫu

Mỗi dòng JSONL chứa một đoạn văn bản sạch. Các đoạn cùng tài liệu dùng chung doc_id dạng chuỗi.

```json
{"doc_id":"bai-001","source":"demo","text":"Nếu trời mưa, tôi sẽ ở nhà."}
```

```sh
uv run vipunct train --data data/corpus.jsonl --out artifacts/run1 --epochs 30 --batch-size 16
uv run vipunct evaluate --data data/corpus.jsonl --out artifacts/run1 --split dev
```

Dùng tối thiểu ba tài liệu khác nhau. Bộ đọc loại trùng theo chuỗi tiếng đã chuẩn hóa, chia theo tài liệu với seed 42, dành khoảng 10% mỗi tập dev và test (ít nhất một tài liệu mỗi tập). Từ vựng chỉ học trên train. Giữ nguyên tệp dữ liệu giữa train và evaluate. Dữ liệu hiện được xử lý trong RAM trên CPU.

Mỗi epoch chọn ngẫu nhiên một biến thể cho từng đoạn theo configs/small.yaml. Mặc định xóa hết dấu chiếm 30%. Bảy biến thể còn lại mỗi loại chiếm 10%, gồm xóa một phần, chèn, đổi loại, giữ nguyên, dịch dấu 1–3 tiếng, kết hợp nhiều lỗi và cắt đoạn giữa câu rồi xóa dấu. Các phép biến đổi chỉ thực hiện khi có vị trí phù hợp.

Evaluate chạy cả tám trường hợp với seed cố định và so sánh với giữ nguyên đầu vào. Macro-F1 lấy trung bình F1 hai dấu, lớp vắng mặt tính 0. Chọn checkpoint theo trung bình macro-F1 trên tám trường hợp ở dev. Kết quả trung bình này không so sánh trực tiếp với báo cáo cũ dùng năm chế độ. Chỉ dùng test để đánh giá cuối.

## Phạm vi

- Bộ mẫu 12 đoạn tự soạn dùng để thử luồng xử lý. Checkpoint demo có thể thêm hoặc xóa dấu sai trên câu mới. Đã thử trên một phần nhỏ Wikipedia, chưa huấn luyện toàn bộ corpus hoặc hỗ trợ cặp đầu vào lỗi được gán nhãn thủ công.
- Không tự viết hoa. Giữ nguyên vị trí có dấu khác, ngoặc hoặc chuỗi dấu phức tạp. Nhận diện số, URL, email và một số viết tắt bằng biểu thức chính quy. Khi xóa dấu giữa hai tiếng viết liền, thêm khoảng trắng để tránh dính tiếng.
- Benchmark mặc định đo 100 lượt làm nóng và 1.000 lượt tính thời gian cho mỗi độ dài, batch 1, 2 luồng CPU. Đo từ chuỗi đến chuỗi với session đã nạp, dùng câu tổng hợp lặp lại. Bộ nhớ đỉnh của tiến trình tính theo byte trên macOS và KiB trên Linux.
