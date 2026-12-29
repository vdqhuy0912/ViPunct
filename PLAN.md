# Kế hoạch triển khai ViPunct-Small

Đã chạy thử pipeline trên dữ liệu mẫu. Xem [hướng dẫn](README.md) và [kết quả](BENCHMARK.md).

## Mục tiêu và cách nghiệm thu

Khôi phục dấu chấm, dấu phẩy bị thiếu và sửa dấu thừa hoặc sai loại trong văn bản tiếng Việt. Mỗi lần chạy mô hình dự đoán một nhãn sau mỗi tiếng, kể cả tiếng cuối. Giữ nguyên từ, chữ hoa, dấu tiếng Việt và các ký tự ngoài phạm vi chỉnh sửa.

| Đầu vào | Đầu ra mong muốn |
|---|---|
| Hôm nay trời đẹp tôi đi bộ | Hôm nay trời đẹp. tôi đi bộ. |
| Nếu trời mưa. tôi sẽ, ở nhà | Nếu trời mưa, tôi sẽ ở nhà. |
| Giá là 3,5 triệu đồng. | Giá là 3,5 triệu đồng. |

Ví dụ đầu giữ nguyên chữ thường sau dấu chấm. Viết hoa tự động nằm ngoài phạm vi phiên bản đầu.

- Tốc độ theo đề xuất trong chat là **P99 dưới 100 ms** trên CPU. Đề xuất đo cho từng nhóm đầu vào tối đa 256 tiếng, batch 1, mô hình đã nạp. Báo cáo riêng thời gian khởi động và thời gian cho toàn bộ đoạn dài. Mức 10–50 ms trong chat chỉ là ước tính.
- Chất lượng đo riêng cho khôi phục và sửa lỗi. Báo cáo precision, recall, F1 từng dấu, macro-F1 trung bình hai dấu, tỷ lệ sửa sai trên văn bản sạch và số lần làm đổi nội dung được bảo vệ. Không tính NONE vào macro-F1.
- Cần xác định CPU đích, loại văn bản ưu tiên, nguồn dữ liệu được phép dùng và ngưỡng chất lượng trước khi nghiệm thu. Có thể bắt đầu kiểm thử bằng ví dụ tự soạn.

## Kiến trúc thử nghiệm đầu tiên

| Thành phần | Cấu hình từ đoạn chat |
|---|---|
| Tokenizer | Tách theo tiếng, từ vựng 16.000 mục, tối đa 256 vị trí |
| Embedding | Cộng ba vector 192 chiều cho tiếng, vị trí và dấu hiện có sau tiếng |
| Encoder | Transformer hai chiều Pre-LN, 4 lớp, 4 head, hidden 192, FFN 768, GELU, dropout 0,1 |
| Gap classification | Ghép hai vector kề nhau, Linear 384 → 128, GELU, Linear 128 → 3. Dùng vector học được ở cuối chuỗi thật |
| Nhãn | NONE, COMMA, PERIOD tương ứng không dấu, dấu phẩy, dấu chấm |
| Huấn luyện | PyTorch, AdamW, learning rate 0,0003, weighted cross-entropy, trọng số thử nghiệm 1/3/3, bỏ qua nhãn -100 |
| Triển khai | Khoảng 5 triệu tham số, ONNX Runtime trên CPU, so sánh FP32 và INT8 |

## Thứ tự thực hiện

### 1. Dựng dự án và kiểm thử quy tắc văn bản

- [x] Tạo pyproject.toml, configs/small.yaml, src/vipunct/ và tests/.
- [x] Viết tokenizer trả về tiếng, vị trí trong chuỗi gốc, dấu hiện có và cờ cho phép sửa. Chuẩn hóa Unicode trên bản dùng để tra từ vựng. Dựng lại kết quả từ chuỗi gốc.
- [x] Bảo vệ số thập phân, số phân nhóm, ngày tháng, viết tắt, URL, email, dấu ba chấm và dấu khác như ? hoặc !. Kiểm thử câu rỗng, xuống dòng, ngoặc kép, dấu liền nhau và tiếng cuối.
- [x] Chia đoạn dài bằng cửa sổ 256 tiếng. Thử chồng lấn 64 tiếng, lấy dự đoán có nhiều ngữ cảnh nhất cho mỗi vị trí. Chỉ xử lý kết thúc đoạn thật như cuối văn bản khi ghép kết quả.

**Điều kiện hoàn thành** — Gắn lại nhãn gốc phải khôi phục nguyên văn. Mỗi vị trí chỉ được xử lý một lần, kể cả tại biên 255, 256 và 257 tiếng.

### 2. Chuẩn bị dữ liệu và bộ đánh giá

- [ ] Lưu JSONL gồm doc_id, source, text sạch. Nếu có cặp lỗi thực tế, thêm input_text và kiểm tra hai bên có cùng chuỗi tiếng. Tách riêng các cặp thay đổi từ.
- [x] Loại trùng, chia train/dev/test theo tài liệu trước khi tạo cửa sổ và gây nhiễu. Chỉ xây từ vựng từ train. Báo cáo tỷ lệ ngoài từ vựng và phân bố nhãn.
- [x] Sinh nhãn đích từ bản sạch. Sinh đầu vào theo tỷ lệ đề xuất trong chat gồm 40% xóa hết, 15% xóa một phần, 15% chèn sai, 15% đổi loại và 15% giữ nguyên. Chỉ lấy embedding dấu từ đầu vào sau gây nhiễu.
- [ ] Cố định bộ đánh giá theo từng loại lỗi. Bổ sung mẫu thực tế được rà soát thủ công, đặc biệt các vị trí có nhiều cách đặt dấu hợp lý. Đo mốc tham chiếu khi giữ nguyên đầu vào.

**Điều kiện hoàn thành** — Có thể tái tạo bộ dữ liệu bằng seed và danh sách tài liệu. Kiểm tra không trùng tài liệu giữa các tập và không lộ dấu đích qua đặc trưng đầu vào.

### 3. Chạy thử toàn bộ quy trình trên dữ liệu nhỏ

- [x] Cài đặt mô hình, mask padding và vị trí được bảo vệ. Kiểm tra logits có dạng [batch, length, 3] và kết quả không đổi khi thêm padding ở chế độ đánh giá.
- [x] Viết lệnh train, evaluate và predict. Lưu checkpoint kèm cấu hình, từ vựng và ánh xạ nhãn.
- [x] Thử học thuộc một tập nhỏ không mâu thuẫn có đủ ba nhãn. Kiểm tra nạp lại checkpoint và chạy từ văn bản đầu vào tới văn bản đầu ra.
- [x] Xuất ONNX sớm với chiều dài động, so sánh logits FP32 với PyTorch và đo sơ bộ trên CPU trước khi huấn luyện lớn.

**Điều kiện hoàn thành** — Chạy được cả hai tác vụ qua CLI, các kiểm thử đều đạt. Kết quả tập nhỏ chỉ dùng để phát hiện lỗi triển khai.

### 4. Huấn luyện và chọn mô hình

- [ ] Huấn luyện cấu hình Small. So sánh với cùng encoder dùng đầu phân loại từng tiếng và phiên bản bỏ embedding dấu để đo đóng góp của từng thành phần.
- [ ] Dùng cùng dữ liệu và ngân sách huấn luyện. Chọn checkpoint trên dev, xem riêng lỗi thêm dấu quá mức, nhầm chấm với phẩy và lỗi biên cửa sổ.
- [ ] Nếu sửa quá nhiều trên câu sạch, thử giảm trọng số hai dấu hoặc điều chỉnh ngưỡng trên dev. Chốt cấu hình trước khi đo test.

**Điều kiện hoàn thành** — Có bảng điểm theo tác vụ, ví dụ lỗi và lý do chọn checkpoint. Ghi rõ nếu chỉ có đánh giá trên lỗi tổng hợp.

### 5. Đo tốc độ và đóng gói

- [ ] Xuất ONNX FP32 và lượng tử hóa động INT8 các phép toán được hỗ trợ. Đo dung lượng tệp thực tế và chênh lệch F1, kiểm tra riêng các vị trí đổi nhãn.
- [x] Dùng lại session, chạy đúng chiều dài đầu vào, dùng argmax khi không cần ngưỡng. Đo từ lúc nhận chuỗi tới lúc trả chuỗi, gồm tách tiếng và dựng lại văn bản.
- [ ] Đề xuất chạy 100 lượt làm nóng rồi ít nhất 1.000 lượt đo mỗi nhóm 32, 64, 128, 256 tiếng. Báo cáo P50/P95/P99, CPU, số luồng, phiên bản runtime, bộ nhớ và kết quả đoạn dài 512/1.024 tiếng.
- [ ] Bàn giao mô hình được chọn, vocab, config, CLI, README và báo cáo có lệnh tái lập. Nếu chưa đạt tốc độ, thử chỉnh số luồng rồi thử Tiny 2 lớp. Nếu cần giảm dung lượng, thử factorized embedding. Chỉ thử distillation khi có mô hình giáo viên phù hợp.

**Điều kiện hoàn thành** — Đối chiếu chất lượng và P99 trên cùng máy cho từng phiên bản. Chỉ kết luận đạt khi có số đo đáp ứng cả hai tiêu chí.

## Mốc tiếp theo

Đã tạo [40.000 đoạn Wikipedia](data/README.md). Tiếp theo cần rà soát các trường hợp viết tắt và cặp câu lỗi, thống nhất ngưỡng F1 và CPU triển khai rồi chạy các thí nghiệm ở bước 4. Các thử nghiệm mô hình hiện chỉ dùng bộ 12 đoạn mẫu.
