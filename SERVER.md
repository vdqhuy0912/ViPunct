# Huấn luyện trên một GPU

Gói server gồm mã, cấu hình, dependency lock, bài kiểm thử và corpus. Không cần tải lại Parquet. Nếu chuyển qua Git, hãy chép riêng data/wiki_vi/corpus.jsonl vì tệp này nằm trong .gitignore. Xem nguồn và giấy phép trong [data/README.md](data/README.md).

## Chạy trên Linux với uv và NVIDIA

Trong thư mục đã giải nén, kiểm tra driver và chạy thử trên 12 đoạn. Lệnh dùng DEVICE=cuda sẽ báo lỗi nếu PyTorch không thấy CUDA.

```bash
nvidia-smi
uv sync --locked
uv run python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))'
DEVICE=cuda DATA=data/sample.jsonl OUT=artifacts/smoke WORKERS=0 BATCH_SIZE=4 EPOCHS=1 ./train.sh
```

Bắt đầu một lần huấn luyện mới trên toàn bộ corpus, giữ terminal mở hoặc dùng tmux.

```bash
DEVICE=cuda ./train.sh
```

Chọn cấu hình bằng biến `CONFIG` (mặc định `configs/small.yaml`). Nếu không đặt `OUT`, tên tệp cấu hình quyết định thư mục lưu kết quả, ví dụ `small.yaml` dùng `artifacts/wiki_small`.

Script mặc định dùng data/wiki_vi/corpus.jsonl, artifacts/wiki_small, seed 42, 30 epoch, batch 128, 4 worker và log mỗi 10 batch. Nếu GPU thiếu bộ nhớ, thử một lần chạy mới với batch nhỏ hơn.

```bash
DEVICE=cuda BATCH_SIZE=32 OUT=artifacts/wiki_b32 ./train.sh
```

DEVICE=auto ưu tiên CUDA, sau đó MPS rồi CPU. PRECISION=auto chọn BF16 nếu CUDA hỗ trợ trực tiếp, nếu không chọn FP16 với GradScaler. CPU và MPS chạy FP32. Có thể ép PRECISION=fp32. Chỉ một GPU mỗi tiến trình. Trên Mac có thể dùng WORKERS=0 BATCH_SIZE=16 để giảm chi phí tạo worker.

## Theo dõi và khôi phục

```bash
uv run tensorboard --logdir artifacts/wiki_small/tb --host 127.0.0.1 --port 6006
```

Dùng SSH chuyển tiếp cổng 6006 để xem từ máy cá nhân. TensorBoard ghi loss, LR, số mẫu mỗi giây, bộ nhớ GPU, macro-F1 và F1 từng dấu theo loại lỗi. ETA trên terminal chỉ tính phần train còn lại trong epoch. Bộ nhớ CUDA là mức đỉnh PyTorch đã cấp phát trong epoch, MPS là mức hiện tại. Có thể tắt TensorBoard bằng --no-tensorboard.

```bash
DEVICE=cuda ./train.sh --resume
```

Giữ nguyên OUT, BATCH_SIZE, dữ liệu, seed và cấu hình. EPOCHS là tổng số epoch mục tiêu. Nếu tăng EPOCHS, lịch cosine được tính lại theo tổng mới. Mỗi lần hoàn tất đánh giá dev sẽ ghi last.pt, gồm trọng số, optimizer, scheduler, scaler, epoch, điểm tốt nhất và số epoch chưa cải thiện. Khi bị ngắt giữa epoch, chạy lại epoch đó. Giữ cả thư mục chạy để dùng bản tốt nhất. Checkpoint cũ chỉ có model.pt và meta.json vẫn dùng được cho predict và export, nhưng thiếu trạng thái để resume.

- best.pt chứa trạng thái đầy đủ ở epoch tốt nhất. model.pt và meta.json là bản dùng cho suy luận từ epoch đó.
- AdamW dùng LR đỉnh 0,0003, weight decay 0,01, warmup 10% số bước rồi cosine decay, gradient clipping 1,0. Xem configs/small.yaml.
- Dừng sau 5 epoch liên tiếp không tăng macro-F1 trung bình trên 8 chế độ dev. Dùng PATIENCE=0 để tắt. Tập test dành cho đánh giá cuối.
- Dữ liệu được giữ trong RAM. Mỗi epoch tạo lại nhiễu, gom mẫu có độ dài gần nhau và đệm đến độ dài lớn nhất trong batch. Validation chạy theo batch FP32 trong lúc train. Lệnh evaluate độc lập dùng CPU.

## Đánh giá và xuất bản dùng cho CPU

```bash
uv run vipunct evaluate --data data/wiki_vi/corpus.jsonl --out artifacts/wiki_small --batch-size 64 --split dev
uv run vipunct export --out artifacts/wiki_small
uv run vipunct evaluate --data data/wiki_vi/corpus.jsonl --out artifacts/wiki_small --batch-size 64 --backend int8 --split dev
```

Xuất lại ONNX sau khi model.pt thay đổi. Trọng số ONNX INT8 dùng cho suy luận CPU, độc lập với FP16/BF16 khi train.

## Thử nghiệm khôi phục dấu trên Wikipedia

Cấu hình `small.yaml` giữ tỷ lệ restore 30% của baseline.
Cấu hình `small-restore.yaml` dùng cùng kiến trúc với restore 60%.
Cấu hình `medium.yaml` dùng cùng tỷ lệ augment với Small 60% và tăng encoder
lên 6 lớp, hidden 256, FFN 1.024. Cả hai dùng cửa sổ 256 và từ vựng 16.000.

Chạy ba thí nghiệm với thư mục đầu ra riêng. Xem cách tạo dữ liệu mở rộng
trong [data/README.md](data/README.md).

```sh
DEVICE=cuda CONFIG=configs/small-restore.yaml OUT=artifacts/small_restore_v1 ./train.sh
DEVICE=cuda CONFIG=configs/small-restore.yaml DATA=data/wiki_vi_expanded OUT=artifacts/small_restore_expanded ./train.sh
DEVICE=cuda CONFIG=configs/medium.yaml DATA=data/wiki_vi_expanded OUT=artifacts/medium_expanded ./train.sh
```

Mỗi lần train lưu bản tốt nhất theo macro-F1 trung bình 8 chế độ tại thư mục
đầu ra chính. Thư mục con `restore/` chứa bản tốt nhất theo macro-F1 của
riêng chế độ xóa hết dấu, gồm model.pt và meta.json. Early stopping vẫn
theo trung bình 8 chế độ. last.pt lưu hai điểm tốt nhất để resume.

Để so sánh, đánh giá cả hai bản trong cùng lần train trên cùng dev.

```sh
uv run vipunct evaluate --data data/wiki_vi_expanded --out artifacts/small_restore_expanded --split dev --batch-size 64
uv run vipunct evaluate --data data/wiki_vi_expanded --out artifacts/small_restore_expanded/restore --split dev --batch-size 64
uv run vipunct export --out artifacts/small_restore_expanded/restore
```

Chỉ dùng test sau khi chốt mô hình. Giữ cố định batch size khi so Small với
Medium và dùng cùng ngân sách huấn luyện. Khi so tập v1 với tập mở rộng,
ghi lại số bước optimizer vì cùng số epoch sẽ tạo số bước khác nhau.

## Fine-tune BamiBERT với đầu BiLSTM–CRF của PhoPunct

Module `vipunct.phopunct` dùng encoder [BamiBERT của Qualcomm](https://huggingface.co/Qualcomm-AI-Research/BamiBERT)
và đầu dự đoán dựa trên [PhoPunct](https://github.com/aisia-research-lab/PhoPunct)
(commit `56d5245`, MIT). Xem [Nguyen và cộng sự, 2026](https://arxiv.org/abs/2607.02259)
về BamiBERT và các điều khoản BSD-3-Clause-Clear cùng Qualcomm Responsible AI License
trên trang mô hình.

Bài thử `restore` dùng văn bản viết thường đã bỏ dấu phân cách như Medium.
Tokenizer của BamiBERT mã hóa từng tiếng kèm khoảng trắng phía trước từ tiếng
thứ hai trong mỗi cửa sổ. BiLSTM đọc subword đầu của từng tiếng được phép
sửa, CRF chọn chuỗi nhãn NONE, COMMA, PERIOD. Giới hạn 256 subword gồm cả
hai token đặc biệt để kiểm soát bộ nhớ khi so sánh với các lượt chạy trước.
Các vị trí được bảo vệ vẫn cung cấp ngữ cảnh cho encoder.

Trên Kaggle, bật GPU và Internet. Model công khai, tải tự động trong lần
chạy đầu tiên. Chạy từ thư mục ViPunct chứa dữ liệu Wikipedia mở rộng.
Để thử nhanh, thêm `--limit 32`, chọn `--epochs 1` và `--out artifacts/bamibert_smoke`.

```sh
uv run --locked --group phopunct python -m vipunct.phopunct train \
  --data data/wiki_vi_expanded --out artifacts/bamibert \
  --device cuda --batch-size 4 --epochs 8 --gradient-checkpointing
```

Mô hình tốt nhất theo macro-F1 trên dev được lưu vào best.pt. Giữ cả thư mục
đầu ra để có cấu hình và tokenizer. Sau khi chốt mô hình, đánh giá trên test.

```sh
uv run --locked --group phopunct python -m vipunct.phopunct evaluate \
  --data data/wiki_vi_expanded --out artifacts/bamibert --split test --device cuda
uv run --locked --group phopunct python -m vipunct.phopunct predict \
  --out artifacts/bamibert --device cuda "nếu trời mưa tôi sẽ ở nhà"
```

So `restore.model.macro_f1` với kết quả ViPunct-Medium trên cùng tập test.
Để dùng checkpoint encoder đã tải sẵn, truyền `--backbone /duong/dan/model` khi train.

### Đo độ trễ BamiBERT trên CPU

Có thể giữ GPU đang bật trong notebook. Hai lệnh sau chỉ chạy suy luận trên CPU.
Dùng lệnh đầu trước khi fine-tune để đo tốc độ với đầu BiLSTM–CRF khởi tạo
ngẫu nhiên. Lệnh thứ hai dùng toàn bộ trọng số từ `best.pt`.

```sh
uv run --locked --group phopunct python -m vipunct.phopunct benchmark \
  --backbone Qualcomm-AI-Research/BamiBERT --device cpu --threads 2 \
  --lengths 32 64 128 256 --warmup 100 --runs 1000 > benchmark_pretrained.json

uv run --locked --group phopunct python -m vipunct.phopunct benchmark \
  --out artifacts/bamibert --device cpu --threads 2 \
  --lengths 32 64 128 256 --warmup 100 --runs 1000 > benchmark_finetuned.json
```

Mỗi lượt đo xử lý một chuỗi tiếng Việt lặp lại như benchmark Medium, từ
tách tiếng đến ghép dấu, bằng PyTorch FP32. Mô hình đã nạp sẵn và tokenizer
đã có cache sau khi làm nóng. `latency_ms` ghi P50, P95 và P99 theo số tiếng
đầu vào. `window_lengths` ghi số subword trong từng cửa sổ, gồm hai token
đặc biệt. Nếu có nhiều cửa sổ, độ trễ tính cho cả chuỗi. So sánh các model
trên cùng máy với cùng số luồng và độ dài đầu vào.
