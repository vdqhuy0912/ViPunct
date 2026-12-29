# Đo thử ViPunct-Small trên Apple M1

Checkpoint demo có 4.951.427 tham số. Huấn luyện 60 epoch với seed 42, chọn epoch 7 theo điểm dev. Tập mẫu gồm 10 đoạn train, 1 đoạn dev và 1 đoạn test. Chưa sử dụng test. Một đoạn dev không đủ để kết luận về độ chính xác.

ONNX Runtime 1.32.0, CPU 2 luồng, batch 1. Mỗi độ dài chạy 100 lượt làm nóng và 1.000 lượt đo. Thời gian tính bằng ms, bao gồm tách tiếng, suy luận và dựng lại chuỗi tổng hợp lặp lại, không gồm nạp mô hình. Các tiến trình khác trên máy có thể ảnh hưởng P99.

| Phiên bản | Số tiếng | P50 | P95 | P99 |
|---|---:|---:|---:|---:|
| FP32 | 32 | 1.16 | 1.53 | 1.84 |
| FP32 | 64 | 2.16 | 2.38 | 2.57 |
| FP32 | 128 | 4.92 | 16.37 | 56.82 |
| FP32 | 256 | 9.89 | 14.21 | 22.29 |
| INT8 | 32 | 0.72 | 1.36 | 2.54 |
| INT8 | 64 | 1.30 | 1.34 | 1.55 |
| INT8 | 128 | 2.74 | 3.73 | 5.48 |
| INT8 | 256 | 5.92 | 8.26 | 11.81 |

Tệp ONNX FP32 có dung lượng 19,84 MB, bản INT8 động 14,42 MB. Chỉ lượng tử hóa MatMul có trọng số phù hợp. Cả hai bản đạt P99 dưới 100 ms trên đầu vào thử tới 256 tiếng. Trong lần chạy sơ bộ riêng với 10 lượt làm nóng và 100 lượt đo, INT8 đạt P99 15,00 ms cho 512 tiếng và 68,33 ms cho 1.024 tiếng.

PyTorch và hai bản ONNX có cùng macro-F1 trên đoạn dev duy nhất, lần lượt 0,50 khi xóa hết dấu, 0,50 khi xóa một phần, 1,00 khi chèn sai, 0,50 khi đổi loại và 1,00 khi giữ nguyên. Cần đánh giá lại trên dữ liệu thật.

## Lệnh tái lập sau khi train và export theo README

```sh
uv run vipunct benchmark --backend int8 --lengths 32 64 128 256
uv run vipunct benchmark --backend fp32 --lengths 32 64 128 256
```
