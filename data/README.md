# ViPunct-Small · Wikipedia tiếng Việt

Bản đầu lấy từ [Wikimedia Wikipedia trên Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia), cấu hình 20231101.vi, phần 0 trong 4 phần. Nội dung do cộng đồng Wikipedia đóng góp. Mỗi dòng giữ URL bài gốc ở trường source để truy xuất lịch sử tác giả. Ghi công theo [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), áp dụng cùng giấy phép cho văn bản dẫn xuất. Đã chọn đoạn, chuẩn hóa Unicode NFC và khoảng trắng. Không thêm dấu vào văn bản nguồn.

## Dữ liệu

| Tập | Bài | Đoạn | Token | Dấu phẩy | Dấu chấm | Ngoài từ vựng |
|---|---:|---:|---:|---:|---:|---:|
| train | 18.560 | 31.971 | 2.361.846 | 99.135 | 85.874 | 2,28% |
| dev | 2.320 | 4.039 | 293.425 | 12.520 | 10.653 | 3,30% |
| test | 2.320 | 3.990 | 292.068 | 12.281 | 10.544 | 3,13% |

Token theo bộ tách tiếng của dự án. Thống kê dấu chỉ tính vị trí được phép sửa. Từ vựng có 15.998 mục phổ biến nhất trên train và hai mã dành cho padding và từ lạ.

**Đưa wiki_vi/corpus.jsonl vào CLI với seed 42.** Bộ đọc tự chia theo doc_id bằng cùng thuật toán với trình tạo dữ liệu. Ba tệp train.jsonl, dev.jsonl và test.jsonl phục vụ kiểm tra hoặc dùng với hệ thống khác. Nếu đưa riêng train.jsonl vào CLI hiện tại, dữ liệu sẽ bị chia lần nữa. Tệp stats.json ghi mã SHA-256 và phân bố nhãn. Không dùng test để tinh chỉnh.

## Chọn và kiểm tra

- Xáo trộn nhóm dòng Parquet và các đoạn trong bài bằng seed 42. Lấy tối đa hai đoạn mỗi bài cho đến khi đủ 40.000 đoạn. Đây là mẫu của một phần kho Wikipedia.
- Chọn đoạn 22–220 token, bắt đầu bằng chữ hoa và kết thúc bằng dấu chấm. Lọc theo từ tiếng Việt phổ biến, tỷ lệ dấu và vị trí bị bỏ qua. Loại một số mẫu văn bản lặp, dấu bất thường, liên kết và đoạn pha tiếng Anh. Bộ lọc dựa trên quy tắc nên có thể còn lỗi.
- Loại trùng toàn đoạn, câu từ 10 token hoặc chuỗi 14 token liên tiếp sau khi chuyển chữ thường, chuẩn hóa chuỗi chữ số và bỏ dấu phân cách. Mỗi doc_id chỉ thuộc một tập. Kiểm tra dựng lại nguyên văn từ nhãn của mọi đoạn sau chuẩn hóa.
- CLI tạo lỗi nhân tạo khi đọc dữ liệu theo cấu hình trong README dự án. Chưa có bản sửa thủ công. Văn phong bách khoa và điều kiện luôn có dấu chấm cuối đoạn có thể khiến mô hình thêm dấu chấm vào lời nói chưa kết thúc. Cần đánh giá riêng trên bản ghi lời nói thực tế.

## Tái tạo từ thư mục dự án

Các tệp lớn chỉ lưu cục bộ. Trình tạo kiểm tra SHA-256 của Parquet trước khi đọc. Lệnh dưới đây ghi lại các tệp trong data/wiki_vi.

```sh
mkdir -p data/raw
curl -fL --retry 3 -o data/raw/vi-0.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.vi/train-00000-of-00004.parquet
uv run --group dataset python -m vipunct.build_wiki --seed 42 --limit 40000
```

SHA-256 của corpus.jsonl bản này là `76a72e850511cd6b5a35099e2d0b0c96ca235b0ea391d000865ac170ad8204e9`.

## Tập train mở rộng với dev/test cố định

`data/wiki_vi_expanded/` giữ nguyên train v1 rồi bổ sung đoạn từ cùng snapshot. Trình tạo duyệt tối đa bốn phần
Parquet và dừng khi đủ số đoạn. Bản 100.000 đoạn đạt mục tiêu ngay ở phần 0. Đoạn bổ sung cần có ít nhất một dấu phẩy được phép
sửa hoặc từ hai dấu chấm được phép sửa. Giới hạn hai đoạn mỗi bài. Trình tạo
loại bài thuộc dev/test và loại đoạn trùng theo quy tắc chữ số, câu dài và
chuỗi 14 token của v1. Dev và test được sao chép nguyên byte.

Tạo dữ liệu v1 theo hướng dẫn trên, rồi tải ba phần còn lại và mở rộng.

```sh
for i in 1 2 3; do
  curl -fL --retry 3 -o "data/raw/vi-${i}.parquet" \
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.vi/train-0000${i}-of-00004.parquet"
done
uv run --locked --group dataset python -m vipunct.expand_wiki --train-target 100000
```

Trình tạo kiểm tra SHA-256 từng phần sử dụng. Tệp stats.json ghi số đoạn
thực tế và SHA-256 của từng tập. Truyền cả thư mục qua
`--data data/wiki_vi_expanded` để giữ nguyên ranh giới tập. Có thể chép ba
tệp JSONL đã tạo lên server để dùng trực tiếp.
