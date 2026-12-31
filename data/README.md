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

## Tập chữ thường cho năm dấu câu

`data/vi_punct_diverse` giữ cách chia bài của `wiki_vi_expanded` và thêm
hai nguồn tiếng Việt. Trường `text` chứa văn bản chuẩn NFC, chữ thường, với
dấu câu gốc để tạo nhãn cho bài toán restore. Trường `corpus` cho biết
nguồn. Trình tạo loại trùng chuỗi token trên toàn bộ các split, kể cả khi
câu chỉ khác ở dấu câu. Với nguồn VTB, trình tạo cũng bỏ khoảng trắng ngay
trước dấu câu.

- [Wikipedia tiếng Việt](https://huggingface.co/datasets/wikimedia/wikipedia)
  giữ URL gốc và ghi công theo mục Wikipedia ở trên.
- [UD Vietnamese VTB](https://github.com/UniversalDependencies/UD_Vietnamese-VTB)
  lấy trường `# text` từ CoNLL-U, giữ split gốc và định danh mẫu. Ghi công
  cho nhóm Vietnamese UD Treebank và nhóm VLSP được dẫn trong README nguồn.
  Giấy phép [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [Tatoeba](https://tatoeba.org/en/downloads) lấy các câu tiếng Việt có dấu
  hỏi, hai chấm hoặc chấm than tại vị trí có thể gán nhãn, chỉ thêm vào train.
  Từng dòng giữ URL câu và tên người đóng góp. Áp dụng ghi công theo
  [điều khoản Tatoeba](https://tatoeba.org/en/terms_of_use) và giấy phép
  [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).

Tái tạo từ thư mục repo. Tatoeba cập nhật bản tải xuống định kỳ. Dùng
SHA-256 trong `stats.json` để nhận biết khi dữ liệu nguồn thay đổi.

```sh
mkdir -p data/raw
vtb_revision=4216d3aed0fa8a11d61284df0776a8a17d7fe6aa
for split in train dev test; do
  curl -fL --retry 3 \
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Vietnamese-VTB/${vtb_revision}/vi_vtb-ud-${split}.conllu" \
    -o "data/raw/vi_vtb-ud-${split}.conllu"
done
curl -fL --retry 3 \
  https://downloads.tatoeba.org/exports/per_language/vie/vie_sentences_detailed.tsv.bz2 \
  -o data/raw/vie_sentences_detailed.tsv.bz2
uv run --locked python -m vipunct.build_diverse
```

Bộ đếm dùng thứ tự nhãn `NONE COMMA PERIOD QUESTION COLON EXCLAMATION`.
Các dấu trong giờ, URL và cụm dấu như `?!` không được tính là nhãn riêng.
Các checkpoint hiện tại có ba nhãn. Để train với năm dấu câu, trainer cần
đọc thứ tự sáu nhãn này và mở rộng đầu dự đoán cùng cách tính điểm.

## Bản tăng cường tiểu thuyết

`data/vi_punct_diverse_novels` bổ sung đoạn văn từ các bản chép Wikisource
của năm tác phẩm tiếng Việt đầu thế kỷ 20. Chỉ lấy đoạn có ít nhất một dấu
hỏi, hai chấm hoặc chấm than ở vị trí có thể gán nhãn. Toàn bộ chương của
mỗi tiểu thuyết ở cùng một split.

| Split | Tác phẩm | Tác giả |
|---|---|---|
| train | [Ngọn cỏ gió đùa](https://vi.wikisource.org/wiki/Ng%E1%BB%8Dn_c%E1%BB%8F_gi%C3%B3_%C4%91%C3%B9a) | Hồ Biểu Chánh |
| train | [Nhơn tình ấm lạnh](https://vi.wikisource.org/wiki/Nh%C6%A1n_t%C3%ACnh_%E1%BA%A5m_l%E1%BA%A1nh) | Hồ Biểu Chánh |
| train | [Chúa tàu Kim Quy](https://vi.wikisource.org/wiki/Ch%C3%BAa_t%C3%A0u_Kim_Quy) | Hồ Biểu Chánh |
| dev | [Ai làm được](https://vi.wikisource.org/wiki/Ai_l%C3%A0m_%C4%91%C6%B0%E1%BB%A3c) | Hồ Biểu Chánh |
| test | [Tố Tâm](https://vi.wikisource.org/wiki/T%E1%BB%91_T%C3%A2m) | Hoàng Ngọc Phách |

Từng đoạn giữ tên tác phẩm, tác giả, URL chương và URL phiên bản. Các URL
này ghi công người đóng góp Wikisource và cho phép xem lịch sử bản chép.
Xem thông tin giấy phép trên trang nguồn và [điều khoản Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use).
Trình trích xuất bỏ chú thích và nội dung điều hướng, bỏ khoảng trắng trước
dấu câu, bỏ ngoặc kép bao ngoài đoạn, chuẩn NFC và chuyển chữ thường.
Văn phong cổ và chính tả từng ấn bản được giữ lại. Chỉ số tổng trên split
mới có thêm thể loại tiểu thuyết, nên khi cần so với số cũ hãy lọc theo
trường `corpus`.

```sh
uv run --locked python -m vipunct.fetch_novels
uv run --locked python -m vipunct.build_diverse \
  --novels data/raw/wikisource_novels.jsonl \
  --out data/vi_punct_diverse_novels
```

## ViPunct ASR v2

Mô hình dự đoán NONE, COMMA, PERIOD và QUESTION. Bộ dữ liệu giữ văn bản gốc
đã chuẩn hóa chữ thường để tạo nhãn. Đầu vào encoder chỉ gồm khóa token.
Quy tắc đổi dấu chấm than đơn sau chữ hoặc số thành dấu chấm khi theo sau
là khoảng trắng hoặc hết đoạn. Giữ các khoảng có dấu hai chấm, chấm phẩy,
cụm dấu phức tạp ngoài loss. Giữ các split từ vi_punct_diverse_novels.

Nguồn bổ sung gồm [5CD-AI Vietnamese Multi-turn Chat Alpaca](https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca)
(Apache-2.0). Chia theo mã hội thoại, lọc câu hỏi và ghép với câu trả lời
cùng lượt nếu phù hợp. Có rút ngắn câu trả lời dài. Tập conversation là
hội thoại dạng văn bản. Với [lamhieu NaturalQA dialogue vi](https://huggingface.co/datasets/lamhieu/naturalqa_dialogue_vi)
(thẻ MIT trên Hugging Face, nguồn gốc trước đó chưa rõ), chỉ thêm các truy vấn
có từ nghi vấn vào train, suy ra dấu hỏi cuối câu. Trường corpus có giá trị
naturalqa_weak cho nhóm này. Có thể có nhãn sai với câu hỏi gián tiếp.
Mã nguồn lọc trùng theo toàn bộ chuỗi token, cả phần hỏi và đáp của Chat Alpaca.
Các bản quyền và thông tin ghi công của bộ gốc áp dụng theo từng nguồn ở trên.

### Tạo dữ liệu ASR từ bản clone mới

Chạy từ gốc repo trên Linux hoặc macOS với Bash, curl và uv. Script tự tải
nguồn nếu thiếu, dùng Python 3.12 và PyArrow, dùng lại các tập đã có và tạo
thư mục mới `data/vi_punct_asr_v2/`. Khi cần chạy lại, chỉ định `--out` khác
hoặc di chuyển thư mục đầu ra cũ. Tatoeba và Wikisource có thể cập nhật
theo thời gian, kiểm tra mã băm bộ gốc và tệp đầu ra trong `stats.json`.

```bash
bash scripts/build_asr.sh
```

Bỏ nhóm câu hỏi suy ra bằng lệnh dưới đây. Tùy chọn này bỏ luôn yêu cầu
đủ 50.000 dấu hỏi trong train.

```bash
bash scripts/build_asr.sh --no-weak --out data/vi_punct_asr_v2_strict
```

Mỗi dòng trong train.jsonl, dev.jsonl và test.jsonl có `doc_id`, `corpus`,
`source`, `text` (câu chuẩn), `input` (các token chữ thường cách nhau một
khoảng trắng) và `labels` (một nhãn sau mỗi token). Giá trị 0 là không dấu,
1 là dấu phẩy, 2 là dấu chấm, 3 là dấu hỏi. Bỏ qua -100 khi chấm điểm
hoặc tính loss. Giữ các ký tự bên trong token như số thập phân và giờ.
Ví dụ rút gọn cho một câu hỏi có lời đáp.

```json
{"text":"bạn đi đâu? mình đi học.","input":"bạn đi đâu mình đi học","labels":[0,0,3,0,0,2]}
```

Đọc trực tiếp hai trường `input` và `labels` khi dùng ở dự án khác.
Trong repo này, dùng `split_data(path, 42, marks=ASR_MARKS)` để sinh lại
nhãn từ trường `text`. Bộ đọc mặc định của trainer cũ chỉ nhận phẩy và chấm.
