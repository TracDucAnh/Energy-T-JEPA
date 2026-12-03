# Vượt 10M: BERT, T-JEPA MSE top-k và Energy T-JEPA trên 100M câu

Mục tiêu: kiểm tra xem khoảng cách giữa các T-JEPA và MLM có còn giữ (hoặc tăng) khi dữ liệu lớn gấp 10 lần, và lợi thế
của energy score so với squared error có lớn dần theo quy mô hay không. Kết quả dùng cho một hình xu hướng 1M → 10M → 100M
trong bài (appendix, kèm một câu ở Main results).

Script: `scripts/run_scale_beyond.sh`. Phân tích: `src/analyze_scale_beyond.py` (xu hướng) và `src/analyze_full_metric.py`
(báo cáo và paired test ở 100M, dùng lại nguyên bản).

---

## 1. Thiết kế

| | Giá trị |
|---|---|
| Arm | `energy_topk_K16b15` (Energy T-JEPA, top-8, K = 16, β = 1.5), `mse_topk` (T-JEPA MSE top-k), `bert_mlm` (BERT) |
| Dữ liệu | **100M câu C4** (`data/c4_sentences_100M`), cùng bộ lọc với 1M và 10M |
| Ngân sách | **3 epoch**, batch hiệu dụng 1,024: khoảng 292,968 bước, bằng số bước của 10M × 30 epoch (292,950) |
| Đánh giá | sau **mỗi epoch** (và epoch 0) |

**Vì sao giữ nguyên số bước:** chi phí GPU tính theo bước, không theo kích thước dataset. Ở cùng số bước, 10M → 100M chỉ
khác ở chỗ **dữ liệu đa dạng hơn 10 lần** (3 lượt thay vì 30 lượt qua dữ liệu), nên đây là câu hỏi "thêm dữ liệu thì sao" ở
dạng sạch nhất, và tốn đúng như một lần chạy 10M. Nó cũng kiểm tra luôn việc BERT ở 10M tụt từ epoch 20 xuống epoch 30: ở
100M gần như không có dữ liệu lặp lại.

**Protocol giữ nguyên** (`scripts/study_lib.sh`, như mọi study khác):
- cùng encoder BERT-base, khởi tạo ngẫu nhiên, seed 0;
- cùng optimizer và lịch học (AdamW, peak 2e-4, warmup 3,500 bước, cosine): vì tổng số bước bằng 10M nên lịch học trùng khớp;
- cùng benchmark (POS, NER, 8 task GLUE, SQuAD v1.1 F1/EM) và cùng cache downstream (`data/downstream_cache`);
- encoder đóng băng, linear head cùng hyperparameter, số epoch cố định, không early stopping;
- paired test: 5 head seed, McNemar chính xác hoặc bootstrap, Holm trong từng họ so sánh;
- cùng luật divergence đặt trước, cùng bộ probe centroid (1,024 vị trí, oracle `bert-base-uncased`).

Khác biệt duy nhất ngoài kích thước corpus: tập validation (20k câu đầu sau khi xáo trộn) và bộ probe centroid được dựng từ
corpus 100M, nên không trùng từng câu với 10M (cùng phân phối, cùng cách dựng).

---

## 2. Chuẩn bị dữ liệu (làm trước, chỉ cần CPU)

`run_scale_beyond.sh` tự dựng corpus nếu chưa có, nhưng nên dựng trước, trong `tmux`, vì bước này dài và **không resume**:
nếu bị ngắt phải chạy lại từ đầu.

```bash
tmux new -s c4_100M
python src/prepare_data.py --out_dir data/c4_sentences_100M --num_train 100000000
```

| | Ước lượng |
|---|---|
| Thời gian | khoảng 15–20 giờ (stream C4 khoảng 10 phút mỗi 1M câu, cộng tokenize) |
| RAM lúc cao điểm | khoảng **40–50 GB** (toàn bộ câu và tập hash khử trùng lặp nằm trong RAM để xáo trộn) |
| Đĩa | khoảng 20 GB (`train.txt` khoảng 12 GB, token `uint16` khoảng 5–6 GB, offsets khoảng 0.8 GB) |

Xong khi có `data/c4_sentences_100M/meta.json`. Kiểm tra `meta.json`: `train.num_sentences` = 100,000,000,
`mean_len` và `p99_len` gần với 10M.

---

## 3. Chạy

```bash
GPUS=0,1,2 bash scripts/run_scale_beyond.sh      # mỗi arm một GPU, hàng đợi chung, tự resume
```

Thời gian ước tính (từ throughput đo ở 10M, cùng số bước), cộng 4 lần đánh giá mỗi arm:

| Arm | GPU-giờ |
|---|---:|
| `energy_topk_K16b15` | khoảng 38 |
| `mse_topk` | khoảng 13 |
| `bert_mlm` | khoảng 10 |

Ba arm chạy song song: khoảng 1.6 ngày, giới hạn bởi Energy. Chạy lại cùng lệnh sẽ tiếp tục từ checkpoint cuối. Biến môi
trường như mọi study: `EPOCHS`, `EVAL_EVERY`, `ARMS`, `NUM_TRAIN_SENTENCES`, `GRAD_ACCUM` (mặc định `auto`).

Thứ tự arm mặc định là dài nhất trước (Energy, MSE, BERT). Nếu chỉ có 2 GPU: `GPUS=0,1`, BERT và MSE sẽ chạy nối tiếp trên
GPU thứ hai.

---

## 4. Phân tích

Tự chạy ở cuối `run_scale_beyond.sh`; chạy lại riêng:

```bash
ANALYZE_ONLY=1 GPUS=0 bash scripts/run_scale_beyond.sh
```

Kết quả trong `results/scale_beyond_100M/`:

| File | Nội dung |
|---|---|
| `report.md` | setup và chi phí, bảng downstream, paired test (ours vs BERT; energy vs MSE), cơ chế centroid ở 100M |
| `paired_tests.md` | từng paired test, task theo task |
| `downstream_tables.md` | ba bảng downstream ở epoch 3 |
| `scaling.md` | điểm 1M → 10M → 100M cho từng arm, Δ so với BERT cùng quy mô, số bước, điểm theo từng epoch ở 100M |
| `fig_scale.{png,pdf}` | (a) GLUE avg và (b) SQuAD F1 theo số câu train, trục log |

Xu hướng đọc các run đã xong: `runs/full_metric_1M` (epoch 50) và `runs/full_metric_10M` (epoch 30); đổi bằng `SMALL_RUN`,
`SMALL_EPOCH`, `MID_RUN`, `MID_EPOCH`.

---

## 5. Đọc kết quả và viết vào bài

Câu hỏi chính và cách đọc:

1. **Khoảng cách với MLM có giữ không?** Xem `Δ vs BERT` trong `scaling.md` và họ "Ours vs the baselines" trong
   `report.md` (số metric tốt hơn / kém hơn có ý nghĩa). Nếu giữ hoặc tăng, đây là bằng chứng mạnh nhất cho claim chính.
   Nếu thu hẹp, cần chỉnh câu chữ ở abstract và introduction trước khi nộp.
2. **Lợi thế của energy score có lớn dần không?** Xem họ "Energy score vs squared error" trong `report.md`: ở 1M hai
   objective ngang nhau, ở 10M Energy hơn ở POS và SQuAD; điểm 100M cho biết xu hướng.
3. **Cơ chế có còn không?** Mục mechanism trong `report.md`: centroid gap, norm output, số completion phủ được ở 100M.

Khi viết vào bài, ghi rõ trục x: 1M → 10M tăng cả dữ liệu và compute (50 epoch của 1M, khoảng 49k bước; 30 epoch của 10M,
khoảng 293k bước), còn 10M → 100M **chỉ tăng dữ liệu** ở cùng số bước. Mỗi điểm một seed (nêu trong Limitations).

---

## 6. Rủi ro

- **RAM khi dựng corpus.** Nếu máy không đủ khoảng 50 GB: dựng 30M thay thế (`NUM_TRAIN_SENTENCES=30000000 EPOCHS=10`)
  và trong bài gọi là "a 3× larger corpus", không gọi là large scale.
- **Stream C4 bị ngắt.** `prepare_data.py` không resume: chạy trong `tmux`, và kiểm tra kết nối tới Hugging Face Hub trước.
- **Grad accumulation.** `GRAD_ACCUM=auto` chọn số micro-batch theo bộ nhớ như ở 10M; độ dài câu ở 100M có cùng phân phối,
  nên lựa chọn sẽ giống 10M.
