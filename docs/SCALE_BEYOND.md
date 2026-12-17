# Vượt 10M: BERT, T-JEPA MSE top-k và Energy T-JEPA trên 100M câu

Mục tiêu: ở **cùng compute** với run 10M, thay dữ liệu lặp lại bằng dữ liệu mới (100M câu, mỗi câu được nhìn 3 lần thay vì
30 lần) có làm thay đổi khoảng cách giữa các T-JEPA và MLM không, và lợi thế của energy score so với squared error có thay
đổi không. Câu hỏi này cần thiết vì ở 10M BERT đạt đỉnh ở epoch 20 rồi tụt ở epoch 30, tức có thể bị ảnh hưởng bởi việc lặp
dữ liệu.

Script: `scripts/run_scale_beyond.sh`. Phân tích: `src/analyze_scale_beyond.py` (xu hướng) và `src/analyze_full_metric.py`
(báo cáo và paired test ở 100M, dùng lại nguyên bản).

---

## 1. Thiết kế

| | Run 10M (đã có) | **Run này** |
|---|---|---|
| Corpus | 10M câu | **100M câu** (`data/c4_sentences_100M`), cùng bộ lọc |
| Số epoch | 30 | **3** |
| Tổng số bước (batch 1,024) | 292,950 | **292,968** |
| Lịch learning rate và lịch τ của EMA | cosine trên 293k bước | **giống hệt, từng bước** |
| Mỗi câu được nhìn | 30 lần | 3 lần |
| Đánh giá | epoch 0, 10, 20, 30 | **epoch 0, 1, 2, 3** |

Lịch learning rate (warmup 3,500 bước, cosine tới bước cuối) và lịch τ (0.996 → 1 tuyến tính) đều **co giãn theo tổng số
bước**. Giữ đúng tổng số bước của 10M nghĩa là cả hai lịch trùng khớp với các run 10M vốn đã ổn định; khác biệt duy nhất là
các batch được rút từ một kho câu lớn gấp 10 lần.

Arm: `energy_topk_K16b15` (Energy T-JEPA, top-8, K = 16, β = 1.5), `mse_topk` (T-JEPA MSE top-k), `bert_mlm` (BERT).

**Protocol giữ nguyên** (`scripts/study_lib.sh`, như mọi study khác): cùng encoder BERT-base, khởi tạo ngẫu nhiên, seed 0;
cùng optimizer và lịch học; cùng benchmark (POS, NER, 8 task GLUE, SQuAD v1.1 F1/EM) và cache downstream; encoder đóng băng,
linear head cùng hyperparameter, không early stopping; paired test 5 head seed có Holm; cùng luật divergence và cùng cách dựng
bộ probe centroid. Tập validation và bộ probe được dựng từ corpus 100M (cùng phân phối, không trùng từng câu với 10M).

---

## 2. Dữ liệu

Corpus `data/c4_sentences_100M` đã dựng cho lần chạy trước và được dùng lại. Nếu cần dựng lại (CPU, khoảng 15–20 giờ,
khoảng 40–50 GB RAM, khoảng 20 GB đĩa; không resume, nên chạy trong `tmux`):

```bash
python src/prepare_data.py --out_dir data/c4_sentences_100M --num_train 100000000
```

---

## 3. Chạy

```bash
GPUS=0,1,2 bash scripts/run_scale_beyond.sh      # mỗi arm một GPU, hàng đợi chung, tự resume
```

Checkpoint nằm ở `runs/scale_beyond_100M_ep3`, **tách khỏi** thư mục của lần chạy 10 epoch (`runs/scale_beyond_100M`), để
run mới không resume từ checkpoint đã sụp và không đọc nhầm log cũ.

| Arm | GPU-giờ (throughput đo ở 10M, cùng số bước) |
|---|---:|
| `energy_topk_K16b15` | khoảng 38 |
| `mse_topk` | khoảng 13 |
| `bert_mlm` | khoảng 10 |

Ba arm song song: khoảng 1.6 ngày, giới hạn bởi Energy, cộng 4 lần đánh giá mỗi arm.

---

## 4. Phân tích

Tự chạy ở cuối script; chạy lại riêng: `ANALYZE_ONLY=1 GPUS=0 bash scripts/run_scale_beyond.sh`.

Kết quả trong `results/scale_beyond_100M_ep3/`:

| File | Nội dung |
|---|---|
| `report.md` | setup và chi phí, bảng downstream, paired test (ours vs BERT; energy vs MSE), cơ chế centroid ở 100M |
| `paired_tests.md` | từng paired test, task theo task |
| `downstream_tables.md` | ba bảng downstream ở epoch 3 |
| `scaling.md` | điểm 1M → 10M → 100M cho từng arm, Δ so với BERT cùng quy mô, số bước, điểm ở từng epoch của 100M |
| `fig_scale.{png,pdf}` | (a) GLUE avg và (b) SQuAD F1 theo số câu train, trục log |

Xu hướng đọc `runs/full_metric_1M` (epoch 50) và `runs/full_metric_10M` (epoch 30); đổi bằng `SMALL_RUN`, `SMALL_EPOCH`,
`MID_RUN`, `MID_EPOCH`.

---

## 5. Đọc kết quả và viết vào bài

1. **Khoảng cách với MLM có giữ không?** `Δ vs BERT` trong `scaling.md` và họ "Ours vs the baselines" trong `report.md`.
   Nếu giữ: lợi thế đến từ objective, không đến từ việc lặp dữ liệu. Nếu thu hẹp: chỉnh claim ở abstract và introduction.
2. **Energy so với MSE:** họ "Energy score vs squared error" trong `report.md`.
3. **So sánh tại cùng số bước:** epoch 1 và 2 ở 100M có cùng số bước (và cùng LR) với epoch 10 và 20 ở 10M, nên `scaling.md`
   cho ba cặp điểm "lặp lại so với dữ liệu mới" cho từng model.

Trong bài gọi là **"ten times more distinct data at the same compute"**, không gọi là "large scale". Trục x của hình: 1M →
10M tăng cả dữ liệu lẫn compute; 10M → 100M chỉ tăng dữ liệu. Mỗi điểm một seed.

---

## 6. Vì sao không chạy 10 epoch

Lần chạy 100M × 10 epoch (976,560 bước, `runs/scale_beyond_100M`) thất bại: cả ba arm, **kể cả BERT**, sụp sau một chuỗi đợt
grad norm tăng vọt (Energy ở bước 129k, MSE ở 275k, BERT ở 315k; BERT: loss 2.46 → 7.26, độ chính xác MLM 0.55 → 0.05).
Nguyên nhân: lịch cosine bị kéo giãn trên 977k bước, nên learning rate ở trên 1.5e-4 trong khoảng 325k bước, so với khoảng
98k bước ở các run 10M (tại bước 129k: 1.92e-4 ở 100M, 1.21e-4 ở 10M). Công thức train dùng chung chưa từng được kiểm chứng
ở vùng đó. Các con số trước khi sụp ứng với các thời điểm train khác nhau (Energy ở epoch 1, MSE ở 2, BERT ở 3) và không dùng
để so sánh.
