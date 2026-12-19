# Vượt 10M: BERT, T-JEPA MSE top-k và Energy T-JEPA trên 100M câu

Mục tiêu: ở **cùng compute** với run 10M, thay dữ liệu lặp lại bằng dữ liệu mới (100M câu, mỗi câu được nhìn 3 lần thay vì
30 lần) có làm thay đổi khoảng cách giữa các T-JEPA và MLM không, và lợi thế của energy score so với squared error có thay
đổi không. Câu hỏi này cần thiết vì ở 10M BERT đạt đỉnh ở epoch 20 rồi tụt ở epoch 30, tức có thể bị ảnh hưởng bởi việc lặp
dữ liệu.

Script: `scripts/run_scale_beyond.sh`. Phân tích: `src/analyze_scale_beyond.py` (xu hướng) và `src/analyze_full_metric.py`
(báo cáo và paired test ở 100M, dùng lại nguyên bản).

---

## 0. Kỳ vọng ghi trước khi chạy (2026-12-18)

**Vì sao thí nghiệm này quyết định claim chính.** Khoảng cách GLUE ở 10M (+4.3) phần lớn đến từ việc BERT tụt ở epoch 30.
Số đọc từ `runs/full_metric_10M/logs/*/train.log`, GLUE avg với head seed 0:

| Model | ep 10 | ep 20 | ep 30 |
|---|---:|---:|---:|
| BERT | 65.2 | **65.4** | 62.8 |
| T-JEPA MSE top-k | 65.2 | 66.6 | **67.1** |
| Energy T-JEPA (K16, β1.5) | 65.0 | 66.3 | 67.0 |

- Ở epoch 20, MSE chỉ hơn BERT 1.2. Lấy điểm tốt nhất của từng model thì MSE hơn 1.7.
- Lần chạy 10 epoch bị hỏng có lịch LR khác nên không so sánh trực tiếp được. Ở đó, sau khoảng 195k bước trên dữ liệu
  mới, BERT đạt 66.7 so với 65.6 của MSE.
- Các lợi thế ổn định qua mọi epoch và mọi quy mô:
  - POS: +0.4 đến +1.6;
  - SQuAD F1: +4 đến +7;
  - STS-B zero-shot (anisotropy).

**Kỳ vọng ở 100M × 3** (một seed, so ở epoch 3, paired test với 5 head seed):

| Kết cục | Điều kiện | Cách viết vào bài |
|---|---|---|
| (A) Lợi thế giữ | GLUE: ours − BERT ≥ +1 và có ý nghĩa | "không phải do lặp dữ liệu". Claim chính mạnh lên rõ. |
| (B) GLUE hòa, token và QA vẫn hơn | \|Δ GLUE\| < 1, POS/SQuAD vẫn hơn | "ngang MLM trên GLUE, hơn ở token và QA, không tái tạo token". Đây chính là điều kiện của "thay thế khả thi". Phải viết lại: lợi thế GLUE ở 10M xuất hiện khi dữ liệu bị lặp. |
| (C) BERT hơn | Δ GLUE ≤ −1 và có ý nghĩa | Không đưa vào bài. Scale up được để là vấn đề mở (xem quyết định bên dưới). |

**Quyết định của tác giả (2026-12-18):** nếu kết quả đủ tốt (A, hoặc B nếu đủ mạnh) thì cân nhắc đưa vào bài; nếu
chiều hướng xấu thì không đưa vào, và để scale up là vấn đề mở. Khi đó câu trong limitations không được viết
"untested" nữa, mà viết là vấn đề mở.

**Vì sao 3 epoch là đủ cho câu hỏi này:**
- Thiết kế cố định compute (cùng 293k bước như 10M) và chỉ đổi một biến: dữ liệu mới thay cho dữ liệu lặp.
- 100M câu, khoảng 26 token mỗi câu, tức khoảng 2.6B token. Con số này cùng bậc với corpus của BERT gốc (3.3B từ).
- 3 epoch là chế độ dữ liệu dồi dào, đúng thông lệ pretraining hiện nay.
- Thứ còn nhỏ là compute: khoảng 8B token đã xem, khoảng 6% BERT-base gốc. Tăng epoch đồng nghĩa với tăng compute, và
  cần chỉnh lại công thức LR, vì run 10 epoch đã diverge. Đó là một thí nghiệm khác.

Dự đoán trước khi chạy: (B) khả năng cao nhất, (A) và (C) ít hơn. Báo cáo cả điểm ở epoch cuối (quy tắc của bài) lẫn
điểm tốt nhất của từng model.

**Kế hoạch tiết kiệm, theo giai đoạn:**
1. **Giai đoạn 1, quyết định claim MLM:** `ARMS="bert_mlm mse_topk"`, khoảng 23 GPU-giờ, chạy song song trên hai GPU,
   khoảng 13 giờ. Chỉ T-JEPA MSE top-k mang câu hỏi "thay thế MLM" (target là phần đóng góp chính so với BERT).
2. **Giai đoạn 2, chỉ chạy nếu ra (A) hoặc (B):** `ARMS="energy_topk_K16b15"`, khoảng 38 GPU-giờ. Giai đoạn này trả lời
   Energy so với MSE ở 100M, không trả lời câu hỏi về MLM.
3. Đánh giá downstream mất khoảng 2 phút mỗi epoch, không đáng để cắt. Giữ đánh giá ở epoch 1, 2, 3: chúng cùng số bước
   và cùng LR với epoch 10, 20, 30 của run 10M, nên cho ba cặp điểm "dữ liệu lặp so với dữ liệu mới". Đây là hình chính
   của phần này.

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
