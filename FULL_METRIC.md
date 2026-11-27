# Thí nghiệm full-metric (chạy trên máy GPU của bạn)

Chạy **đầy đủ mọi baseline và mọi biến thể T-JEPA** trên cùng budget: `NUM_TRAIN_SENTENCES` câu C4 (**mặc định 30M**), 50 epoch, batch hiệu dụng 1024, seed 0, benchmark (POS, NER, GLUE, SQuAD F1/EM) mỗi 10 epoch. Họ JEPA được chạy thêm ở **mức che 40%**.

## 1. Các nhánh (23)

| Nhóm | Nhánh | Mức che |
|---|---|---|
| MLM | `bert_mlm`, `spanbert` | theo recipe gốc (`BASELINES.md`) |
| Replaced token detection | `electra` | theo recipe gốc |
| Latent prediction | `d2v`, `bootbert` | theo recipe gốc |
| Joint embedding | `vicreg`, `barlow_twins` | theo recipe gốc |
| JEPA ngây thơ | `naive_tjepa`, `naive_tjepa_m40` | 25% và 40% |
| Biến thể target | `mse_last`, `mse_last_m40`, `energy_last`, `energy_last_m40` | 25% và 40% |
| **Ours** | `mse_topk`, `mse_topk_m40` | 25% và 40% |
| **Ours** | `energy_topk`, `energy_topk_m40` (K = 4, β = 1) | 25% và 40% |
| **Ours** | `energy_topk_K16b15`, `energy_topk_K16b15_m40` (K = 16, β = 1.5) | 25% và 40% |
| **Ours** | `energy_topk_K16b12`, `energy_topk_K16b12_m40` (K = 16, β = 1.2) | 25% và 40% |
| **Ours** | `energy_topk_K8b12`, `energy_topk_K8b12_m40` (K = 8, β = 1.2) | 25% và 40% |

- **Cách đặt tên:** nhánh của thí nghiệm scale, cộng `_K<n>b<chữ số>` (K = n; β đọc là d.ddd, ví dụ `b15` → 1.5, `b12` → 1.2), cộng `_m40` (che 40%). Muốn thêm một cặp (K, β) khác thì chỉ cần thêm tên vào biến `JEPA` trong `run_full_metric.sh` và vào `SETTINGS` trong `analyze_full_metric.py`.
- **Mức che** là che span U[1, 5] không chồng nhau. Mặc định 25%. Đo trên 5.000 câu C4, mức 40% đạt thực tế **40,0%** (p10 38,1%).
- Baseline giữ đúng cách che của phương pháp gốc. Script **từ chối** đặt `_m40` cho baseline.

### BootBERT dùng optimizer gốc

Với optimizer chung (AdamW lr 2e-4), BootBERT sụp đổ trong epoch đầu và không hồi phục:
- hạng hiệu dụng của trạng thái token còn 2,4 ở bước 1k;
- latent loss về 0 từ bước 4k;
- MLM kẹt ở mức đoán theo tần suất từ (7,2 nats);
- downstream bằng mức lớp phổ biến nhất.

Vì vậy riêng BootBERT chạy **recipe gốc** của ltgoslo/boot-bert: LAMB lr 5e-3, warmup 1,6%, cosine xuống 5e-4, weight decay 0.02 → 0.2, clip 2.0. **Số câu, số epoch và batch hiệu dụng vẫn giữ chung** với mọi nhánh. Chi tiết trong `BASELINES.md`.

**Nếu đã có thư mục `bootbert` cũ** (chạy bằng AdamW), script sẽ **bỏ qua** nhánh này và in lệnh cần chạy, vì `config.yaml` cũ khác recipe mới. Nên đổi tên thư mục cũ thay vì xoá, để giữ làm bằng chứng cho appendix:

```bash
mv runs/full_metric_1M/bootbert runs/full_metric_1M/bootbert_shared_adamw
rm -f runs/full_metric_1M/units_ep*_bootbert.pt
```

Lớp kiểm tra này áp dụng cho mọi nhánh: thư mục nào được train với config khác config hiện tại thì không bao giờ được dùng lại hay train tiếp.

## 2. Chạy

```bash
bash run_full_metric.sh                     # GPU 0, 30M câu
GPUS=0,1,2,3 bash run_full_metric.sh        # mỗi GPU một worker, hàng đợi chung
nohup env GPUS=0,1,2,3 bash run_full_metric.sh > full_metric.log 2>&1 &
NUM_TRAIN_SENTENCES=1000000 GPUS=0,1,2,3 bash run_full_metric.sh   # tiếp tục run 1M đã có (chỉ train nhánh mới)
ANALYZE_ONLY=1 bash run_full_metric.sh      # chỉ làm lại báo cáo
```

- **Lấy lại kết quả cũ:** những nhánh đã chạy xong trong `runs/scale_<N>` (cùng cỡ corpus) với **cấu hình khớp hoàn toàn** (model, loss, data, optimizer, EMA, seed) được lấy lại thay vì train lại. Phần lấy lại gồm checkpoint, log, chỉ số centroid và dự đoán ghép cặp, bằng hard link nếu được, không thì copy. Khác ở bất kỳ khoá nào thì nhánh đó được train lại, và log ghi rõ khoá khác. Đổi nguồn bằng `SOURCE_DIR=…`.
- **Cần thư mục checkpoint của run scale** (có file `.pt`), không phải thư mục kết quả.
- Chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng. Các biến budget nằm trong `study_lib.sh`, dùng chung với `run_scale.sh` và `run_ablation.sh`.

## 3. Đổi số câu pretrain

Số câu do biến `NUM_TRAIN_SENTENCES` quyết định, **mặc định `30000000` (30M)**. Biến này nằm trong `study_lib.sh`, dùng chung cho mọi study (scale, ablation, full-metric), và **mọi nhánh luôn dùng cùng một số câu**.

```bash
NUM_TRAIN_SENTENCES=1000000 bash run_full_metric.sh    # 1M câu
NUM_TRAIN_SENTENCES=10000000 bash run_full_metric.sh   # 10M câu
```

Mọi thư mục được đặt theo cỡ corpus, nên các cỡ khác nhau không ghi đè lên nhau:

| | 30M (mặc định) | 1M | 10M |
|---|---|---|---|
| Corpus (tự tạo lần đầu, stream từ C4) | `data/c4_sentences_30M` | `data/c4_sentences_1M` | `data/c4_sentences_10M` |
| Checkpoint | `runs/full_metric_30M` | `runs/full_metric_1M` | `runs/full_metric_10M` |
| Kết quả | `results/full_metric_30M` | `results/full_metric_1M` | `results/full_metric_10M` |
| Nguồn để lấy lại nhánh đã xong | `runs/scale_30M` | `runs/scale_1M` | `runs/scale_10M` |

Cần biết:
- **Chỉ lấy lại nhánh từ run scale cùng cỡ corpus.** Script so cả đường dẫn corpus. Ở 30M, nếu chưa chạy `run_scale.sh` thì cả 23 nhánh đều phải train.
- **Chi phí tăng gần tuyến tính theo số câu,** vì số epoch giữ nguyên 50. 30M tốn khoảng **30 lần** 1M (mục 4). Muốn giữ tổng số bước như ở 1M thì giảm số epoch cùng tỷ lệ, ví dụ `EPOCHS=5` ở 10M, hoặc `EPOCHS=2` ở 30M (khoảng 1,2 lần số bước của 1M × 50 epoch).
- **Warmup cố định 3.500 bước,** không đổi theo số câu, như nhau cho mọi nhánh (riêng BootBERT: 1,6% số bước theo recipe gốc).
- **Tạo corpus chỉ cần CPU và làm một lần:** khoảng 10 phút cho 1M câu, nên khoảng **5 giờ cho 30M**. Bộ nhớ đỉnh khoảng 10 GB RAM (danh sách câu và bảng khử trùng lặp); file token khoảng 2 GB. Nhiều máy dùng chung ổ thì chỉ một máy tạo, các máy khác chờ.
- **Đánh giá downstream** (cache benchmark, tập probe centroid) dùng chung cho mọi cỡ corpus, không phụ thuộc số câu.

## 4. Chi phí (ước lượng)

Ngoại suy từ thông lượng đo được ở lần chạy 1M (chỉ phần train, chưa tính đánh giá). Giờ GPU mỗi nhánh ở 1M:

| Nhánh | Giờ ở 1M |
|---|---:|
| `energy_topk_K16b15`, `energy_topk_K16b12` (mỗi mức che) | khoảng 6 |
| `energy_topk_K8b12` (mỗi mức che) | khoảng 4 |
| `energy_topk`, `energy_last` (mỗi mức che) | khoảng 2,9 |
| `vicreg`, `barlow_twins` | khoảng 3 mỗi nhánh |
| `bootbert` | khoảng 2,5 (LAMB có thể chậm hơn một chút) |
| `naive_tjepa`, `mse_topk`, `mse_last` (mỗi mức che) | khoảng 2,2 |
| `electra`, `d2v` | khoảng 2 mỗi nhánh |
| `spanbert`, `bert_mlm` | khoảng 1,7 mỗi nhánh |
| **Tổng 23 nhánh ở 1M** | **khoảng 73 giờ GPU** (khoảng 18 giờ trên 4 GPU) |
| **Tổng ở 30M, 50 epoch** | **khoảng 2.200 giờ GPU** (khoảng 23 ngày trên 4 GPU) |

Nếu đã có run 1M, chỉ cần thêm 5 nhánh (`bootbert` và 4 nhánh K16b12 / K8b12) với `NUM_TRAIN_SENTENCES=1000000`: khoảng 22 giờ GPU, khoảng 6 giờ trên 4 GPU (bị chặn bởi nhánh K = 16 dài nhất).

## 5. Output

```
runs/full_metric_<N>/               CHECKPOINT (nặng, gitignore)
├── <arm>/                          config.yaml, train.log, backbone_ep*.pt, centroid_ep*.pt, logs/*.jsonl
│                                   (nhánh lấy lại có file IMPORTED)
└── units_ep050_<arm>.pt            dự đoán 5 head seed cho kiểm định ghép cặp

results/full_metric_<N>/            KẾT QUẢ
├── report.md                       báo cáo chính (mục 6)
├── paired_tests.md                 mọi kiểm định ghép cặp, theo từng task
├── downstream_tables.md            3 bảng downstream (token · GLUE · QA)
├── fig_masking.png                 mỗi task: từng biến thể JEPA ở 25% (●) và 40% (▲)
├── fig_points_{tokens,sentences}.{png,pdf}   point cloud 2×5 ở mức che mặc định: BERT, SpanBERT, ELECTRA (discriminator), data2vec, BootBERT, VICReg, Barlow Twins, Naive T-JEPA, T-JEPA MSE, Energy T-JEPA
├── fig_points_{tokens,sentences}_2x2.{png,pdf}   2×2: data2vec → Naive T-JEPA → T-JEPA MSE top-8 → Energy T-JEPA top-8
│                                   (cụm bị collapse: khoanh nét đứt + ô phóng to ghi hệ số zoom)
├── default_masking/                báo cáo kiểu scale cho các nhánh mặc định:
│                                   lưới 2×2, tiêu chí centroid C1–C4, so với baseline, hình centroid
├── logs/<arm>/                     bản sao log và config
└── run_info.txt
```

## 6. Đọc báo cáo (`report.md`)

1. **Setup và chi phí:** nguồn của từng nhánh (lấy lại hay train), grad accumulation, thông lượng, giờ train.
2. **Downstream:** ba bảng token / GLUE / QA (SQuAD F1 và EM) cho cả 23 nhánh cộng random init.
3. **Tóm tắt kiểm định ghép cặp**, Holm trong từng họ. Mỗi dòng ghi số task tốt hơn/kém hơn có ý nghĩa, Δ trung bình và các task có ý nghĩa:
   - **Ours so với baseline** (ở mức che mặc định): mỗi mô hình của bạn so với 7 baseline và Naive T-JEPA;
   - **Che 40% so với 25%**, cho từng biến thể JEPA;
   - **Energy score so với MSE** ở cùng target và mức che, cho mọi cài đặt (K, β);
   - **Mỗi cài đặt (K, β) khác so với K = 4, β = 1** ở mỗi mức che: (16, 1.5), (16, 1.2), (8, 1.2).
4. **Cơ chế centroid** cho mọi nhánh có predictor, ở cả hai mức che: centroid gap, chuẩn đầu ra, số completion được phủ, độ trải, Δ độ trải.

**Lưu ý:** một seed pretrain. Kiểm định ghép cặp chỉ tính độ bất định của tập test và head, chưa tính độ biến thiên giữa các seed.
