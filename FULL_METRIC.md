# Thí nghiệm full-metric (chạy trên máy GPU của bạn)

Chạy **đầy đủ mọi baseline và mọi biến thể T-JEPA** trên cùng budget với thí nghiệm scale: 1M câu C4, 50 epoch, batch hiệu dụng 1024, seed 0, benchmark (POS, NER, GLUE, SQuAD F1/EM) mỗi 10 epoch. Họ JEPA được chạy thêm ở **mức che 40%**.

## 1. Các nhánh (19)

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

- **Cách đặt tên:** nhánh của thí nghiệm scale, cộng `_K16b15` (K = 16, β = 1.5), cộng `_m40` (che 40%).
- **Mức che** là che span U[1, 5] không chồng nhau. Mặc định 25%. Đo trên 5.000 câu C4, mức 40% đạt thực tế **40,0%** (p10 38,1%).
- Baseline giữ đúng cách che của phương pháp gốc. Script **từ chối** đặt `_m40` cho baseline.

## 2. Chạy

```bash
bash run_full_metric.sh                     # GPU 0
GPUS=0,1,2,3 bash run_full_metric.sh        # mỗi GPU một worker, hàng đợi chung
nohup env GPUS=0,1,2,3 bash run_full_metric.sh > full_metric.log 2>&1 &
ANALYZE_ONLY=1 bash run_full_metric.sh      # chỉ làm lại báo cáo
```

- **Lấy lại kết quả cũ:** những nhánh đã chạy xong trong `runs/scale_1M` với **cấu hình khớp hoàn toàn** (model, loss, data, optimizer, EMA, seed) được lấy lại thay vì train lại. Có thể là `bert_mlm`, `d2v`, `mse_topk`, `energy_topk`, `mse_last`, `energy_last`. Phần lấy lại gồm checkpoint, log, chỉ số centroid và dự đoán ghép cặp, bằng hard link nếu được, không thì copy. Khác ở bất kỳ khoá nào thì nhánh đó được train lại, và log ghi rõ khoá khác. Đổi nguồn bằng `SOURCE_DIR=…`.
- **Cần thư mục checkpoint của run scale** (có file `.pt`), không phải thư mục kết quả.
- Chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng. Các biến budget nằm trong `study_lib.sh`, dùng chung với `run_scale.sh` và `run_ablation.sh`.

## 3. Đổi số câu pretrain

Số câu do biến `NUM_TRAIN_SENTENCES` quyết định, mặc định `1000000` (1M). Biến này nằm trong `study_lib.sh`, dùng chung cho mọi study, và **mọi nhánh luôn dùng cùng một số câu**.

```bash
NUM_TRAIN_SENTENCES=10000000 GPUS=0,1,2,3 bash run_full_metric.sh   # 10M câu
NUM_TRAIN_SENTENCES=500000 bash run_full_metric.sh                  # 500k câu
```

Mọi thư mục được đặt theo cỡ corpus, nên các cỡ khác nhau không ghi đè lên nhau:

| | 1M (mặc định) | 10M | 500k |
|---|---|---|---|
| Corpus (tự tạo lần đầu, stream từ C4) | `data/c4_sentences_1M` | `data/c4_sentences_10M` | `data/c4_sentences_500k` |
| Checkpoint | `runs/full_metric_1M` | `runs/full_metric_10M` | `runs/full_metric_500k` |
| Kết quả | `results/full_metric_1M` | `results/full_metric_10M` | `results/full_metric_500k` |
| Nguồn để lấy lại nhánh đã xong | `runs/scale_1M` | `runs/scale_10M` | `runs/scale_500k` |

Cần biết:
- **Chỉ lấy lại nhánh từ run scale cùng cỡ corpus.** Script so cả đường dẫn corpus. Nếu chưa có run scale ở cỡ đó, cả 19 nhánh đều được train. Có thể chỉ định nguồn khác bằng `SOURCE_DIR=…`, nhưng chỉ nhánh có cấu hình khớp hoàn toàn mới được lấy.
- **Chi phí tăng gần tuyến tính theo số câu,** vì số epoch giữ nguyên 50. Ở 10M, ước lượng khoảng 10 lần bảng ở mục 4 (cộng 6 nhánh không còn được lấy lại). Muốn giữ tổng số bước như ở 1M thì giảm số epoch cùng tỷ lệ, ví dụ `NUM_TRAIN_SENTENCES=10000000 EPOCHS=5`.
- **Warmup cố định 3.500 bước,** không đổi theo số câu. Ở corpus lớn, warmup chiếm phần nhỏ hơn của quá trình train, nhưng vẫn như nhau cho mọi nhánh nên so sánh vẫn công bằng.
- **Tạo corpus mới tốn thời gian và chỉ cần CPU:** khoảng 10 phút cho 1M câu, tăng theo số câu. Corpus được tạo một lần; nhiều máy dùng chung ổ thì chỉ một máy tạo, các máy khác chờ.
- **Đánh giá downstream** (cache benchmark, tập probe centroid) dùng chung cho mọi cỡ corpus, không phụ thuộc số câu.

## 4. Chi phí (ước lượng)

Ngoại suy từ thông lượng đo được ở lần chạy 1M (chỉ phần train, chưa tính đánh giá). Giả định 6 nhánh được lấy lại, còn 13 nhánh phải train:

| Nhánh phải train | Giờ ước tính |
|---|---:|
| `energy_topk_K16b15`, `energy_topk_K16b15_m40` | khoảng 6 mỗi nhánh |
| `energy_topk_m40`, `energy_last_m40` | khoảng 2,9 mỗi nhánh |
| `vicreg`, `barlow_twins` | khoảng 3 mỗi nhánh |
| `bootbert` | khoảng 2,5 |
| `naive_tjepa`, `naive_tjepa_m40`, `mse_topk_m40`, `mse_last_m40` | khoảng 2,2 mỗi nhánh |
| `spanbert` | khoảng 1,7 |
| `electra` | khoảng 2 (thêm generator 1/3 độ rộng) |
| **Tổng** | khoảng 39 giờ trên 1 GPU, khoảng 10 giờ trên 4 GPU |

## 5. Output

```
runs/full_metric_1M/                CHECKPOINT (nặng, gitignore)
├── <arm>/                          config.yaml, train.log, backbone_ep*.pt, centroid_ep*.pt, logs/*.jsonl
│                                   (nhánh lấy lại có file IMPORTED)
└── units_ep050_<arm>.pt            dự đoán 5 head seed cho kiểm định ghép cặp

results/full_metric_1M/             KẾT QUẢ
├── report.md                       báo cáo chính (mục 6)
├── paired_tests.md                 mọi kiểm định ghép cặp, theo từng task
├── downstream_tables.md            3 bảng downstream (token · GLUE · QA)
├── fig_masking.png                 mỗi task: từng biến thể JEPA ở 25% (●) và 40% (▲)
├── fig_points_{tokens,sentences}.png   point cloud 2×5 ở mức che mặc định: BERT, SpanBERT, ELECTRA (discriminator), data2vec, BootBERT, VICReg, Barlow Twins, Naive T-JEPA, T-JEPA MSE, Energy T-JEPA
├── default_masking/                báo cáo kiểu scale cho các nhánh mặc định:
│                                   lưới 2×2, tiêu chí centroid C1–C4, so với baseline, hình centroid
├── logs/<arm>/                     bản sao log và config
└── run_info.txt
```

## 6. Đọc báo cáo (`report.md`)

1. **Setup và chi phí:** nguồn của từng nhánh (lấy lại hay train), grad accumulation, thông lượng, giờ train.
2. **Downstream:** ba bảng token / GLUE / QA (SQuAD F1 và EM) cho cả 19 nhánh cộng random init.
3. **Tóm tắt kiểm định ghép cặp**, Holm trong từng họ. Mỗi dòng ghi số task tốt hơn/kém hơn có ý nghĩa, Δ trung bình và các task có ý nghĩa:
   - **Ours so với baseline** (ở mức che mặc định): mỗi mô hình của bạn so với 7 baseline và Naive T-JEPA;
   - **Che 40% so với 25%**, cho từng biến thể JEPA;
   - **Energy score so với MSE** ở cùng target và mức che;
   - **K = 16, β = 1.5 so với K = 4, β = 1** ở mỗi mức che.
4. **Cơ chế centroid** cho mọi nhánh có predictor, ở cả hai mức che: centroid gap, chuẩn đầu ra, số completion được phủ, độ trải, Δ độ trải.

**Lưu ý:** một seed pretrain. Kiểm định ghép cặp chỉ tính độ bất định của tập test và head, chưa tính độ biến thiên giữa các seed.
