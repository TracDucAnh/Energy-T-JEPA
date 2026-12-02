# Thí nghiệm full-metric (chạy trên máy GPU của bạn)

Chạy **đầy đủ mọi baseline và mọi biến thể T-JEPA** trên cùng budget: `NUM_TRAIN_SENTENCES` câu C4 (**mặc định 10M**), `EPOCHS` epoch (**mặc định 30**), câu tối đa 128 token, batch hiệu dụng 1024, seed 0, benchmark (POS, NER, GLUE, SQuAD F1/EM) mỗi 10 epoch. Họ JEPA được chạy thêm ở **mức che 40%**.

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

**Nếu đã có thư mục `bootbert` cũ** (chạy bằng AdamW, ví dụ trong run 1M), script sẽ **bỏ qua** nhánh này và in lệnh cần chạy, vì `config.yaml` cũ khác recipe mới. Nên đổi tên thư mục cũ thay vì xoá, để giữ làm bằng chứng cho appendix:

```bash
mv runs/full_metric_1M/bootbert runs/full_metric_1M/bootbert_shared_adamw
rm -f runs/full_metric_1M/units_ep*_bootbert.pt
```

Lớp kiểm tra này áp dụng cho mọi nhánh: thư mục nào được train với config khác config hiện tại thì không bao giờ được dùng lại hay train tiếp.

### Run phân kỳ: báo cáo checkpoint cuối cùng trước khi phân kỳ

Mọi nhánh dùng chung một optimizer, kể cả khi nhánh đó phân kỳ giữa chừng. Ở 10M × 30 epoch, VICReg, Barlow Twins và `energy_topk_m40` train khoẻ vài epoch, rồi grad norm nổ, loss **tăng** và embedding collapse. Đây là phân kỳ tối ưu, không phải objective hút về nghiệm tầm thường.

Quy tắc trong `divergence.py` được **định trước và giống nhau cho mọi nhánh**. Onset là thời điểm sớm hơn trong hai sự kiện sau:
- **Grad nổ có làm hỏng biểu diễn.** Có ít nhất 5 trong 20 lần log grad norm vượt 10 lần median (median của 200 lần log gần nhất không phải spike), **và** trong vòng 5k bước, effective rank của sentence embedding (diag) giảm hơn 30% so với trước chuỗi spike. Onset là spike đầu tiên của chuỗi. Chuỗi spike nào mà run tự hồi phục (rank không giảm) thì bị bỏ qua.
- **Embedding collapse.** Cosine giữa các sentence embedding (diag) lên ≥ 0,95 **sau khi** đã từng < 0,5. Encoder chưa train có cosine khoảng 0,95, nên run nào collapse ngay từ đầu (Naive T-JEPA, BootBERT với optimizer chung) không bị tính là "phân kỳ" mà là collapse, và vẫn báo cáo ở epoch cuối.

Nhánh phân kỳ được báo cáo ở **epoch cuối cùng kết thúc trước onset**, trong mọi bảng, paired test và chỉ số centroid. Báo cáo ghi rõ bước onset, lý do, và epoch được dùng trên tổng số epoch. Khi chạy:
- `pretrain.py` lưu `backbone_epXXX.pt` và `centroid_epXXX.pt` **mỗi epoch**. Nó chỉ giữ các epoch có eval, 2 epoch gần nhất (`logging.keep_backbones`) và epoch trước phân kỳ; khi đang nghi ngờ phân kỳ thì giữ tất cả. Mỗi nhánh tốn thêm khoảng 1 GB đĩa.
- Khi phân kỳ được xác nhận, script ghi `<arm>/divergence.json` rồi eval ngay checkpoint trước phân kỳ, ghi vào `logs/downstream.jsonl` với `prediverge: true`. Training vẫn chạy tiếp tới hết. Nếu muốn dừng để tiết kiệm GPU thì thêm `EXTRA="logging.stop_on_divergence=true"`; nhánh dừng như vậy vẫn được tính là xong.
- Trên mọi hình (`fig_*` của `analyze_scale.py`, `fig_masking.png`, `fig_ablation_*.png`), đường cong của nhánh phân kỳ có nét liền tới onset (đánh dấu bằng đường chấm đứng) và **mờ đi** sau onset. Điểm được báo cáo là **marker rỗng, lớn hơn**: vòng tròn quanh điểm trên đường downstream và panel Δ, tam giác hoặc chấm rỗng ở `fig_masking`, cột rỗng ở `fig_centroid_ambiguity`. Chú thích nhỏ ở góc hình chỉ xuất hiện khi có nhánh phân kỳ.
- Kiểm tra log có sẵn (không cần GPU): `python src/divergence.py runs/full_metric_10M/*`. Thêm `--write` để ghi `divergence.json`; khi đó phân tích sẽ dùng epoch trước phân kỳ, **nếu** checkpoint của epoch đó tồn tại.

Các run 10M đã sập trước khi có cơ chế này chỉ còn checkpoint của epoch có eval, nên phải chạy lại (VICReg và Barlow Twins với cấu hình gốc, projector 8192):

| Run | Onset | Epoch báo cáo |
|---|---|---:|
| VICReg (8192) | bước 111.400 | 11 |
| Barlow Twins (8192) | bước 69.450 | 7 |
| VICReg (2048, std 15) | bước 89.400 | 9 |
| Barlow Twins (2048) | bước 92.100 | 9 |

Thu nhỏ projector xuống 2048 không ngăn được phân kỳ, và lệch khỏi recipe gốc, nên không dùng.

## 2. Chạy

```bash
bash scripts/run_full_metric.sh                     # GPU 0, 10M câu, 30 epoch
GPUS=0,1,2,3 bash scripts/run_full_metric.sh        # mỗi GPU một worker, hàng đợi chung
nohup env GPUS=0,1,2,3 bash scripts/run_full_metric.sh > full_metric.log 2>&1 &
NUM_TRAIN_SENTENCES=1000000 EPOCHS=50 GPUS=0,1,2,3 bash scripts/run_full_metric.sh   # tiếp tục run 1M × 50 epoch đã có (chỉ train nhánh mới)
ANALYZE_ONLY=1 bash scripts/run_full_metric.sh      # chỉ làm lại báo cáo
```

- **Lấy lại kết quả cũ:** những nhánh đã chạy xong trong `runs/scale_<N>` (cùng cỡ corpus) với **cấu hình khớp hoàn toàn** (model, loss, data, optimizer, EMA, seed) được lấy lại thay vì train lại. Phần lấy lại gồm checkpoint, log, chỉ số centroid và dự đoán ghép cặp, bằng hard link nếu được, không thì copy. Khác ở bất kỳ khoá nào thì nhánh đó được train lại, và log ghi rõ khoá khác. Đổi nguồn bằng `SOURCE_DIR=…`.
- **Cần thư mục checkpoint của run scale** (có file `.pt`), không phải thư mục kết quả.
- Chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng. Các biến budget nằm trong `study_lib.sh`, dùng chung với `run_scale.sh` và `run_ablation.sh`.

**Bộ nhớ GPU (dùng tối đa card 96 GB).** Batch hiệu dụng luôn là 1024 câu. Mỗi nhánh tự chọn số bước tích luỹ gradient nhỏ nhất (1, 2, 4…) mà micro-batch xấu nhất (mọi câu dài 128 token, chạy forward + backward thật) dùng không quá **92% bộ nhớ GPU** (`optim.memory_headroom`, khoảng 88 GB). 8 GB còn lại dành cho CUDA context, state của optimizer và đánh giá downstream. `study_lib.sh` bật `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` để giảm phân mảnh. Dòng `grad_accum=… peak … GB of … GB` trong `train.log` cho biết kết quả đo. Nếu gặp OOM, hạ ngưỡng bằng `EXTRA="optim.memory_headroom=0.88"`. Số bước tích luỹ không đổi kết quả, trừ VICReg và Barlow Twins: BatchNorm của chúng tính trên micro-batch.

## 3. Đổi số câu pretrain

Số câu do biến `NUM_TRAIN_SENTENCES` quyết định, **mặc định `10000000` (10M)**; số epoch do `EPOCHS`, **mặc định 30**. Biến này nằm trong `study_lib.sh`, dùng chung cho mọi study (scale, ablation, full-metric), và **mọi nhánh luôn dùng cùng một số câu**.

```bash
NUM_TRAIN_SENTENCES=1000000 EPOCHS=50 bash scripts/run_full_metric.sh   # 1M câu × 50 epoch (lần chạy trước)
NUM_TRAIN_SENTENCES=30000000 bash scripts/run_full_metric.sh            # 30M câu
```

Mọi thư mục được đặt theo cỡ corpus, nên các cỡ khác nhau không ghi đè lên nhau:

| | 10M (mặc định) | 1M | 30M |
|---|---|---|---|
| Corpus (tự tạo lần đầu, stream từ C4) | `data/c4_sentences_10M` | `data/c4_sentences_1M` | `data/c4_sentences_30M` |
| Checkpoint | `runs/full_metric_10M` | `runs/full_metric_1M` | `runs/full_metric_30M` |
| Kết quả | `results/full_metric_10M` | `results/full_metric_1M` | `results/full_metric_30M` |
| Nguồn để lấy lại nhánh đã xong | `runs/scale_10M` | `runs/scale_1M` | `runs/scale_30M` |

**Dữ liệu:** mỗi mẫu train là **một câu C4** (6–64 từ), tokenize sẵn, tối đa **128 token**. Câu dài hơn bị cắt, khoảng 0,01% số câu vì p99 khoảng 70 token. Không ghép câu thành đoạn. Batch gom các câu có độ dài gần nhau và chỉ pad tới câu dài nhất trong batch.

Cần biết:
- **Chỉ lấy lại nhánh từ run scale cùng cỡ corpus.** Script so cả đường dẫn corpus và số epoch. Ở 10M, nếu chưa chạy `run_scale.sh` thì cả 23 nhánh đều phải train. Thư mục 1M cũ (50 epoch) không bao giờ bị dùng nhầm: chạy lại nó phải đặt `EPOCHS=50`.
- **Chi phí tỷ lệ với số câu × số epoch.** 10M × 30 epoch tốn khoảng **6 lần** 1M × 50 epoch (mục 4).
- **Warmup cố định 3.500 bước,** không đổi theo số câu, như nhau cho mọi nhánh (riêng BootBERT: 1,6% số bước theo recipe gốc). Ở 10M × 30 epoch (khoảng 293k bước) đó là khoảng 1,2% quá trình train; ở 1M × 50 epoch (khoảng 49k bước) là khoảng 7%.
- **Tạo corpus chỉ cần CPU và làm một lần:** khoảng 10 phút cho 1M câu, nên khoảng **1,7 giờ cho 10M** (5 giờ cho 30M). Bộ nhớ đỉnh khoảng 3,5 GB RAM ở 10M; file token khoảng 0,6 GB. Nhiều máy dùng chung ổ thì chỉ một máy tạo, các máy khác chờ.
- **Đánh giá downstream** (cache benchmark, tập probe centroid) dùng chung cho mọi cỡ corpus, không phụ thuộc số câu.

## 4. Chi phí (ước lượng)

Ngoại suy từ thông lượng đo được ở lần chạy 1M × 50 epoch (chỉ phần train, chưa tính đánh giá). 10M × 30 epoch = **6 lần** số bước đó.

| Nhánh | Giờ ở 1M × 50 epoch |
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
| **Tổng 23 nhánh ở 10M × 30 epoch (mặc định)** | **khoảng 440 giờ GPU** (khoảng 4,6 ngày trên 4 GPU) |
| Tổng ở 30M × 30 epoch | khoảng 1.300 giờ GPU (khoảng 14 ngày trên 4 GPU) |

Nếu đã có run 1M × 50 epoch, chỉ cần thêm 5 nhánh (`bootbert` và 4 nhánh K16b12 / K8b12) với `NUM_TRAIN_SENTENCES=1000000 EPOCHS=50`: khoảng 22 giờ GPU, khoảng 6 giờ trên 4 GPU (bị chặn bởi nhánh K = 16 dài nhất).

## 5. Output

```
runs/full_metric_<N>/               CHECKPOINT (nặng, gitignore)
├── <arm>/                          config.yaml, train.log, backbone_ep*.pt, centroid_ep*.pt, logs/*.jsonl
│                                   (nhánh lấy lại có file IMPORTED; nhánh phân kỳ có divergence.json)
└── units_ep<EPOCHS>_<arm>.pt       dự đoán 5 head seed cho kiểm định ghép cặp (vd. units_ep030_…)

results/full_metric_<N>/            KẾT QUẢ
├── report.md                       báo cáo chính (mục 6)
├── paired_tests.md                 mọi kiểm định ghép cặp, theo từng task
├── downstream_tables.md            3 bảng downstream (token · GLUE · QA)
├── fig_masking.png                 mỗi task: từng biến thể JEPA ở 25% (●) và 40% (▲)
├── fig_points_{tokens,sentences}.{png,pdf}   point cloud 2×5 ở mức che mặc định: BERT, SpanBERT, ELECTRA (discriminator), Data2vec, BootBERT, VICReg, Barlow Twins, Naive T-JEPA, T-JEPA MSE, Energy T-JEPA (K = 16, β = 1,5: cấu hình của bảng)
├── fig_points_{tokens,sentences}_2x2.{png,pdf}   2×2: Data2vec → Naive T-JEPA → T-JEPA MSE top-8 → Energy T-JEPA top-8 (K = 16, β = 1,5)
│                                   (cụm bị collapse: khoanh nét đứt + ô phóng to ghi hệ số zoom)
├── default_masking/                báo cáo kiểu scale cho các nhánh mặc định:
│                                   lưới 2×2, tiêu chí centroid C1–C4, so với baseline, hình centroid
├── logs/<arm>/                     bản sao log và config
└── run_info.txt
```

**Hình cho paper:** mọi hình dùng **Times New Roman**. Máy Linux thường không có font này: chép từ Mac (`/System/Library/Fonts/Supplemental/Times New Roman*.ttf`) vào thư mục `fonts/` của repo (gitignore) trước khi chạy. Nếu thiếu font, script in cảnh báo và dùng Liberation Serif. Point cloud xuất cả PNG (300 dpi) lẫn PDF. Panel nào có đám mây nhỏ hơn 10% đám mây lớn nhất cùng hình thì **tự động** có ô phóng to; điều này quyết định từ dữ liệu, không gán cứng cho model nào. Vẽ lại riêng point cloud: `python src/plot_point_clouds.py --run_dir runs/full_metric_<N> --epoch <EPOCHS> --out_dir results/full_metric_<N>`.

## 6. Đọc báo cáo (`report.md`)

1. **Setup và chi phí:** nguồn của từng nhánh (lấy lại hay train), grad accumulation, thông lượng, giờ train.
2. **Downstream:** ba bảng token / GLUE / QA (SQuAD F1 và EM) cho cả 23 nhánh cộng random init.
3. **Tóm tắt kiểm định ghép cặp**, Holm trong từng họ. Mỗi dòng ghi số task tốt hơn/kém hơn có ý nghĩa, Δ trung bình và các task có ý nghĩa:
   - **Ours so với baseline** (ở mức che mặc định): mỗi mô hình của bạn so với 7 baseline và Naive T-JEPA;
   - **Che 40% so với 25%**, cho từng biến thể JEPA;
   - **Energy score so với MSE** ở cùng target và mức che, cho mọi cài đặt (K, β);
   - **Mỗi cài đặt (K, β) khác so với K = 4, β = 1** ở mỗi mức che: (16, 1.5), (16, 1.2), (8, 1.2).
4. **Cơ chế centroid** cho mọi nhánh có predictor, ở cả hai mức che: centroid gap, chuẩn đầu ra, số completion được phủ, độ trải, Δ độ trải.

**Với mô hình collapse hoàn toàn** (ví dụ Naive T-JEPA, BootBERT với optimizer chung), output và target là hằng số, nên centroid gap bằng 0 một cách tầm thường. Tiêu chí C1 trong `default_masking/report.md` ghi *undefined* cho các mô hình này. Cột độ trải của chúng là tỷ lệ của hai số gần 0, nên không có ý nghĩa và không đưa vào paper.

**Lưu ý:** một seed pretrain. Kiểm định ghép cặp chỉ tính độ bất định của tập test và head, chưa tính độ biến thiên giữa các seed. Thêm seed bằng `EXTRA="seed=1" CKPT_DIR=runs/full_metric_10M_s1 RESULTS_DIR=results/full_metric_10M_s1 ARMS="…"`.

## 7. Kết quả đã có: 1M × 50 epoch (`runs/full_metric_1M`, 19 nhánh)

- **T-JEPA top-8 (MSE và Energy) ngang BERT MLM** (GLUE avg 63.7 / 62.8 so với 63.6) và thắng có ý nghĩa ở POS, NER và SQuAD EM. Chúng thắng SpanBERT, data2vec, VICReg, Barlow Twins, Naive T-JEPA; thắng ELECTRA trừ CoLA.
- **Cơ chế:** MSE top-8 có centroid gap +0.031 và ‖output‖/‖z*‖ = 0.77 (centroid nằm trong mặt cầu, đúng Corollary A.2). Energy cho gap −0.014, chuẩn 1.00, phủ 2,2–3,9 completion. Target spread hai bên như nhau (0.620 so với 0.623), nên downstream hoà; downstream đi theo target spread (Spearman 0.79 với GLUE avg).
- **Energy có lợi khi target yếu:** lớp cuối + che 40%, Energy − MSE = +10.2 trung bình, thắng 11 / thua 0.
- **Chưa có:** BootBERT recipe gốc, K16b12, K8b12. Với 1M cần `NUM_TRAIN_SENTENCES=1000000 EPOCHS=50`, và đổi tên thư mục `bootbert` cũ trước (mục 1).
