# Thí nghiệm scale (chạy trên máy GPU của bạn)

Mục tiêu: chứng minh ở **mức cơ chế** rằng squared error (MSE) gây ra *centroid degeneracy*, và Energy T-JEPA ngăn được điều đó. Đồng thời so sánh downstream với các baseline phổ biến, tất cả dùng **cùng một budget**.

## 1. Các nhánh

| Nhóm | Nhánh | Mô tả (setting đầy đủ, paper và repo: `BASELINES.md`) |
|---|---|---|
| MLM | `bert_mlm` | BERT, masked language modelling chuẩn (15% token, 80/10/10, không NSP) |
| MLM | `spanbert` | SpanBERT: span trọn từ, độ dài Geo(0.2) ≤ 10 từ, 80/10/10 theo span, MLM + span boundary objective |
| Replaced token detection | `electra` | ELECTRA (cấu hình Base): generator rộng 1/3 điền 15% token bị che, discriminator (backbone) phát hiện token bị thay; loss = MLM + 50·BCE |
| Latent prediction | `d2v` | data2vec theo paper: linear head, Smooth L1 (β = 4), target là output FFN của top-10 block, masking kiểu BERT, EMA 0.999 → 0.9999 |
| Latent prediction | `bootbert` | BootBERT trên encoder BERT: encoder không thấy token bị che, decoder 4 lớp hồi quy lớp cuối của teacher EMA (Smooth L1) + 0.1·MLM. **Dùng optimizer gốc (LAMB lr 5e-3)** vì với optimizer chung nó sụp đổ (`BASELINES.md`) |
| Joint embedding | `vicreg` | VICReg: hai view span-mask độc lập (15–20%), mean-pool, expander 8192-8192-8192, hệ số 25/25/1 |
| Joint embedding | `barlow_twins` | Barlow Twins: cùng view, projector 8192-8192-8192, λ = 0.005 |
| JEPA ngây thơ | `naive_tjepa` | **Naive T-JEPA (I-JEPA-style)**: I-JEPA chuyển nguyên sang text. Encoder ngữ cảnh không thấy span bị che, predictor được hỏi bằng mask token + vị trí, target = layer cuối của target encoder (LN), MSE. Baseline thể hiện centroid degeneracy. |
| **Ours** | `energy_topk` | **Energy T-JEPA**: energy score β = 1, K = 4 mẫu, target = top-8 layer của target encoder, mỗi layer LN |
| **Ours** | `mse_topk` | T-JEPA MSE với target top-8 đã LN. Kỳ vọng: top-k + LN giữ cho mô hình **không sập**, nhưng MSE **vẫn** tạo centroid. |
| Ablation target | `mse_last` | T-JEPA MSE với target = layer cuối (đã LN) thay cho top-8: một biến thể của `mse_topk`, encoder vẫn đọc `[MASK]` |
| Ablation target | `energy_last` | Energy T-JEPA với target layer cuối đã LN |

Bốn nhánh T-JEPA dùng chung một kiến trúc: encoder đọc `[MASK]`, predictor transformer 4 layer, teacher EMA (τ 0.996 → 1) với stop-gradient. Hai yếu tố được thay đổi tạo thành lưới 2×2:

|  | target top-8 (LN) | target layer cuối (LN) |
|---|---|---|
| **MSE** (point predictor) | `mse_topk` | `mse_last` |
| **Energy score** (K = 4 mẫu) | `energy_topk` | `energy_last` |

## 2. Budget chung cho mọi nhánh

Các biến nằm trong `study_lib.sh` (phần chung của `run_scale.sh` và `run_ablation.sh`); mỗi biến đổi được qua biến môi trường:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `NUM_TRAIN_SENTENCES` | `10000000` | **số câu pretrain** (mặc định 10M, chung cho mọi study). Đổi biến này là mọi nhánh cùng dùng budget mới; thư mục được đặt theo cỡ corpus: 10M → `data/c4_sentences_10M`, `runs/scale_10M`, `results/scale_10M`; 1M → `…_1M` |
| `EPOCHS` | `30` | số epoch pretrain (lần chạy 1M trước dùng 50: chạy lại nó bằng `NUM_TRAIN_SENTENCES=1000000 EPOCHS=50`) |
| `BATCH_SIZE` | `1024` | batch **hiệu dụng** (mỗi bước optimizer) |
| `GRAD_ACCUM` | `auto` | chọn tự động số micro-batch nhỏ nhất vừa bộ nhớ (thử 1, 2, 4… với batch xấu nhất là mọi câu dài bằng câu dài nhất của corpus, tối đa 128 token); hoặc đặt một số nguyên |
| `EVAL_EVERY` | `10` | đánh giá benchmark mỗi 10 epoch (epoch 0, 10, …, 50) |

Chung cho mọi nhánh: backbone BERT-base, seed 0, AdamW (lr 2e-4, cosine, warmup 3500 step; riêng BootBERT dùng recipe gốc LAMB), độ dài tối đa 128 token (code tham chiếu và paper dùng 256; câu C4 có p99 khoảng 70 token nên gần như không khác). Các siêu tham số **không được tinh chỉnh riêng** cho từng phương pháp.

Lưu ý về VICReg và Barlow Twins: khi có accumulation, BatchNorm của projector và các thống kê phương sai/hiệp phương sai được tính trên micro-batch (`BATCH_SIZE / grad_accum` câu). Dòng `batch_size=… = a × m` trong `train.log` cho biết số này.

```bash
NUM_TRAIN_SENTENCES=1000000 GPUS=0,1,2,3 bash scripts/run_scale.sh   # 1M câu, mọi nhánh như nhau → runs/scale_1M, results/scale_1M
```

## 3. Benchmark (backbone đóng băng, head tuyến tính, mỗi 10 epoch)

| Nhóm | Task | Metric |
|---|---|---|
| Token | POS (UD English-EWT), NER (CoNLL-2003) | accuracy, F1 thực thể |
| GLUE (dev) | CoLA, SST-2, MRPC, STS-B, QQP, MNLI-m/mm, QNLI, RTE | MCC, acc, F1, Spearman, F1, acc, acc, acc |
| QA | SQuAD v1.1 (dev) | F1, kèm EM |

Ở epoch cuối, `analyze_scale.py preds` chạy lại benchmark với 5 head seed để làm kiểm định ghép cặp (McNemar cho accuracy, bootstrap cho các metric khác).

## 4. Chứng minh cơ chế: centroid degeneracy

**Tập probe cố định** (`centroid.py`, tạo một lần):
- 1024 câu val, mỗi câu che **một từ**.
- Một MLM **oracle** (`bert-base-uncased` đã pretrain, *chỉ dùng để tạo tập đánh giá*) đề xuất 8 phương án điền hợp lý v₁…v₈ cùng xác suất, và độ mơ hồ (entropy) của vị trí đó.
- Mỗi phương án được đưa qua **target encoder của chính mô hình**, cho 8 target hợp lý z₁…z₈ tại vị trí bị che.

Các chỉ số được log trong `diag.jsonl` ở mỗi lần `diag` (theo thời gian), và lưu cho từng probe ở các epoch eval (`centroid_epXXX.pt`):

| Chỉ số | Ý nghĩa | MSE (lý thuyết) | Energy (lý thuyết) |
|---|---|---|---|
| `centroid_gap` | cos(output, tâm có trọng số của các zₘ) − maxₘ cos(output, zₘ) | **> 0**: gần tâm hơn mọi phương án | **< 0**: mỗi mẫu nằm trên một phương án |
| `offmanifold` | khoảng cách tới phương án gần nhất / khoảng cách giữa các phương án | lớn | nhỏ |
| `pred_norm`, `sample_norm` | ‖output‖ / ‖z*‖ | **< 1**: trung bình các vector chuẩn hoá bị co lại | ≈ 1 cho từng mẫu |
| `n_modes` | số phương án khác nhau mà K mẫu phủ được | = 1 | > 1 ở vị trí mơ hồ |
| `tgt_alt_spread_rel`, `bb_alt_spread_rel` | các phương án còn **tách biệt** đến đâu trong không gian target / backbone | giảm theo thời gian nếu encoder **gộp** phương án | ít giảm hơn |

Mọi chỉ số được tách theo nửa **ít mơ hồ** (`_lo`) và **mơ hồ hơn** (`_hi`), vì lý thuyết dự đoán centroid degeneracy tăng theo độ mơ hồ.

**Các tiêu chí đặt trước khi chạy** (báo cáo tự đánh giá *PASS / FAIL / inconclusive*, kèm khoảng tin cậy bootstrap 95% trên các probe):
- **C1:** output của MSE là centroid ở vị trí mơ hồ (`centroid_gap_hi` > 0), ở cả `mse_topk` và `mse_last`.
- **C2:** mẫu của Energy ít giống centroid hơn output của MSE, trên **cùng các probe** (Δ gap < 0), cho từng loại target.
- **C3:** `mse_topk` **không sập** (nhờ top-k + LN) nhưng output **vẫn là centroid**. Đây là luận điểm "top-k LN chống sập, nhưng centroid degeneracy là cố hữu của MSE".
- **C4:** MSE gộp các phương án ở mức encoder nhiều hơn Energy (mức thay đổi độ tách biệt từ epoch 0 đến epoch cuối, Energy − MSE > 0).

Lưu ý trung thực cho C4: theo lập luận ở §4 của đề cương, điểm kỳ vọng tại optimum của mọi scoring rule proper đều giảm khi encoder gộp các phương án. Energy score được dự đoán là **làm yếu** động lực gộp, chứ không xoá hẳn. C1–C3 là cơ chế ở **predictor** (nơi Energy khác MSE về bản chất); C4 kiểm tra xem khác biệt ở **encoder** có đo được không.

## 5. Chạy

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # bản CUDA hợp với driver
pip install -r requirements.txt

GPUS=0,1,2,3 bash scripts/run_scale.sh                       # 1 máy, 4 GPU
nohup env GPUS=0,1,2,3 bash scripts/run_scale.sh > ss.log 2>&1 &   # chạy nền
ARMS="energy_topk mse_topk" bash scripts/run_scale.sh         # chỉ một số nhánh
```

Thứ tự công việc của script:
1. Tạo corpus `NUM_TRAIN_SENTENCES` câu, cache benchmark và tập probe centroid, **mỗi thứ một lần**. Bước này cần internet để stream C4, tải dataset từ Hugging Face và tải oracle `bert-base-uncased`.
2. Train các nhánh qua một hàng đợi chung: mỗi GPU một worker, GPU nào rảnh thì nhận nhánh kế tiếp.
3. Khi **mọi** nhánh đã xong: `plot_point_clouds.py` (point cloud), `collect_downstream.py` (bảng downstream), `analyze_scale.py preds` (GPU) rồi `report`. Mọi thứ ghi vào `results/scale_<N>/` (mặc định `results/scale_10M/`).

**Nhiều máy:**
- **Cách A, các máy dùng chung ổ:** chạy cùng một lệnh trên mỗi máy, các nhánh tự chia nhau.
- **Cách B, không dùng chung ổ:** `NUM_NODES=2 NODE_RANK=0|1 …`. Chạy xong thì `rsync` các thư mục `runs/scale_<N>/<arm>/` về một máy, rồi chạy `ANALYZE_ONLY=1 bash scripts/run_scale.sh`.

**Chạy tiếp sau khi bị ngắt:** chạy lại đúng lệnh cũ. Nhánh đã xong được bỏ qua; nhánh dở dang tiếp tục từ `last.pt`.

## 6. Tài nguyên ước tính

- **Bộ nhớ:** `GRAD_ACCUM=auto` tự chia batch 1024 cho vừa GPU, nên không cần chỉnh tay.
- **Đĩa:** khoảng 55 GB cho 12 nhánh (mỗi nhánh có 5 backbone khoảng 0,4 GB và `last.pt` khoảng 1,8 GB).
- **Thời gian:** đo ở lần chạy 1M trước (chỉ phần train, 50 epoch): Energy 2,9 giờ, T-JEPA MSE 2,2 giờ, data2vec 2,0 giờ, BERT 1,6 giờ. Các nhánh mới **chưa đo**, ước lượng: SpanBERT khoảng 1,7 giờ; ELECTRA khoảng 2 giờ (thêm generator 1/3 độ rộng); Naive T-JEPA khoảng 2,2 giờ; BootBERT khoảng 2,5 giờ (thêm teacher và decoder); VICReg và Barlow Twins khoảng 3 giờ (hai lượt encoder cùng projector 8192 chiều). Mỗi nhánh cộng thêm phần đánh giá benchmark 6 lần.

| Cấu hình (12 nhánh) | Ở 1M × 50 epoch (chỉ train) | Ở 10M × 30 epoch mặc định (khoảng 6 lần) |
|---|---|---|
| 1 GPU | khoảng 28 giờ | khoảng 170 giờ |
| 4 GPU | khoảng 8 giờ | khoảng 45 giờ |
| từ 12 GPU trở lên | khoảng 3 giờ (bằng nhánh dài nhất) | khoảng 18 giờ |

Ở 10M, tạo corpus mất khoảng 1,7 giờ CPU (một lần). Benchmark chạy ở epoch 0, 10, 20, 30.

## 7. Output

Hai thư mục tách riêng (đổi bằng `CKPT_DIR=…` và `RESULTS_DIR=…`):

```
runs/scale_10M/                     CHECKPOINT (CKPT_DIR, nặng, gitignore)
├── <arm>/                          bert_mlm, spanbert, electra, d2v, bootbert, vicreg, barlow_twins, naive_tjepa,
│                                   energy_topk, mse_topk, mse_last, energy_last
│   ├── config.yaml, train.log, last.pt, backbone_ep010…050.pt
│   ├── centroid_ep000.pt, centroid_ep010…050.pt     chỉ số centroid cho từng probe
│   └── logs/{train,val,diag,downstream}.jsonl       diag.jsonl có thêm các khoá cd/*
└── units_ep050_<arm>.pt            kết quả benchmark từng đơn vị (5 head seed) cho kiểm định ghép cặp

results/scale_10M/                  KẾT QUẢ (RESULTS_DIR, nhẹ, gitignore)
├── fig_points_{tokens,sentences}.{png,pdf}      point cloud 2×5 (7 baseline + Naive T-JEPA + 2 ours)
├── fig_points_{tokens,sentences}_2x2.{png,pdf}  2×2: data2vec → Naive T-JEPA → T-JEPA MSE top-8 → Energy T-JEPA top-8
│                                   (cụm bị collapse: khoanh nét đứt + ô phóng to ghi hệ số zoom)
├── downstream_tables.md            3 bảng downstream ở epoch cuối (token · GLUE · QA)
├── report.md                       kiểm định ghép cặp, lưới 2×2, cơ chế centroid C1–C4, so với baseline
├── fig_grid_{training,downstream,interaction}.png
├── fig_centroid.png                các chỉ số centroid theo thời gian
├── fig_centroid_ambiguity.png      ít mơ hồ so với mơ hồ, ở epoch cuối
├── fig_vs_baselines_{training,downstream}.png
├── logs/<arm>/                     bản sao các log jsonl, train.log, config.yaml
└── run_info.txt                    ngân sách (số câu, epoch, batch), commit git, thời điểm xong
```

## 8. Đọc báo cáo (`results/scale_<N>/report.md`)

1. **End of training:** loss (energy score ở β=1, sai số bình phương của trung bình), độ phân tán, rank, cos và trạng thái collapse của lưới 2×2.
2. **Benchmark ở epoch 50** cho các nhánh của lưới 2×2, kèm mức majority-class.
3. **Kiểm định ghép cặp trong lưới 2×2:** loss khi giữ nguyên target, và target khi giữ nguyên loss.
4. **Tương tác loss × target** (bootstrap ghép cặp).
5. **Centroid degeneracy:** bảng chỉ số (ít / nhiều mơ hồ), Δ Energy − MSE trên cùng probe, mức encoder gộp phương án từ epoch 0, và **kết luận cho C1–C4**.
6. **Energy T-JEPA so với các baseline:** BERT, SpanBERT, data2vec, BootBERT, VICReg, Barlow Twins và T-JEPA MSE kiểu I-JEPA, gồm trạng thái cuối, điểm benchmark và kiểm định ghép cặp. Bảng centroid (mục 5) có thêm BootBERT, một predictor dạng điểm khác.

**Mã hoá màu:** xanh dương = energy score, cam = MSE, xanh lá = latent prediction (data2vec nét liền, BootBERT nét đứt), vàng = MLM (BERT nét liền, SpanBERT nét đứt), xám = joint embedding (VICReg nét liền, Barlow Twins nét đứt). Với T-JEPA: nét liền ● = target top-8, nét đứt ■ = target layer cuối.

## 9. Giới hạn

- Mỗi nhánh chạy **một seed pretrain**. Kiểm định ghép cặp chỉ tính độ bất định của tập test, tập probe và linear probe, chưa tính độ biến thiên giữa các seed. Muốn tính thêm, chạy lại với `EXTRA="seed=1" CKPT_DIR=runs/scale_1M_s1 RESULTS_DIR=results/scale_1M_s1`.
- Oracle là một MLM đã pretrain trên dữ liệu khác. Các phương án nó đề xuất là xấp xỉ của "các cách điền hợp lý", không phải phân phối thật.
- Các siêu tham số dùng chung, không tinh chỉnh riêng cho từng baseline.
