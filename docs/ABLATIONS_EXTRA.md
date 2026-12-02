# Ablation bổ sung: cần chạy gì, chạy thế nào, điền vào đâu

Các ablation và phân tích **đã có dữ liệu** đã được viết vào paper:
- `paper/ablations.tex` (phần chính): bảng target × objective, hình cơ chế (K, β, độ mơ hồ).
- `paper/additional_ablations.tex` (appendix): masking 40%, merge ở mức encoder, chi phí.

Hình được vẽ bằng `python src/plot_ablations.py`, xuất ra `results/paper_figures/ablations/`.

File này liệt kê các phần **còn để trống** (dấu `–` hoặc `[Result to be added]` trong `.tex`), kèm lệnh chạy.

| Mã | Câu hỏi | Arm cần chạy | Điền vào | Ưu tiên |
|---|---|---|---|---|
| B | Lợi ích đến từ **phân phối** hay chỉ từ **hình dạng loss** $d^\beta$? | `energy_K2_beta1.5_noise0`, `energy_K2_beta1.2_noise0`, `energy_K16_beta1.2` (+ tham chiếu `energy_K16_beta1.5`, `mse_topk`) | `tab:abl-noise` (ablations.tex) | 1 |
| E | Kết quả có vững qua **seed pretrain** không? | `bert_mlm_seed{1,2}`, `mse_topk_seed{1,2}`, `energy_K16_beta1.5_seed{1,2}` (seed 0 = arm không hậu tố) | `tab:abl-seeds` (ablations.tex) | 1 |
| F | Predictor transformer khác **linear head** của Data2vec thế nào? | `mse_topk_linear` (+ `mse_topk`) | đoạn *Predictor* (additional_ablations.tex) | 2 |
| I | Kết luận có phụ thuộc **probe tuyến tính** không? | eval lại backbone 10M với head MLP | đoạn *Probe* (additional_ablations.tex) | 2 |
| 3 | Ví dụ định tính | `qualitative_neighbors.py` | `tab:qualitative` (further_analysis.tex) | 3 |
| 4 | Thí nghiệm trên ảnh | chưa có code | đoạn *Images* (further_analysis.tex) | 3 |

Mọi arm chạy ở **1M câu × 50 epoch**, cùng giao thức với các study khác: cùng encoder, dữ liệu, optimizer, lịch học, batch 1024, đánh giá đóng băng mỗi 10 epoch. Nhờ vậy chúng so trực tiếp được với `runs/full_metric_1M` và `runs/ablation_1M`.

---

## 1. Chạy trên croissant (khuyến nghị: tham chiếu nằm sẵn ở đây)

```bash
# mọi arm (tham chiếu mse_topk, bert_mlm, energy_K16_beta1.5 được import từ runs/full_metric_1M nếu cùng config)
GPUS=0,1,2,3 bash scripts/run_ablation_extra.sh

# chỉ một phần, ví dụ B trước
ARMS="energy_K2_beta1.5_noise0 energy_K2_beta1.2_noise0 energy_K16_beta1.2 energy_K16_beta1.5 mse_topk" \
  GPUS=0,1 bash scripts/run_ablation_extra.sh

# phân tích: dự đoán cho paired test (GPU, 5 head seed) rồi report_extra.md
ANALYZE_ONLY=1 bash scripts/run_ablation_extra.sh
```

- Checkpoint: `runs/ablation_extra_1M/<arm>/`. Kết quả: `results/ablation_extra_1M/report_extra.md`.
- Tên arm: `energy[_K<n>][_beta<b>][_noise<d>]`, `mse_topk`, `mse_topk_linear`, `bert_mlm`, cộng hậu tố `_seed<n>` tuỳ chọn.
  - `noise0` tắt nhiễu của predictor: K mẫu trùng nhau, phần đẩy nhau bằng 0, nên energy score thành hồi quy một điểm với loss $d^\beta$.
  - `K2` là K nhỏ nhất energy score chấp nhận, và cũng rẻ nhất.

Thời gian ước tính trên một GPU của croissant (theo throughput ở 1M):

| Arm | Giờ/arm | Số arm | Tổng |
|---|---:|---:|---:|
| Energy K16 (β1.2; β1.5 seed 1, 2) | ~6.3 | 3 | ~19 |
| Energy noise0 (K2) | ~2.3 | 2 | ~5 |
| MSE top-k seed 1, 2 · linear head | ~2.2 | 3 | ~7 |
| BERT seed 1, 2 | ~1.6 | 2 | ~3 |
| **Tổng** | | 10 | **~34 GPU-giờ** |

## 2. Hoặc chạy trên Modal, rồi phân tích trên croissant

Tên arm trên Modal giống hệt (`ARM_OVERRIDES` và hậu tố `_seed<n>` trong `modal_runs/app.py`). Volume đã có corpus 1M và cache downstream.

```bash
export MODAL_PROFILE=anhtracducdinh
for a in energy_K2_beta1.5_noise0 energy_K2_beta1.2_noise0 energy_K16_beta1.2 mse_topk_linear \
         mse_topk_seed1 mse_topk_seed2 bert_mlm_seed1 bert_mlm_seed2 \
         energy_K16_beta1.5_seed1 energy_K16_beta1.5_seed2; do
  modal run --detach modal_runs/app.py::train_arm --arm $a --run-root ablation_extra_1M --epochs 50
done
# khi xong: tải về croissant rồi phân tích như mục 1
modal volume get energy-tjepa runs/ablation_extra_1M runs/ --force
ANALYZE_ONLY=1 bash scripts/run_ablation_extra.sh
```

A100 trên Modal chậm hơn khoảng 1,5 lần (batch chia 2–4 micro-batch), tức khoảng 50 GPU-giờ, khoảng 145 USD. Mỗi run có timeout 6 giờ; arm Energy K16 có thể cần chạy lại cùng lệnh một lần (tự `--resume`).

## 3. Probe MLP (I), trên backbone 10M sẵn có

```bash
for a in bert_mlm spanbert electra d2v bootbert mse_topk energy_topk_K16b15 energy_topk_K16b12; do
  python src/downstream.py --ckpt runs/full_metric_10M/$a/backbone_ep030.pt --head mlp \
    --out results/full_metric_10M/probe_mlp.jsonl
done
python src/downstream.py --ckpt runs/full_metric_10M/vicreg/backbone_ep010.pt --head mlp --out results/full_metric_10M/probe_mlp.jsonl
python src/downstream.py --ckpt runs/full_metric_10M/barlow_twins/backbone_ep006.pt --head mlp --out results/full_metric_10M/probe_mlp.jsonl
```

## 4. Ví dụ định tính (3)

```bash
python src/qualitative_neighbors.py --run_root runs/full_metric_10M --out results/full_metric_10M/qualitative.md
# hoặc trên Modal, với các checkpoint 10 epoch ở đó:
modal run modal_runs/app.py::qualitative --run-root sphere_1M_10ep
```

Script đọc `last.pt` (cần cả predictor) của `mse_topk` và `energy_topk_K16b15`. Với mỗi câu, script liệt kê:
- 30 completion mà oracle MLM cho là khả dĩ nhất;
- tỷ lệ mẫu Energy rơi gần từng completion;
- ba completion gần nhất với đầu ra MSE, kèm cosine tới centroid.

## 5. Thí nghiệm trên ảnh (4)

Chưa có code. Cần một bản I-JEPA nhỏ: ViT-S/16, ImageNet-100 hoặc CIFAR-100, che theo block, target EMA. Chạy hai objective (MSE và energy score, K=16, β=1,5) cùng ngân sách, rồi đo linear probe và centroid gap trên ảnh. Dự đoán của paper: energy **không** giúp nhiều trên ảnh.

---

## Sau khi có số

1. `results/ablation_extra_1M/report_extra.md`:
   - **Mục 1** cho GLUE, POS, SQuAD, gap, số completion phủ → `tab:abl-noise`.
   - **Mục B** (paired test có noise so với không noise) → viết kết luận vào đoạn *Distribution or loss shape?*.
   - **Mục E** (trung bình ± độ lệch qua 3 seed, Δ so với BERT cùng seed) → `tab:abl-seeds`.
   - **Mục F** → đoạn *Predictor*.
2. Vẽ lại các hình nếu cần: `python src/plot_ablations.py`. Upload `fig_abl_*.pdf` lên thư mục `figure/` trên Overleaf.
