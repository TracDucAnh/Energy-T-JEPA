# Lưới 2×2: loss × target, cộng baseline data2vec (chạy trên máy GPU của bạn)

Thí nghiệm này trả lời hai câu hỏi trên **cùng một backbone**:

1. Energy T-JEPA có tốt hơn T-JEPA chuẩn (point predictor + MSE) không?
2. Kết quả đó có phụ thuộc vào cách tạo target (trung bình top-8 layer kiểu data2vec, hay chỉ layer cuối) không?

|                                   | target top-8 (`data2vec`) | target layer cuối (`last_layer`) |
|---|---|---|
| **Energy T-JEPA** (β = 1, K = 4, có ε) | `es_top8` | `es_last` |
| **T-JEPA, point MSE** (không ε, K = 1) | `mse_top8` | `mse_last` |

Mọi thứ khác giống hệt nhau giữa 4 nhánh:
- encoder đọc `[MASK]` và predictor transformer;
- EMA τ 0.996 → 1;
- 1 triệu câu C4 và seed 0;
- 30 epoch, batch 512;
- downstream (SST-2, AG News, SNLI; backbone đóng băng + linear probe 5 epoch) **mỗi 5 epoch**, tính cả epoch 0.

Target `last_layer` là layer cuối của EMA encoder cộng LayerNorm không tham số.

### Baseline `d2v`: data2vec theo paper gốc

Nhánh thứ năm là **data2vec chuẩn**, dùng làm mốc để so với hai phiên bản Energy T-JEPA (`es_top8`, `es_last`).
Mọi thành phần riêng của phương pháp được đặt theo paper (Baevski et al., 2022, §3.3–3.4, §4.3):

| Thành phần | data2vec (`d2v`) | Energy T-JEPA |
|---|---|---|
| Đầu dự đoán | **linear head** 768→768 trên layer cuối của student | predictor transformer 4 layer + ε |
| Loss | **Smooth L1, β = 4** (điểm) | energy score (phân phối) |
| Target | **output FFN trước residual cuối** của **top-10** block, LN không tham số từng block, lấy trung bình | top-8 block output (hoặc layer cuối), LN |
| Masking | **15% token đơn lẻ, 80% [MASK] / 10% ngẫu nhiên / 10% giữ nguyên** | 25% theo span 1–5, tất cả [MASK] |
| EMA τ | **0.999 → 0.9999 trong 10% đầu**, rồi giữ nguyên | 0.996 → 1 suốt quá trình |

Phần dùng chung với mọi nhánh: backbone BERT-base, 1M câu C4, AdamW lr 2e-4, batch 512, 30 epoch, seed 0, protocol downstream.

**Những chỗ khác paper gốc (cố ý, để so sánh công bằng):**
- backbone BERT-base thay vì RoBERTa-base; dữ liệu là 1M câu ngắn (≤ 128 token) thay vì BookCorpus + Wikipedia theo khối 512 token; 30 epoch thay vì 1M update;
- dùng optimizer và lịch LR chung của project (data2vec: Adam, lịch tri-stage);
- τ đạt 0.9999 sau 10% số step, giữ đúng *tỉ lệ* của paper (100k / 1M update);
- loss Smooth L1 lấy trung bình trên các chiều, nên thang có thể khác cài đặt fairseq một hằng số (Adam gần như không nhạy với điều này);
- random token trong 10% được lấy đều từ id ≥ 999 của vocab `bert-base-uncased` (bỏ qua token đặc biệt và `[unused]`).

## Giả thuyết (ghi trước khi chạy)

- **H1 (loss):** `es_*` so với `mse_*` khi giữ nguyên target.
- **H2 (target):** `*_top8` so với `*_last` khi giữ nguyên loss.
- **H3 (tương tác):** energy score giúp nhiều hơn khi target là layer cuối.
  - Nếu `mse_last` sập còn `es_last` không, thì chính loss đã thay được "bộ ổn định" của data2vec.
  - Nếu cả hai `*_last` đều sập, thì top-8 là yếu tố chống sập và nên được báo cáo như vậy.
- **H4 (so với data2vec):** `es_top8` và `es_last` so với `d2v`, về biểu diễn (rank, participation ratio, cos) và downstream.

## 1. Yêu cầu

- GPU NVIDIA hỗ trợ **bf16** (Ampere trở lên: A100, A6000, RTX 30xx/40xx, H100…).
- **Bộ nhớ GPU:** batch 512 đo được peak khoảng **44 GB** cho nhánh energy score ở worst case (mọi câu dài 128 token) trên A100-80GB. Nhánh MSE và `d2v` tốn ít hơn. Với GPU nhỏ hơn, xem mục 3.
- **Đĩa:** khoảng 25 GB cho 5 nhánh. Mỗi nhánh lưu 6 backbone (epoch 5, 10, …, 30; mỗi file khoảng 0,4 GB) và `last.pt` (khoảng 1,8 GB), cộng dữ liệu khoảng 1 GB.
- **Internet ở lần chạy đầu:** để stream C4, tải tokenizer `bert-base-uncased` và 3 bộ downstream từ Hugging Face.
- **Python 3.10+**:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # chọn bản CUDA hợp với driver của bạn
pip install -r requirements.txt
```

## 2. Chạy

```bash
# 1 GPU: 5 nhánh chạy lần lượt
bash run_grid.sh

# chỉ chạy một số nhánh (vd. chỉ phép so sánh với data2vec)
ARMS="es_top8 es_last d2v" bash run_grid.sh

# nhiều GPU: nhánh thứ i chạy trên GPU (i mod số GPU), song song
GPUS=0,1,2,3 bash run_grid.sh

# chạy nền, an toàn khi mất kết nối SSH
nohup bash run_grid.sh > grid.log 2>&1 &
```

Script làm theo thứ tự:
1. Tạo corpus 1M câu tại `data/c4_sentences` nếu chưa có (khoảng 10 phút), rồi tạo cache downstream **một lần** (để các nhánh chạy song song không ghi đè cache của nhau).
2. Train các nhánh (mặc định cả 5).
3. Chạy `analyze_grid.py preds` trên GPU: dự đoán từng mẫu test của backbone epoch 30 với 5 head seed.
4. Chạy `analyze_grid.py report`: vẽ hình và viết báo cáo.

**Chạy tiếp sau khi bị ngắt:** chạy lại đúng lệnh cũ. Nhánh đã xong (đã có downstream ở epoch 30) được bỏ qua; nhánh dở dang tiếp tục từ `last.pt`.

Các biến môi trường tuỳ chọn:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `GPUS` | `0` | danh sách GPU, phân tách bằng dấu phẩy |
| `GRID_DIR` | `runs/grid` | thư mục output |
| `DATA_DIR` | `data/c4_sentences` | corpus đã tokenize |
| `CACHE_DIR` | `data/downstream_cache` | cache downstream |
| `ARMS` | `es_top8 mse_top8 es_last mse_last d2v` | các nhánh cần chạy |
| `EXTRA` | rỗng | override thêm, áp dụng **cho mọi nhánh** (vd. `optim.batch_size=256`) |
| `PYTHON` | `python` | trình thông dịch |

## 3. GPU ít bộ nhớ hơn

Kiểm tra trước với nhánh tốn bộ nhớ nhất:

```bash
python pretrain.py --setting ema --probe_memory \
  --set loss.objective=energy model.target=data2vec optim.batch_size=512
```

Nếu báo không vừa, giảm batch **cho mọi nhánh** qua `EXTRA`, ví dụ `EXTRA="optim.batch_size=256" bash run_grid.sh`.
- Mọi nhánh phải dùng cùng batch thì so sánh mới công bằng.
- Batch nhỏ hơn thì số step mỗi epoch tăng. Warmup tính theo step (3500, tối đa 10% tổng số step) nên tự điều chỉnh; LR giữ nguyên.
- Kết quả với batch khác sẽ không so trực tiếp được với các run 30 epoch trên Modal.

## 4. Thời gian ước tính

Trên A100-80GB (đo trên Modal): nhánh energy score khoảng **2,5 giờ**. Nhánh MSE và `d2v` nhanh hơn chút, vì predictor chỉ chạy 1 lần (`d2v` chỉ có một lớp linear); hai nhánh này chưa đo riêng. Bảy lần eval downstream thêm khoảng 10 phút mỗi nhánh.

| Cấu hình | Thời gian (5 nhánh) |
|---|---|
| 1 × A100 | khoảng 11–12 giờ |
| 5 × A100 | khoảng 2,5–3 giờ |
| 4 × A100 | khoảng 5 giờ (GPU 0 chạy 2 nhánh) |

GPU khác thì tỉ lệ theo throughput: `train.log` in ra `tok/s` mỗi 50 step; A100 đạt khoảng 92k tok/s.

## 5. Theo dõi trong lúc chạy

```bash
tail -f runs/grid/es_top8/train.log                 # loss, disp, grad norm, tok/s, dòng [diag]
python analyze_run.py runs/grid/es_top8              # 3 hình cho một nhánh, chạy được giữa chừng
python analyze_grid.py report --grid_dir runs/grid   # báo cáo tạm (bỏ qua phần kiểm định nếu chưa có preds)
```

Dòng `[diag] … ⚠ POSSIBLE COLLAPSE` chỉ là cảnh báo heuristic: một chỉ số rank/std tụt dưới 25% giá trị ở step 0. Các run trước có cảnh báo này trong warmup rồi hồi phục, nên hãy xem đường cong theo thời gian.

## 6. Output

```
runs/grid/
├── es_top8/  mse_top8/  es_last/  mse_last/  d2v/
│   ├── train.log                     stdout của pretrain.py
│   ├── config.yaml                   cấu hình đầy đủ của nhánh
│   ├── logs/{train,val,diag,downstream}.jsonl
│   ├── backbone_ep005…030.pt         backbone (target encoder) ở mỗi lần eval (epoch 0 = random init, không lưu)
│   └── last.pt                       checkpoint để resume
├── preds_ep030_<arm>.pt              dự đoán từng mẫu test (5 head seed)
└── report/
    ├── report.md
    ├── fig_grid_training.png
    ├── fig_grid_downstream.png
    ├── fig_vs_d2v_training.png
    └── fig_vs_d2v_downstream.png
```

## 7. Đọc báo cáo (`report/report.md`)

**Bảng 1 — cuối quá trình train.** Các cột so được giữa mọi nhánh:
- `val ES (β=1)`: energy score với β = 1. Với point predictor, nó bằng E‖ŷ − z‖.
- `val ‖μ−z‖²/D`: sai số bình phương của *dự đoán trung bình*. Với nhánh ES, đây là ước lượng không chệch qua K mẫu. Với nhánh MSE, nó chính là loss.
- `val disp (β=1)`: = 1 nghĩa là các mẫu được calibrate; nhánh MSE bằng 0 theo định nghĩa.

Lưu ý: mỗi nhánh có không gian target EMA riêng, nên chênh lệch loss chỉ mang tính tham khảo. Kết luận chính dựa trên downstream và trạng thái collapse.

Cột `collapse` phân loại theo trạng thái cuối:
- **complete collapse**: std của target token (đã L2-normalize, nhân √D) < 0,1, *hoặc* cos trung bình giữa các câu > 0,99;
- **dimensional collapse**: participation ratio của câu, *hoặc* rank của target, dưới 25% giá trị ở step 0;
- còn lại là **no collapse**.

Cột `worst dip` ghi mức participation ratio thấp nhất trong suốt quá trình train.

**Bảng 2 — accuracy theo epoch** (0, 5, …, 30), từng task.

**Bảng 3 — kiểm định ghép cặp** ở epoch 30: McNemar exact trên cùng các mẫu test, head seed 0, hiệu chỉnh Holm cho cả 12 kiểm định. Bốn contrast:

| contrast | so sánh | trả lời |
|---|---|---|
| objective (top-8 targets) | `es_top8` vs `mse_top8` | H1 với target top-8 |
| objective (last-layer targets) | `es_last` vs `mse_last` | H1 với target layer cuối |
| target (Energy T-JEPA) | `es_last` vs `es_top8` | H2 với energy score |
| target (point MSE) | `mse_last` vs `mse_top8` | H2 với MSE |

Cột `Δ over head seeds` cho thấy riêng độ ngẫu nhiên của linear probe làm Δ dao động bao nhiêu.

**Bảng 4 — tương tác** (H3): (ES − MSE)|layer cuối − (ES − MSE)|top-8, kèm khoảng tin cậy 95% bằng bootstrap ghép cặp trên các mẫu test. Nếu khoảng tin cậy không chứa 0 thì có tương tác.

**Hình:**
- `fig_grid_training.png`: loss, độ phân tán, rank, participation ratio, cos theo thời gian.
- `fig_grid_downstream.png`:
  - hàng trên: accuracy theo epoch;
  - hàng dưới: biểu đồ tương tác 2×2 ở epoch 30. Hai đường song song nghĩa là không có tương tác.

**Bảng 5 — Energy T-JEPA so với data2vec** (H4), chỉ có khi nhánh `d2v` đã chạy:
- trạng thái cuối của 3 nhánh `d2v`, `es_top8`, `es_last`: participation ratio, rank và cos của câu, cos của token, trạng thái collapse, accuracy ở epoch cuối;
- McNemar ghép cặp `es_top8` vs `d2v` và `es_last` vs `d2v` cho từng task (Holm trên 6 kiểm định).

Loss của data2vec (Smooth L1 trên target của nó) **không so được** với loss của Energy T-JEPA, vì mỗi phương pháp có target và hàm loss riêng. Vì vậy phần này chỉ so trên **không gian biểu diễn của backbone** (feature dùng cho downstream) và trên accuracy. Riêng panel "rank của target" chỉ để tham khảo.

**Hình:**
- `fig_vs_d2v_training.png`: chẩn đoán collapse theo thời gian cho 3 nhánh: participation ratio và rank của câu, cos của câu và token, std của câu đã L2-normalize, rank của target.
- `fig_vs_d2v_downstream.png`: accuracy theo epoch cho từng task, cộng một panel Δ (arm − data2vec) ở epoch 30, có khoảng tin cậy 95% ghép cặp khi đã có `preds`.

**Mã hoá màu:** màu là loss (xanh dương = energy score, cam = MSE, xanh lá = data2vec). Kiểu nét và marker là target (nét liền ● = top-8, nét đứt ■ = layer cuối, ◆ = target của data2vec).

## 8. Giới hạn

- Mỗi nhánh chạy **một seed**. Từ kinh nghiệm các run trước, hai run gần như tương đương có thể lệch khoảng 2 điểm trên SST-2. Kết luận chắc chắn nhất đến từ các khác biệt lớn (collapse hay không) và từ AG News/SNLI, vì hai tập test này lớn.
- Kiểm định McNemar chỉ tính độ không chắc chắn của tập test và của linear probe, chưa tính độ biến thiên giữa các seed pretrain. Muốn tính thêm, chạy lại cả lưới với `EXTRA="seed=1"` và `GRID_DIR=runs/grid_s1`.
