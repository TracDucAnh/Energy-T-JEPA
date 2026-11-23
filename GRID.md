# Lưới thí nghiệm: loss × target, EMA vs SIGReg, baseline data2vec (chạy trên máy GPU của bạn)

Thí nghiệm này trả lời hai câu hỏi trên **cùng một backbone**:

1. Energy T-JEPA có tốt hơn T-JEPA chuẩn (point predictor + MSE) không?
2. Kết quả đó có phụ thuộc vào cách tạo target (trung bình top-8 layer kiểu data2vec, hay chỉ layer cuối) không?

|                                   | target top-8 (`data2vec`) | target layer cuối (`last_layer`) |
|---|---|---|
| **Energy T-JEPA** (β = 1, K = 4, có ε) | `es_top8` | `es_last` |
| **T-JEPA, point MSE** (không ε, K = 1) | `mse_top8` | `mse_last` |
| **Energy T-JEPA, SIGReg** (không EMA) | `es_top8_sigreg` | `es_last_sigreg` |
| **Context visible-only** (kiểu I-JEPA), Energy / MSE | `es_top8_vis` / `mse_top8_vis` | |
| **data2vec** (baseline, xem bên dưới) | `d2v` | |

Mọi thứ khác giống hệt nhau giữa các nhánh của lưới 2×2:
- encoder đọc `[MASK]` và predictor transformer;
- EMA τ 0.996 → 1;
- 1 triệu câu C4 và seed 0;
- 30 epoch, batch 512;
- downstream **mỗi 5 epoch**, tính cả epoch 0: POS, NER, GLUE (CoLA, SST-2, MRPC, STS-B, QQP, MNLI-m/mm, QNLI, RTE) và SQuAD, với backbone đóng băng và head tuyến tính (chi tiết trong README).

Target `last_layer` là layer cuối của EMA encoder cộng LayerNorm không tham số.

### Hai nhánh visible-only: context đúng kiểu JEPA

`es_top8_vis` và `mse_top8_vis` giống hệt `es_top8` / `mse_top8` (target top-8, EMA, cùng loss), **chỉ khác phía context**:
- **encoder không bao giờ thấy span bị che**: span bị loại khỏi attention, chứ không thay bằng `[MASK]`;
- **predictor được hỏi bằng mask token học được cộng vị trí** tại mỗi vị trí bị che; với Energy T-JEPA, ε chỉ được cộng ở đó.

Pilot 3 epoch với visible-only + target layer cuối đã sập. Hai nhánh này kiểm tra visible-only khi có target top-8 và lịch 30 epoch đầy đủ.

### Hai nhánh SIGReg: Energy T-JEPA không dùng EMA

`es_top8_sigreg` và `es_last_sigreg` giống hệt `es_top8` / `es_last` (encoder, predictor, energy score, masking, công thức target), **chỉ khác cơ chế chống sập**:
- không có teacher EMA; target được tính bởi **chính encoder đó** trên câu đầy đủ;
- target tính ở **eval mode** (không dropout) nhưng **có gradient**, như LeJEPA không dùng stop-grad;
- loss là `(1−λ)·ES + λ·SIGReg`, λ = 0,05, với SIGReg áp lên đúng các token target mà energy score dự đoán (lấy mẫu 8192 token).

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
- **H6 ([MASK] hay visible-only):** `es_top8_vis` so với `es_top8`, và `mse_top8_vis` so với `mse_top8`. Nếu bản visible-only không sập và downstream ngang hoặc tốt hơn, mô hình có thể chuyển sang context thuần JEPA mà vẫn ổn định.
- **H5 (EMA vs SIGReg):** §4 của đề cương dự đoán rằng chỉ ràng buộc ngân sách biên (SIGReg) mới biến collapse thành trung tính. Trường hợp quyết định là target layer cuối: nếu `es_last` (EMA) sập mà `es_last_sigreg` không, đó là bằng chứng trực tiếp cho §4.

## 1. Yêu cầu

- GPU NVIDIA hỗ trợ **bf16** (Ampere trở lên: A100, A6000, RTX 30xx/40xx, H100…).
- **Bộ nhớ GPU:** batch 512, worst case (mọi câu dài 128 token), đo trên A100-80GB:
  - nhánh EMA energy score: peak khoảng **44 GB**; nhánh MSE và `d2v` tốn ít hơn;
  - nhánh **SIGReg**: khoảng **68 GB** (đo với thiết kế SIGReg cũ; thiết kế mới dự kiến tương đương), vì gradient đi qua cả lượt tính target. Cần GPU 80 GB, hoặc giảm batch cho **mọi** nhánh (mục 3).
- **Đĩa:** khoảng 35 GB cho 7 nhánh. Mỗi nhánh lưu 6 backbone (epoch 5, 10, …, 30; mỗi file khoảng 0,4 GB) và `last.pt` (khoảng 1,8 GB), cộng dữ liệu khoảng 1 GB.
- **Internet ở lần chạy đầu:** để stream C4, tải tokenizer `bert-base-uncased` và 3 bộ downstream từ Hugging Face.
- **bash** (3.2 trở lên) và **Python 3.10+**:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # chọn bản CUDA hợp với driver của bạn
pip install -r requirements.txt
```

## 2. Chạy

### Một máy

```bash
bash run_grid.sh                          # 1 GPU: các nhánh chạy lần lượt
GPUS=0,1,2,3 bash run_grid.sh             # 4 GPU, song song
ARMS="es_top8 es_top8_sigreg" bash run_grid.sh   # chỉ một số nhánh
nohup env GPUS=0,1,2,3 bash run_grid.sh > grid.log 2>&1 &   # chạy nền, an toàn khi mất SSH
```

Mỗi GPU có một *worker* lấy nhánh kế tiếp còn trống từ một **hàng đợi chung** (`runs/grid/.claims/`). GPU nào xong trước thì nhận việc tiếp, nên tải được cân bằng tự động. Các nhánh dài nhất (SIGReg) được xếp lên đầu hàng đợi.

### Nhiều máy (2 hoặc 4 máy) chạy cùng lúc

**Cách A — các máy dùng chung ổ lưu trữ** (NFS, Lustre, ổ mạng…), cùng một thư mục project:

```bash
# chạy đúng lệnh này trên MỖI máy, cùng lúc
GPUS=0,1,2,3 bash run_grid.sh
```

- Mọi GPU trên mọi máy cùng lấy việc từ một hàng đợi; mỗi nhánh chạy đúng một lần.
- Dữ liệu và cache chỉ do một máy tạo, các máy khác chờ.
- Máy nào hoàn thành nhánh cuối cùng sẽ tự chạy phân tích, đúng một lần.
- Thêm máy giữa chừng cũng được: máy mới chỉ nhận các nhánh chưa ai nhận.

**Cách B — các máy KHÔNG dùng chung ổ:** chia tĩnh các nhánh theo `NUM_NODES` / `NODE_RANK`:

```bash
# 2 máy
NUM_NODES=2 NODE_RANK=0 GPUS=0,1,2,3 bash run_grid.sh    # máy 1
NUM_NODES=2 NODE_RANK=1 GPUS=0,1,2,3 bash run_grid.sh    # máy 2

# 4 máy: NUM_NODES=4 và NODE_RANK = 0, 1, 2, 3 trên từng máy
```

Nhánh thứ i (theo thứ tự trong `ARMS`) thuộc về máy `i mod NUM_NODES`. Khi tất cả xong, gom kết quả về một máy rồi chạy phân tích:

```bash
rsync -a may2:/duong/dan/project/runs/grid/ runs/grid/      # lặp lại cho từng máy khác
ANALYZE_ONLY=1 GPUS=0 bash run_grid.sh
```

Ở cách B, mỗi máy tự tạo corpus. `prepare_data.py` đọc C4 theo thứ tự cố định nên các máy sẽ ra cùng 1M câu. Để chắc chắn tuyệt đối, có thể tạo trên một máy rồi `rsync` thư mục `data/` sang các máy kia trước khi chạy.

### Thứ tự công việc của script
1. Tạo corpus 1M câu tại `data/c4_sentences` (khoảng 10 phút) và cache downstream, mỗi thứ **một lần**.
2. Train các nhánh qua hàng đợi.
3. Khi **mọi** nhánh đã xong: `analyze_grid.py preds` (GPU; dự đoán từng mẫu test ở epoch 30, 5 head seed), rồi `analyze_grid.py report` (vẽ hình, viết báo cáo).

**Chạy tiếp sau khi bị ngắt:** chạy lại đúng lệnh cũ. Nhánh đã xong (đã có downstream epoch 30) được bỏ qua; nhánh dở dang tiếp tục từ `last.pt`.
- Nếu một tiến trình bị kill trên cùng máy, claim của nó tự được nhận lại.
- Nếu **cả một máy** chết khi đang giữ nhánh (cách A), xoá claim của nhánh đó để máy khác nhận: `rm -r runs/grid/.claims/<arm>`.

Các biến môi trường tuỳ chọn:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `GPUS` | `0` | GPU của máy này, phân tách bằng dấu phẩy |
| `ARMS` | `es_top8_sigreg es_last_sigreg es_top8 es_last es_top8_vis mse_top8 mse_last mse_top8_vis d2v` | các nhánh và thứ tự ưu tiên |
| `NUM_NODES`, `NODE_RANK` | `1`, `0` | chia tĩnh nhánh giữa các máy (cách B) |
| `ANALYZE_ONLY` | `0` | `1` = chỉ chạy phân tích |
| `GRID_DIR` | `runs/grid` | thư mục output (cách A: phải nằm trên ổ chung) |
| `DATA_DIR` | `data/c4_sentences` | corpus đã tokenize |
| `CACHE_DIR` | `data/downstream_cache` | cache downstream |
| `EXTRA` | rỗng | override thêm, áp dụng **cho mọi nhánh** (vd. `optim.batch_size=256`) |
| `PYTHON` | `python` | trình thông dịch |

## 3. GPU ít bộ nhớ hơn

Kiểm tra trước với nhánh tốn bộ nhớ nhất (SIGReg):

```bash
python pretrain.py --setting sigreg --probe_memory \
  --set loss.objective=energy model.target=data2vec optim.batch_size=512
```

Nếu báo không vừa, giảm batch **cho mọi nhánh** qua `EXTRA`, ví dụ `EXTRA="optim.batch_size=256" bash run_grid.sh`.
- Mọi nhánh phải dùng cùng batch thì so sánh mới công bằng.
- Batch nhỏ hơn thì số step mỗi epoch tăng. Warmup tính theo step (3500, tối đa 10% tổng số step) nên tự điều chỉnh; LR giữ nguyên.
- Kết quả với batch khác sẽ không so trực tiếp được với các run 30 epoch trên Modal.

## 4. Thời gian ước tính

Trên A100-80GB (đo trên Modal):
- nhánh EMA energy score: khoảng **2,5 giờ**;
- nhánh SIGReg: khoảng **3,6 giờ** (đo với thiết kế cũ);
- nhánh MSE và `d2v`: nhanh hơn EMA chút, vì predictor chỉ chạy 1 lần (`d2v` chỉ có một lớp linear); chưa đo riêng.

Bảy lần eval downstream thêm khoảng 10 phút mỗi nhánh.

| Cấu hình (9 nhánh, hàng đợi chung) | Thời gian ước tính, chưa tính benchmark mới |
|---|---|
| 1 máy × 1 A100 | khoảng 24–25 giờ |
| 1 máy × 4 A100 | khoảng 7–8 giờ |
| 2 máy × 4 A100 (8 GPU) | khoảng 5–6 giờ |
| 3 máy × 3 A100 (9 GPU) | khoảng 3,6–4 giờ (bị giới hạn bởi nhánh SIGReg dài nhất) |

Từ 9 GPU trở lên thì không nhanh thêm, vì mỗi nhánh chạy trên một GPU. Thời gian khi đó bằng nhánh dài nhất.
Bộ benchmark mới (POS, NER, GLUE, SQuAD) cộng thêm khoảng 8–10 phút cho mỗi lần eval, tức khoảng 1 giờ mỗi nhánh.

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
├── es_top8/  mse_top8/  es_last/  mse_last/  d2v/  es_top8_sigreg/  es_last_sigreg/  es_top8_vis/  mse_top8_vis/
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
    ├── fig_vs_d2v_downstream.png
    ├── fig_ema_vs_sigreg_{training,downstream}.png
    ├── fig_points.png                 point cloud: data2vec + 3 bản target top-8 (plot_point_clouds.py)
    └── fig_points_last.png            point cloud: data2vec + 3 bản target layer cuối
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

**Bảng 6 — EMA so với SIGReg** (H5), chỉ có khi các nhánh `*_sigreg` đã chạy:
- trạng thái cuối của `es_top8`, `es_top8_sigreg`, `es_last`, `es_last_sigreg` (cùng các cột như bảng 5);
- McNemar ghép cặp SIGReg vs EMA, cùng target (`es_top8_sigreg` vs `es_top8`, `es_last_sigreg` vs `es_last`), Holm trên 6 kiểm định.

**Hình:**
- `fig_ema_vs_sigreg_training.png`: chẩn đoán collapse theo thời gian cho 4 nhánh.
- `fig_ema_vs_sigreg_downstream.png`: accuracy theo epoch cộng panel Δ (SIGReg − EMA) ở epoch 30.

Dòng đáng xem nhất là `es_last` so với `es_last_sigreg`. Nếu nhánh EMA sập (`collapse` khác "no collapse", accuracy gần mức chance) còn nhánh SIGReg thì không, đó là bằng chứng cho §4 của đề cương.

### Point cloud (`plot_point_clouds.py`, chạy tự động sau phân tích)

**`report/fig_points.png`** đặt 4 mô hình cạnh nhau: **data2vec · T-JEPA MSE · Energy T-JEPA EMA · Energy T-JEPA SIGReg**, ba bản sau dùng target top-8.
**`report/fig_points_last.png`** là ảnh song song cùng bố cục, với ba bản dùng **target layer cuối**. Cột data2vec giữ nguyên làm mốc chung.
- **Hàng 1:** embedding layer cuối của từng token (khoảng 25k token từ 1000 câu val cố định), tô màu theo loại từ.
- **Hàng 2:** vector câu (mean-pool, đúng feature dùng cho downstream) của 4000 câu AG News test cân bằng, tô màu theo chủ đề, kèm độ chính xác 10-NN theo chủ đề.

Embedding được L2-normalize rồi chiếu PCA, mỗi hàng dùng chung một trục. Mô hình sập hoàn toàn hiện ra thành một chấm, sập theo chiều thành vài cụm hoặc vệt; mô hình tốt thành đám mây rộng có cấu trúc. Mỗi panel ghi tỉ lệ phương sai PC1/PC2, tổng phương sai, effective rank và cos trung bình.

**Bảng 7 — [MASK] so với visible-only** (H6), chỉ có khi các nhánh `*_vis` đã chạy:
- trạng thái cuối và điểm benchmark của `es_top8`, `es_top8_vis`, `mse_top8`, `mse_top8_vis`;
- kiểm định ghép cặp visible-only vs [MASK] cho từng loss.

Hình: `fig_mask_vs_visible_training.png` (chẩn đoán collapse) và `fig_mask_vs_visible_downstream.png` (điểm theo epoch, cộng panel Δ).

**Mã hoá màu:** màu là loss / cơ chế chống sập (xanh dương = energy score + EMA, vàng cam = energy score + SIGReg, cam = MSE, xanh lá = data2vec). Kiểu nét và marker là target (nét liền ● = top-8, nét đứt ■ = layer cuối, ◆ = target của data2vec, nét chấm ▲ = top-8 với context visible-only).

## 8. Giới hạn

- Mỗi nhánh chạy **một seed**. Từ kinh nghiệm các run trước, hai run gần như tương đương có thể lệch khoảng 2 điểm trên SST-2. Kết luận chắc chắn nhất đến từ các khác biệt lớn (collapse hay không) và từ các tập test lớn (MNLI, QQP, QNLI, POS, NER, SQuAD). RTE (277), MRPC (408) và CoLA (1.043) có tập test nhỏ.
- Kiểm định McNemar chỉ tính độ không chắc chắn của tập test và của linear probe, chưa tính độ biến thiên giữa các seed pretrain. Muốn tính thêm, chạy lại cả lưới với `EXTRA="seed=1"` và `GRID_DIR=runs/grid_s1`.
