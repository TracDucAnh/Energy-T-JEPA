# Energy T-JEPA

Baseline tối giản cho đề xuất *"From Centroids to Distributions: Replacing the Squared-Error
Objective in Text JEPA"* ([docs/Energy-T-JEPA.tex](docs/Energy-T-JEPA.tex)).

Kiến trúc T-JEPA (mặc định):

- **Context encoder** (BERT-base) đọc câu có các span target thay bằng `[MASK]`.
- **Predictor** (transformer hẹp) nhận hidden state của encoder tại mọi vị trí, cộng biến ẩn ε,
  và dự đoán biểu diễn target tại các vị trí bị che.
- **Target** = EMA encoder chạy trên câu đầy đủ, trung bình top-8 layer đã LayerNorm (kiểu data2vec).

Thiết kế này gần với data2vec. Khác biệt là predictor transformer riêng, biến ẩn ε và loss energy score
(thay cho linear head và hồi quy điểm). Tinh thần JEPA được giữ: dự đoán trong không gian ẩn, có EMA teacher, có predictor.

Energy T-JEPA chỉ thay hai thứ so với T-JEPA:

1. **Loss**: squared error → **energy score** (β = 1, K = 4 mẫu) — eq. (5), (8).

**Đối chứng chính** `--set loss.objective=mse`: cùng backbone (khởi tạo giống hệt), predictor **tất định**
(bỏ ε, K = 1), loss là squared error ‖ŷ − z‖²/D. Đây là T-JEPA chuẩn với point predictor.
`--set loss.beta=2.0` (vẫn giữ ε) chỉ là **ablation**: theo Remark 1 nó bằng squared error của *trung bình* các mẫu,
nên nó tách vai trò của kênh nhiễu khỏi vai trò của scoring rule.
2. **Biến ẩn ε ~ N(0, I) đưa vào predictor** (chính là z trong JEPA của LeCun), để predictor phát ra
   một phân phối thay vì một điểm.

Ablation hướng về I-JEPA: `--set model.context=visible_only` (encoder không bao giờ thấy các span target;
predictor được hỏi bằng mask token + vị trí, ε chỉ cộng ở đó) và `model.target=last_layer`
(layer cuối + LN không tham số) hoặc `model.target=last_layer_raw`. Trong pilot 3 epoch
(`jepa_b1`, `jepa_b2`), biến thể `visible_only` + `last_layer` **collapse hoàn toàn trong 500 step**
với cả MSE lẫn energy score. Bản T-JEPA với `[MASK]` + target thô (`tjepa_paper_b2`) thì collapse theo chiều ở mức câu.

Chống collapse (§4): **teacher EMA** (τ 0.996 → 1) tạo target theo `model.target`, chạy ở eval mode, với
**stop-gradient** trên target. Target top-K đã chuẩn hoá làm cho việc collapse trở nên "đắt" (xem §4 của đề cương).

Các run 30 epoch `ema` và `ema_beta2` trong `modal_runs/results/` dùng đúng cấu hình mặc định này.

## Cấu trúc

Mọi lệnh chạy **từ thư mục gốc của repo**. Các script trong `scripts/` tự `cd` về gốc và đưa `src/` vào
`PYTHONPATH`. Khi gọi tay `python src/<file>.py …`, Python tự thấy các module cùng thư mục `src/`.

```
README.md  requirements.txt
configs/default.yaml   toàn bộ hyper-parameter
src/                   mã Python (phẳng: các module import lẫn nhau theo tên)
scripts/               các study (run_*.sh, study_lib.sh) và make_figures.sh
docs/                  tài liệu từng study, đề cương (.tex), ảnh kiến trúc
paper/                 các file .tex của paper (gitignore)
modal_runs/app.py      chạy trên Modal (gitignore)
data/ runs/ results/ fonts/   dữ liệu, checkpoint, kết quả, font Times New Roman (gitignore)
```

**src/**, theo vai trò:

```
# mô hình và huấn luyện
tjepa.py               EnergyTJEPA: encoders + NoisyPredictor (ε) + EMA
energy_loss.py         energy_score()
baselines.py           BERT, SpanBERT, ELECTRA, BootBERT, VICReg, Barlow Twins trên cùng BERT-base → docs/BASELINES.md
lamb.py                optimizer LAMB chép từ ltgoslo/boot-bert (chỉ BootBERT dùng, recipe gốc)
data.py                dataset, length-grouped sampler, span-mask collator
prepare_data.py        câu tiếng Anh từ C4 → tokenize sẵn (.npy)
pretrain.py            stage 1 (+ gọi stage 2 mỗi 10 epoch)
# đánh giá và chẩn đoán
downstream.py          stage 2: freeze backbone, train head (POS, NER, GLUE, SQuAD)
paired_test.py         kiểm định ghép cặp (McNemar / bootstrap) giữa 2 backbone, nhiều head seed
diagnostics.py         chẩn đoán collapse (eval mode, câu + mask + noise cố định)
centroid.py            tập probe (oracle MLM) và các chỉ số centroid degeneracy
divergence.py          quy tắc phân kỳ định trước: onset, epoch báo cáo (checkpoint cuối trước onset)
# báo cáo của các study
analyze_run.py         hình cho 1 run + phần dùng chung của mọi hình (font, kích thước in, finish)
compare_runs.py        so sánh nhiều run khác nhau một setting
plot_diagnostics.py    diagnostics / downstream theo thời gian (nhiều run)
collect_downstream.py  bảng markdown kết quả downstream ở epoch cuối
analyze_scale.py       study scale: benchmark, kiểm định ghép cặp, lưới 2×2, cơ chế centroid, so với baseline
analyze_full_metric.py study full-metric: bảng downstream, kiểm định theo họ, cơ chế, hình mức che
analyze_ablation.py    study ablation: bảng downstream, kiểm định với K=4, chọn setting, cơ chế, chi phí
analyze_extra.py       ablation bổ sung (noise, predictor, seed) → docs/ABLATIONS_EXTRA.md
# hình của paper (CPU, từ kết quả đã có; chạy hết bằng scripts/make_figures.sh)
plot_main_results.py   Δ so với BERT (paired CI) và centroid theo thời gian, 10M
plot_divergence.py     phân kỳ của VICReg / Barlow Twins (appendix)
plot_ablations.py      cơ chế (K, β, độ mơ hồ), merge ở mức encoder, chi phí
plot_small_scale.py    appendix 1M: động học downstream + collapse, centroid MSE vs Energy
plot_point_clouds.py   point cloud 2×5 (GPU: cần checkpoint)
sphere_embeddings.py   embedding thật cho hình khối cầu (GPU)
plot_sphere.py         hình khối cầu (CPU, từ file .npz của sphere_embeddings.py)
qualitative_neighbors.py  ví dụ định tính: completion gần nhất của đầu ra predictor (GPU)
```

**scripts/**:

```
study_lib.sh           phần chung: budget, thư mục, hàng đợi GPU, dữ liệu, bảng nhánh, lấy lại nhánh đã xong
run_scale.sh           study scale (12 nhánh cùng budget) → docs/SCALE.md
run_full_metric.sh     mọi baseline + mọi biến thể T-JEPA (che 25% và 40%) → docs/FULL_METRIC.md
run_ablation.sh        ablation K, β của Energy T-JEPA → docs/ABLATION.md
run_ablation_extra.sh  ablation bổ sung: noise, linear head, seed → docs/ABLATIONS_EXTRA.md
make_figures.sh        vẽ lại mọi hình của paper và gom PDF cho Overleaf (xem dưới)
```

## Vẽ lại hình của paper

```bash
bash scripts/make_figures.sh            # mọi hình trừ khối cầu, vài phút, chỉ CPU
SPHERE=1 bash scripts/make_figures.sh   # thêm hình khối cầu (CPU nặng, khoảng 5-10 phút)
```

Hình nằm trong `results/paper_figures/{main,ablations,small_scale,sphere}/`. Các PDF mà `paper/*.tex` dùng
được chép vào `results/paper_figures/overleaf/`, sẵn để upload lên thư mục `figure/` trên Overleaf. Đường dẫn
kết quả đầu vào đổi được qua biến môi trường (`RUN_10M`, `RUN_1M`, `ABL_1M`, `DIV_LOGS`, `SPHERE_NPZ`): xem đầu
file `scripts/make_figures.sh`.

## Chạy

```bash
pip install -r requirements.txt

# 0. dữ liệu: 1M câu train + 20k câu val (stream C4, khoảng 10 phút)
python src/prepare_data.py --out_dir data/c4_sentences

# 1. kiểm tra batch size vừa GPU (worst case: mọi câu dài bằng câu dài nhất của corpus, tối đa max_length=128)
python src/pretrain.py --setting ema --probe_memory

# 2. stage 1 + stage 2 định kỳ (30 epoch, eval mỗi 10 epoch, head 5 epoch)
python src/pretrain.py --setting ema
python src/pretrain.py --setting ema --resume          # chạy tiếp từ runs/ema/last.pt

# 3. vẽ
python src/analyze_run.py runs/ema                     # → runs/ema/figures/fig_{loss,downstream,representation}.png
python src/plot_diagnostics.py runs/ema runs/ema_beta2 --out diagnostics.png
python src/compare_runs.py runs/ema:β=1 runs/ema_beta2:β=2 --out_dir figures/beta1_vs_beta2
```

Đổi hyper-parameter mà không sửa file: `--set optim.batch_size=640 loss.beta=0.5 eval.head=mlp`.

**Batch size**: mặc định 512. Đã đo trên A100-80GB: peak khoảng 44GB ở worst case L = 128. `max_length` = 128 (code tham chiếu và paper dùng 256; câu C4 có p99 khoảng 70 token nên gần như không khác). Nên chạy `--probe_memory` trên máy thật trước.

### Stage 2 riêng lẻ

```bash
python src/downstream.py --ckpt runs/ema/backbone_ep030.pt --out results.jsonl
```

**Mức sàn = chance**: `chance_acc` là độ chính xác khi luôn đoán lớp phổ biến nhất trên tập test
(≈ 1/C với task cân bằng). Giá trị này được log cạnh mọi kết quả và vẽ thành đường chấm trên plot.
Không dùng BERT pretrained làm mốc so sánh vì quy mô dữ liệu pretrain khác nhau. Epoch 0 trong
`downstream.jsonl` là backbone random-init của chính run đó.

Bộ benchmark (backbone đóng băng, head tuyến tính, 5 epoch):

| Nhóm | Task | Tập dùng làm test | Metric chính |
|---|---|---|---|
| Token | POS (UD English-EWT, UPOS) | test | accuracy |
| | NER (CoNLL-2003) | test | F1 mức thực thể |
| GLUE | CoLA · SST-2 · MRPC · STS-B · QQP · MNLI (m/mm) · QNLI · RTE | dev | MCC · acc · F1 · Spearman · F1 · acc · acc · acc |
| QA | SQuAD v1.1 | dev | F1 (kèm EM) |

- Task câu đơn dùng mean-pool layer cuối.
- Cặp câu được encode riêng từng câu rồi ghép thành `[u, v, |u−v|, u·v]`.
- Task token dùng subword đầu tiên của mỗi từ.
- SQuAD encode `[CLS] câu hỏi [SEP] cửa sổ ngữ cảnh [SEP]` (cửa sổ trượt 128 token) và train một head tuyến tính dự đoán điểm đầu/cuối trên encoder đóng băng.
- Mỗi task log `test_score` (metric chính), `chance_score` (luôn đoán lớp phổ biến nhất của tập train) và `n_test`. Các log cũ dùng `test_acc` vẫn đọc được.

## Output (`runs/<setting>/`)

| File | Nội dung |
|---|---|
| `logs/train.jsonl` | mỗi 50 step: `loss`, `energy_score`, `attraction`, `pair`, `disp_ratio`, `pred_cos`, `target_std`, `grad_norm`, `lr`, `tau`, throughput; cùng `es_b1`, `es_b2`, `attraction_b1`, `pair_b1` (score ở β = 1 và 2, bất kể β train) để so sánh giữa các β |
| `logs/diag.jsonl` | mỗi 1000 step (eval mode, 2048 câu val cố định): loss terms + collapse stats + `collapse_flag` |
| `logs/val.jsonl` | cuối mỗi epoch: loss trên toàn bộ tập val (mask cố định) |
| `logs/downstream.jsonl` | epoch 0 (random init), 10, 20, 30: train/test/chance acc từng task; thêm một dòng `prediverge: true` cho epoch trước phân kỳ nếu run phân kỳ |
| `backbone_epXXX.pt` | encoder dùng cho eval (EMA: target encoder). Lưu mỗi epoch, nhưng chỉ giữ các epoch có eval, 2 epoch gần nhất và epoch trước phân kỳ |
| `divergence.json` | chỉ có khi run phân kỳ (`divergence.py`): bước onset, lý do, epoch được báo cáo |
| `last.pt` | checkpoint đầy đủ để `--resume` |

### Đọc các collapse diagnostics

Các thống kê được tính cho `target_tok` (không gian target mà predictor hồi quy tới),
`backbone_tok` / `backbone_sent` (feature dùng cho downstream, mức token / câu) và
`context_tok` (chỉ có ở `ema`):

- `norm_rank` = effective rank / D (exp entropy của phổ covariance) và `pr`
  (participation ratio): giảm mạnh nghĩa là **dimensional collapse**.
- `std`: std theo từng chiều của embedding đã L2-normalize, nhân √D. Giá trị ≈ 1 là đẳng hướng,
  → 0 là **complete collapse**.
- `cos`: cosine trung bình giữa các cặp ngẫu nhiên, → 1 là collapse.
- `disp_ratio` = E d(X,X′) / E d(X,z*): → 0 nghĩa là predictor **bỏ qua ε**
  (quay về point predictor, rủi ro §6); ≈ 1 nghĩa là độ phân tán của mẫu đã calibrated.
- `collapse_flag`: bật khi một metric rank/std tụt xuống dưới 25% giá trị ở step 0. Đây chỉ là
  heuristic; nên xem cả đường cong theo thời gian.

## Ghi chú thiết kế

- Khoảng cách trong energy score là RMS (‖u‖/√D). Phép scale dương này giữ nguyên
  tính strictly proper, và làm loss không phụ thuộc vào D.
- `predictor_dropout = 0` để ε là nguồn đa dạng duy nhất của các mẫu; nhờ vậy `disp_ratio`
  đo đúng việc predictor có dùng ε hay không. Với `visible_only`, ε chỉ được cộng tại các mask token.
- (Ablation) `visible_only` được cài bằng cách chặn attention (key) vào các span: mọi token ngữ cảnh có output
  giống hệt khi chạy encoder trên câu đã bỏ span với `position_ids` gốc (đã kiểm, sai số ~1e-7).
  Output tại vị trí span bị bỏ, thay bằng mask token của predictor. Mọi span được dự đoán chung
  một lượt predictor (I-JEPA chạy predictor riêng cho từng block).
- Masking: ~25% token thật của mỗi câu, chia thành các span không chồng nhau, độ dài span
  ~ U[1, 5]; không bao giờ mask [CLS]/[SEP]/[PAD]. RNG được seed riêng cho từng worker.
- Chưa có trong baseline này: MI proxy, MLM-oracle conditional variance, thang loss
  (ℓ1, cosine, InfoNCE), cùng các task SQuAD/MTEB của §5.
