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

## Kết quả nổi bật (10M câu, trước thí nghiệm scale-beyond)

Bài: *Energy T-JEPA: Making Joint-Embedding Predictive Architectures Work for Text, and What They Gain over Masked
Language Modeling*.

Điều kiện so sánh: cùng BERT-base, cùng 10M câu (0,26 tỷ token), 30 epoch (mỗi mô hình thấy 7,85 tỷ token, khoảng 6%
của BERT-base gốc), encoder đóng băng. Mọi chênh lệch dưới đây có ý nghĩa
trong kiểm định ghép cặp (khoảng tin cậy loại trừ 0; có Holm khi so nhiều metric).

**So với BERT (masked language modeling):**

| | Energy T-JEPA | BERT |
|---|---|---|
| GLUE trung bình, linear probe | **67.0** | 62.8 |
| SQuAD F1 | **17.6** | 12.3 |
| GLUE trung bình, MLP probe | **71.4** | 68.4 |
| Anisotropy lớp cuối (thấp hơn tốt hơn) | **0.22** | 0.93 |
| STS-B zero-shot, lớp cuối | **59.6** | 30.4 |
| Gom từ loại không cần nhãn (k-means NMI) | **0.53** | 0.28 |
| Embedding câu không huấn luyện, trung bình 6 bộ STS | **50.7** | 26.1 |
| Tìm câu hỏi trùng (AP), không huấn luyện | **34.1** | 8.6 |
| Ô láng giềng bị 1% token "hot" chiếm (hubness, thấp hơn tốt hơn) | **3.2%** | 20.9% |

- **Kiểm định ghép cặp:** hơn có ý nghĩa ở 7–8/13 metric, không thua metric nào.
- **Lần đầu:** text JEPA đầu tiên chỉ dự đoán biểu diễn mà vượt MLM với frozen features.
- **Không chỉ do hình nón:** lợi thế của embedding không huấn luyện vẫn còn sau khi trừ vector trung bình
  (STS +4.8, câu trùng +31.5).
- **Ít nhãn:** QNLI +2.7 (100 nhãn) và +2.5 (1,000 nhãn).

**Energy score so với squared error (T-JEPA MSE top-k):**
- **Predictor:**
  - lấy mẫu các completion thay vì trả về centroid;
  - độ trải khớp với sai số (spread–skill ≈ 1);
  - bao phủ completion đúng nhiều hơn (0.66 so với 0.18).
- **Downstream:** POS +0.9, SQuAD F1 +1.3, không thua metric nào.
- **Lợi thế tăng khi context để ngỏ nhiều hơn:**
  - text che 40%: SQuAD F1 +7.9;
  - ảnh khi block che lớn dần: −0.6 → +3.3 → +9.8 linear top-1 trên ImageNet-1K.
- **Encoder:**
  - căn chỉnh với DINOv2/CLIP tốt hơn ở 32/32 thiết lập;
  - embedding không huấn luyện tốt hơn (STS +2.4, gom cụm +3.6);
  - ít hub hơn ở mọi chỉ số.

**Lý thuyết:** chứng minh hai tầng suy biến về centroid, và energy score khôi phục phân phối. Các chứng minh đã được
kiểm tra bằng Lean 4 (mục bên dưới).

**Không có lợi thế, nói thẳng:**
- **Fine-tune toàn bộ:** ngang BERT (GLUE 71.8 so với 71.8).
- **GLUE trung bình:** Energy hòa MSE (67.0 so với 67.1).
- **Compute:** Energy tốn gấp 2.8 lần.
- **Hubness:** Data2vec ít hub hơn Energy.
- **Dữ liệu lặp:** khoảng cách GLUE với BERT ở 10M một phần do BERT tụt ở epoch cuối (+1.2 ở epoch 20). Thí nghiệm
  scale-beyond (100M câu, cùng số bước) sẽ kiểm tra điều này.
- **Seed:** mỗi mô hình 10M chỉ có một lần pretrain.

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
uncertainty.py         uncertainty của dự đoán: collect (GPU), analyze, so 2 quy mô → docs/UNCERTAINTY_SCALES.md
anisotropy.py          hình học lớp cuối (anisotropy, STS-B zero-shot): collect (GPU), analyze, cone, summarize
clustering.py          từ loại không cần nhãn: k-means trên trạng thái token so với nhãn UPOS (GPU)
finetune.py            fine-tune toàn bộ encoder trên 5 task GLUE và SQuAD: export, run (GPU), summarize
platonic.py            căn chỉnh với mô hình ảnh trên benchmark PRH (WIT): mutual k-NN, truy hồi ít cặp
frozen_uses.py         encoder đóng băng không fine-tune: embedding zero-shot (STS, câu trùng, gom cụm), probe ít nhãn (GPU)
hubness.py             hubness của lớp cuối: k-occurrence trên câu và token, raw và centered (GPU)
plot_ambiguity.py      hình ảnh và text khi context để ngỏ nhiều hơn (CPU, từ runs/image_in1k)
                       → docs/ANISOTROPY.md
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

## Lý thuyết kiểm chứng bằng máy (Lean 4)

Thư mục `lean/` formalize các mệnh đề trong appendix lý thuyết bằng Lean 4 + Mathlib:
- squared error học centroid ở hai tầng;
- energy score học phân phối các completion, và centroid là nghiệm thua chặt;
- `β = 2` chính là squared error;
- cận collision entropy;
- residual theo context;
- cận đường kính.

Mọi định lý đều compile. Mỗi định lý chỉ phụ thuộc ba tiên đề chuẩn (`propext`, `Classical.choice`, `Quot.sound`);
không có `sorry`. Kết quả duy nhất lấy từ tài liệu là đặc trưng của energy distance (Székely và Rizzo, 2013). Nó được nêu
thành giả thiết tường minh `EnergyDistanceCharacterization`, không khai báo `axiom`. Bảng đối chiếu label trong paper với
tên định lý, phạm vi và cách kiểm tra (`lake exe cache get && lake build && lake env lean Check.lean`) nằm trong
[lean/README.md](lean/README.md). Lần kiểm tra cho paper chạy trên một máy CPU (Modal).

**Kết quả kiểm tra** (Lean v4.38.0-rc1, Mathlib commit `2d8fc53`, 2026-12-18): build thành công, 9 kết quả trong paper (cùng dạng cặp của V)
tương ứng 17 định lý, tất cả chỉ dựa trên ba tiên đề chuẩn.

| Paper | Nội dung | Định lý Lean |
|---|---|---|
| `prop:mse` | Squared error = ‖y − μ‖² + V | `sq_error_decomp` |
| setup | Pairwise form of V | `spread_pairwise` |
| `cor:two-level`(a) | Unique minimizer μ; μ strictly inside the sphere, equal to no completion | `sq_error_min_iff`, `centroid_inside`, `centroid_ne_completion` |
| `cor:two-level`(b) | V = 0 only if all completions coincide | `spread_eq_zero_iff` |
| `prop:residual` | Residual over contexts; zero iff the target is a function of the context | `residual_decomp`, `residual_eq_zero_iff` |
| `cor:diameter` | Concentrated law ⇒ near-valid centroid | `mean_sub_le`, `norm_mean_ge` |
| `prop:collision` | Pair-mass floor ½ Δ^β (1 − 2^(−H₂)), for every β > 0 | `collision_floor`, `collision_entropy_identity` |
| `prop:es` | Energy score = ½ energy distance + const; P is the unique minimizer | `score_decomp`, `score_min`, `score_eq_min_iff` |
| `cor:es-centroid` | Every point predictor, the centroid included, is strictly worse | `point_strictly_suboptimal` |
| `rem:beta2` | At β = 2 the score is ‖m_F − μ_P‖² + V_P (sees only the mean) | `score_two` |

```
✔ Built EnergyTJEPA.Centroid
✔ Built EnergyTJEPA.Collision
✔ Built EnergyTJEPA.EnergyScore
✔ Built EnergyTJEPA
Build completed successfully (18491 jobs).

$ lake env lean Check.lean
'EnergyTJEPA.sq_error_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.spread_pairwise' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.sq_error_min_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.centroid_inside' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.centroid_ne_completion' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.spread_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.residual_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.residual_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.mean_sub_le' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.norm_mean_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.collision_floor' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.collision_entropy_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_min' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_eq_min_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.point_strictly_suboptimal' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_two' depends on axioms: [propext, Classical.choice, Quot.sound]
```

Chưa formalize: Lemma `lem:dpi` (của công trình trước) và `prop:info-residual` (cần entropy và mutual information),
tính không chệch của estimator (`rem:estimator`), phần lập luận định tính ảnh/text.


## Vẽ lại hình của paper

```bash
bash scripts/make_figures.sh            # mọi hình trừ khối cầu, vài phút, chỉ CPU
SPHERE=1 bash scripts/make_figures.sh   # thêm hình khối cầu (CPU nặng, khoảng 5-10 phút)
```

Hình nằm trong `results/paper_figures/{main,ablations,small_scale,sphere}/`. Các PDF mà `paper/*.tex` dùng
được chép vào `results/paper_figures/overleaf/`, sẵn để upload lên thư mục `figure/` trên Overleaf. Đường dẫn
kết quả đầu vào đổi được qua biến môi trường (`RUN_10M`, `RUN_1M`, `ABL_1M`, `DIV_LOGS`, `SPHERE_NPZ`): xem đầu
file `scripts/make_figures.sh`.

## Kết quả phụ: hình học lớp cuối, dự đoán token so với dự đoán biểu diễn (10M)

Đánh giá frozen đọc lớp cuối của encoder. Với BERT, lớp này đi vào softmax trên từ vựng; với T-JEPA, nó không đi vào
readout nào. Thí nghiệm đo **anisotropy** (cosine trung bình giữa hai token không liên quan: 0 là trải đều, 1 là dồn
vào một hình nón) và **STS-B zero-shot** (cosine của embedding câu so với điểm người chấm, không train) ở từng lớp
của 4 checkpoint 10M (epoch 30) và một BERT chưa train, trên 2,000 câu C4 validation, 3 lần lấy mẫu. Chi tiết,
kỳ vọng ghi trước khi chạy và lệnh chạy: [docs/ANISOTROPY.md](docs/ANISOTROPY.md). Appendix:
`paper/anisotropy.tex` (`app:anisotropy`).

![Hình nón lớp cuối](results/paper_figures/anisotropy/fig_cone.png)

| Lớp 11 / 12 | anisotropy L11 | anisotropy L12 | góc trung vị L12 | STS-B L11 | STS-B L12 | STS-B L12 centered |
|---|---|---|---|---|---|---|
| Chưa train | 0.598 | 0.619 | 38° | 54.2 | 54.3 | 47.9 |
| BERT | 0.766 | **0.934** | **11°** | 62.8 | **30.4** | 61.7 |
| Data2vec | 0.566 | 0.028 | 80° | 56.4 | 50.4 | 48.7 |
| T-JEPA MSE top-k | 0.358 | 0.431 | 44° | 56.8 | 57.1 | 52.6 |
| Energy T-JEPA | 0.323 | 0.220 | 61° | 58.5 | 59.6 | 55.0 |

- **Lớp cuối của BERT dồn trong một hình nón hẹp** (hướng trung bình giữ 91% bình phương chuẩn); lớp cuối của các
  mô hình latent thì không.
- **STS-B zero-shot của BERT tụt ở đúng lớp 12**: −32.5 [−36.4, −28.6] so với lớp 11, thấp hơn cả encoder chưa
  train; Energy T-JEPA hơn BERT 29.2 [24.8, 33.7] ở lớp 12. Từ lớp 2 đến 11 BERT ngang hoặc hơn.
- **Trừ hướng trung bình thì BERT hồi phục** (30.4 → 61.7): thông tin không mất, cái giá nằm ở hình học.
- Đây là lợi thế của dự đoán biểu diễn nói chung (MSE top-k cũng không tụt), không riêng energy score. Mỗi mô hình
  một lần pretrain; hình nón hình thành muộn (STS-B lớp cuối của BERT: 65.4 → 61.2 → 30.4 ở epoch 10 → 20 → 30).

**Từ loại không cần nhãn** (`src/clustering.py`, `results/clustering/`): k-means (k = 17) trên lớp cuối của 14,708
từ một-WordPiece của UD English EWT, so với nhãn UPOS thật.

| 10M, epoch 30 | NMI | ARI | silhouette | NMI centered | ARI centered | POS (probe tuyến tính) |
|---|---|---|---|---|---|---|
| BERT | 0.28 | 0.11 | −0.111 | 0.38 | 0.19 | 94.6 |
| Data2vec | 0.45 | 0.23 | 0.025 | 0.44 | 0.22 | 93.9 |
| T-JEPA MSE top-k | 0.53 | 0.40 | 0.031 | 0.53 | 0.36 | 94.9 |
| Energy T-JEPA | 0.53 | 0.36 | 0.045 | 0.52 | 0.34 | 95.8 |

- Lớp cuối của BERT xếp từ loại kém xa các mô hình latent; trừ hướng trung bình chỉ lên 0.38. Probe tuyến tính vẫn
  đọc được nhãn từ mọi mô hình: thông tin còn, nhưng không được xếp theo từ loại.
- Hai objective T-JEPA ngang nhau khi huấn luyện đủ. Khoảng cách ở encoder trong bảng sphere (gán đúng nhóm 88.0% so
  với 69.1%) chỉ có ở các run 1M 10 epoch; ở 1M 50 epoch là 89.5% so với 89.1%, ở 10M là 88.6% so với 87.4%.

## Kết quả phụ: frozen features và fine-tune toàn bộ (10M)

Fine-tune mọi trọng số của encoder kèm head tuyến tính, một công thức chung cho mọi model, không dò siêu tham số
(AdamW 2e-5, SQuAD 3e-5; batch 32; 3 epoch, SQuAD 2 epoch; warmup 10%), 3 seed, dev set, chấm model cuối
(`src/finetune.py`, `results/finetune_10M/`; appendix `app:finetune`).

| Model | CoLA | SST-2 | MRPC | STS-B | RTE | TB fine-tune | SQuAD F1 / EM | TB frozen (5 task) | SQuAD F1 frozen |
|---|---|---|---|---|---|---|---|---|---|
| BERT | 48.6 | 90.6 | 83.0 | 80.3 | 56.3 | 71.8 | 80.4 / 71.8 | 60.9 | 12.3 |
| Data2vec | 49.6 | 89.8 | 81.1 | 70.7 | 54.3 | 69.1 | 79.3 / 70.8 | 59.9 | 13.1 |
| T-JEPA MSE top-k | 51.7 | 90.3 | 84.5 | 79.4 | 54.8 | 72.1 | 80.8 / 71.8 | 65.8 | 16.4 |
| Energy T-JEPA | 49.6 | 90.5 | 84.3 | 79.3 | 55.6 | 71.8 | 80.3 / 71.5 | 65.7 | 17.6 |

- Fine-tune xong, T-JEPA ngang BERT (chênh theo từng seed không quá 1.1 điểm trung bình hay 1.8 F1); Data2vec thấp hơn.
- Với frozen features, T-JEPA hơn rõ: +4.8 đến 4.9 điểm trên 5 task này, +4.1 đến 5.3 F1 SQuAD, +2.7 đến 3.3 GLUE
  với probe MLP, +27 đến 29 STS-B zero-shot ở lớp cuối. Giống I-JEPA so với MAE trên ảnh.

## Kết quả phụ: encoder đóng băng không fine-tune (10M)

Embedding câu không huấn luyện gì (mean pooling lớp cuối, cosine; kiểu MTEB): STS12–16 và SICK-R (Spearman trung bình),
SprintDuplicateQuestions (average precision), tiêu đề 20 Newsgroups (k-means NMI); raw và sau khi trừ embedding trung
bình (cent.). Ít nhãn: linear probe trên 100 hoặc 1,000 ví dụ của SST-2 và QNLI, 10 lần rút chung cho mọi mô hình
(`src/frozen_uses.py`, `results/frozen_uses_10M_3seeds/`; appendix `app:frozen-uses`).

| Model | STS raw | STS cent. | Dup. raw | Dup. cent. | Clust. raw | Clust. cent. | SST-2 n=100 | n=1000 | QNLI n=100 | n=1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| BERT | 26.1 | 48.3 | 8.6 | 16.1 | 20.8 | 22.8 | 71.7 | 79.1 | 55.7 | 62.3 |
| Data2vec | 41.9 | 43.4 | 28.9 | 35.2 | 14.9 | 14.4 | 67.0 | 75.9 | 59.9 | 64.8 |
| T-JEPA MSE top-k | 48.3 | 52.0 | 32.8 | 44.6 | 19.8 | 20.5 | 72.0 | 80.6 | 58.6 | 64.7 |
| Energy T-JEPA | **50.7** | **53.1** | **34.1** | **47.6** | **23.4** | **23.6** | 71.8 | 79.8 | 58.4 | 64.8 |

Trung bình qua 3 seed đánh giá (k-means, pool và các lần rút few-shot; STS và câu trùng là tất định).
Energy T-JEPA trừ BERT (95% paired bootstrap): STS +24.6 [+23.1, +26.1] raw, +4.8 [+3.9, +5.6] centered; câu hỏi trùng
+25.6 raw, +31.5 centered; gom cụm +2.6 [+2.1, +3.3] raw; QNLI +2.7 (n=100), +2.5 (n=1000); SST-2 hòa ở n=100, +0.7
[+0.1, +1.3] ở n=1000. Energy T-JEPA cao nhất ở mọi cột zero-shot; MSE top-k và Data2vec thua BERT ở gom cụm.
Energy trừ MSE: STS +2.4 [+1.7, +3.1] raw, +1.1 centered; gom cụm +3.6 [+3.1, +4.0]; câu trùng +1.4 [−0.8, +3.5] raw
(chưa chắc), +3.0 centered; ít nhãn hai bên ngang nhau (MSE nhỉnh hơn ở SST-2 n=1000). Kỳ vọng được ghi trước trong
header của script, và đều đạt.

## Kết quả phụ: hubness của lớp cuối (10M)

k = 10, cosine, 8,000 câu (STS và tiêu đề 20 Newsgroups) và 8,000 token (UD EWT), trung bình qua 5 lần rút điểm
(`src/hubness.py`, `results/hubness_10M/`; appendix `app:hubness`). Skew: độ lệch của k-occurrence (0 = không có hub);
top 1%: tỉ lệ ô láng giềng bị 1% điểm "hot" nhất chiếm (%). Càng thấp càng tốt.

| Model | Sentences skew raw | cent. | top 1% | Tokens skew raw | cent. | top 1% |
|---|---|---|---|---|---|---|
| BERT | 5.57 | 4.86 | 8.9 | 37.2 | 1.29 | 20.9 |
| Data2vec | **2.22** | 1.84 | **5.4** | **0.75** | **0.74** | **2.8** |
| T-JEPA MSE top-k | 3.25 | 2.09 | 7.0 | 1.92 | 0.83 | 4.6 |
| Energy T-JEPA | 2.54 | **1.73** | 6.0 | 1.01 | 0.79 | 3.2 |

BERT nhiều hub nhất ở mọi cột; mọi mô hình latent ít hơn ở cả 5 lần rút. Ở token, 1% token chiếm 20.9% ô láng giềng
của BERT so với 3.2% của Energy; trừ trung bình gỡ được phần lớn ở token nhưng không ở câu (4.86 so với 1.73).
Energy ít hub hơn MSE ở mọi chỉ số, mọi lần rút; Data2vec (lớp cuối đẳng hướng nhất) ít hub nhất, Energy thứ hai.
Antihub không theo xu hướng ở câu (MSE 6.1% so với BERT 5.6% raw).

## Kết quả phụ: thí nghiệm ảnh, energy score khi context để ngỏ nhiều hơn

I-JEPA ViT-S/16, ImageNet-1K, 100 epoch, ba mô hình chỉ khác objective: **I-JEPA** (smooth ℓ1, loss của code gốc),
**I-JEPA MSE** (squared error) và **Energy I-JEPA** (energy score, K = 16, β = 1.5). Cả ba dự đoán lớp cuối của target
encoder như I-JEPA gốc (không dùng target top-k), nên I-JEPA MSE là bản ảnh của T-JEPA MSE top-k về objective, không về
target. Block target lớn hơn thì ảnh mơ hồ hơn; I-JEPA MSE và Energy I-JEPA dùng cùng mask. Top-1 của encoder đóng băng,
trung bình 3 seed head (`runs/image_in1k/report_image.md`, hình `src/plot_ambiguity.py`; appendix `app:image-exp`).

| Block (% ảnh) | Mô hình | Linear | 1% nhãn | k-NN |
|---|---|---|---|---|
| 15–20 (mặc định I-JEPA) | I-JEPA | 43.3 | 19.0 | 31.9 |
| | I-JEPA MSE | 45.4 | 21.5 | 34.5 |
| | Energy I-JEPA | 44.8 | 20.3 | 33.4 |
| 25–30 | I-JEPA MSE | 46.4 | 20.4 | 33.7 |
| | Energy I-JEPA | **49.7** | **23.8** | **39.1** |
| 35–40 | I-JEPA MSE | 33.5 | 11.8 | 17.3 |
| | Energy I-JEPA | 43.2 | 17.9 | 27.3 |

Energy I-JEPA trừ I-JEPA MSE (linear): −0.6 → +3.3 → +9.8 khi block lớn dần; k-NN −1.1 → +5.5 → +10.0. So với giả thuyết
ghi trước: H1 hụt sát nút (−0.6, ngoài biên ±0.5); H2 bị bác bỏ (thước đo không cần oracle cho thấy ảnh để ngỏ ngang
text); H3 đúng rất mạnh. Ở text, lợi thế SQuAD của Energy T-JEPA so với T-JEPA MSE top-k tăng từ +1.3 (che 25%) lên +7.9 (che 40%).

## Kết quả phụ: căn chỉnh với mô hình ảnh (10M)

Trong các mô hình latent prediction, mô hình nào giữ được nhiều hơn "cảnh" mà câu mô tả? Phép đo của Platonic
Representation Hypothesis (Huh et al., 2024; Balestriero & LeCun, 2026): cặp ảnh–chú thích WIT (1,024 và 4,096),
mutual k-NN giữa lớp cuối đóng băng và DINOv2 / CLIP, không fit ánh xạ (`src/platonic.py`, `results/platonic_10M_v2/`,
appendix `app:platonic`).

| Model | WIT-1024 DINOv2 | WIT-1024 CLIP | WIT-4096 DINOv2 | WIT-4096 CLIP | R@1 DINOv2 (1,000 cặp) | R@1 CLIP |
|---|---|---|---|---|---|---|
| Chưa train | 0.028 | 0.030 | 0.015 | 0.019 | 0.018 | 0.021 |
| BERT (token) | 0.065 | 0.089 | 0.043 | 0.058 | 0.061 | 0.130 |
| Data2vec | 0.051 | 0.063 | 0.030 | 0.038 | 0.031 | 0.057 |
| T-JEPA MSE top-k | 0.062 | 0.080 | 0.039 | 0.052 | 0.047 | 0.104 |
| Energy T-JEPA | 0.074 | 0.092 | 0.045 | 0.060 | 0.048 | 0.107 |

- Energy > MSE top-k > Data2vec ở cả 32 cấu hình (2 bộ × 2 encoder ảnh × k = 5, 10, 20, 50 × thô/centered), mọi CI
  ghép cặp không chứa 0; WIT-4096, k = 10: Energy − MSE = +0.0057 (DINOv2), +0.0078 (CLIP).
- Không vượt token prediction: BERT ngang Energy ở k = 10; với ánh xạ fit trên 1,000 cặp, Energy = MSE và BERT cao hơn.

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
