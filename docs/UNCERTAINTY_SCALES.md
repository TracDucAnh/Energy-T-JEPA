# Uncertainty quantification: 1M so với 10M câu

Report này so sánh thí nghiệm UQ (xem [UNCERTAINTY.md](UNCERTAINTY.md)) giữa hai quy mô. Cả hai dùng một seed pretrain.

| | 1M | 10M |
|---|---|---|
| Checkpoint | `runs/full_metric_1M/ckpt_1M_ep50_uq` (epoch 50) | `runs/full_metric_10M/ckpt_10M_ep30_uq` (epoch 30, đúng các model của Table 1) |
| Model | Energy T-JEPA (K = 16, β = 1.5), T-JEPA MSE top-k, Data2vec, BERT | như 1M |

Số liệu đầy đủ nằm ở `results/uncertainty_scales/uncertainty_scales.md`, hình ở `results/uncertainty_scales/fig_uncertainty_scales.pdf`.

## 0. Nói đơn giản: UQ đã chứng minh được gì

**Bối cảnh.** Hãy hình dung mỗi probe là một câu điền từ, ví dụ "she opened the ___ and let the cat in". Ngữ cảnh cho phép nhiều đáp án: door, window, gate.

- Một oracle (BERT-base đã pretrain sẵn) liệt kê 8 đáp án khả dĩ nhất kèm xác suất. Đó là "đáp án mẫu" của mỗi câu.
- Energy T-JEPA không trả lời bằng chữ. Nó tung ra 16 "mũi tên" (sample) trong không gian biểu diễn.
- Câu hỏi của UQ: 16 mũi tên đó có thực sự là một phân phối trên các đáp án, hay chỉ là một điểm bị nhiễu làm rung rinh?

**Ba điều đã chứng minh, ở cả 1M lẫn 10M câu, trên câu mà không model nào từng thấy:**

1. **Model biết khi nào mình không chắc (Q1, spread–skill).**
   - Spread là độ toả của 16 mũi tên; skill là khoảng cách trung bình từ mũi tên tới đáp án thật.
   - Nếu model "thành thật", hai đại lượng này phải bằng nhau. Toả rộng mà sai ít là quá dè dặt; toả hẹp mà sai nhiều là quá tự tin.
   - Kết quả: tỉ số là 0.99 (1M) và 1.01 (10M), và giữ trong khoảng 0.98–1.05 ở cả 10 nhóm, từ câu dễ nhất đến câu khó nhất.
   - Nói cách khác, câu khó thì mũi tên toả rộng, câu dễ thì chụm lại, và độ toả đúng bằng mức sai.
2. **Các mũi tên chỉ vào những nghĩa khác nhau (Q2, recall).**
   - Xét các câu có ít nhất 2 đáp án hợp lý (xác suất ≥ 0.1). Đếm xem mỗi đáp án hợp lý có được ít nhất một mũi tên chỉ gần nhất hay không.
   - Energy chạm khoảng 2/3 số đáp án hợp lý (0.66 và 0.64).
   - Một predictor một điểm (MSE, Data2vec) chỉ chạm tối đa một đáp án: 0.12–0.20.
   - Đối chứng quan trọng là 16 mũi tên ngẫu nhiên có cùng tâm và cùng độ toả với Energy. Chúng chỉ chạm khoảng 1/3 (0.36).
   - Vậy không phải cứ toả rộng là chạm được nhiều nghĩa: hướng của các mũi tên mang thông tin về các lựa chọn.
3. **Khi đổi ra xác suất, Energy calibrated ngang BERT ở chỗ mơ hồ (Q3, ECE).**
   - Calibrated nghĩa là khi model nói "70% chắc" thì nó đúng khoảng 70% số lần. ECE là độ lệch trung bình giữa hai con số đó.
   - Trên nửa câu mơ hồ, ECE của Energy là 0.059 so với 0.053 của BERT ở 1M, và 0.023 so với 0.019 ở 10M (lệch 2.3 so với 1.9 điểm phần trăm). Không chênh lệch nào có ý nghĩa thống kê.
   - Điều đáng nói: BERT được train trực tiếp trên xác suất của từ, còn Energy chưa bao giờ thấy một xác suất từ nào. Vậy mà Energy calibrated ngang BERT, và tốt lên rõ khi tăng dữ liệu (ECE giảm 0.059 → 0.023).

**Điều UQ không chứng minh:**

- **Energy không đoán đúng từ bằng BERT.**
  - NLL (độ "bất ngờ" trước từ thật, càng thấp càng tốt): BERT thấp hơn 0.26–0.40 nats.
  - Top-1 (đáp án xác suất cao nhất có trúng từ thật không): BERT 53% so với Energy 36% trên câu mơ hồ ở 10M.
  - Điều này hợp lý vì BERT được train đúng cho việc đoán từ.
- **Trên nửa câu dễ ở 10M, BERT calibrated tốt hơn** (0.024 so với 0.077). Energy hơi quá dè dặt ở đó, vì cùng một nhiệt độ T phải phục vụ cả câu dễ lẫn câu khó.
- **So với MSE top-k, calibration gần như hoà.** Thứ sample thêm vào là *các nghĩa nào* (Q2), không phải *mức bất định bao nhiêu*.

**Cách đọc khoảng tin cậy 95% (bootstrap ghép cặp).**

- Bốc lại ngẫu nhiên 8,192 probe 2,000 lần, mỗi lần tính lại chênh lệch.
- Nếu 95% số lần chênh lệch cùng một dấu (khoảng không chứa 0) thì chênh lệch là thật. Ngược lại thì xem như hoà.
- Ví dụ, Energy trừ Data2vec về ECE câu mơ hồ ở 10M là −0.047 [−0.060, −0.019]: Energy tốt hơn thật. Energy trừ BERT là +0.003 [−0.016, +0.021]: hoà.

**Bảng tra metric:**

| Metric | Hỏi gì | Lý tưởng | Ví dụ (Energy, 10M) |
|---|---|---|---|
| spread / skill | mũi tên có toả rộng đúng bằng mức sai không? | 1 | 1.01 |
| Spearman | câu khó thì toả rộng, câu dễ thì chụm? | 1 | 0.88 |
| recall | bao nhiêu phần đáp án hợp lý có mũi tên chạm tới? | cao | 0.64 (khoảng 2/3) |
| off-manifold | mũi tên cách đáp án gần nhất bao xa (đơn vị: khoảng cách giữa các đáp án) | 0 | 1.03 (lơ lửng giữa các đáp án) |
| NLL | độ bất ngờ trước từ thật; e^(−NLL) là xác suất model dành cho từ thật | thấp | 1.77 nats, tức xác suất khoảng 0.17 |
| ECE | lệch trung bình giữa "độ tự tin" và "tỉ lệ trúng" | 0 | 0.023 (lệch 2.3 điểm) |
| top-1 | đáp án có xác suất cao nhất có trúng từ thật không | cao | 36% |
| tự tin thừa | độ tự tin trung bình trừ tỉ lệ trúng (+ là quá tự tin, − là quá dè dặt) | 0 | +2.0 (câu mơ hồ), −7.0 (câu dễ) |

**Một câu tóm tắt cho bài báo:** noise cộng energy score làm predictor học được một phân phối thật. Độ toả của nó trung thực, các sample chỉ về những nghĩa khác nhau, và ở chỗ ngữ cảnh mơ hồ, xác suất suy ra từ đó tin cậy được ngang BERT. Tất cả lặp lại ở 1M và 10M câu.

## 1. Đổi tập probe: vì sao, và điều đó làm lộ ra gì

Lần chạy UQ đầu tiên (chỉ có 1M) lấy probe từ val split của corpus 1M. Cách này không dùng được cho 10M:

- Corpus 1M và corpus 10M cùng lấy từ đầu stream train của C4, cùng cách lọc và dedup.
- Vì vậy 1.02M câu của corpus 1M nằm trọn trong 10.02M câu của corpus 10M.
- Hệ quả: khoảng 99.8% câu probe cũ nằm trong tập train của model 10M. NLL và top-1 của từ được viết sẽ bị thổi phồng.

Thay vào đó, probe mới lấy từ **split validation chính thức của C4**: 20,000 câu, ở `/vol/data/c4_heldout`, tạo bằng `prepare_data.py --split validation`.

- Split này không thuộc corpus nào trong hai corpus trên.
- Kiểm tra: chỉ 47 dòng trong 1.02M câu của corpus 1M trùng nguyên văn với một câu held-out, chủ yếu là câu mẫu lặp lại. Corpus 10M gấp khoảng 10 lần, nên ước tính vẫn dưới 2% số probe.
- Cả hai quy mô dùng đúng cùng 8,192 probe. Vì vậy so sánh "10M trừ 1M" được tính bằng bootstrap ghép cặp theo từng probe.
- Thống kê probe gần như giữ nguyên: median entropy của oracle 1.64 nats (cũ 1.62); từ được viết nằm trong 8 completion ở 74% probe.

**Phát hiện quan trọng:** kết luận nổi bật nhất của lần chạy đầu không lặp lại.

| ECE trên nửa mơ hồ, 1M | Energy | BERT | Δ (95% CI) |
|---|---:|---:|---|
| Probe cũ (val của corpus 1M) | 0.032 | 0.065 | −0.033 [−0.051, −0.008] |
| Probe held-out (C4 validation) | 0.059 | 0.053 | +0.006 [−0.015, +0.028] |

Cả hai tập probe đều held-out với model 1M, nên không tập nào "sai". Mỗi nửa chỉ có khoảng 3,000 probe, ECE chia 10 bin, nên khoảng tin cậy rộng cỡ ±0.02. Chênh lệch 0.033 trước đây nhiều khả năng là nhiễu của tập probe.

Vì vậy câu "half BERT's calibration error on ambiguous contexts" đã bị **rút lại** trong paper:

- Appendix giờ nêu cả kết quả cũ lẫn việc nó không lặp lại.
- Main results giờ viết "on par with BERT".

## 2. Kết quả theo ba câu hỏi

### H2: spread của sample có khớp với sai số không?

Kết quả này **vững ở cả hai quy mô**.

| | all | nửa mơ hồ | nửa còn lại | dải 10 decile | Spearman |
|---|---:|---:|---:|---:|---:|
| 1M | 0.991 | 0.979 | 1.007 | 0.982–1.002 | 0.85 |
| 10M | 1.008 | 0.991 | 1.031 | 0.988–1.048 | 0.88 |

- Tỉ số spread/skill nằm trong khoảng 0.98–1.05 ở mọi decile, ở cả hai quy mô.
- Tương quan theo từng probe tăng lên ở 10M (0.85 → 0.88).
- Ở 10M, nửa dễ có tỉ số 1.03: sample hơi quá rộng so với sai số, tức hơi thiếu tự tin. Điều này khớp với H1 (mục bên dưới).

### H3: sample có chỉ về các completion khác nhau không?

Kết quả này cũng **vững ở cả hai quy mô**. Số liệu tính trên 3,635 probe mơ hồ có ít nhất 2 completion với xác suất ≥ 0.1.

| | recall 1M | recall 10M | offmanifold 1M | offmanifold 10M |
|---|---:|---:|---:|---:|
| Energy T-JEPA (16 sample) | **0.66** | **0.64** | 1.01 | 1.03 |
| Isotropic control (16 sample) | 0.36 | 0.36 | 1.07 | 1.09 |
| T-JEPA MSE top-k (1 điểm) | 0.18 | 0.20 | 0.72 | 0.69 |
| Data2vec (1 điểm) | 0.12 | 0.17 | 0.72 | 0.59 |

- Energy hơn noise đẳng hướng có cùng spread: +0.29 [0.29, 0.30] ở 1M và +0.28 [0.27, 0.29] ở 10M. Hướng của các sample mang thông tin về các lựa chọn.
- Recall gần như không đổi theo quy mô. Model lớn hơn không làm sample tập trung lại.
- Output của các predictor một điểm tiến gần completion hơn ở 10M (offmanifold của Data2vec 0.72 → 0.59), nhưng vẫn chỉ phủ được một completion.

### H1: xác suất trên 8 completion có calibrated không?

Kết quả này **đổi so với lần chạy đầu**.

| Model | quy mô | NLL mơ hồ | NLL còn lại | ECE mơ hồ | ECE còn lại | top-1 mơ hồ | top-1 còn lại | tự tin thừa, mơ hồ | tự tin thừa, còn lại |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Energy | 1M | 1.951 | 1.075 | 0.059 | 0.062 | 25.7 | 65.6 | +5.9 | −6.1 |
| Energy | 10M | 1.767 | 0.859 | **0.023** | 0.077 | 36.4 | 73.8 | +2.0 | −7.0 |
| MSE top-k | 1M | 1.963 | 1.095 | 0.054 | 0.074 | 25.8 | 65.4 | +5.4 | −7.4 |
| MSE top-k | 10M | 1.793 | 0.858 | 0.041 | 0.085 | 35.1 | 74.9 | +4.1 | −8.1 |
| Data2vec | 1M | 2.127 | 1.567 | 0.054 | 0.163 | 16.7 | 53.4 | +4.4 | −16.3 |
| Data2vec | 10M | 1.924 | 1.074 | 0.070 | 0.157 | 28.7 | 71.9 | +6.2 | −15.4 |
| BERT | 1M | 1.692 | 0.717 | 0.053 | 0.063 | 42.5 | 77.6 | +5.1 | −6.3 |
| BERT | 10M | **1.368** | **0.550** | **0.019** | **0.024** | **52.7** | **82.0** | +1.9 | −2.3 |

"Tự tin thừa" là confidence trung bình trừ accuracy, tính bằng điểm phần trăm; số âm nghĩa là thiếu tự tin.

**Energy trừ model khác** (bootstrap ghép cặp, 95% CI; số âm có lợi cho Energy):

| vs | quy mô | ΔECE mơ hồ | ΔECE còn lại | ΔNLL mơ hồ | ΔNLL còn lại |
|---|---|---|---|---|---|
| BERT | 1M | +0.006 [−0.015, +0.028] | −0.001 [−0.011, +0.016] | +0.259 [+0.210, +0.306] | +0.358 [+0.331, +0.385] |
| BERT | 10M | +0.003 [−0.016, +0.021] | +0.053 [+0.039, +0.064] | +0.399 [+0.354, +0.445] | +0.308 [+0.285, +0.332] |
| Data2vec | 1M | +0.005 [−0.018, +0.025] | **−0.101** [−0.114, −0.083] | **−0.176** | **−0.491** |
| Data2vec | 10M | **−0.047** [−0.060, −0.019] | **−0.080** [−0.094, −0.066] | **−0.157** | **−0.215** |
| MSE top-k | 1M | +0.005 [−0.013, +0.024] | −0.012 [−0.023, +0.002] | −0.012 [−0.039, +0.011] | **−0.020** [−0.037, −0.003] |
| MSE top-k | 10M | −0.018 [−0.030, +0.007] | −0.008 [−0.020, +0.003] | −0.026 [−0.053, +0.001] | +0.001 [−0.015, +0.016] |

**10M trừ 1M, cùng một model:**

| Model | ΔECE mơ hồ | ΔECE còn lại | ΔNLL mơ hồ | ΔNLL còn lại | Δtop-1 mơ hồ (điểm) |
|---|---|---|---|---|---|
| Energy | **−0.036** [−0.048, −0.007] | +0.015 [−0.001, +0.026] | −0.184 | −0.217 | +10.7 |
| MSE top-k | −0.012 [−0.030, +0.010] | +0.011 [−0.003, +0.024] | −0.170 | −0.237 | +9.3 |
| Data2vec | +0.016 [−0.006, +0.035] | −0.005 [−0.022, +0.009] | −0.203 | −0.493 | +12.0 |
| BERT | **−0.033** [−0.044, −0.003] | **−0.038** [−0.047, −0.027] | −0.324 | −0.167 | +10.2 |

Mọi ΔNLL và Δtop-1 trong bảng này đều có ý nghĩa thống kê.

**Đọc kết quả:**

1. **Trên nửa mơ hồ, Energy calibrated ngang BERT ở cả hai quy mô.**
   - ECE: 0.059 so với 0.053 ở 1M; 0.023 so với 0.019 ở 10M. Không chênh lệch nào có ý nghĩa thống kê.
   - Đây là điểm thật sự đáng nói. Energy không học xác suất trên từ, chỉ học khoảng cách trong không gian biểu diễn, vậy mà vẫn calibrated như một model được huấn luyện trực tiếp trên phân phối từ.
2. **Calibration của Energy trên nửa mơ hồ cải thiện rõ khi tăng quy mô.**
   - ECE giảm 0.059 → 0.023 (có ý nghĩa). Tự tin thừa giảm +5.9 → +2.0 điểm.
   - BERT cũng cải thiện tương tự. MSE top-k cải thiện ít và không có ý nghĩa; Data2vec còn xấu đi.
   - Ở 10M, Energy calibrated tốt hơn Data2vec có ý nghĩa (−0.047). So với MSE (−0.018) thì Energy tốt hơn nhưng chưa có ý nghĩa.
3. **BERT thắng ở mọi chỗ còn lại.**
   - NLL thấp hơn 0.26–0.40 nats; top-1 trên nửa mơ hồ ở 10M là 53% so với 36%.
   - Ở 10M, BERT calibrated tốt hơn nhiều trên nửa dễ: ECE 0.024 so với 0.077.
   - Nguyên nhân: một nhiệt độ T dùng chung cho cả hai nửa. Các model của ta bị kéo về phía thiếu tự tin trên nửa dễ (Energy −7.0 điểm, BERT −2.3).
   - Điều này hợp lý vì BERT được train trực tiếp trên từ, còn câu hỏi H1 là "đoán từ".
4. **So với MSE top-k, khác biệt calibration nhỏ ở cả hai quy mô.**
   - Một điểm ở centroid, sau khi fit nhiệt độ, vẫn chứa thông tin về mức bất định của ngữ cảnh.
   - Thứ sample của Energy thêm vào là *giữa những completion nào* (H3), không phải *bất định bao nhiêu*.

## 3. Bài báo claim được gì

**Claim được** (ở cả 1M và 10M, trên probe chưa model nào thấy):

- Predictor của Energy T-JEPA học một **phân phối thật**: spread khớp sai số ở mọi decile, và sample chỉ về các completion khác nhau, tốt hơn hẳn noise cùng độ rộng.
- Trên ngữ cảnh mơ hồ, xác suất suy ra từ sample **calibrated ngang BERT**.
- Calibration này **cải thiện khi tăng dữ liệu**, và ở 10M tốt hơn Data2vec.

**Không claim:**

- Energy calibrated tốt hơn BERT. Kết quả đó không lặp lại.
- Energy đoán từ tốt hơn BERT.
- Calibration tốt hơn MSE top-k (chưa có ý nghĩa thống kê).
- Bất định epistemic.

**Vai trò trong bài:** UQ vẫn là bằng chứng trực tiếp rằng noise cộng energy score tạo ra một phân phối có ý nghĩa, đúng như lý thuyết dự đoán, và giờ được xác nhận ở hai quy mô. Phần calibration so với BERT chuyển từ "điểm cộng" thành "không thua". Đổi lại, bài báo trung thực hơn và chịu được phản biện.

## 4. Đã cập nhật

- **Paper:**
  - `paper/further_analysis.tex`: viết lại đoạn uncertainty cho hai quy mô, kèm hình `figure/fig_uncertainty_scales.pdf` (một cột) và ba bảng `tab:uncertainty-calib` (table*), `tab:uncertainty-diff`, `tab:uncertainty-samples`.
  - `paper/Experiments.tex`: câu trỏ sang appendix đổi thành "calibration on ambiguous contexts on par with BERT", nêu rõ cả hai quy mô.
- **Code:**
  - `src/prepare_data.py --split`: tạo corpus held-out từ split validation của C4.
  - `modal_runs/app.py`: thêm `prepare_heldout` và tham số `--data` cho `uncertainty`.
  - `src/uncertainty.py compare`: so sánh nhiều quy mô trên cùng probe, có bootstrap ghép cặp "10M − 1M".
- **Kết quả:**
  - `results/uncertainty_1M_heldout/`
  - `results/uncertainty_10M_heldout/`
  - `results/uncertainty_scales/`
  - Bản sao của hình ở `results/paper_figures/uncertainty/`.
- **Slide:** phần Uncertainty trong `slide/main.tex` đã viết lại theo kết quả hai quy mô: setup, "Reading the numbers", Q1–Q2, Q3, bootstrap, bảng scorecard so với BERT, và tóm tắt.
- **Gạch dưới số đứng thứ hai:** đã áp dụng cho bảng calibration và bảng recall, cả trong paper lẫn trong slide.

## 5. Lệnh chạy lại

```bash
export MODAL_PROFILE=anhtracducdinh
modal run modal_runs/app.py::prepare_heldout          # một lần, CPU
modal run modal_runs/app.py::uncertainty --ckpt-dir full_metric_1M/ckpt_1M_ep50_uq --out uncertainty_1M_heldout --data /vol/data/c4_heldout
modal run modal_runs/app.py::uncertainty --ckpt-dir full_metric_10M/ckpt_10M_ep30_uq --out uncertainty_10M_heldout --data /vol/data/c4_heldout
modal volume get energy-tjepa runs/uncertainty_1M_heldout/ results/
modal volume get energy-tjepa runs/uncertainty_10M_heldout/ results/
python src/uncertainty.py compare --dirs 1M=results/uncertainty_1M_heldout 10M=results/uncertainty_10M_heldout --out_dir results/uncertainty_scales
```

Mỗi lượt UQ mất khoảng 3 phút trên A100-80GB, tức dưới $0.2.
