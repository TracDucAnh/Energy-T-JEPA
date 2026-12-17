# Uncertainty quantification: predictor có biết mình không chắc chắn không?

> **Code:** `src/uncertainty.py` (`collect` trên GPU, `analyze` trên CPU) và hàm `uncertainty` trong
> `modal_runs/app.py`. Lệnh chạy ở mục 8.

Thí nghiệm này chạy inference trên các checkpoint 1M đã có, mất chưa tới một GPU-giờ, và trả lời một câu hỏi mà điểm
downstream không trả lời được: **khi một từ bị che có nhiều cách điền hợp lý, predictor có biết điều đó không, và có
biết đúng mức không?**

---

> **Cập nhật (10/12/2026):** probe giờ lấy từ split validation của C4 (`/vol/data/c4_heldout`), không còn lấy từ val split của corpus 1M, vì các câu đó nằm trong tập train của model 10M. Thí nghiệm đã chạy ở cả 1M và 10M. Trên probe mới, kết quả "ECE bằng một nửa BERT" ở 1M **không lặp lại**. Kết quả và claim hiện hành nằm trong [UNCERTAINTY_SCALES.md](UNCERTAINTY_SCALES.md).

## 1. Câu chuyện: một chỗ trống, nhiều đáp án

Xét câu:

> *I drank a cup of ___ this morning.*

*coffee*, *tea*, *water*, *milk* đều hợp lý. Đây không phải nhiễu: mỗi từ là một **nghĩa** khác nhau, và ngữ cảnh
không đủ để chọn.

Ba loại model trả lời chỗ trống này theo ba cách:

- **BERT** cho một phân phối trên từ vựng: 40% *coffee*, 30% *tea*, ... Nó được train đúng cho việc này
  (cross-entropy với một token thật).
- **Point predictor** (T-JEPA MSE top-k, Data2vec) cho **một vector**. Squared error được cực tiểu bởi trung bình có
  điều kiện, nên vector đó nằm ở **centroid** của *coffee*, *tea*, *water*, *milk*: một "đồ uống trung bình" không
  phải đồ uống nào cả. Đây là centroid degeneracy trong bài.
- **Energy T-JEPA** cho **K = 16 vector** (16 lần rút nhiễu ε). Energy score là strictly proper, nên về lý thuyết 16
  vector này phải rải ra theo đúng phân phối các cách điền: vài cái gần *coffee*, vài cái gần *tea*, ...

Bài báo đã cho thấy hai điều:
- **Bằng chứng gián tiếp:** điểm downstream tốt hơn.
- **Bằng chứng cơ chế:** `centroid_gap` (point predictor nằm gần centroid hơn mọi cách điền).

Phần còn thiếu là **kiểm tra trực tiếp chính phân phối mà Energy dự đoán**. Nó có thật sự khớp với độ bất định của
ngôn ngữ không, hay 16 sample chỉ là nhiễu ngẫu nhiên?

## 2. "Quantify uncertainty" ở đây nghĩa là gì, và trả lời câu hỏi gì

Quantify uncertainty là đo xem độ không chắc chắn mà model **tự báo** có khớp với độ không chắc chắn **thật** không.
Một model tốt không chỉ đoán đúng mà còn biết khi nào mình có thể sai, và sai theo kiểu nào.

Thí nghiệm trả lời ba câu hỏi, mỗi câu một giả thuyết:

| | Câu hỏi | Giả thuyết |
|---|---|---|
| **H1** | Khi predictor nói "70% chắc", nó có đúng 70% số lần không? Và ai làm tốt hơn: dự đoán phân phối hay dự đoán điểm? | Trên ngữ cảnh mơ hồ, Energy **calibrated** tốt hơn MSE top-k và Data2vec. |
| **H2** | Độ trải của 16 sample có trung thực không: rộng ở chỗ khó, hẹp ở chỗ dễ, và rộng **đúng bằng** sai số thật? | Tỉ số spread–skill của Energy ≈ 1 ở mọi mức độ khó. |
| **H3** | Độ trải đó có ý nghĩa không, tức các sample rơi vào các **nghĩa** khác nhau, hay chỉ rải nhiễu quanh một điểm? | Trên ngữ cảnh mơ hồ, sample của Energy phủ nhiều cách điền hợp lý; point predictor phủ tối đa một. |

Cùng nhau, ba câu này nói lên một điều:
- H3 cho thấy predictor **biết các khả năng là gì**;
- H2 cho thấy predictor **biết mình không chắc bao nhiêu**;
- H1 cho thấy hai điều trên **chuyển thành xác suất dùng được**.

Đó là ý nghĩa của "dự đoán một phân phối thay vì một điểm" khi đo trực tiếp.

## 3. Làm sao biết "đáp án đúng" là một phân phối?

Mỗi câu train chỉ có một từ thật, nên ta cần một tập đánh giá biết trước các cách điền hợp lý. Repo đã có sẵn: **bộ probe
centroid** (`src/centroid.py`).

1. Lấy câu từ tập validation, che **đúng một từ** (một token chữ cái nguyên vẹn).
2. Một **oracle** (`bert-base-uncased` pretrained, chỉ dùng để dựng tập đánh giá, không bao giờ dùng để train) đề xuất
   **8 cách điền** có xác suất cao nhất $v_1..v_8$, kèm xác suất $p_m$ (chuẩn hoá lại trên 8 từ) và **entropy** của vị
   trí đó (độ mơ hồ).
3. Chia probe theo entropy của oracle: nửa **mơ hồ** (`_hi`, entropy ≥ median) và nửa **rõ ràng** (`_lo`). Mọi chỉ số
   đều báo riêng hai nửa. Lý thuyết dự đoán khác biệt nằm ở `_hi`; `_lo` là đối chứng, ở đó các model nên ngang nhau.
4. Với mỗi model có target encoder: điền từng $v_m$ vào câu, encode bằng **target encoder của chính model đó**, được
   $z_1..z_8$. Đó là vị trí của 8 cách điền **trong không gian của model**, và
   $Q_c = \sum_m p_m\,\delta_{z_m}$ là phân phối tham chiếu. Encode câu gốc được target thật $z^\*$.

Nhờ bước 4, mỗi model được chấm trong không gian riêng của nó; không ai bị ép vào không gian của model khác. Mọi khoảng
cách $d$ là khoảng cách RMS $\|u - v\| / \sqrt D$.

**Kích thước:** 8,192 probe (bộ hiện có dùng 1,024; tăng lên để CI hẹp hơn). Oracle chạy một lần, cache lại.

## 4. Bốn model và cách mỗi model "nói" độ bất định

| Model | Predictor | Output tại chỗ trống |
|---|---|---|
| **Energy T-JEPA** (`energy_topk_K16b15`) | transformer, nhận thêm nhiễu ε | 16 vector |
| **T-JEPA MSE top-k** (`mse_topk`) | transformer, cùng kiến trúc, không nhiễu | 1 vector |
| **Data2vec** (`d2v`) | linear head (smooth ℓ1) | 1 vector |
| **BERT** (`bert_mlm`) | MLM head | phân phối trên từ vựng |

- Energy và MSE top-k dùng **cùng cách dựng target** (trung bình 8 layer trên của teacher EMA) và cùng kiến trúc
  predictor; chỉ khác loss. Đây là **cặp so sánh trực tiếp nhất**.
- BERT không có không gian target nên chỉ tham gia H1, và là **mốc tham chiếu**, không phải đối thủ. Nó được train
  chính xác cho dự đoán token, và oracle cũng là một BERT MLM, nên nếu BERT tốt nhất ở H1 thì đó là điều dự kiến.

## 5. H1: calibration của predictor

**Calibration là gì.** Dự báo thời tiết nói "70% mưa": nếu trong tất cả những ngày được dự báo 70% có đúng 70% ngày mưa,
thì dự báo đó *calibrated*. Model quá tự tin nói 90% nhưng chỉ đúng 60%; model quá dè dặt thì ngược lại.

**Đổi output thành xác suất trên 8 ứng viên.** Để so cả bốn model trên cùng một sân, ta biến output của mỗi model thành
một phân phối $q$ trên 8 cách điền:

- **Energy:** mỗi sample "bầu" cho các cách điền gần nó, rồi lấy trung bình 16 lá phiếu:
  $q_m = \frac1K \sum_k \mathrm{softmax}_m\!\big(-d(\hat z_k, z_m)^p/T\big)$, với $p \in \{1, 2\}$.
- **MSE top-k, Data2vec:** cùng công thức với K = 1.
- **BERT:** softmax của MLM head, giữ 8 ứng viên, chuẩn hoá lại, cũng chia cho nhiệt độ $T$.

**Fit nhiệt độ để công bằng.** Mỗi model có $T$ riêng (và $p$ riêng, chọn giữa khoảng cách và bình phương khoảng cách),
fit (cực tiểu NLL) trên một nửa số probe và đánh giá trên nửa còn lại, rồi đổi vai (2-fold). Nhờ vậy một point predictor vẫn có thể biểu diễn độ bất định qua khoảng cách: điểm
centroid cách đều *coffee* và *tea* thì vẫn cho hai từ xác suất gần bằng nhau. Không fit $T$ thì so sánh thiên vị cho
Energy.

**Chỉ số.** Chỉ tính trên các probe mà từ thật nằm trong 8 ứng viên (tỉ lệ này được báo kèm).

- **NLL của từ thật** $-\log q_{\text{true}}$: không phụ thuộc vào xác suất của oracle, oracle chỉ chọn ứng viên.
  Thấp hơn là tốt hơn.
- **ECE** (expected calibration error, 10 bin) của dự đoán top-1: trung bình chênh lệch giữa độ tự tin và độ chính xác
  trong mỗi bin. Kèm **reliability diagram** (trục x: độ tự tin; trục y: tỉ lệ đúng; đường chéo là hoàn hảo).

**Vì sao kỳ vọng Energy tốt hơn ở `_hi`.** Khi *coffee* và *tea* đều khả dĩ nhưng *water* thì kém hơn, một điểm duy nhất
phải đứng ở **một** vị trí và chỉ diễn tả được một mẫu khoảng cách. 16 sample có thể đặt 7 cái ở *coffee*, 6 ở *tea*,
3 ở *water*: một hình dạng mà một điểm không thể tạo ra. Ở `_lo` chỉ có một đáp án, một điểm là đủ, nên các model nên
ngang nhau.

**Đọc kết quả:**
- Energy có NLL và ECE thấp hơn MSE top-k và Data2vec ở `_hi`, ngang ở `_lo`: phân phối dự đoán chuyển thành xác suất
  tốt hơn đúng ở nơi lý thuyết dự đoán.
- Ngang nhau ở cả hai nửa: điểm + nhiệt độ đã đủ cho calibration ở mức token; lợi ích của Energy nằm ở chỗ khác (H3 và
  downstream). Viết trung thực như vậy.

## 6. H2: độ trải có trung thực không (spread–skill)

**Ý tưởng, mượn từ dự báo thời tiết ensemble.** Một hệ ensemble chạy nhiều mô phỏng; độ trải giữa các mô phỏng phải
bằng sai số thật của chúng. Nếu đáp án thật giống như **thêm một lần rút** từ cùng phân phối với các sample, thì
khoảng cách sample–đáp án và khoảng cách sample–sample có cùng kỳ vọng:

$$
\mathbb E\, d(X, X') = \mathbb E\, d(X, Z) \quad\text{khi } X, X', Z \text{ độc lập, cùng phân phối.}
$$

**Chỉ số.** Với mỗi probe:
- *spread* = trung bình $d(\hat z_k, \hat z_l)$ trên các cặp $k \neq l$;
- *skill* = trung bình $d(\hat z_k, z^\*)$.

Chia probe thành 10 bin theo spread, vẽ trung bình spread / trung bình skill trong từng bin.

| Tỉ số | Nghĩa |
|---|---|
| ≈ 1 ở mọi bin | calibrated: sample trải đúng bằng sai số, chỗ dễ hẹp, chỗ khó rộng |
| < 1 | quá tự tin: sample chụm lại trong khi đáp án thật ở xa |
| > 1 | quá dè dặt: sample rải rộng hơn mức cần |

Tỉ số tổng thể ≈ 1 thì chưa đủ (lúc train, `disp_ratio` đã khoảng 0.99–1.0); điều cần thấy là **≈ 1 ở từng bin**.
Model có thể đúng trung bình mà vẫn sai từng chỗ: trải đều ở mọi nơi bất kể khó dễ.

Chỉ Energy có chỉ số này; point predictor có spread = 0. Trong bài, đây là **một tính chất**, không phải một cuộc so tài.

## 7. H3: các sample có phủ nhiều nghĩa không (mode coverage)

**Vì sao cần.** H2 có thể đạt được bằng cách rải nhiễu đúng biên độ quanh centroid. H3 kiểm tra xem các sample có
thật sự rơi **vào các cách điền** khác nhau không.

**Chỉ số.** Chỉ trên các probe `_hi` có ít nhất hai cách điền với $p_m \ge 0.1$ (tập "hợp lý").

- Một cách điền được **phủ** nếu nó là cách điền gần nhất của ít nhất một sample.
- **Recall** = số cách điền hợp lý được phủ / số cách điền hợp lý.
- Point predictor có tối đa một cách điền được phủ.
- **Đối chứng chặn "phủ bằng cách rải nhiễu":** 16 sample Gauss đẳng hướng quanh **chính trung bình** của các sample
  Energy, với **cùng độ trải** (trên từng probe). Đối chứng có đúng độ lớn bất định của Energy nhưng hướng ngẫu nhiên.
  Energy phủ nhiều hơn đối chứng nghĩa là **hướng** của các sample chỉ về các cách điền, không chỉ độ trải của chúng.
- Báo kèm `offmanifold` (`centroid.py`): khoảng cách từ sample tới cách điền gần nhất, theo đơn vị khoảng cách giữa các
  cách điền. Chỉ số này không dùng làm đối chứng được: một điểm ở centroid luôn gần mọi cách điền về mặt hình học, nên
  point predictor tự nhiên có `offmanifold` thấp hơn các sample đúng nghĩa trải ra.

**Đọc kết quả.** Energy có recall cao hơn point predictor **và** cao hơn đối chứng: các sample là các nghĩa khác nhau,
không phải nhiễu. Đây là bản định lượng của `tab:qualitative` trong bài: bảng đó gán từng sample cho cách điền gần nhất, nhưng chỉ trên 5
câu ở 10M; H3 làm cùng việc trên hàng nghìn probe.

## 8. Chạy

**Checkpoint:** `runs/full_metric_1M/ckpt_1M_ep50_uq/` (epoch 50, bước 48,800; xem `README.md` trong thư mục), gồm
trọng số **predictor**, không chỉ backbone. Upload lên Modal volume một lần:

```bash
export MODAL_PROFILE=anhtracducdinh
modal volume put energy-tjepa runs/full_metric_1M/ckpt_1M_ep50_uq runs/full_metric_1M/ckpt_1M_ep50_uq
modal run modal_runs/app.py::uncertainty                                  # → /vol/runs/uncertainty_1M
modal run modal_runs/app.py::uncertainty --n 64 --out uncertainty_smoke   # chạy thử, vài phút
modal volume get energy-tjepa runs/uncertainty_1M results/uncertainty_1M
```

Trên máy có GPU:

```bash
D=runs/full_metric_1M/ckpt_1M_ep50_uq
python src/uncertainty.py collect --data_dir data/c4_sentences_1M --n 8192 --out_dir results/uncertainty_1M \
    --ckpt energy_topk_K16b15=$D/energy_tjepa_K16_beta1.5.pt mse_topk=$D/tjepa_mse_topk.pt \
           d2v=$D/data2vec.pt bert_mlm=$D/bert_mlm.pt
python src/uncertainty.py analyze --out_dir results/uncertainty_1M
```

**Ba pretraining seed.** Seed 1 và 2 của Energy, MSE top-k và BERT đã có từ ablation seeds
(`runs/ablation_extra_1M/<arm>_seed<n>`). Data2vec chưa có, nên cần train thêm (khoảng 2 giờ mỗi seed trên croissant).
Trên croissant, từ thư mục repo:

```bash
ARMS="d2v_seed1 d2v_seed2" GPUS=0,1 bash scripts/run_ablation_extra.sh   # chỉ cần cho Data2vec
python tools/pack_uq_ckpts.py            # → runs/full_metric_1M/ckpt_1M_ep50_uq/<arm>_seed{1,2}.pt (bỏ optimizer state)
```

Copy các file `<arm>_seed*.pt` về máy có Modal CLI, rồi:

```bash
for f in runs/full_metric_1M/ckpt_1M_ep50_uq/*_seed*.pt; do
  modal volume put energy-tjepa "$f" runs/full_metric_1M/ckpt_1M_ep50_uq/; done
modal run modal_runs/app.py::uncertainty --seed 1          # → /vol/runs/uncertainty_1M_seed1
modal run modal_runs/app.py::uncertainty --seed 2          # → /vol/runs/uncertainty_1M_seed2
modal run modal_runs/app.py::uncertainty_summary           # → /vol/runs/uncertainty_1M_seeds
modal volume get energy-tjepa runs/uncertainty_1M_seeds results/
```

`uncertainty_seeds.md` báo mean ± sd qua các seed. Với mỗi hiệu số (Energy trừ model khác, cùng seed), ký hiệu
`(k↑ j↓ /n)` cho biết số seed mà CI bootstrap 95% nghiêng về Energy (k) hoặc bất lợi cho Energy (j), giống cách đếm
better/worse của `tab:abl-seeds`. Một model thiếu seed nào thì được tính trên các seed còn lại, và bảng ghi rõ số seed.

**Kiểm tra tự động** (`checks.json` và đầu `uncertainty.md`):
- bộ 1,024 probe của bài phải có entropy median 1.66 nats và 73% từ thật nằm trong 8 cách điền (đúng corpus 1M);
- các chỉ số centroid tính lại từ checkpoint phải khớp với giá trị log cuối cùng của run (đúng checkpoint).

**Chi phí:** mỗi model khoảng 8k × (9 forward target + 16 sample), vài phút trên A100. Tổng **dưới 1 GPU-giờ**, khoảng
3–5 USD.

**Thống kê:** paired bootstrap trên probe (2,000 lần lấy mẫu lại) cho hiệu Energy − MSE top-k và Energy − Data2vec,
báo CI 95%.

**Kết quả** trong `results/uncertainty_1M/`:

| File | Nội dung |
|---|---|
| `uncertainty.md` | kiểm tra; bảng H1 (NLL, ECE, top-1), tách `_hi` và `_lo`, kèm CI; H2 theo decile; H3 (recall, `offmanifold`, đối chứng) kèm CI |
| `fig_uncertainty.{png,pdf}` | (a) reliability diagram H1 trên `_hi`, bốn model; (b) spread–skill theo decile, Energy |
| `probe.npz`, `units_<arm>.npz` | số liệu theo từng probe, để phân tích lại bằng `analyze` mà không cần GPU |
| `checks.json` | thống kê bộ probe và chỉ số centroid của từng checkpoint |

## 9. Không claim

- **OOD hay epistemic uncertainty.** Predictor học độ bất định *của dữ liệu* ($Z \mid C$: ngữ cảnh để ngỏ nhiều nghĩa),
  không học độ bất định *của model* (chưa thấy loại dữ liệu này bao giờ). Không dùng spread để phát hiện văn bản lạ.
- **Calibration downstream.** Predictor bị bỏ khi đánh giá downstream (encoder đóng băng + linear head), nên không có lý
  do cơ chế nào để head của Energy calibrated hơn.
- **Thắng BERT ở mức token.** BERT là mốc tham chiếu (xem mục 4).
- **Hạn chế của oracle.** Ứng viên đến từ một BERT MLM, có thể nghiêng về BERT. NLL tính trên **từ thật** nên ít phụ
  thuộc oracle; nếu cần kiểm tra độ vững, dựng lại probe với một oracle khác (ví dụ RoBERTa).

## 10. Viết vào bài

Một subsection trong appendix, đặt sau phần centroid probes, khoảng nửa trang + một hình:

1. **Câu hỏi:** downstream và `centroid_gap` cho thấy point predictor bị kéo về centroid; ở đây ta kiểm tra trực tiếp
   phân phối mà Energy dự đoán.
2. **Thiết lập:** bộ probe, 8 cách điền của oracle, mỗi model chấm trong không gian của chính nó, nhiệt độ fit chéo.
3. **H3 → H2 → H1:** sample rơi vào các nghĩa khác nhau; độ trải khớp sai số; nhờ đó xác suất calibrated hơn ở ngữ cảnh
   mơ hồ.
4. **Một câu về giới hạn:** aleatoric, không epistemic; một seed (nếu không chạy thêm seed).

Câu chốt nên nói đúng mức kết quả cho phép, ví dụ: *"the energy predictor's samples land on distinct plausible
completions, spread as much as they err, and yield better-calibrated completion probabilities where the context is
ambiguous; a point predictor matches it only where one completion dominates."* Viết lại câu này nếu H1 không đạt.
