# Thí nghiệm ảnh: squared error đủ cho ảnh, energy score cần cho text

Thiết kế cho Appendix `app:image-exp` (`paper/further_analysis.tex`) và `app:image-text`. **Đã chạy xong** (kết quả:
`runs/image_in1k/report_image.md`; hình `src/plot_ambiguity.py`).

**Kết quả so với giả thuyết ghi trước:**
- **H1 hụt sát nút:** ở block chuẩn, Energy − MSE = −0.59 [90% CI −0.92, −0.27], ngoài biên ±0.5; Energy không hơn.
- **H2 bị bác bỏ:** MSE co norm trên ảnh (0.43) không nhỏ hơn text (0.31); độ trải mẫu 0.67 so với 0.71. Các thước
  đo không cần oracle không xác nhận "ảnh tập trung".
- **H3 đúng, rất mạnh:** Δ linear −0.6 → +3.3 → +9.8; kNN −1.1 → +5.5 → +10.0; độ trải mẫu tăng đơn điệu.
- Trong bài, kết quả này được nối với text: ở 40% che, lợi thế SQuAD của Energy so với MSE tăng từ +1.3 lên +7.9.

---

## 0. Phát biểu đúng mục tiêu

Không thí nghiệm nào "chứng minh" được MSE tốt cho ảnh theo nghĩa tuyệt đối. Thứ kiểm định được là **các dự đoán của lý thuyết trong bài** (Proposition `prop:residual`, Corollary `cor:diameter`, Proposition `prop:collision`):

> Squared error hại khi luật có điều kiện của target cho trước context **phân tán** (nhiều completion tách nhau, như text). Khi luật đó **tập trung** (phần context bỏ ngỏ chỉ là nuisance, như ảnh), centroid gần mọi target hợp lệ, và energy score không mang lại gì thêm.

Từ đó có ba nhóm bằng chứng, xếp từ yếu đến mạnh:

1. **Tương đương trên ảnh:** ở cấu hình I-JEPA chuẩn, Energy ≈ MSE về downstream.
2. **Cơ chế đo được:** các chỉ số độ phân tán của luật có điều kiện cho thấy ảnh tập trung, text phân tán. Các chỉ số này **không cần oracle** và tính được giống hệt nhau cho cả hai modality.
3. **Liều–đáp ứng (mạnh nhất):** tăng dần độ mơ hồ của ảnh bằng cách che block lớn hơn thì ảnh dịch dần về chế độ của text: độ phân tán tăng, và Energy bắt đầu hơn MSE.

Nhóm 3 biến "MSE ổn cho ảnh" từ một khẳng định về modality thành một khẳng định về **độ mơ hồ của target**. Đây là đúng luận điểm của bài.

---

## 1. Giả thuyết, dự đoán và điều kiện bác bỏ

| | Dự đoán | Bác bỏ nếu |
|---|---|---|
| H1 (downstream, ảnh, block chuẩn) | Linear probe top-1 của Energy nằm trong ±0.5 điểm so với MSE (kiểm định tương đương TOST) | Energy hơn MSE > 0.5 điểm và có ý nghĩa sau Holm |
| H2 (cơ chế, ảnh vs text) | Độ co norm của MSE trên ảnh ≈ 0, còn trên text thì rõ rệt; độ trải mẫu của Energy trên ảnh nhỏ hơn hẳn text | Ảnh và text có độ phân tán tương đương |
| H3 (liều–đáp ứng) | Block càng lớn thì độ co norm của MSE càng tăng, mẫu Energy trải rộng hơn, và hiệu Energy − MSE trên linear probe tăng từ ≈ 0 lên dương | Không có xu hướng đơn điệu nào |

Nếu H1 sai (Energy hơn MSE ngay ở cấu hình chuẩn) mà H3 đúng, lý thuyết vẫn đứng, chỉ là ảnh chuẩn đã đủ mơ hồ. Cần viết đúng như vậy, không giấu kết quả.

---

## 2. Thiết kế tổng thể: ma trận 2 × 2 cộng sweep

**Ma trận modality × objective** (bảng chính của đoạn *Images*):

| | MSE | Energy (K=16, β=1.5) |
|---|---|---|
| Text (đã có: `runs/full_metric_10M`) | `mse_topk` | `energy_topk_K16b15` |
| Ảnh (mới: ImageNet-1K) | `img_mse` | `img_energy` |

Ở mỗi ô, đo cùng một bộ chỉ số cơ chế (mục 5) và downstream của modality đó.

**Sweep độ mơ hồ trên ảnh** (`pred_mask_scale`, giữ 4 block như I-JEPA):

| Mức | `pred_mask_scale` | Ghi chú |
|---|---|---|
| chuẩn | (0.15, 0.20) | đúng config chính thức |
| vừa | (0.25, 0.30) | |
| lớn | (0.35, 0.40) | context còn ít; ghi lại tỉ lệ che thực tế |

Bên text đã có một phiên bản của sweep này (mask 25% so với 40%, `tab:abl-mask`): ở 40%, Energy chỉ mất 1.7 điểm SQuAD F1, còn MSE mất 8.4. Sweep ảnh là bản đối xứng của nó.

---

## 3. Setup ảnh

Code nền là I-JEPA chính thức (`facebookresearch/ijepa`, archived, license **CC BY-NC 4.0**: dùng cho nghiên cứu được, nhưng phải giữ notice khi phát hành). Mọi khác biệt so với bản gốc đều là **option có flag** và được liệt kê ở mục 7.

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Dữ liệu | ImageNet-1K train (≈1.28M ảnh), crop 224, `crop_scale` (0.3, 1.0), không augment màu hay flip | config chính thức |
| Encoder | **ViT-S/16** (D = 384) | khác bản gốc (ViT-H/14): để vừa ngân sách |
| Predictor | ViT hẹp, `pred_emb_dim` 384, **`pred_depth` 6** | khác bản gốc (12): để K = 16 mẫu còn chạy nổi |
| Che | 1 block context, scale (0.85, 1.0); 4 block target, scale (0.15, 0.2), aspect (0.75, 1.5), không chồng nhau | config chính thức |
| Target | layer-norm lớp cuối của EMA encoder (`F.layer_norm`), stop-gradient | config chính thức |
| EMA | 0.996 → 1.0 | config chính thức |
| Optimizer | AdamW, lr 2e-4 → 1e-3 (warmup), cosine về 1e-6; wd 0.04 → 0.4; batch hiệu dụng 2048 (dùng grad accumulation nếu cần) | config chính thức |
| Epoch | **100**, warmup tỉ lệ theo (40/300 × 100 ≈ 13) | khác bản gốc (300): ngân sách |
| Precision | bf16 | config chính thức |

**Objective, là thứ duy nhất thay đổi giữa các arm:**

| Arm | Loss | Ghi chú |
|---|---|---|
| `img_sl1` | `smooth_l1` | loss trong **code** chính thức của I-JEPA (chỉ chạy ở mức che chuẩn) |
| `img_mse` | $d(\hat z, z^*)^2$ | loss trong **paper** I-JEPA (Eq. 1: $\sum\|\hat s - s\|_2^2$); đúng là β = 2, K = 1, khớp với T-JEPA MSE bên text |
| `img_energy` | energy score, K = 16, β = 1.5 | khớp với cấu hình chính bên text |

**Vì sao chạy cả hai point loss.** Paper I-JEPA ghi loss là khoảng cách $\ell_2$ bình phương, nhưng code chính thức dùng `F.smooth_l1_loss` (Huber, ngưỡng 1: bậc hai khi sai số dưới 1, trị tuyệt đối khi trên 1). Hai loss này cùng gặp vấn đề mà bài phân tích:
- MSE có nghiệm tối ưu là **trung bình có điều kiện**;
- smooth ℓ1 có nghiệm tối ưu là một **tâm Huber theo từng tọa độ, nằm giữa trung bình và trung vị có điều kiện**. Nếu là ℓ1 thuần, như V-JEPA, thì nghiệm là trung vị theo tọa độ.

Cả ba đều là point loss. Trung vị của các completion tách xa nhau cũng không phải là một completion hợp lệ, giống như trung bình. Và mỗi loss chỉ về 0 khi encoder gộp những gì context để ngỏ. Chạy cả hai giúp tránh phản biện kiểu "MSE không phải loss thật của I-JEPA".

Nhiễu của Energy: $\varepsilon \sim \mathcal N(0, I_{384})$ cho mỗi token đầu vào predictor, được chiếu qua một ma trận học được $W$ rồi cộng vào input của predictor, giống $g_\phi(s + W\varepsilon)$ bên text. Không dùng dropout trong predictor.

Bên ảnh **không dùng target top-k**, vì I-JEPA gốc train tốt với lớp cuối. Theo lý thuyết, ảnh không có áp lực gộp nội dung ở cấp encoder. Một arm tùy chọn `img_*_topk` dùng trung bình top-8 cho cả hai objective, chỉ chạy nếu cần đối xứng hoàn toàn với text, hoặc nếu Energy dùng lớp cuối bị collapse (xem rủi ro, mục 9).

---

## 4. Đánh giá downstream (cùng tinh thần với text)

- **Linear probe ImageNet-1K** trên target encoder đóng băng, đặc trưng là trung bình các token patch (giống I-JEPA). Một recipe cố định cho mọi arm, số epoch cố định, không early stopping. Đặc trưng được trích một lần ra đĩa, sau đó train head trên GPU.
- **Low-shot 1%** (khoảng 13 ảnh mỗi lớp) với cùng head. Mặc định lấy ngẫu nhiên theo lớp, seed theo head seed; truyền `--subset_file` để dùng split 1% chuẩn.
- **kNN** (k = 20, cosine), rẻ, dùng để kiểm tra chéo.
- **Kiểm định:** exact McNemar theo từng ảnh trên 50k ảnh val, Holm trên toàn bộ họ so sánh. H1 dùng **TOST** với biên ±0.5 điểm top-1 (bootstrap CI 90% của hiệu nằm trọn trong biên). Dùng 3 seed cho head; pretrain 1 seed (ghi rõ trong Limitations).

---

## 5. Chỉ số cơ chế không cần oracle (dùng chung cho ảnh và text)

Với target đã layer-norm, $\|z\|^2 = D$, nên $\mathbb E\|Z\|^2 = D = \|\mu\|^2 + \operatorname{tr}\operatorname{Cov}(Z\mid c)$. Predictor MSE tối ưu xuất ra $\mu$, do đó:

| Chỉ số | Định nghĩa | Ý nghĩa |
|---|---|---|
| **M1. Độ co norm** | $1 - \|\hat y\|^2/D$ của predictor MSE | ước lượng $\operatorname{tr}\operatorname{Cov}(Z\mid c)/D$, phần target mà context để ngỏ. Text: khoảng $1 - 0.87^2 \approx 0.24$ ở nửa mơ hồ. Dự đoán cho ảnh: gần 0 |
| **M2. FVU** | $\mathbb E\|\hat y - z\|^2 / \mathbb E\|z - \bar z\|^2$ | tỉ lệ phương sai không giải thích được; kiểm tra chéo M1 |
| **M3. Độ trải mẫu** | trung bình $d(X_k, X_l)$ giữa các mẫu Energy, chia cho trung bình $d$ giữa target của hai vị trí không liên quan | độ rộng của phân phối dự đoán. Dự đoán: ảnh nhỏ, text lớn |
| **M4. Độ trải theo độ khó** | tương quan Spearman giữa M3 và lỗi MSE theo từng vị trí | mẫu có trải ra **đúng ở chỗ khó** hay không; text đã thấy điều này qua phép chia theo entropy |

M1–M3 cũng được tính lại trên checkpoint text 10M (`mse_topk`, `energy_topk_K16b15`, validation sentences), bằng cùng một script. Nhờ vậy hai modality được so trên **cùng một thước đo**, thay cho centroid gap bên text vốn cần oracle MLM mà ảnh không có.

Tùy chọn (định tính): với mỗi mẫu Energy trên ảnh, tìm patch target gần nhất trong một bank lấy từ val, rồi xem các mẫu của cùng một block có rơi vào **cùng lớp ảnh** hay không. Dự đoán: ảnh thì các mẫu cùng lớp (chỉ khác nuisance); text thì khác từ (khác nội dung, `tab:qualitative`).

---

## 6. Danh sách run và ngân sách

| Run | Mức che | Ghi chú |
|---|---|---|
| `img_sl1` | chuẩn | tham chiếu I-JEPA |
| `img_mse` | chuẩn | H1, H2 |
| `img_energy` | chuẩn | H1, H2 |
| `img_mse_s30`, `img_energy_s30` | vừa | H3 |
| `img_mse_s40`, `img_energy_s40` | lớn | H3 |

Tổng cộng 7 run. **Ước lượng rất thô**, phải đo lại bằng một lần chạy throughput khoảng 200 bước trước khi chốt: ViT-S/16 với 100 epoch, MSE khoảng 12–18 GPU-giờ mỗi run, Energy K = 16 khoảng 2–3 lần số đó. Tổng khoảng 150–200 GPU-giờ, tức khoảng 2 ngày trên 4 GPU của croissant. Cộng thêm trích đặc trưng và linear probe, khoảng 1–2 GPU-giờ mỗi run.

Nếu thiếu thời gian, cắt theo thứ tự: (1) bỏ `img_sl1`; (2) giảm xuống 50 epoch cho cả bảy run; (3) dùng K = 8 thay cho 16 (cả text và ảnh đều cần ghi chú); (4) chỉ giữ mức che chuẩn và mức lớn.

Tính theo deadline (full paper 22/1/2027 AOE): code và chạy thử khoảng 3–4 ngày, chạy hết khoảng 2–3 ngày, phân tích và viết khoảng 2 ngày.

---

## 7. Khác biệt so với I-JEPA chính thức (đều là option có flag)

1. ViT-S/16 thay cho ViT-H/14 (`meta.model_name`).
2. `pred_depth` 6 thay cho 12.
3. 100 epoch thay cho 300, warmup theo tỉ lệ.
4. Thêm objective `mse` và `energy` bên cạnh `smooth_l1` (mặc định vẫn là `smooth_l1`).
5. Nhiễu predictor $W\varepsilon$, chỉ bật khi `objective=energy`.
6. Ghi log M1–M3 trong lúc train (chỉ đọc, không ảnh hưởng gradient).
7. (Tùy chọn) target top-k.

Ngoài các mục trên, code giữ nguyên như bản gốc: mask collator, vòng lặp train, EMA, layer-norm target, lịch lr và wd.

---

## 8. Code và cách chạy

| File | Nội dung |
|---|---|
| `src/image/` | I-JEPA chính thức (commit `52c1ae9`, LICENSE CC BY-NC 4.0 giữ nguyên). Mọi chỗ sửa có comment `[Energy T-JEPA]`; mặc định của mọi option mới giữ nguyên hành vi gốc |
| `src/image/configs/in1k_vits16_ep100.yaml` | config ViT-S/16, 100 epoch, mục `loss` |
| `src/image/src/models/vision_transformer.py` | predictor: `noise_dim` (mặc định 0) và `num_samples` |
| `src/image/src/train.py` | `loss.objective` (`smooth_l1` mặc định / `mse` / `energy`), `optimization.grad_accum` (mặc định 1), `logging.mechanism_every` (mặc định 0) |
| `src/image/main.py` | `--port` (mặc định 40112), để nhiều run chạy song song trên một máy |
| `src/image/probe.py` | trích đặc trưng; linear, 1% và kNN; lưu đúng/sai của từng ảnh |
| `src/mechanism.py` | M1–M4, dùng chung cho checkpoint ảnh và text |
| `src/analyze_image.py` | `results/image_in1k/report_image.md`: bảng, McNemar + Holm, TOST cho H1, bảng H2, bảng H3 |
| `scripts/run_image.sh` | hàng đợi 7 arm trên nhiều GPU, tự resume, rồi probe, mechanism, phân tích |

Thứ tự chạy trên croissant:

```bash
# 0. ImageNet: <IMAGENET_ROOT>/imagenet/{train,val}/<class>/*.JPEG (val đã chia theo lớp)
# 1. đo bộ nhớ và tốc độ (5 phút mỗi objective) → chọn ACCUM_POINT / ACCUM_ENERGY, ước lượng GPU-giờ
BENCH=1 IMAGENET_ROOT=/path GPUS=0 bash scripts/run_image.sh
# 2. chạy hết (mặc định ACCUM_POINT=2, ACCUM_ENERGY=8)
GPUS=0,1,2,3 IMAGENET_ROOT=/path ACCUM_POINT=2 ACCUM_ENERGY=8 bash scripts/run_image.sh
# 3. chỉ số cơ chế của các run text 10M (cùng thước đo), rồi báo cáo
TEXT_ONLY=1 bash scripts/run_image.sh
ANALYZE_ONLY=1 bash scripts/run_image.sh   # → results/image_in1k/report_image.md
```

Chưa có: arm tùy chọn target top-k cho ảnh (chỉ cần nếu Energy với target lớp cuối collapse, xem mục 9) và hình H3 (vẽ khi có số).

Vào bài khi có số: thay đoạn *Images* bằng bảng 2 × 2 và hình H3; cập nhật Limitations (bỏ câu "argued, not tested") và Appendix `app:image-text`.

---

## 9. Rủi ro

- **Energy với target lớp cuối có thể collapse trên ảnh**, giống text (Energy với lớp cuối collapse sau 4 epoch). Phía ảnh chưa có luật divergence tự động: theo dõi loss và `jepa_mechanism.jsonl` (độ trải M3 về 0 hoặc norm sụp là dấu hiệu collapse). Nếu xảy ra, chạy cặp `img_*_topk` cho **cả hai** objective. Lúc đó so sánh vẫn công bằng, và bản thân kết quả này đáng báo cáo.
- **ViT-S, 100 epoch** cho accuracy tuyệt đối thấp hơn nhiều so với bài I-JEPA. Không sao, vì so sánh là giữa các objective ở cùng ngân sách, nhưng phải ghi rõ.
- **Mức che lớn có thể làm mask collator không tìm đủ context** (`min_keep`). Cần ghi lại tỉ lệ che thực tế và số lần sampler thử lại.
- **M1 chỉ đúng khi predictor MSE gần tối ưu.** Kiểm tra chéo bằng M2, và báo cáo ở cuối training.
