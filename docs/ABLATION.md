# Ablation Energy T-JEPA (chạy trên máy GPU của bạn)

**Mục tiêu:** tìm setting Energy T-JEPA mạnh nhất trên downstream, với **cùng budget** như thí nghiệm scale (SCALE.md): `NUM_TRAIN_SENTENCES` câu C4 (mặc định 10M, chung cho mọi study; các đường dẫn `_1M` bên dưới là của lần chạy 1M × 50 epoch, chạy lại cỡ đó bằng `NUM_TRAIN_SENTENCES=1000000 EPOCHS=50`), `EPOCHS` epoch (mặc định 30), batch hiệu dụng 1024, seed 0, benchmark mỗi 10 epoch.

**Bối cảnh:** ở `runs/scale_1M`, khi dùng target top-8, Energy T-JEPA (K = 4) và T-JEPA MSE hoà nhau trên downstream (GLUE avg 62.8 so với 63.7, không task nào khác biệt có ý nghĩa sau Holm). Energy score loại bỏ được centroid degeneracy ở predictor, nhưng hình học của encoder hai bên thay đổi như nhau. Ablation này xem các núm vặn riêng của energy score (K, β, ε) có tạo ra khác biệt ở downstream hay không.

## 1. Cái gì cố định, cái gì được quét

**Cố định, giống nhau cho T-JEPA MSE và Energy T-JEPA** (không nằm trong ablation):
- **Predictor:** transformer 4 lớp, độ rộng 384, 6 head, FFN 1536.
- **Target:** trung bình top-8 lớp đã layer-norm của encoder EMA.
- **Context:** encoder đọc `[MASK]` tại chỗ.
- **Kiểu che:** span masking.
- **Backbone, budget, optimizer, lịch học, seed.**

**Được quét:** chỉ các thay đổi so với tham chiếu `energy_K4` (energy score, β = 1, K = 4).

## 2. Chạy

```bash
bash scripts/run_ablation.sh                        # quét mặc định K = 8, 16, 32 trên GPU 0
GPUS=0,1,2 bash scripts/run_ablation.sh             # mỗi GPU một nhánh (hàng đợi tự chia)
nohup env GPUS=0,1,2 bash scripts/run_ablation.sh > ablation.log 2>&1 &   # chạy nền
ARMS="energy_K4_beta0.5 energy_K4_beta1.5" bash scripts/run_ablation.sh  # thêm nhánh vào cùng thư mục
ANALYZE_ONLY=1 bash scripts/run_ablation.sh         # chỉ làm lại báo cáo
```

- Chạy lại cùng lệnh sẽ **chạy tiếp** từ chỗ dừng: nhánh đã xong được bỏ qua, nhánh dở dang chạy tiếp từ `last.pt`.
- **Nhiều máy:** dùng chung `runs/ablation_1M` (NFS) thì chạy cùng lệnh trên mỗi máy. Nếu không dùng chung ổ: `NUM_NODES=2 NODE_RANK=0|1 …`, rồi gom các thư mục `runs/ablation_1M/<arm>/` về một máy và chạy `ANALYZE_ONLY=1 bash scripts/run_ablation.sh`.
- **Các biến budget** (`NUM_TRAIN_SENTENCES`, `EPOCHS`, `BATCH_SIZE`, `GRAD_ACCUM`, `EVAL_EVERY`), cũng như `GPUS`, `CKPT_DIR`, `RESULTS_DIR`, `EXTRA`, nằm trong `study_lib.sh` và dùng chung với `run_scale.sh`. Mỗi biến đổi được qua biến môi trường.
- **Báo cáo chỉ gồm các nhánh của lần chạy đó.** Báo cáo luôn có `energy_K4` và `mse_topk` (tự thêm vào `ARMS`), cộng với các nhánh trong `ARMS`. Ví dụ chạy riêng các nhánh β thì báo cáo **không có** quét K, và báo cáo mới ghi đè báo cáo cũ. Muốn một báo cáo đầy đủ thì chạy lại `ANALYZE_ONLY=1` với `ARMS` gồm mọi nhánh, ví dụ `ARMS="energy_K8 energy_K16 energy_K32 energy_K4_beta0.5 energy_K4_beta1.5"`.

## 3. Hai nhánh tham chiếu được lấy lại, không train lại

| Nhánh ablation | Lấy từ `runs/scale_1M/` | Mô hình |
|---|---|---|
| `mse_topk` | `mse_topk` | T-JEPA MSE, target top-8 |
| `energy_K4` | `energy_topk` | Energy T-JEPA, β = 1, K = 4 (tham chiếu) |

- **Những gì được lấy:** checkpoint `backbone_ep*.pt`, log, chỉ số centroid `centroid_ep*.pt`, và dự đoán 5 head seed `units_ep050_*.pt`. Dùng hard link (không tốn thêm ổ đĩa); nếu không link được thì copy.
- **Cần thư mục checkpoint của lần chạy scale** (`runs/scale_1M`, có các file `.pt`), không phải thư mục kết quả `results/scale_1M`. Đổi nguồn bằng `SOURCE_DIR=…`.
- **Chỉ lấy lại khi cấu hình khớp hoàn toàn:** script so cấu hình huấn luyện của lần chạy nguồn (model, loss, data, optimizer, EMA, seed) với cấu hình mà ablation sẽ dùng. Khác ở bất kỳ đâu, ví dụ `EXTRA="seed=1"`, thì nhánh đó được **train lại**, và log ghi rõ khoá nào khác.
- Thư mục của nhánh được lấy lại có file `IMPORTED`.

## 4. Tên nhánh = setting

Tên nhánh là `energy` cộng các thay đổi `_<khoá><giá trị>` so với tham chiếu. Ví dụ `energy_K16_beta0.5` nghĩa là K = 16, β = 0.5, còn lại như tham chiếu. Khoá không hợp lệ (kể cả `pdepth`, `pwidth`, `top`) bị báo lỗi trước khi bắt đầu train.

| Khoá | Tham số config | Ý nghĩa | Riêng cho energy? |
|---|---|---|---|
| `K` | `loss.num_samples` | số mẫu ε cho mỗi ngữ cảnh | có |
| `beta` | `loss.beta` | số mũ của energy score, trong (0, 2) | có |
| `noise` | `model.noise_dim` | số chiều của ε | có |
| `mask` | `data.mask_ratio` | tỷ lệ token bị che | không, dùng chung |
| `span` | `data.max_span_length` | độ dài span tối đa | không, dùng chung |
| `lr` | `optim.lr` | learning rate đỉnh | không, dùng chung |
| `ema` | `ema.start` | momentum EMA lúc đầu (tăng dần tới 1.0) | không, dùng chung |

## 5. Các hướng ablation và thứ tự đề xuất

| Bước | Nhánh | Câu hỏi | Ghi chú |
|---|---|---|---|
| 1 (mặc định) | `energy_K8`, `energy_K16`, `energy_K32` | Nhiều mẫu hơn (gradient của energy score ít nhiễu hơn, phủ nhiều mode hơn) có giúp downstream không? | |
| 2 | `energy_K<tốt nhất>_beta0.5`, `…_beta1.5`, `…_beta1.9` | β điều khiển trực tiếp phổ từ phân phối (β nhỏ) tới centroid (β → 2 là MSE của trung bình), nên kiểm tra thẳng câu chuyện cơ chế. | Riêng cho energy |
| 3 | `…_noise64`, `…_noise768` | Predictor cần bao nhiêu "độ ngẫu nhiên" để biểu diễn nhiều mode? | Riêng cho energy |
| 4 | `…_mask0.4`, `…_span10` | Che nhiều thì vị trí mơ hồ hơn, tức đúng chỗ lý thuyết dự đoán energy score có lợi hơn MSE. Đây là trục hứa hẹn nhất để tách hai objective. | **Dùng chung:** cần thêm nhánh MSE cùng setting (script hiện chỉ có một nhánh MSE) |
| 5 | `…_lr1e-4`, `…_lr4e-4`, `…_ema0.999` | Siêu tham số chung chưa được tinh chỉnh | Dùng chung, cùng lưu ý như bước 4 |
| 6 | setting tốt nhất và `mse_topk` với `EXTRA="seed=1"`, rồi `"seed=2"` | Xác nhận kết quả với seed pretrain mới | Đặt `CKPT_DIR`/`RESULTS_DIR` riêng cho mỗi seed |

Ngoài ra có một hướng không cần train lại: đánh giá encoder context thay vì encoder target (`eval.encoder`).

## 6. Chi phí (ước lượng)

Ngoại suy từ thông lượng đo được ở lần chạy scale (K = 4: 4.825 câu/s; MSE, K = 1: 6.255 câu/s), giả định mỗi mẫu thêm tốn chi phí như nhau. Chưa tính thời gian đánh giá, và chưa được kiểm tra.

| K | Giờ train (50 epoch) |
|---|---:|
| 4 (lấy lại, không chạy) | 2,9 |
| 8 | khoảng 3,8 |
| 16 | khoảng 5,5 |
| 32 | khoảng 9 |

Bộ nhớ của predictor tăng theo K, nên `GRAD_ACCUM=auto` sẽ chia micro-batch nhỏ hơn ở K lớn. Batch hiệu dụng vẫn là 1024. Các nhánh β, `noise`, `lr`, `ema` tốn gần như bằng nhánh K tương ứng.

## 7. Output

```
runs/ablation_1M/                   CHECKPOINT (CKPT_DIR, nặng, gitignore)
├── mse_topk/, energy_K4/           lấy lại từ runs/scale_1M (có file IMPORTED)
├── energy_K8/, energy_K16/, …      config.yaml, train.log, last.pt, backbone_ep010…050.pt,
│                                   centroid_ep000…050.pt, logs/{train,val,diag,downstream}.jsonl
└── units_ep050_<arm>.pt            dự đoán 5 head seed cho kiểm định ghép cặp

results/ablation_1M/                KẾT QUẢ (RESULTS_DIR, nhẹ, gitignore)
├── report.md
├── fig_ablation_<khoá>.png         mỗi metric theo giá trị được quét (K, beta, …)
├── logs/<arm>/                     bản sao log và config
└── run_info.txt                    budget, commit git, thời điểm xong
```

## 8. Đọc báo cáo (`results/ablation_1M/report.md`)

1. **Setup và chi phí:** cấu hình từng nhánh, nguồn (lấy lại hay train), grad accumulation, thông lượng, giờ train, val ES (β = 1, so sánh được giữa các K), tỷ lệ phân tán.
2. **Tóm tắt và chọn setting:** token avg, GLUE avg, SQuAD F1, Δ trung bình so với `energy_K4` trên 12 metric (trung bình 5 head seed), và số task tốt hơn hoặc kém hơn có ý nghĩa sau Holm.
   - **Quy tắc chọn:** một nhánh chỉ được chọn khi nó tốt hơn `energy_K4` có ý nghĩa ở ít nhất một task và không kém hơn có ý nghĩa ở task nào. Trong các nhánh như vậy, chọn nhánh có Δ trung bình cao nhất.
   - Nếu không nhánh nào đạt, báo cáo **giữ `energy_K4`** và ghi nhánh có Δ trung bình cao nhất kèm chữ "trong phạm vi nhiễu".
3. **Ba bảng downstream** ở epoch cuối: token, GLUE, QA. In đậm là setting Energy tốt nhất mỗi cột; MSE nằm ở dòng đầu để tham chiếu.
4. **Kiểm định ghép cặp:** mỗi nhánh so với `energy_K4`; `energy_K4` so với `mse_topk`; setting được chọn so với `mse_topk`. Holm trên toàn bộ các kiểm định.
5. **Cơ chế centroid** trên nửa vị trí mơ hồ: centroid gap kèm CI 95%, chuẩn của mẫu và của trung bình mẫu, số completion được phủ, khoảng cách tới completion gần nhất, độ trải của target và Δ spread từ epoch 0.
6. **Hình `fig_ablation_<khoá>.png`:** mỗi metric theo giá trị được quét, giữ các tham số khác ở tham chiếu. MSE là đường đứt nét, thanh lỗi là khoảng của 5 head seed. Có thêm ô thông lượng.

## 9. Lưu ý

- **Kết quả chọn lạc quan.** Setting được chọn ngay trên các tập dev/test được báo cáo (GLUE dev, CoNLL test, SQuAD dev), với một seed pretrain. Cần xác nhận bằng seed mới (bước 6) trước khi đưa vào bài.
- **Trục dùng chung phải áp cho cả MSE.** Những thay đổi không riêng của energy score (masking, lr, EMA) chỉ tinh chỉnh cho Energy thì phép so sánh với MSE sẽ thiên vị.
- **Code của hai nhánh tham chiếu.** Chúng được train ở commit `2fbcc36`. Từ đó tới giờ chỉ có cách tự chọn grad accumulation thay đổi; về mặt toán, batch hiệu dụng giữ nguyên nên phép so sánh vẫn tương đương.
