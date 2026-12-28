# Seed pretrain ở 10M: thêm seed 1 và 2 cho mọi model của bảng chính

Mục tiêu: mọi model trong bảng chính (`tab:main`) đều có 3 seed pretrain ở 10M. Bài báo cáo ở 10M dưới dạng **mean ± sd
qua 3 seed** (quyết định của tác giả, 2026-12-27; ban đầu định dùng seed 0 ± sd, đã bỏ). Vì vậy mọi con số seed 0 của
`tab:main` được trích trong bài sẽ đổi sang mean: đây là một lượt sửa số liệu thống nhất trên toàn bài (mục 5).

**Seed 0 đã chạy rồi và không chạy lại**: nó được import (hard link) từ `runs/full_metric_10M`. Script chỉ train seed 1 và 2,
sau đó tổng hợp và phân tích cả 3 seed.

Script: `scripts/run_seeds_10M.sh`. Phân tích: `src/analyze_seeds.py` (tự chạy ở cuối script).

---

## 0. Kỳ vọng ghi trước khi chạy (2026-12-27)

**Vì sao thí nghiệm này cần.**
- Mỗi model ở 10M hiện chỉ được pretrain một lần. Paired test chỉ tính phương sai qua các mẫu test, không tính phương sai
  qua các lượt pretrain.
- `Experiments.tex` lập luận bằng độ lệch chuẩn đo ở **1M** ("well above the seed-to-seed standard deviation of 0.6 to 0.7
  GLUE points measured at 1M sentences"); `limitations.tex` viết "seeds were not repeated at 10M or 100M".
- Ở 1M, seed 0 là seed có lợi nhất cho model của chúng ta, nên câu hỏi "seed 0 ở 10M có may mắn không" là hợp lý.

**Quy tắc báo cáo, cố định trước:**
- Mọi model được báo cáo **đúng như seed 0 trong `tab:main`**: ở **epoch cuối (30)**. Không so với epoch tốt nhất của bất kỳ
  model nào.
- Ngoại lệ duy nhất là ba model mà seed 0 trong `tab:main` vốn không báo cáo ở epoch 30. Seed 1 và 2 của chúng theo đúng quy
  tắc của seed 0, để cả 3 seed được đo theo cùng một cách:
  - VICReg và Barlow Twins (†): diverge, báo cáo ở checkpoint trước onset theo luật divergence cố định trước. Luật chạy
    online và dừng run khi đã xác nhận (`logging.stop_on_divergence=true`), như seed 0.
  - Naive T-JEPA (§): collapse ngay từ đầu, seed 0 được báo cáo ở epoch 10 rồi dừng. Seed 1 và 2 dừng sau lượt đánh giá ở
    epoch 10 (`logging.stop_after_epoch=10`); lịch LR và EMA vẫn tính trên 30 epoch như seed 0.
- Các model còn lại chạy **không có luật divergence online** (`logging.divergence=false`), nên luôn có epoch cuối. Phân
  tích chạy lại luật trên log và chỉ ghi chú nếu luật lẽ ra gắn cờ một run; run đó vẫn được báo cáo ở epoch 30.
- Định dạng: **mean ± sd** (sd mẫu, ddof = 1, qua seed 0, 1, 2). Đánh dấu `\best` và `\second` theo mean.

**Điểm xuất phát (seed 0, `tab:main`, GLUE avg ở epoch báo cáo):** Energy T-JEPA β1.5 67.0, β1.2 66.3, MSE top-k 67.1,
BERT 62.8, SpanBERT 64.7, Data2vec 63.0. Energy β1.5 − BERT = **+4.2**. Phần lớn khoảng cách này đến từ việc BERT tụt ở
epoch 30 khi lớp cuối co thành hình nón (`app:scale-beyond`, `app:cone-symptoms`). Vì vậy câu hỏi then chốt là: **hình nón
của BERT có lặp lại ở seed khác không**.

**Tiêu chí, cố định trước** (`analyze_seeds.py` tự áp dụng, mục 6 của `report_seeds.md`). Δ = GLUE avg (×100) của Energy
T-JEPA β1.5 − BERT cùng seed, cả hai ở epoch 30:

| Kết cục | Điều kiện | Cách viết vào bài |
|---|---|---|
| (A) Lợi thế giữ | Δ > 0 ở **mọi** seed, trung bình Δ ≥ +2, POS và SQuAD F1 tốt hơn BERT có ý nghĩa (Holm) ở **mọi** seed | `tab:main` thành mean ± sd; sửa số liệu thống nhất trên toàn bài (mục 5). |
| (B) Giữ ở trung bình | trung bình Δ > 0 nhưng thiếu ít nhất một điều kiện của (A) | Như (A), và ghi rõ điều kiện nào không đạt (mục 5). |
| (C) Không giữ | trung bình Δ ≤ 0 | Không đưa seed vào bài (mục 5). |

**Quyết định của tác giả (2026-12-27):** theo cùng quy tắc với scale beyond: kết quả có lợi thì đưa vào phần experiments ở
quy mô 10M để làm bài mạnh thêm; nếu không thì không đưa vào.

**Ghi chú về (C).** Bỏ sd ra khỏi bài là lựa chọn hợp lệ. Nhưng sau khi đã biết kết quả, câu "The lead is well above the
seed-to-seed standard deviation" (`Experiments.tex`) và con số +4.2 trong abstract và introduction sẽ không còn đúng. Nên
viết lại các câu đó cho đúng với phương sai thật, kể cả khi không thêm bảng.

**Dự đoán trước khi chạy:** (A). BERT có hình nón ở cả 10M và 100M, và lợi thế trên POS và SQuAD ổn định ở mọi seed tại 1M.

---

## 1. Thiết kế

| | Seed 0 (đã có, không chạy lại) | **Run này** |
|---|---|---|
| Model | 11 model của `tab:main` (`runs/full_metric_10M`) | cùng 11 model, hậu tố `_seed1`, `_seed2` |
| Corpus | `data/c4_sentences_10M` | **giống hệt** |
| Số epoch, số bước | 30, 292,950 | **giống hệt** |
| Optimizer, lịch LR, lịch τ, batch 1024, công thức riêng (BootBERT: LAMB) | như `BASELINES.md` | **giống hệt** |
| Đánh giá | epoch 0, 10, 20, 30, encoder đóng băng, linear head | **giống hệt** |
| Seed | 0 | **1, 2** |

11 model: `bert_mlm`, `spanbert`, `electra`, `d2v`, `bootbert`, `vicreg`, `barlow_twins`, `naive_tjepa`, `mse_topk`,
`energy_topk_K16b12`, `energy_topk_K16b15`. Hàng *Random initialization* là encoder chưa train, không phải lượt pretrain,
nên không cần seed.

Seed thay đổi khởi tạo, mask và thứ tự dữ liệu; mọi thứ khác giữ nguyên. `config_matches` kiểm tra seed 0 có đúng config
không trước khi import; các khóa `logging.*` (luật divergence, điểm dừng) không thuộc danh tính config.

**Thay đổi code:** `logging.stop_after_epoch` (`src/pretrain.py`, `configs/default.yaml`, mặc định `null`): kết thúc run sau
lượt đánh giá ở epoch đó, lịch học vẫn tính trên `optim.epochs`. Chỉ dùng cho Naive T-JEPA. Mặc định không đổi hành vi
của mọi run khác.

**Protocol giữ nguyên** (`scripts/study_lib.sh`): cùng benchmark (POS, NER, 8 task GLUE, SQuAD v1.1 F1/EM) và cache downstream;
linear head cùng hyperparameter, không early stopping; paired test 5 head seed có Holm.

---

## 2. Chạy (croissant)

```bash
GPUS=0,1,2,3 bash scripts/run_seeds_10M.sh      # mỗi GPU một worker, hàng đợi chung, tự resume
```

Checkpoint ở `runs/seeds_10M/`, kết quả ở `results/seeds_10M/`. Chạy trong `tmux`; nếu bị ngắt, chạy lại đúng lệnh trên.
Đầu script kiểm tra seed 0 của cả 11 model đã được import; model nào thiếu sẽ có WARNING, và **không** bị train lại.

GPU-giờ mỗi seed (throughput đo ở `runs/full_metric_10M`):

| Model | GPU-giờ / seed | Ghi chú |
|---|---:|---|
| Energy T-JEPA β1.5, β1.2 | 37.6 mỗi model | |
| BootBERT | 16.6 | |
| T-JEPA MSE top-k | 13.3 | |
| ELECTRA | 12.7 | |
| Data2vec | 12.3 | |
| SpanBERT | 10.2 | |
| BERT | 9.5 | |
| VICReg | ≈ 9 (tối đa 20.6) | dừng khi diverge; seed 0 onset ở step 111k |
| Barlow Twins | ≈ 4 (tối đa 19.9) | dừng khi diverge; seed 0 onset ở step 47k |
| Naive T-JEPA | ≈ 4.4 | 10 epoch |
| **Tổng mỗi seed** | **≈ 167** (tối đa ≈ 195 nếu VICReg và Barlow không diverge) | |

**Hai seed: khoảng 335 GPU-giờ** (tối đa khoảng 390), cộng vài GPU-giờ cho đánh giá và paired test. Throughput đo trên GPU
95 GB của croissant (BERT vừa micro-batch 1024; Energy và VICReg cần 2 micro-batch), nên áp dụng cho GPU 96 GB.

Thời gian thực (mô phỏng hàng đợi, thứ tự mặc định: BERT, rồi Energy β1.5, rồi phần còn lại):

| GPU | Tổng | BERT seed 1, 2 xong | Energy β1.5 seed 1, 2 xong (đủ để ra kết cục A/B/C) |
|---|---:|---:|---:|
| 2 × 96 GB | **khoảng 7 ngày** (171 giờ; tối đa 8.3 ngày nếu VICReg và Barlow không diverge) | khoảng 10 giờ | khoảng 2 ngày (48 giờ) |
| 4 GPU | khoảng 3.5 ngày | khoảng 10 giờ | khoảng 2 ngày |
| 8 GPU | khoảng 2 ngày | | |

Cộng thêm vài giờ cho paired test ở cuối (5 head seed × 22 arm, một GPU).

**Theo giai đoạn** (nếu GPU hạn chế; kết cục A/B/C chỉ cần giai đoạn 1):
1. **Giai đoạn 1, cặp quyết định:** `ARMS="energy_topk_K16b15_seed1 energy_topk_K16b15_seed2 bert_mlm_seed1 bert_mlm_seed2"`,
   khoảng 94 GPU-giờ. BERT xong sau khoảng 10 giờ, nên sớm biết hình nón có lặp lại không.
2. **Giai đoạn 2, phần còn lại của bảng:** chạy lại lệnh không có `ARMS` (các arm đã xong được bỏ qua), khoảng 240 GPU-giờ.

**Kiểm tra sớm trong lúc chạy:**
```bash
grep '"epoch": 30' runs/seeds_10M/bert_mlm_seed1/logs/downstream.jsonl
tail -1 runs/seeds_10M/bert_mlm_seed1/logs/diag.jsonl | python -c "import json,sys; print(json.load(sys.stdin)['backbone_sent/cos'])"
```

Không chạy trên Modal: volume chưa có corpus 10M, và mỗi function có timeout 6 giờ.

---

## 3. Phân tích

Tự chạy ở cuối script; chạy lại riêng: `ANALYZE_ONLY=1 GPUS=0 bash scripts/run_seeds_10M.sh`. Các bước:
1. `analyze_ablation.py preds`: dự đoán của 5 head seed ở epoch báo cáo của từng arm (Naive T-JEPA: epoch 10); seed 0 dùng
   lại file đã có của full-metric.
2. `analyze_seeds.py` → `results/seeds_10M/report_seeds.md` và `paired_tests_seeds.md`.

| Mục trong `report_seeds.md` | Nội dung |
|---|---|
| 1 | mọi arm và seed: epoch báo cáo, GLUE avg, POS, NER, SQuAD F1; luật divergence chạy lại trên log (chỉ ghi chú) |
| 2 | `tab:main` dạng mean ± sd, đủ 14 cột; độ dịch mean − seed 0 của từng ô (số trong bài sẽ đổi bao nhiêu) |
| 3 | Δ của model chúng ta so với BERT cùng seed (GLUE, POS, NER, SQuAD F1): mean ± sd và từng seed |
| 4 | paired test từng seed, Holm trong từng seed, cùng họ với `tab:main` (model của mình so với mọi baseline và Naive T-JEPA); Energy vs MSE |
| 5 | BERT ở từng seed: cosine cuối, cosine tối đa, step vào hình nón, loss spike, held-out MLM loss |
| 6 | kết cục A / B / C |
| 7 | LaTeX của `tab:main`: mỗi ô `mean\std{sd}`, `\best`/`\second` theo mean, tên method rút gọn |

Ngoài ra: `seed_table.json` (seed 0, mean, sd của từng ô và của Δ GLUE so với BERT), đầu vào của `src/find_seed0_numbers.py`
(mục 5).

Đã chạy thử trên log seed 0 có sẵn: khi chỉ có seed 0, mục 7 tái tạo **từng ô** của `tab:main` hiện tại, cùng `\best` và
`\second`.

---

## 4. Đọc kết quả

1. **Mục 6**: kết cục.
2. **Mục 5**: nếu BERT vào hình nón ở mọi seed (cosine ≥ 0.8 sau khoảng 180k–210k bước như seed 0), thì sự tụt ở epoch 30
   là đặc tính của MLM dưới công thức chung, không phải do seed. Nên thêm một câu vào `app:cone-symptoms` dù kết cục là gì.
3. **Mục 4**: số metric tốt hơn / kém hơn BERT ở từng seed. Ở seed 0, bài viết "better on 7 or 8 of the 13 test metrics and
   worse on none"; câu này nên thành khoảng giá trị qua 3 seed.
4. **Mục 2, bảng độ dịch mean − seed 0**: cho biết các câu trong bài sẽ đổi nhiều đến đâu. Nếu thứ hạng giữa các model đổi
   (ví dụ MSE top-k và Energy β1.5 đổi chỗ trên GLUE), các câu so sánh phải viết lại, không chỉ thay số.

---

## 5. Kế hoạch đưa vào bài

### Bố cục `tab:main` (đã thử, 2026-12-27)

Cách thêm sd mà không làm bảng chật: **rút gọn cột Method**. Cột này rộng vì có citation, ký hiệu và chữ "(ours)":
- bỏ citation khỏi các hàng: các baseline đã được cite trong đoạn setup (`sec:data-baselines`), caption ghi "baselines
  cited in Section~\ref{sec:data-baselines}";
- bỏ "(ours)": các hàng tô xám là của chúng ta, caption ghi "Shaded: ours";
- "Energy T-JEPA, $K{=}16$, $\beta{=}1.5$ (ours)" → "Energy, $\beta{=}1.5$"; "T-JEPA MSE top-$k$ (ours)" → "MSE top-$k$";
  $K{=}16$ chuyển vào caption;
- "Naive T-JEPA (I-JEPA style)$^\S$" → "Naive T-JEPA$^\S$", "I-JEPA style" chuyển vào chú thích §.

Mỗi ô là `mean\std{sd}`, với macro `\newcommand{\std}[1]{{\scriptsize$\,\pm$#1}}` trong `main.tex`. Build thử với sd giả
(`scratchpad/mb_seed`): bảng vừa khổ, chữ chỉ nhỏ hơn bảng cũ một chút và vẫn đọc được; vì `\resizebox` thu cả chiều cao,
bảng còn ngắn hơn khoảng 36pt, nên main text không dài thêm. Mục 7 của report sinh sẵn các hàng theo bố cục này.

### Sửa số liệu thống nhất trên toàn bài (nếu A hoặc B)

**Quyết định của tác giả (2026-12-27):** main text báo cáo số của 3 seed (mean ± sd) cho nhất quán với kết quả chính; các
phân tích ở appendix chạy trên arm 10M ghi rõ là chạy trên **seed 0**. Chỉ áp dụng **sau khi có kết quả 3 seed**; trước đó
giữ bài nguyên như hiện tại.

Khi báo cáo mean, mọi con số seed 0 của `tab:main` được trích ở chỗ khác đều phải đổi. Hiện có khoảng 8 file `.tex` trích
các số này (GLUE avg 62.8, 67.0, 67.1, 66.3, 64.7, 63.0; Δ +4.2; SQuAD 17.6, 16.4, 12.3; POS 95.8, 94.6; …), cộng README và
project page. Quy trình:

1. `python src/find_seed0_numbers.py --table results/seeds_10M/seed_table.json --out results/seeds_10M/revision.md`:
   liệt kê mọi dòng trích một giá trị seed 0 (paper, README, `project_page/data.js`, `index.html`) cùng mean ± sd thay thế.
   Cùng một giá trị có thể mang nghĩa khác (ví dụ 94.6 cũng xuất hiện trong bảng 1M), nên **duyệt từng chỗ bằng tay**,
   không thay tự động.
2. Phân loại từng chỗ:
   - số trích từ `tab:main` ở 10M (abstract, introduction, Experiments, conclusion, overview, limitations): đổi sang mean;
   - bảng appendix lặp lại hàng của `tab:main` (ví dụ `additional_ablations.tex`, cột 10M của `scale_beyond.tex`): đổi sang
     mean, thêm sd nếu bảng có chỗ;
   - phân tích chạy trên checkpoint seed 0 (anisotropy, hubness, platonic, fine-tuning, frozen uses, centroid): **giữ**
     nguyên vì đó là phép đo trên một checkpoint cụ thể, nhưng ghi rõ "seed 0" ở caption hoặc trong setup của appendix;
   - Δ và kết quả paired test: Δ đổi sang mean ± sd qua seed; các câu "significantly better on X of 13" thành khoảng giá
     trị qua 3 seed (mục 4 của report). Hình `fig:main-delta` (paired test từng metric) giữ seed 0, ghi rõ trong caption.
3. Các câu xếp hạng (ví dụ "T-JEPA MSE top-$k$ and both Energy T-JEPA settings reach 66.3 to 67.1") phải được đọc lại nếu
   thứ hạng đổi.
4. Xu hướng 1M → 10M → 100M (`scale_beyond.tex`, `fig_scale_beyond`): điểm 10M thành mean ± sd; 1M đã có 3 seed (dùng
   mean cho nhất quán); 100M vẫn một seed, ghi rõ.
5. Abstract và introduction: +4.2 (GLUE) và +5 F1 (SQuAD) đổi sang mean.
6. Build, kiểm tra main text vẫn trong 8 trang và vị trí các heading, grep lại các giá trị seed 0 cũ lần cuối.

### Các sửa khác nếu (A)

1. **`section/Experiments.tex`, đoạn kết quả:** câu "The lead is well above the seed-to-seed standard deviation of 0.6 to
   0.7 GLUE points measured at 1M sentences (Table~\ref{tab:abl-seeds})" → "It holds in three pretraining seeds: against
   BERT of the same seed, the GLUE gap is $+a \pm s$ (Table~\ref{tab:main})".
2. **`section/Ablations.tex`, đoạn *Pretraining seeds* và `tab:abl-seeds`** (1M): rút còn một câu, chuyển bảng 1M sang
   `appendix/Small_scale_study.tex` (nhãn `tab:abl-seeds-1M`), sửa tham chiếu ở `small_scale_study.tex` (dòng 91 và 119).
3. **`appendix/limitations.tex`, đoạn *Seeds*:** "Each model in Table~\ref{tab:main} is pretrained once" → "three times";
   "seeds were not repeated at 10M or 100M" → "at 100M".
4. **`appendix/Overview.tex` (dòng 30):** tách phần seed, tham chiếu `tab:main`.
5. **`appendix/anisotropy.tex` (app:cone-symptoms):** một câu: hình nón của BERT xuất hiện ở cả 3 seed (mục 5 của report).
6. **README và project page** (cả hai repo): bảng chính và scorecard thành mean ± sd; repo anonymous không thêm tên.
7. Upload lên Overleaf mọi file đã sửa ở trên, kèm `main.tex` (macro `\std`, abstract).

### Nếu (B)

- Như (A), và ghi rõ điều kiện nào không đạt, ví dụ "positive in two of three seeds".
- Limitations: thêm một câu về phương sai giữa các seed ở 10M.

### Nếu (C)

- Theo quyết định của tác giả, không đưa seed vào bài. Viết lại các câu nêu ở ghi chú mục 0.
- Limitations giữ "each model is pretrained once" cho 10M.
