# Anisotropy: việc đọc ra từ vựng có làm hỏng hình học của biểu diễn BERT không?

Script: [src/anisotropy.py](../src/anisotropy.py). Modal: `modal_runs/app.py::anisotropy`. Checkpoint: 4 mô hình 10M ×
30 epoch có sẵn (`runs/full_metric_10M/ckpt_10M_ep30_uq`, giống thí nghiệm UQ).

---

## 1. Thí nghiệm này chứng minh điều gì?

### Giả thuyết trong bài

Trong phần Main results ([paper/Experiments.tex](../paper/Experiments.tex)), bài viết:

> "This is consistent with a known cost of a vocabulary readout, which pushes tied embeddings into a narrow cone and
> leaves frozen MLM features anisotropic and weak on semantic similarity (Gao et al., 2019; Li et al., 2020); a latent
> target has no such readout."

Câu này đang ở dạng *giả thuyết* ("consistent with"). Lập luận đằng sau:

- **BERT** phải đọc ra một từ trong khoảng 30k từ ở mỗi vị trí bị che: lớp cuối đi qua một softmax với ma trận
  embedding dùng chung (tied). Gao et al. (2019) cho thấy kiểu huấn luyện này đẩy embedding vào một **hình nón hẹp**
  (anisotropy). Li et al. (2020) cho thấy hệ quả: embedding câu của BERT đông lạnh dồn về một hướng chung, nên cosine
  giữa hai câu bất kỳ đều cao, và độ tương đồng ngữ nghĩa (STS) kém.
- **T-JEPA / Energy T-JEPA** dự đoán *biểu diễn* (top-8 lớp của target encoder), không có softmax trên từ vựng. Nếu
  giả thuyết đúng, các lớp trên của encoder không bị kéo về hình nón ấy.

### Câu hỏi cụ thể

1. Ở các lớp cuối, biểu diễn của BERT có **anisotropic hơn** (cosine giữa các token/câu không liên quan cao hơn) so
   với Energy T-JEPA không?
2. STS-B zero-shot của BERT có **giảm ở các lớp cuối** trong khi Energy T-JEPA thì không?
3. Nếu có, phần giảm đó có **do hướng chung** gây ra không? Kiểm tra: trừ đi vector trung bình rồi đo lại (centering).
   Nếu STS-B của BERT hồi phục sau centering, thì chính anisotropy (một hướng trội) là nguyên nhân, đúng cơ chế mà
   Li et al. mô tả.

### Thí nghiệm này KHÔNG chứng minh

- Lợi thế **riêng của energy score**: T-JEPA MSE top-k cũng không có readout từ vựng, nên nhiều khả năng cũng có lợi
  thế này. Đây là lợi thế của *latent prediction so với token prediction*. Phần riêng của energy (centroid gap, độ phủ
  các completion, POS/SQuAD) đã có ở chỗ khác trong bài.
- Quan hệ nhân quả chặt chẽ giữa *hàm mục tiêu* và hình học: BERT còn khác T-JEPA ở masking (15% token lẻ vs 25% span)
  và ở EMA target. Thí nghiệm "Token T-JEPA" (đổi đúng hàm mục tiêu) mới tách được, và chưa làm.

---

## 2. Phương pháp

### Mô hình (5 encoder)

| arm | encoder được đo | vì sao |
|---|---|---|
| Untrained | BERT-base khởi tạo ngẫu nhiên (seed 0) | mức sàn: hình học khi chưa học gì |
| BERT (`bert_mlm`) | BERT encoder (bỏ MLM head) | token prediction |
| Data2vec (`d2v`) | EMA target encoder | latent prediction, predictor tuyến tính |
| T-JEPA MSE top-k (`mse_topk`) | EMA target encoder | latent prediction, điểm |
| Energy T-JEPA (`energy_topk_K16b15`) | EMA target encoder | latent prediction, phân phối |

Encoder được đo là **đúng encoder dùng cho đánh giá downstream** (`cfg["eval"]["encoder"]` = target), nên kết quả
nối thẳng với Table 1.

### Dữ liệu

- **Anisotropy**: 2,000 câu ngẫu nhiên (seed 0) của **C4 validation** (`/vol/data/c4_heldout`), không nằm trong corpus
  pretraining của mô hình nào.
- **STS-B**: tập dev của GLUE (1,500 cặp câu, điểm tương đồng 0–5 do người chấm), lấy từ cache của
  [src/downstream.py](../src/downstream.py).

### Ba đại lượng, đo ở **mỗi lớp** l = 0 (embedding) … 12

Lấy `hidden_states` của encoder (bf16 như downstream).

1. **Token anisotropy** (Ethayarajh, 2019): cosine trung bình giữa trạng thái của **hai token ngẫu nhiên thuộc hai câu
   khác nhau** (50,000 cặp, bỏ [CLS]/[SEP]).
   - Hai token không liên quan thì lẽ ra phải gần trực giao: giá trị **≈ 0 là đẳng hướng** (dùng hết không gian),
     **gần 1 là mọi biểu diễn nằm trong một hình nón hẹp**.
2. **Sentence anisotropy**: như trên nhưng giữa **embedding câu** (mean pooling, như downstream) của hai câu khác nhau.
   Đây là đại lượng ảnh hưởng trực tiếp tới STS.
3. **STS-B zero-shot** (Li et al., 2020): Spearman giữa cosine(embedding câu 1, embedding câu 2) và điểm của người
   chấm. **Không train gì**, nên không có head hay siêu tham số nào ảnh hưởng.
   - **Centered**: trừ vector trung bình của các embedding câu C4 ở cùng lớp trước khi tính cosine. Trung bình lấy từ
     C4, không lấy từ STS-B, để không rò thông tin tập đánh giá.

### Kiểm định

- **Kiểm tra tính đúng**: ở lớp 12, STS-B zero-shot phải trùng giá trị `stsb/test_cos_spearman` đã log trong lúc train
  (`runs/full_metric_10M/logs/<arm>/downstream.jsonl`): BERT 30.4, Data2vec 50.4, MSE top-k 57.1, Energy 59.6. Có
  trong `checks.json` và đầu báo cáo.
- **Khác biệt so với BERT** trên STS-B ở lớp 12 (thô và centered): bootstrap có ghép cặp trên 1,500 cặp STS-B (2,000
  lần lấy mẫu lại), khoảng tin cậy 95%.
- Anisotropy là trung bình trên 50,000 cặp: sai số chuẩn cỡ 0.001, không cần khoảng tin cậy.

---

## 3. Kết quả kỳ vọng (viết TRƯỚC khi chạy)

Một tín hiệu đã có sẵn trong log: STS-B zero-shot ở **lớp cuối** của BERT là 65.4 (epoch 10) → 61.2 (epoch 20) →
**30.4 (epoch 30)**, trong khi Energy T-JEPA tăng đều 56.8 → 59.0 → **59.6** (MSE top-k: 55.9 → 57.0 → 57.1). Lớp cuối
của BERT tụt mạnh trong giai đoạn cuối huấn luyện. Thí nghiệm này hỏi: tụt ở đâu, và vì sao.

| | nếu giả thuyết đúng | nếu giả thuyết sai |
|---|---|---|
| Token / sentence anisotropy của BERT | tăng mạnh ở các lớp cuối (11–12), cao hơn rõ Energy | ngang Energy ở mọi lớp |
| STS-B zero-shot của BERT | đạt đỉnh ở lớp giữa, tụt ở lớp 11–12 | không tụt, hoặc tụt nhưng ở cả T-JEPA |
| Energy T-JEPA / MSE top-k | anisotropy thấp đến lớp 12; STS-B giữ hoặc tăng đến lớp cuối | — |
| Sau centering | STS-B lớp 12 của BERT hồi phục phần lớn: nguyên nhân là một hướng trội | không hồi phục: nguyên nhân khác (mất thông tin) |

Cách đọc kết hợp:

- **Cả ba đúng** (BERT anisotropic ở lớp cuối, STS tụt, centering hồi phục): giả thuyết được xác nhận; có thể đổi câu
  trong bài từ "consistent with" thành khẳng định, kèm hình ở appendix.
- **Anisotropy cao nhưng centering không hồi phục**: lớp cuối của BERT mất thông tin ngữ nghĩa thật, không chỉ lệch
  hướng; vẫn ủng hộ luận điểm "readout từ vựng có giá", nhưng phải viết khác ("loses", không chỉ "anisotropic").
- **Không có khác biệt**: giữ câu giả thuyết hiện tại (hoặc bỏ), không đẩy luận điểm này xa hơn.

---

## 4. Cách chạy

### Trên Modal (khuyến nghị, ~10 phút A100)

```bash
export MODAL_PROFILE=<profile>
modal run modal_runs/app.py::anisotropy          # collect + analyze + cone → /vol/runs/anisotropy_10M
modal run modal_runs/app.py::anisotropy --seed 1 # mẫu câu/cặp khác → /vol/runs/anisotropy_10M_seed1 (tương tự seed 2)
modal volume get energy-tjepa runs/anisotropy_10M results/       # và runs/anisotropy_10M_seed{1,2}
python src/anisotropy.py summarize --dirs results/anisotropy_10M results/anisotropy_10M_seed1 \
    results/anisotropy_10M_seed2 --out_dir results/anisotropy_10M_seeds                    # CPU, mean ± sd
```

### Trên máy có GPU

```bash
python src/anisotropy.py collect \
    --ckpt bert_mlm=<bert_mlm.pt> d2v=<data2vec.pt> mse_topk=<tjepa_mse_topk.pt> \
           energy_topk_K16b15=<energy_tjepa_K16_beta1.5.pt> \
    --data_dir data/c4_heldout --cache_dir data/downstream_cache --out_dir results/anisotropy_10M
python src/anisotropy.py analyze --out_dir results/anisotropy_10M --label "10M, epoch 30"     # CPU
python src/anisotropy.py cone --out_dir results/anisotropy_10M                                 # CPU, hình nón
```

`data/c4_heldout`: `python src/prepare_data.py --out_dir data/c4_heldout --split validation --num_train 0`.

Tuỳ chọn của `collect`: `--n_sentences 2000`, `--pairs 50000`, `--seed 0` (mẫu câu, cặp và token giữ lại),
`--no_random` (bỏ encoder chưa train). `cone`: `--layer 12`, `--rays 400`, `--arms`.

### Đầu ra

| file | nội dung |
|---|---|
| `layers_<arm>.npz` | `tok_aniso`, `sent_aniso` [13]; `cos_raw`, `cos_centered` [13, 1500] (cosine từng cặp STS-B); `tok_L11`, `tok_L12` [3000, 768] (trạng thái token giữ lại cho hình nón) |
| `sts_labels.npy`, `checks.json` | nhãn STS-B; số câu/token/cặp, epoch, STS-B lớp 12 so với log |
| `anisotropy.md`, `metrics.json` | bảng tóm tắt, bảng theo lớp, khác biệt so với BERT kèm khoảng tin cậy |
| `fig_layers.{png,pdf}` | (`analyze`, một lần lấy mẫu) (a) token anisotropy, (b) sentence anisotropy, (c) STS-B zero-shot (nét đứt: centered), theo lớp |
| `fig_anisotropy.{png,pdf}` | (`summarize`, hình của paper, rộng một cột) (a) anisotropy theo lớp, trung bình ± độ lệch chuẩn qua các lần lấy mẫu; (b) STS-B zero-shot với dải CI 95% bootstrap trên các cặp; nét đứt: BERT centered |
| `fig_cone.{png,pdf}`, `cone.json` | hình nón của lớp 12 (`cone`); góc trung vị, phân vị 10/90 |
| `anisotropy_seeds.md` | trung bình ± độ lệch chuẩn qua các seed lấy mẫu (`summarize`) |

---

## 5. Kết quả (10M, epoch 30; chạy 2026-12-16 trên Modal)

Đầy đủ: [results/anisotropy_10M/anisotropy.md](../results/anisotropy_10M/anisotropy.md), hình
[results/anisotropy_10M_seeds/fig_anisotropy.png](../results/anisotropy_10M_seeds/fig_anisotropy.png) (có CI).

**Kiểm tra:** STS-B zero-shot ở lớp 12 trùng đúng giá trị đã log cho cả 4 mô hình (30.4 / 50.4 / 57.1 / 59.6), nên
pipeline đo đúng encoder và đúng cách pooling của downstream.

### Bảng tóm tắt (lớp 12 = lớp dùng cho downstream)

| | token aniso. L11 → L12 | STS-B L11 → L12 | STS-B L12, centered |
|---|---|---|---|
| Untrained | 0.598 → 0.618 | 54.2 → 54.3 | 48.1 |
| **BERT** | 0.765 → **0.934** | 62.8 → **30.4** | **61.7** |
| Data2vec | 0.566 → 0.027 | 56.4 → 50.4 | 48.7 |
| T-JEPA MSE top-k | 0.357 → 0.429 | 56.8 → 57.1 | 52.7 |
| **Energy T-JEPA** | 0.323 → **0.220** | 58.5 → **59.6** | 55.0 |

Khác biệt trên STS-B (×100, bootstrap ghép cặp trên 1,500 cặp, 95%):

| so sánh | Δ |
|---|---|
| Energy − BERT, lớp 12 | +29.2 [+24.8, +33.7] |
| Energy − BERT, lớp 12, centered | −6.7 [−8.6, −4.9] |
| Energy − BERT, lớp 11 | −4.4 [−6.1, −2.7] |
| BERT lớp 12 − BERT lớp 11 | −32.5 [−36.4, −28.6] |
| BERT lớp 12 − encoder chưa train | −23.9 [−28.3, −19.7] |
| Energy − MSE top-k, lớp 12 | +2.5 [+0.7, +4.4] |

### Đối chiếu với kỳ vọng (mục 3)

1. **Anisotropy của BERT tăng vọt ở lớp cuối: đúng.** Cosine giữa hai token không liên quan đi từ 0.43 (lớp 10) lên
   0.77 (lớp 11) và **0.93 (lớp 12)**: gần như mọi trạng thái nằm trong một hình nón. Energy T-JEPA lại *giảm* ở lớp
   cuối (0.32 → 0.22), MSE top-k ở mức 0.43.
2. **STS-B của BERT tụt ở lớp cuối: đúng, nhưng hẹp hơn dự đoán.**
   - Dự đoán "đỉnh ở lớp giữa" sai: mọi mô hình đã train đều đạt đỉnh ở **lớp 1** (68–71), là lớp còn gần với từ
     vựng bề mặt; từ lớp 2 đến 11, BERT ngang hoặc **hơn** T-JEPA (lớp 11: BERT hơn Energy 4.4 điểm).
   - Chỗ tụt nằm **đúng ở lớp 12**, lớp đi vào softmax từ vựng: −32.5 điểm so với lớp 11, xuống **dưới cả encoder chưa
     train** (−23.9). Các mô hình latent không tụt ở lớp 12 (Energy còn tăng 1.1).
3. **Centering hồi phục BERT: đúng.** Trừ vector trung bình đưa STS-B lớp 12 của BERT từ 30.4 về 61.7, ngang lớp 11.
   Vậy nguyên nhân là **một hướng chung trội**, đúng cơ chế Li et al. mô tả, chứ không phải mất thông tin ngữ nghĩa.

### Nghĩa là gì

- **Điều được xác nhận:** lớp cuối của BERT (lớp nối với readout từ vựng) bị dồn vào một hình nón, và đặc trưng đông
  lạnh ở lớp đó kém trên độ tương đồng ngữ nghĩa; lớp cuối của các mô hình dự đoán biểu diễn thì không. Hiệu ứng khu
  trú đúng ở lớp kề readout, đúng như giả thuyết readout dự đoán. Log theo epoch cho thấy hình nón hình thành muộn
  (STS-B lớp 12 của BERT: 65.4 → 61.2 → 30.4 ở epoch 10 → 20 → 30), khớp với việc GLUE đông lạnh của BERT đạt đỉnh ở
  epoch 20.
- **Điều phải nói cẩn thận:** thông tin ngữ nghĩa *không mất*. Sau centering, BERT lớp 12 còn hơn Energy 6.7 điểm, và
  ở các lớp giữa BERT ngang hoặc hơn. Cái giá là ở **hình học** của lớp cuối, thứ mà đánh giá frozen (linear probe trên
  lớp cuối) nhìn thấy. Không nên viết "BERT kém về ngữ nghĩa"; nên viết "lớp cuối của BERT anisotropic, và đặc trưng
  đông lạnh của nó kém trên STS".
- **Lợi thế của latent prediction nói chung, không riêng energy:** MSE top-k cũng không tụt. Energy nhỉnh hơn MSE top-k
  ở lớp 12 (+2.5 [+0.7, +4.4], anisotropy 0.22 so với 0.43), nhưng đó là một seed pretraining, chỉ nên nêu như quan sát.
- **Sentence anisotropy** không phân biệt rõ: BERT và T-JEPA đều ở 0.8–0.9 ở các lớp giữa, encoder chưa train ở 0.95.
  Đo ở mức token rõ hơn.
- **Data2vec** có lớp cuối gần đẳng hướng (token 0.03) nhưng STS-B vẫn thấp (50.4): anisotropy thấp là cần, không đủ.

### Độ ổn định qua 3 lần lấy mẫu (seed 0, 1, 2)

Cùng 4 checkpoint 10M; mỗi seed lấy 2,000 câu C4 validation và 50,000 cặp ngẫu nhiên khác nhau
([results/anisotropy_10M_seeds/anisotropy_seeds.md](../results/anisotropy_10M_seeds/anisotropy_seeds.md)):

| | token aniso. L11 | token aniso. L12 | STS-B L12 | STS-B L12 centered | góc trung vị tới trục, L12 |
|---|---|---|---|---|---|
| Untrained | 0.598 ± 0.001 | 0.619 ± 0.001 | 54.3 | 47.9 ± 0.1 | — |
| BERT | 0.766 ± 0.001 | **0.934 ± 0.000** | **30.4** | 61.7 ± 0.1 | **11.3° ± 0.0** |
| Data2vec | 0.566 ± 0.000 | 0.028 ± 0.000 | 50.4 | 48.7 ± 0.0 | — |
| T-JEPA MSE top-k | 0.358 ± 0.002 | 0.431 ± 0.002 | 57.1 | 52.6 ± 0.1 | 43.6° ± 0.3 |
| Energy T-JEPA | 0.323 ± 0.001 | **0.220 ± 0.001** | **59.6** | 55.0 ± 0.0 | **61.1° ± 0.1** |

**Lưu ý:** đây là seed **lấy mẫu dữ liệu đo**, không phải seed **pretraining**. Độ lệch chuẩn nhỏ chỉ cho thấy phép đo
chính xác; nó không nói gì về việc một lần pretrain BERT khác có tạo ra hình nón như vậy không. Ở 10M mỗi mô hình chỉ có
một lần pretrain (STS-B thô không đổi giữa các seed vì cặp STS-B cố định). Đó là giới hạn phải ghi trong bài.

### Hình nón ([results/anisotropy_10M/fig_cone.png](../results/anisotropy_10M/fig_cone.png))

`python src/anisotropy.py cone --out_dir results/anisotropy_10M` (CPU, vài giây). Mỗi mô hình là một hình nón khối
nhìn cùng góc, cùng colormap (inferno, luỹ thừa 0.6) và cùng đường đồng mức với các hình quả cầu của bài. Đỉnh ở gốc,
trục thẳng đứng là hướng trung bình của các trạng thái token ở lớp 12:

- **Màu = mật độ tia.** Mật độ theo góc p(θ) của các token (kernel Gauss 1.5°) được quét đều quanh trục và dọc các tia
  đơn vị, chiếu lên mặt phẳng nhìn; mỗi điểm trên tia nhân trọng số r², để màu đo số tia trên một đơn vị góc khối chứ
  không đo việc mọi tia hội tụ ở đỉnh. **Cam/vàng đậm = nơi nhiều tia dồn lại, nhạt dần về tím đen = nơi không có
  token**; chuẩn hoá theo mật độ cao nhất của từng nón (như các quả cầu). Mép nón tối dần cho cảm giác khối.
- Vì đây là hình chiếu của một khối phát sáng, một vỏ nón sáng (các token cùng góc θ) hiện thành **hai dải sáng ở hai
  bên** (nơi nhìn xuyên qua vỏ theo phương tiếp tuyến), không phải hai cụm token.
- **Nửa góc của nón** = góc chứa 95% token; 5% còn lại không vẽ (`--cover`). Chỏm là mặt cầu đơn vị (mọi tia dài 1).
- BERT: góc trung vị 11° (10%–90%: 9°–17°), nón 95% = 23°: một chùm hẹp, mọi token gần như chỉ cùng một hướng.
- T-JEPA MSE top-k: 44° (36°–64°), nón 95% = 77°; khoảng 4% token ngược hướng trục (góc > 90°, ngoài phần vẽ).
- Energy T-JEPA: 61° (56°–69°), nón 95% = 71°; gần trục tối: 99% token cách trục hơn 53°, không token nào dưới 50° (nón rỗng).

Chỉ góc tới trục là số đo; **hướng quanh trục (azimuth) không đo được** một cách có nghĩa (chiếu 768 chiều xuống 2 chiều
là tuỳ ý), nên mật độ được quét đều quanh trục: hình đối xứng tròn xoay là do cách vẽ, không phải do dữ liệu. Phải ghi điều này trong chú thích hình. Số liệu:
`cone.json` (góc trung vị, phân vị 10/90, nửa góc vẽ, tỉ lệ token ngoài nón).

### Câu đề xuất cho bài (thay câu "consistent with")

> "BERT's last layer, the one that feeds its vocabulary softmax, lies in a narrow cone (mean cosine 0.93 between
> unrelated tokens, against 0.22 for Energy T-JEPA), and its zero-shot STS-B falls from 62.8 at layer 11 to 30.4,
> below an untrained encoder; removing the mean direction restores it (Appendix X). Latent targets show no such drop."

Đã đưa vào bài: main text (literature review, kết quả, contribution phụ ở phần giới thiệu) tham chiếu xuống appendix `paper/anisotropy.tex` (`app:anisotropy`, khoảng 1 trang: định nghĩa, cơ chế, setup, hình nón, hình theo lớp có CI, bảng, phạm vi).

## 6. Từ loại không cần nhãn (bổ sung 2026-12-17)

`src/clustering.py`: k-means (k = 17, năm seed) trên trạng thái lớp cuối (chuẩn hóa L2) của 14,708 từ một-WordPiece
của UD English EWT, câu không mask; NMI và ARI so với nhãn UPOS thật, silhouette cosine của nhãn thật, độ chính
xác tâm cụm nhãn gần nhất; bản thô và bản trừ trạng thái trung bình. Kết quả: `results/clustering/`; bảng trong
appendix (`tab:aniso-pos`) và README.

- BERT ở 10M: NMI 0.28 (centered 0.38), silhouette âm; các mô hình latent 0.45 đến 0.53. Probe tuyến tính đọc được
  nhãn từ mọi mô hình (POS 93.9 đến 95.8): thông tin còn, lớp cuối của BERT không xếp theo từ loại.
- Energy và MSE top-k ngang nhau khi huấn luyện đủ (NMI 0.53 cả hai ở 10M). Khoảng cách ở encoder của bảng sphere
  (88.0% so với 69.1%, đúng cả ở đủ chiều) chỉ có ở các run 1M 10 epoch; 1M 50 epoch: 89.5% so với 89.1%; 10M: 88.6%
  so với 87.4%. Đã thêm câu cảnh báo vào appendix sphere.


## Encoder đóng băng không fine-tune (`src/frozen_uses.py`)

Xem README, mục "encoder đóng băng không fine-tune". Kết quả: `results/frozen_uses_10M_3seeds/frozen_uses_10M.md`.

| Model | STS raw | STS cent. | Dup. raw | Dup. cent. | Clust. raw | Clust. cent. | SST-2 n=100 | n=1000 | QNLI n=100 | n=1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| BERT | 26.1 | 48.3 | 8.6 | 16.1 | 20.8 | 22.8 | 71.7 | 79.1 | 55.7 | 62.3 |
| Data2vec | 41.9 | 43.4 | 28.9 | 35.2 | 14.9 | 14.4 | 67.0 | 75.9 | 59.9 | 64.8 |
| T-JEPA MSE top-k | 48.3 | 52.0 | 32.8 | 44.6 | 19.8 | 20.5 | 72.0 | 80.6 | 58.6 | 64.7 |
| Energy T-JEPA | **50.7** | **53.1** | **34.1** | **47.6** | **23.4** | **23.6** | 71.8 | 79.8 | 58.4 | 64.8 |


## Hubness (`src/hubness.py`)

Xem README, mục "hubness của lớp cuối". Kết quả: `results/hubness_10M/`.

| Model | Sentences skew raw | cent. | top 1% | Tokens skew raw | cent. | top 1% |
|---|---|---|---|---|---|---|
| BERT | 5.57 | 4.86 | 8.9 | 37.2 | 1.29 | 20.9 |
| Data2vec | **2.22** | 1.84 | **5.4** | **0.75** | **0.74** | **2.8** |
| T-JEPA MSE top-k | 3.25 | 2.09 | 7.0 | 1.92 | 0.83 | 4.6 |
| Energy T-JEPA | 2.54 | **1.73** | 6.0 | 1.01 | 0.79 | 3.2 |
