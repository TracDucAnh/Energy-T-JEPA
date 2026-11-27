# Baselines: setting của từng mô hình

File này ghi lại, cho mỗi mô hình trong thí nghiệm scale (`run_scale.sh`):
- paper và repo chính thức đã đọc để cài đặt;
- setting gốc;
- setting dùng ở đây;
- mọi chỗ khác với bản gốc.

Code nằm ở `baselines.py` (BERT, SpanBERT, BootBERT, VICReg, Barlow Twins), `tjepa.py` (data2vec, T-JEPA MSE, Energy T-JEPA) và `data.py` (các kiểu che).

## 1. Giao thức chung cho mọi mô hình

| Mục | Setting |
|---|---|
| Backbone | BERT-base: 12 lớp, 768 chiều, 12 head, FFN 3072, post-LN, position embedding tuyệt đối; khởi tạo ngẫu nhiên, seed 0 |
| Tokenizer | `bert-base-uncased` (WordPiece, 30.522 token), độ dài tối đa 128 |
| Dữ liệu | 1M câu C4 (`NUM_TRAIN_SENTENCES`), trung bình 26 token mỗi câu |
| Huấn luyện | 50 epoch, batch hiệu dụng 1024 (tự chia micro-batch qua `GRAD_ACCUM=auto`) |
| Optimizer | AdamW β = (0.9, 0.98), weight decay 0.01, lr đỉnh 2e-4, warmup 3500 bước, cosine về 1e-6, clip gradient 1.0, bf16 |
| Đánh giá | Backbone đóng băng, mean-pool lớp cuối, head tuyến tính: POS, NER, GLUE, SQuAD (mỗi 10 epoch) |
| Cơ chế | Probe centroid đo trên mọi mô hình có predictor và target (T-JEPA, data2vec, BootBERT) |

**Khác bản gốc với mọi baseline:** cùng backbone, dữ liệu, optimizer, lịch học và budget, không tinh chỉnh riêng từng phương pháp. Đây là lựa chọn để so sánh công bằng, nhưng reviewer có thể cho rằng baseline bị tinh chỉnh kém. Nên quét lr nhỏ cho mọi phương pháp (xem mục 6).

## 2. MLM

### BERT (`bert_mlm`)

- **Paper:** Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- **Gốc:** che 15% token đơn lẻ (80% `[MASK]`, 10% token ngẫu nhiên, 10% giữ nguyên); head MLM dùng chung trọng số với word embedding; có thêm next-sentence prediction (NSP).
- **Ở đây:** giữ nguyên MLM (`data.masking=bert`, `data.mask_ratio=0.15`, `BertForMaskedLM`), tỷ lệ che thực tế 15,1%.
- **Khác gốc:** **không có NSP**, vì dữ liệu là câu đơn lẻ (RoBERTa, Liu et al. 2019, cũng cho thấy NSP không cần thiết).

### SpanBERT (`spanbert`)

- **Paper:** Joshi et al., *SpanBERT: Improving Pre-training by Representing and Predicting Spans*, TACL 2020.
- **Repo:** facebookresearch/SpanBERT, đã đọc `pretraining/fairseq/data/masking.py` (`PairWithSpanMaskingScheme`, `span_masking`), `models/pair_bert.py` (`BertPairTargetPredictionHead`), `criterions/spanbert_loss.py`, và lệnh huấn luyện trong `pretraining/README.md`.
- **Gốc** (giữ nguyên ở đây):
  - Che `ceil(0.15·n)` token, theo span gồm **trọn từ**; độ dài span tính bằng số từ, theo Geo(p = 0.2) cắt trong [1, 10] (`--geometric-p 0.2 --span-lower 1 --span-upper 10`).
  - Các span chồng hoặc kề nhau được gộp.
  - Thay thế 80/10/10 **theo cả span** (`--replacement-method span`).
  - Span boundary objective (SBO): mỗi token trong span được dự đoán từ hai token ngay ngoài biên (`--endpoints external`) cộng một embedding vị trí 200 chiều (`--pair-positional-embedding-size 200`), qua Linear → GELU → LayerNorm → Linear → GELU → LayerNorm, rồi qua output embedding dùng chung cộng bias; tối đa 15 token mỗi span (`--max-pair-targets 15`).
  - Loss = MLM CE / số target + 1.0 × SBO CE / số target (`--pair-loss-weight 1.0`), không NSP (`--no-nsp`).
- **Cài đặt:** `SpanBERT` trong `baselines.py`, `masking="spanbert"` trong `data.py`.
- **Khác gốc:**
  - Bản gốc: BERT-large cased, các đoạn liên tục 512 token, Adam lr 1e-4, warmup 10k, 2,4M bước. Ở đây: BERT-base uncased, câu đơn lẻ, optimizer chung.
  - Chỉ tiêu che tính trên token thật (bỏ `[CLS]`/`[SEP]`). Với câu ngắn, làm tròn lên nên tỷ lệ che thực tế là **17,7%**.
  - Vì `[CLS]` và `[SEP]` luôn đứng ngoài span, mọi span đều có hai biên nằm trong câu (biên có thể chính là `[CLS]` hoặc `[SEP]`). Bản gốc bỏ SBO cho span chạm mép chuỗi.
  - Token thay ngẫu nhiên được lấy đều trong từ vựng (id ≥ 999).

### ELECTRA (`electra`)

- **Paper:** Clark, Luong, Le & Manning, *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*, ICLR 2020.
- **Repo:** google-research/electra, đã đọc `configure_pretraining.py`, `run_pretraining.py` (`get_generator_config`, `_get_masked_lm_output`, `_get_fake_data`, `_get_discriminator_output`) và `pretrain/pretrain_helpers.py` (`mask`, `sample_from_softmax`).
- **Gốc** (giữ nguyên ở đây, cấu hình ELECTRA-Base):
  - **Che:** max(1, round(0.15 · n)) vị trí (n tính cả `[CLS]`/`[SEP]`, tối đa `max_predictions_per_seq` = 19 với 128 token), lấy đều có hoàn lại trong các token thật; 85% thành `[MASK]`, 15% giữ nguyên, không có token ngẫu nhiên.
  - **Generator:** BERT với hidden = round(768 × 1/3) = 256, cùng số lớp (12), FFN 4 × hidden, hidden/64 = 4 head; dùng chung embedding token, vị trí, type (cả LayerNorm) với discriminator qua phép chiếu 768 → 256; head MLM dense → GELU → LN → embedding dùng chung.
  - **Tạo input giả:** các vị trí bị che được thay bằng mẫu lấy từ generator (nhiệt độ 1, không truyền gradient). Mẫu trùng token gốc được tính là "original".
  - **Discriminator:** BERT-base; head dense → GELU → dense → 1 logit; sigmoid cross-entropy trên mọi token thật.
  - **Loss** = 1 × MLM + 50 × BCE (`gen_weight`, `disc_weight`).
  - **Đánh giá:** dùng discriminator.
- **Cài đặt:** `ELECTRA` trong `baselines.py` (generator là `ElectraForMaskedLM` của HuggingFace, discriminator là `BertModel` chung), `masking="electra"` trong `data.py`. Encoder discriminator của ELECTRA trùng khít `BertModel` (cùng tham số, cùng đầu ra), nên đúng là backbone BERT-base chung.
- **Khác gốc:**
  - Bản gốc ELECTRA-Base: chuỗi 512 token, batch 256, 766k bước, Adam (β₂ = 0.999, ε = 1e-6), lr 2e-4, warmup 10k, giảm tuyến tính. Ở đây: câu ≤ 128 token và optimizer chung của study (AdamW β₂ = 0.98, lr 2e-4 — **cùng lr đỉnh** với bản gốc —, warmup 3.500, cosine), batch hiệu dụng 1024, số bước do số câu và số epoch quyết định.
  - Lấy mẫu vị trí và mẫu thay thế bằng `torch` thay cho TensorFlow (Gumbel-argmax và lấy mẫu categorical là cùng một phân phối).

## 3. Latent prediction

### data2vec (`d2v`)

- **Paper:** Baevski et al., *data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language*, ICML 2022 (recipe cho NLP).
- **Gốc** (giữ nguyên ở đây): che kiểu BERT (15%, 80/10/10); target là trung bình K = 10 lớp trên cùng, lấy đầu ra FFN trước residual cuối, layer-norm không tham số; head hồi quy tuyến tính; Smooth L1 với β = 4; teacher EMA τ tăng từ 0.999 lên 0.9999 trong 10% đầu quá trình huấn luyện.
- **Cài đặt:** `EnergyTJEPA` trong `tjepa.py` với `predictor=linear`, `objective=smooth_l1`, `target=data2vec_ffn`, `target_top_k=10`.
- **Khác gốc:** RoBERTa-base trên khoảng 160GB văn bản, 1M bước, Adam lr 2e-4. Ở đây: câu C4 và budget chung.

### BootBERT (`bootbert`)

- **Paper:** Samuel, *Mean BERTs make erratic language teachers: the effectiveness of latent bootstrapping in low-resource settings*, BabyLM Challenge @ CoNLL 2023 (arXiv 2310.19420).
- **Repo:** ltgoslo/boot-bert, đã đọc `pretrain/model.py`, `pretrain/dataset.py` (`SpanMaskingStrategy`), `pretrain/train.py` và `configs/base.json`.
- **Gốc** (giữ nguyên ở đây):
  - **Che:** Binomial(n, 0.15) token (ít nhất 1); span dài Geo(1/3) mod 10 ở vị trí ngẫu nhiên, tối đa 128 lần thử; `[CLS]`/`[SEP]` không bao giờ bị che.
  - **Encoder:** student **không thấy token bị che**.
  - **Decoder:** 4 lớp, không dropout, trên toàn chuỗi. Vị trí nhìn thấy nhận output của encoder; vị trí bị che nhận một `mask_embedding` học được (khởi tạo `randn`).
  - **Hai head tại vị trí bị che:**
    - MLM: Linear → GELU → LayerNorm không affine → Dropout → embedding dùng chung cộng bias;
    - latent: Linear → GELU → LayerNorm không affine → Linear.
  - **Teacher:** EMA của student, gồm cả embedding và transformer; τ tăng tuyến tính từ 0.996 lên 1; chạy ở eval mode.
  - **Target:** lớp cuối của teacher tại vị trí bị che, layer-norm không tham số.
  - **Loss:** Smooth L1 (β = 1) + 0.1 × MLM CE (`--mlm_weight_start/end 0.1`).
  - **Đánh giá:** dùng student, teacher bị bỏ.
- **Cài đặt:** `BootBERT` trong `baselines.py`, `masking="bootbert"` trong `data.py`. Theo yêu cầu, chạy trên **transformer encoder chuẩn (BERT)** thay cho LTG-BERT.
- **Khác gốc:**
  - **Kiến trúc:** bản gốc là LTG-BERT (NormFormer, attention vị trí tương đối kiểu disentangled, GEGLU, vocab 16k cased, khởi tạo truncated-normal). Ở đây: encoder BERT-base; decoder là 4 lớp BERT nhận vào qua `inputs_embeds`, có position embedding tuyệt đối riêng (thay cho vị trí tương đối); các head khởi tạo theo BERT (normal 0.02).
  - **Ẩn token bị che:** bỏ token bị che khỏi attention key thay vì xoá hẳn khỏi chuỗi. Với position embedding tuyệt đối, trạng thái các token nhìn thấy là như nhau.
  - **Optimizer: dùng recipe gốc, không dùng optimizer chung.** Với AdamW chung (lr 2e-4), BootBERT sụp đổ ngay trong epoch đầu: hạng hiệu dụng của trạng thái token còn 2,4 ở bước 1k và 1,0 từ bước 3k; latent loss về đúng 0 từ bước 4k; mọi token ra cùng một vector từ bước 8k (std 0,001, cos 1,0). MLM không bao giờ vượt mức đoán theo tần suất từ (cross-entropy 7,2 nats, accuracy khoảng 5%), trong khi BERT với cùng optimizer đạt 18% ở bước 1k. Downstream vì thế bằng mức lớp phổ biến nhất (POS 16, NER 0, GLUE 30,7). Vì vậy BootBERT chạy optimizer gốc của `pretrain/train.py`:
    - LAMB (`lamb.py`, chép nguyên từ repo, kể cả đặc điểm: trust ratio chỉ áp cho nhóm có weight decay), β = (0.9, 0.98), eps 1e-6;
    - lr 5e-3, warmup tuyến tính 1,6% số bước, cosine xuống 10% (5e-4);
    - weight decay cosine 0.02 → 0.2, không decay bias, norm và embedding;
    - grad clip 2.0.
    
    Cấu hình: `optim.name=lamb` và các khoá `optim.*` trong `study_lib.sh`.
  - **Quy mô giữ chung:** cùng số câu, số epoch và batch hiệu dụng (1024 câu) với mọi nhánh. Bản gốc dùng batch 4096 × 256 token, 62,5k bước; ở đây một batch chỉ khoảng 30k token, nên lr 5e-3 của LAMB được dùng ở batch token nhỏ hơn nhiều so với bản gốc.
  - **Trong paper:** ghi rằng với setting chung BootBERT sụp đổ, nên báo cáo nó với recipe gốc. Bản sụp đổ nên giữ lại làm bằng chứng trong appendix (xem `FULL_METRIC.md`, mục "BootBERT").
  - **Tỷ lệ che thực tế 21,8%** trên câu C4. Thuật toán gốc được viết cho đoạn dài; trên câu ngắn, việc lấy ít nhất 1 token và span cuối vượt chỉ tiêu đẩy tỷ lệ lên.

## 4. Joint embedding

Đã có tiền lệ dùng trên text, nhưng các công trình đó đều **fine-tune** từ encoder đã pretrain: Klein & Nabi, ACL 2022; Pappadopulo & Farina, Findings of NAACL 2024 ([CLS], view dropout/xáo trộn/EDA, projector 3 × 8192); Li et al., ACL 2024 (BERT/RoBERTa, 1 epoch, lr 1e-5; chỉ ra BT/VICReg gốc yếu trên STS). Ở đây chúng được **train from scratch**.

**View:** hai lần che span độc lập của cùng một câu. Mỗi view che tỷ lệ ~ U[0.15, 0.20] (thực tế 17,5%), span dài U[1, 5], không chồng nhau, thay bằng `[MASK]` (`masking="two_views"`, `mask_ratio=0.15`, `mask_ratio_max=0.20`, `max_span_length=5`). Không dùng view dropout: khi train from scratch, view dropout cho phép mô hình đi đường tắt. Bằng chứng là nhánh SimCSE from scratch đã bỏ: `nce_acc` = 0.998 ngay ở bước 50, POS chỉ ở mức đoán lớp phổ biến nhất.

**Pooling:** mean-pool lớp cuối trên các token thật (`baselines.<model>.pooling: mean`), trùng với đặc trưng dùng ở downstream. Các paper text trước đó dùng `[CLS]`; chọn được bằng `pooling: cls`.

### VICReg (`vicreg`)

- **Paper:** Bardes, Ponce & LeCun, *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*, ICLR 2022.
- **Repo:** facebookresearch/vicreg, `main_vicreg.py`.
- **Gốc** (giữ nguyên ở đây):
  - **Expander:** Linear → BN → ReLU, hai lần, rồi Linear không bias (8192-8192-8192).
  - **Loss** = 25 · MSE(x, y) + 25 · [mean ReLU(1 − std(x)) + mean ReLU(1 − std(y))] / 2 + 1 · [Σ off-diag cov(x)² + Σ off-diag cov(y)²] / D, trong đó std = √(var + 1e-4).
- **Khác gốc:**
  - Bản gốc: ResNet-50 trên ảnh, LARS lr 0.2·bs/256, batch 2048, weight decay 1e-6, 1000 epoch.
  - Phương sai và hiệp phương sai tính trên **micro-batch** (512 hoặc 1024 câu), không gom qua nhiều GPU.
  - Loss tính bằng float32.

### Barlow Twins (`barlow_twins`)

- **Paper:** Zbontar et al., *Barlow Twins: Self-Supervised Learning via Redundancy Reduction*, ICML 2021.
- **Repo:** facebookresearch/barlowtwins, `main.py`.
- **Gốc** (giữ nguyên ở đây):
  - **Projector:** Linear không bias → BN → ReLU, hai lần, rồi Linear không bias (8192-8192-8192); BatchNorm (affine = False) trên đầu ra.
  - **Loss:** c = bn(z₁)ᵀ bn(z₂) / N; loss = Σ(c_ii − 1)² + λ Σ_{i≠j} c_ij², với λ = 0.005 (paper; repo mặc định 0.0051).
- **Khác gốc:** như VICReg (bản gốc: ResNet-50, LARS, batch 2048); ma trận tương quan chéo tính trên micro-batch.

## 5. JEPA ngây thơ

### Naive T-JEPA, I-JEPA-style (`naive_tjepa`)

- **Paper gốc:** Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), CVPR 2023, chuyển nguyên sang text.
- **Gốc (I-JEPA, giữ nguyên ở đây):**
  - encoder ngữ cảnh chỉ thấy phần ngữ cảnh, không thấy vùng target;
  - predictor nhận trạng thái ngữ cảnh và được hỏi tại mỗi vị trí target bằng một mask token học được cộng position embedding;
  - target là đầu ra lớp cuối của target encoder EMA, layer-norm không tham số;
  - loss là squared error; τ tăng từ 0.996 lên 1.
- **Chuyển sang text:**
  - "vùng target" là các span bị che; encoder ngữ cảnh đọc cả câu nhưng không token nào được nhìn vào span (span bị loại khỏi attention key, giữ nguyên vị trí). Với position embedding tuyệt đối, cách này cho ra cùng trạng thái ngữ cảnh như khi xoá span đi;
  - predictor là cùng predictor transformer 4 lớp (384 chiều) của T-JEPA, không có nhiễu;
  - che span U[1, 5] tới 25% như T-JEPA.
- **Cài đặt:** `EnergyTJEPA` với `context=visible_only`, `target=last_layer`, `objective=mse`.
- **Khác gốc:** ảnh → text; ViT → BERT-base; che theo khối 2D → span 1D; optimizer và budget chung.
- **Quan hệ với paper JEPA Paradox:** cùng thiết kế T-JEPA (ngữ cảnh chỉ thấy phần nhìn thấy, predictor hỏi bằng vị trí, target lớp cuối, MSE). Khác ở chỗ ở đây target có LN như I-JEPA; JEPA Paradox không nhắc LN.

## 6. Ours và ablation target

| Nhánh | Setting |
|---|---|
| `energy_topk` (ours) | Energy T-JEPA: encoder ngữ cảnh đọc `[MASK]` (span U[1,5], 25%), predictor transformer 4 lớp (384 chiều) có nhiễu ε, energy score β = 1, K = 4, target là trung bình top-8 lớp đã layer-norm của teacher EMA (τ 0.996 → 1) |
| `mse_topk` (ours) | Như trên nhưng predictor dạng điểm (không ε, K = 1), squared error |
| `mse_last` | T-JEPA MSE với target lớp cuối thay cho top-8 (encoder vẫn đọc `[MASK]`): biến thể của `mse_topk`, ablation target |
| `energy_last` | Energy T-JEPA với target lớp cuối: ablation target |

## 7. Cần quyết định hoặc lưu ý trước khi chạy và viết bài

1. **Pooling của VICReg/BT:** dùng mean (khớp downstream) hay `[CLS]` (theo các paper text trước)? Mặc định đang là mean.
2. **Trích dẫn giao thức view mask:** giao thức này lấy từ paper JEPA Paradox, hiện đang chờ review ở ICLR 2027 nên chưa trích dẫn được trong bài ẩn danh. Có thể mô tả giao thức trực tiếp trong bài, không cần trích.
3. **Không tuyên bố "first"** cho VICReg/BT from scratch trên text (xem câu đề xuất trong lần trao đổi trước).
4. **Tinh chỉnh công bằng:** cân nhắc quét lr (ví dụ 1e-4, 2e-4, 5e-4) cho mọi phương pháp, vì tất cả đang dùng chung một lr.
5. **Tỷ lệ che thực tế khác nhau giữa các phương pháp** (15–25%) vì mỗi phương pháp theo recipe gốc của nó. Nên ghi rõ trong phần setup của bài.
