<p align="center"><img src="assets/banner.png" width="100%" alt="Energy T-JEPA: predict the distribution of what is missing, not its centroid"></p>

# Energy T-JEPA

> **Thesis.** A masked word admits several completions that differ in meaning, and a squared-error JEPA is pulled
> toward their centroid, which matches none of them. This *centroid degeneracy* acts at two levels with two
> remedies: averaging the teacher's top layers keeps the completions apart in the **encoder**, and the **energy
> score**, a strictly proper scoring rule, lets a stochastic **predictor** sample the completions instead of
> averaging them. Trained by representation prediction alone, with the data and steps of BERT, the resulting
> text JEPAs outperform masked language modeling with frozen features and match it once fine-tuned, and their last
> layer avoids BERT's narrow cone. With ten times more data and the same steps, Energy T-JEPA keeps its lead
> while squared error falls behind. The energy score's gain grows as the context leaves more open, on text and on
> images.

**The three spheres in motion.** The same spheres move through a 3-D box on the figure-eight orbit of the
three-body problem, seen from above at an angle; each one swings slowly under a fixed light from the upper left,
so its density turns away now and then and comes back (same data, projection and density as the figure; one
projection gain shared by the three models).

<p align="center"><img src="assets/threebody.gif" width="100%" alt="Naive T-JEPA, T-JEPA MSE top-k and Energy T-JEPA top-k as three spheres orbiting each other: one collapsed point, one density pulled toward the centre, one spread over several lobes"></p>

*Rendered with `python src/plot_sphere_video.py --npz <sphere_embeddings.npz>` (CPU, a few minutes; needs
ffmpeg).*

**Anh Trac Duc Dinh · Khang Hoang Nhat Vo** · ViLAR Research Group ·
[Project page](https://tracducanh.github.io/Energy-T-JEPA/)

Code for *Energy T-JEPA: Making Joint-Embedding Predictive Architectures Work for Text, and What They Gain over
Masked Language Modeling*. The repository trains Energy T-JEPA, its squared-error
counterpart (T-JEPA MSE top-$k$) and every baseline of the paper on one shared BERT-base backbone. It then
evaluates them with frozen linear probes and measures centroid degeneracy at the predictor and at the encoder.

## Method in one paragraph

Energy T-JEPA has three parts:

- **Context encoder** (BERT-base). It reads the sentence with the target spans replaced by `[MASK]`.
- **Predictor** (a narrow 4-layer transformer, width 384). It reads the encoder states at every position,
  adds a latent noise vector ε ~ N(0, I), and predicts the target representation at the masked positions.
  Each context gets K samples, one per draw of ε.
- **Target.** The EMA encoder (τ 0.996 → 1, eval mode, stop-gradient) reads the full sentence. The target
  is the mean of its top-8 layer-normed layers (Data2vec-style).

The loss is the **energy score** (β ∈ (0, 2), K samples) instead of the squared error. At β = 2 the energy
score reduces to the squared error of the sample mean, so T-JEPA MSE top-$k$ (no ε, K = 1, squared error)
is the β = 2, K = 1 case of the same model.

The models are config overrides of [configs/default.yaml](configs/default.yaml) (`--set key=value`).
The full arm table is `scale_arm_overrides` in `scripts/study_lib.sh`:

| Model | Arm | Overrides |
|---|---|---|
| Energy T-JEPA, main table | `energy_topk_K16b15` | `loss.num_samples=16 loss.beta=1.5 model.target=data2vec model.target_top_k=8` |
| Energy T-JEPA, K = 4, β = 1 (config default) | `energy_topk` | `model.target=data2vec model.target_top_k=8` |
| T-JEPA MSE top-$k$ | `mse_topk` | `loss.objective=mse model.target=data2vec model.target_top_k=8` |
| Naive T-JEPA (I-JEPA-style) | `naive_tjepa` | `loss.objective=mse model.target=last_layer model.context=visible_only` |
| Last-layer targets (ablation) | `mse_last`, `energy_last` | `model.target=last_layer` (+ `loss.objective=mse`) |
| Data2vec | `d2v` | `model.predictor=linear loss.objective=smooth_l1 model.target=data2vec_ffn model.target_top_k=10 data.masking=bert …` |

The other baselines (BERT, SpanBERT, ELECTRA, BootBERT, VICReg, Barlow Twins) are in `src/baselines.py`.
Their settings and every departure from the original recipes are listed in [docs/BASELINES.md](docs/BASELINES.md).

![Energy T-JEPA architecture](assets/architecture.png)

*The context encoder f<sub>θ</sub> reads the masked sentence; the predictor g<sub>φ</sub>, fed noise ε,
emits K samples per masked position; the EMA target encoder averages its top-k layers into the target z\*.
The energy score attracts the samples to z\* and repels them from each other, whereas squared error returns
the centroid of the plausible completions (bottom right). T-JEPA MSE top-k draws no noise and predicts one
point.*

## Results

### Highlights

Same backbone (BERT-base), same 10M sentences (0.26B tokens) and 30 epochs (7.85B tokens seen by every model, about 6%
of the original BERT-base), frozen encoders. Every difference below is significant in
a paired test (interval excluding zero; Holm across metrics where several are compared).

**Against BERT (masked language modeling).**

| | Energy T-JEPA | BERT |
|---|---|---|
| GLUE average, linear probe | **67.0** | 62.8 |
| SQuAD F1 | **17.6** | 12.3 |
| GLUE average, MLP probe | **71.4** | 68.4 |
| Last-layer anisotropy (lower is better) | **0.22** | 0.93 |
| Zero-shot STS-B, last layer | **59.6** | 30.4 |
| Parts of speech without labels (k-means NMI) | **0.53** | 0.28 |
| Training-free sentence embeddings, mean of 6 STS sets | **50.7** | 26.1 |
| Duplicate questions (AP), training-free | **34.1** | 8.6 |
| Neighbor slots taken by the top 1% of tokens (hubness, lower is better) | **3.2%** | 20.9% |

- **Paired tests:** 7 or 8 of the 13 test metrics are significantly better and none worse.
- **First latent-only text JEPA:** to our knowledge, the first text JEPA trained by representation prediction alone
  that outperforms masked language modeling with frozen features.
- **Not explained by the cone alone:** the lead on training-free embeddings survives subtracting the mean
  embedding (STS +4.8, duplicates +31.5).
- **Few labels:** QNLI +2.7 with 100 labels and +2.5 with 1,000.
- **Ten times more data, same steps** (100M sentences × 3 epochs): GLUE 66.7 against 65.1 and
  SQuAD F1 19.0 against 12.5; 4 test metrics significantly better and none worse
  ([Beyond 10M](#beyond-10m-100m-sentences-at-the-same-steps)).

**Energy score against squared error (T-JEPA MSE top-k).**
- **Predictor:**
  - it samples the completions instead of their centroid;
  - its spread matches its error (spread–skill ≈ 1);
  - it covers more of the plausible completions (0.66 against 0.18).
- **Downstream:** POS +0.9 and SQuAD F1 +1.3, worse on no metric. With 100M fresh sentences the gap widens:
  GLUE 66.7 against 63.5, SQuAD F1 +15.2, 6 test metrics better and none worse.
- **Gain grows as the context leaves more open:**
  - text at 40% masking: SQuAD F1 +7.9;
  - images, as the masked blocks grow: −0.6 → +3.3 → +9.8 linear top-1 on ImageNet-1K.
- **Encoder:**
  - aligns more closely with DINOv2 and CLIP, in 32 of 32 settings;
  - better training-free embeddings: STS +2.4, clustering +3.6;
  - fewer hubs on every measure.

**Theory.** The two levels of centroid degeneracy are proved, and the energy score recovers the distribution of
completions. The proofs are machine-checked in Lean 4 ([lean/README.md](lean/README.md)).

**Where there is no lead, stated as is:**
- **Full fine-tuning:** matches BERT, GLUE 71.8 against 71.8.
- **GLUE average at 10M:** the energy score ties squared error (67.0 against 67.1).
- **Compute:** the energy score costs 2.8 times the pretraining compute.
- **Hubness:** Data2vec has fewer hubs than Energy T-JEPA.
- **Scale:** with ten times more data and the same steps, the GLUE lead over BERT narrows from +4.2 to +1.7
  (SQuAD F1 widens from +5.4 to +6.5). Larger compute and encoders are untested.
- **Seeds:** one pretraining run per model at 10M and 100M. At 1M the seed-to-seed sd of the GLUE difference
  from BERT is about 1.1, so the 100M lead is about 1.5 sd.


Every encoder is BERT-base, pretrained from scratch on the same C4 sentences with the same optimizer and
schedule (BootBERT alone keeps its original LAMB recipe, see [docs/BASELINES.md](docs/BASELINES.md)). A linear
head is trained on the frozen features. Scores ×100; GLUE and SQuAD on the dev sets, POS and NER on the test
sets. MRPC and QQP report F1, STS-B Spearman correlation, CoLA Matthews correlation, the rest accuracy; the GLUE
average follows the leaderboard.

- **Why frozen encoders.** The question is what each pretraining objective puts into the representation, so the
  representation is evaluated as pretraining leaves it, the standard protocol of self-supervised representation
  learning (frozen evaluation in I-JEPA and V-JEPA; fixed probes such as SentEval in NLP). Fine-tuning answers a
  different question: it updates every weight with labeled data, mixing what pretraining provided with what each
  task's labels rebuild, and it needs a per-task, per-model search of learning rate and epochs. A two-layer MLP
  probe keeps the ranking ([Ablations](#linear-or-mlp-probe-10m-backbones)). Full fine-tuning on five GLUE tasks and
  SQuAD brings our models level with BERT ([Frozen features and full fine-tuning](#frozen-features-and-full-fine-tuning-10m-backbones)).
- **Why untuned baselines.** Each baseline keeps the objective, masking and loss weights of its paper, and every
  model, ours included, uses the one optimizer and schedule fixed before any result. Tuning some baselines on this
  benchmark would give them a selection step that the other models do not receive. The cost is visible in two
  places: SpanBERT reaches SQuAD F1 11.7 at 1M but 1.0 at 10M, and ELECTRA's POS accuracy falls from 90.6 to
  77.4. Both are reported as trained; neither changes the comparison with BERT, trained under the same rule.

### Main results: 10M sentences × 30 epochs

| Corpus | Sentences | Tokens (with [CLS]/[SEP]) | Epochs | Steps | Tokens seen |
|---|---|---|---|---|---|
| 1M | 1.0M | ≈26.2M (estimated) | 50 | 48.8k | ≈1.31B |
| 10M | 10.0M | 261.8M | 30 | 293.0k | 7.85B |
| 100M (scale-beyond) | 100.0M | 2,623.3M | 3 | 293.0k | 7.87B |

| Method | POS | NER | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI-m/mm | QNLI | RTE | GLUE avg | SQuAD F1 | SQuAD EM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Random initialization* | 72.1 | 26.1 | 2.6 | 65.5 | 73.9 | 60.7 | 62.9 | 53.2 / 54.8 | 70.7 | 53.8 | 55.8 | 6.7 | 0.8 |
| BERT | 94.6 | <ins>68.0</ins> | 36.3 | 81.7 | 76.8 | 52.5 | 67.2 | 57.7 / 59.2 | 70.6 | <ins>57.0</ins> | 62.8 | 12.3 | 5.9 |
| SpanBERT | 92.7 | 64.0 | 31.9 | 80.6 | 76.1 | **72.5** | **70.0** | 58.6 / 60.9 | 74.0 | 51.3 | 64.7 | 1.0 | 0.3 |
| ELECTRA | 77.4 | 50.9 | **53.2** | 63.6 | 75.4 | 23.1 | 57.0 | 48.1 / 50.1 | 63.2 | 54.5 | 55.3 | 7.5 | 2.3 |
| Data2vec | 93.9 | 64.7 | 28.8 | 80.7 | 76.2 | 58.9 | 68.2 | 60.1 / 61.2 | **74.5** | 54.9 | 63.0 | 13.1 | 7.4 |
| BootBERT | 89.9 | 45.8 | 5.5 | 66.4 | **78.1** | 59.6 | 59.2 | 53.2 / 54.0 | 67.7 | 53.1 | 55.8 | 6.0 | 0.6 |
| VICReg † | 46.5 | 7.7 | 7.6 | 69.2 | 71.5 | 24.1 | 61.7 | 45.3 / 46.0 | 58.9 | 48.4 | 48.6 | 4.2 | 1.8 |
| Barlow Twins † | 27.4 | 0.4 | 1.9 | 60.8 | 62.8 | 21.2 | 54.3 | 40.8 / 41.2 | 53.7 | 46.6 | 43.2 | 1.9 | 0.3 |
| Naive T-JEPA (I-JEPA style) § | 16.0 | 0.0 | 3.3 | 47.1 | 0.0 | 4.1 | 24.8 | 34.7 / 34.6 | 52.0 | 50.9 | 31.5 | 1.9 | 0.3 |
| **T-JEPA MSE top-k (ours)** | 94.9 | 67.8 | <ins>43.8</ins> | **83.4** | **78.1** | <ins>66.5</ins> | <ins>69.8</ins> | <ins>61.8</ins> / <ins>63.3</ins> | 74.1 | <ins>57.0</ins> | **67.1** | <ins>16.4</ins> | 9.8 |
| **Energy T-JEPA, K=16, β=1.2 (ours)** | <ins>95.1</ins> | 67.7 | 41.1 | <ins>83.3</ins> | <ins>77.4</ins> | 65.9 | 69.6 | 61.1 / 63.1 | <ins>74.3</ins> | 55.6 | 66.3 | **17.6** | **11.1** |
| **Energy T-JEPA, K=16, β=1.5 (ours)** | **95.8** | **68.8** | 42.0 | 82.5 | 77.3 | 66.2 | <ins>69.8</ins> | **62.1** / **63.5** | 73.5 | **60.6** | <ins>67.0</ins> | **17.6** | <ins>10.9</ins> |

† Diverged under the shared optimizer; reported at the last checkpoint before the onset (epochs 10 and 6 of 30,
pre-specified rule in [docs/FULL_METRIC.md](docs/FULL_METRIC.md)). § Collapsed in the first 1.1k steps;
reported at epoch 10. **Bold**: best; <ins>underline</ins>: second. All sixteen T-JEPA variants of this run
(targets, K, β, masking 25 / 40%), on every metric: [Every T-JEPA variant at
10M](#every-t-jepa-variant-at-10m-all-metrics).

- **Representation prediction alone outperforms masked language modelling under the same budget.** T-JEPA
  MSE top-k and both Energy T-JEPA settings reach a GLUE average of 66.3–67.1, against 62.8 for BERT, 64.7 for
  SpanBERT and 63.0 for Data2vec. In paired tests they are significantly better than BERT on 7 or 8 of the 13
  test metrics and significantly worse on none (mean difference +3.4 to +4.1 points). The gains concentrate on
  sentence-level semantics and extractive QA: STS-B (+13.7 to +15.7), MNLI (+3.3 to +4.4), QNLI (+2.7 to +3.7),
  QQP (+2.2 to +2.6) and SQuAD F1 (+4.1 to +5.4).
- **The energy score removes the centroid that squared error leaves, at no cost in accuracy.** With K = 16 and
  β = 1.5, Energy T-JEPA is significantly better than T-JEPA MSE top-k on POS (+0.9) and SQuAD (F1 +1.3,
  EM +1.1) and worse on no metric; with β = 1.2 the two are on par.
- **The target decides whether training succeeds.** Naive T-JEPA (I-JEPA transferred unchanged) collapses and
  ends below the untrained encoder; last-layer targets train but stay weak; averaging the teacher's top layers
  makes the difference.
- **Joint-embedding baselines are the weakest non-collapsed models.** VICReg and Barlow Twins fall below the
  untrained encoder before they diverge, and are as weak at 1M sentences, where they train to completion.
- **The lead is robust.** It is well above the seed-to-seed standard deviation of the GLUE average (0.6–0.7
  points over three pretraining seeds at 1M), and it holds with a two-layer MLP probe (71.1–71.7 against 68.4
  for BERT; [Ablations](#ablations)).
- **Latent prediction avoids a cost of token prediction.** BERT's last layer, which feeds its vocabulary
  softmax, lies in a narrow cone (mean cosine 0.93 between unrelated tokens, against 0.22 for Energy T-JEPA), and
  its zero-shot STS-B falls from 62.8 at layer 11 to 30.4; the latent models show no such drop
  ([Geometry of the last layer](#geometry-of-the-last-layer-token-against-latent-prediction-10m)).

<p align="center"><img src="assets/fig_main_delta.png" width="48%"></p>

*Difference from BERT on every test metric, with paired 95% confidence intervals (exact McNemar test for
per-example accuracy, bootstrap over test examples otherwise). Filled markers: significant after Holm
correction over all comparisons with the baselines.*

### Beyond 10M: 100M sentences at the same steps

BERT, T-JEPA MSE top-k and Energy T-JEPA (K = 16, β = 1.5) are pretrained again on 100M C4 sentences for 3 epochs:
the same 293k steps, learning-rate and EMA schedules as the 10M × 30-epoch run, and almost the same tokens seen
(7.87B against 7.85B); steps and tokens are matched, not FLOPs (Energy T-JEPA costs about four times BERT per step). Epochs 1, 2 and 3 end where epochs 10, 20 and 30 of the 10M run end, so the only change is
that each sentence is seen 3 times instead of 30. The reporting rules, including the divergence rule, were fixed
before the run ([docs/SCALE_BEYOND.md](docs/SCALE_BEYOND.md)).

| Method | GLUE 1M | GLUE 10M | GLUE 100M | POS 1M | POS 10M | POS 100M | NER 1M | NER 10M | NER 100M | SQuAD F1 1M | SQuAD F1 10M | SQuAD F1 100M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BERT | 63.6 | 62.8 | 65.1 † | 93.9 | 94.6 | 94.2 | 62.7 | 68.0 | 64.9 | 11.9 | 12.3 | 12.5 |
| **T-JEPA MSE top-k (ours)** | **63.7** | **67.1** | 63.5 | 94.6 | 94.9 | 94.9 | **65.8** | 67.8 | 65.0 | **12.5** | 16.4 | 3.8 |
| **Energy T-JEPA, K=16, β=1.5 (ours)** | 63.6 | 67.0 | **66.7** | **94.8** | **95.8** | **95.0** | 64.7 | **68.8** | **66.8** | 12.3 | **17.6** | **19.0** |
| *Δ T-JEPA MSE top-k* | 0.0 | +4.3 | −1.6 | +0.7 | +0.4 | +0.7 | +3.0 | −0.2 | +0.1 | +0.7 | +4.1 | −8.7 |
| *Δ Energy T-JEPA* | 0.0 | +4.2 | +1.7 | +1.0 | +1.3 | +0.8 | +2.0 | +0.8 | +1.9 | +0.4 | +5.4 | +6.5 |

1M → 10M grows the data and the compute together (48.8k → 293k steps); 10M → 100M grows only the data. Linear head
of seed 0; Δ: difference from BERT at the same size, from unrounded scores. † BERT is flagged at step 164k by the
divergence rule fixed in advance (epoch 1.68: the mean cosine of its sentence embeddings rose from about 0.55 to
0.95), although it does not collapse and its MLM loss keeps falling; it is reported at epoch 1, its last checkpoint
before step 164k and its best epoch. **Bold**: best at each size.

Every evaluated epoch of the 100M run (Avg 10M: GLUE average of the 10M run at the same step, on repeated data):

| Method | Epoch | POS | NER | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI-m/mm | QNLI | RTE | GLUE avg | Avg 10M | SQuAD F1 | SQuAD EM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BERT | 1 | 94.2 | 64.9 | 35.0 | 81.7 | 78.9 | **67.7** | 68.3 | 60.3 / 62.0 | 73.7 | 52.3 | 65.1 | 65.2 | 12.5 | 6.4 |
| | 2 † | 94.8 | 67.1 | 38.9 | 82.0 | 78.4 | 62.1 | 68.4 | 59.7 / 61.3 | 72.8 | 51.6 | 64.5 | 65.4 | 12.9 | 6.7 |
| | 3 † | 95.0 | 67.7 | 36.3 | 81.8 | 78.6 | 56.6 | 65.8 | 58.6 / 59.4 | 70.8 | 53.4 | 63.0 | 62.8 | 11.9 | 5.9 |
| **T-JEPA MSE top-k (ours)** | 1 | **95.5** | 71.4 | 40.5 | 80.4 | 76.7 | 66.1 | 69.6 | **61.1** / 62.7 | **74.5** | 51.3 | 65.3 | 65.2 | 14.7 | 8.8 |
| | 2 | 95.1 | 68.1 | 38.3 | 81.1 | 77.3 | 59.6 | 67.2 | 59.4 / 60.2 | 71.9 | 53.8 | 63.8 | 66.6 | 7.3 | 4.7 |
| | 3 | 94.9 | 65.0 | 40.7 | 80.8 | 76.8 | 59.1 | 68.2 | 59.5 / 60.9 | 72.0 | 48.7 | 63.5 | 67.1 | 3.8 | 2.5 |
| **Energy T-JEPA, K=16, β=1.5 (ours)** | 1 | 95.2 | **72.1** | 35.9 | 80.2 | 77.4 | 65.4 | 68.4 | 60.3 / 61.6 | 73.7 | **59.9** | 65.4 | 65.0 | 14.6 | 8.8 |
| | 2 | 95.4 | 68.8 | 39.3 | **82.6** | **79.5** | 66.4 | **70.0** | 60.5 / 62.5 | 74.0 | 56.7 | 66.4 | 66.3 | 17.9 | 11.4 |
| | 3 | 95.0 | 66.8 | **41.8** | 82.5 | 78.1 | 66.8 | **70.0** | 60.7 / **62.8** | 73.4 | 58.1 | **66.7** | 67.0 | **19.0** | **12.2** |

† After the rule flags BERT (its MLM loss keeps falling): shown for completeness, used in no comparison. **Bold**: best among the rows
without †. The untrained encoder reaches SQuAD F1 6.7.

<p align="center"><img src="assets/fig_scale_beyond.png" width="100%"></p>

*Solid: 100M sentences × 3 epochs; dashed: 10M × 30 epochs, at matched steps. (a) GLUE average; (b) SQuAD F1;
(c) mean cosine of the sentence embeddings, with the 0.95 threshold of the divergence rule (BERT's crosses it at step 164k); (d)
centroid gap of the predictor (> 0: the output sits at the centroid of the completions).*

- **Energy T-JEPA keeps its lead over BERT.** It improves at every epoch on fresh data (GLUE 65.4 → 66.4 → 66.7,
  SQuAD F1 14.6 → 17.9 → 19.0). In paired tests (Holm) at 100M it is significantly better than BERT on 4 test
  metrics (POS +0.8, QQP +1.6, SQuAD F1 +6.5, EM +5.8) and worse on none.
- **BERT's late drop is not caused by repeated data, and it is not a collapse.** BERT optimizes masked language
  modeling as intended: its MLM loss keeps falling at 10M and 100M. What declines is its frozen features: on fresh
  data its sentence embeddings narrow into a cone (mean cosine 0.95 at epoch 1.68, token effective rank from about
  360 to 114), and its STS-B falls from 67.7 to 56.6, as it fell from 70.3 to 52.5 at 10M. One optimizer and schedule,
  tuned for no method, serve every model, so the training dynamics favor none of them.
- **Squared error degrades with fresh data.** T-JEPA MSE top-k ends below BERT (GLUE 63.5; STS-B −11.6, SQuAD F1
  −8.7) and below Energy T-JEPA on 6 test metrics, better on none (SQuAD F1 +15.2 for Energy). It does not
  collapse by the rule: its sentence effective rank stays near 157.
- **Top-k targets make collapse costly, not impossible.** The last-layer token effective rank of T-JEPA MSE top-k
  peaks (236 at step 36k) and then halves (113), as at 10M (241 → 126); its predictor sits on the centroid (gap
  +0.020, norm 0.88, one completion covered). Energy T-JEPA stays near 280 (286 → 278), below the centroid (gap −0.005)
  and covers 3.3 completions: the energy score weakens the incentive to merge.
- **Why fresh data hurts squared error is a hypothesis we do not test.** More varied contexts admit more valid
  completions per context, which strengthens the pull toward their average; the target spread of T-JEPA MSE top-k
  shrinks more at 100M than at 10M (0.635 against 0.660), consistent with this but not establishing it.
- **Scope.** One pretraining run per model, 7.9B tokens seen: far below BERT's original pretraining.

Figure: `python src/plot_scale_beyond.py --r10 runs/full_metric_10M --r100 results/scale_beyond_100M_ep3 --onset 164000`.
Paper: appendix "Scaling the Data at Equal Steps".

### Centroid degeneracy

A fixed probe set masks one word per sentence; an oracle masked language model gives eight plausible
completions, each passed through the model's own target encoder (median oracle entropy 1.55 nats; the written
word is among the eight at 77% of the positions). The **centroid gap** is
cos(output, centroid) − max<sub>m</sub> cos(output, z<sub>m</sub>): positive when an output lies nearer the
centroid of the completions than any of them.

![Centroid metrics over training](assets/fig_main_centroid.png)

*Centroid degeneracy over training at 10M, on the more ambiguous half of the probes. (a) Centroid gap. (b) Norm
of the outputs relative to the target. (c) Completions matched by at least one output.* T-JEPA MSE top-k does
not collapse, yet its point prediction drifts to the centroid (gap +0.022, 95% CI [+0.018, +0.026]; norm 0.87
of the target's; one completion). Both Energy T-JEPA settings stay below zero (−0.005 and −0.004), keep the
target norm (1.00), and cover four of eight completions with K = 16 samples.

<p align="center"><img src="assets/fig_sphere.png" width="70%"></p>

*Avoiding collapse does not remove the centroid. Predictor outputs at masked words of UD English EWT,
projected on the two directions that best separate their part-of-speech tags; colors show a von Mises–Fisher
kernel density (bandwidth ≈ 6°). Left: T-JEPA MSE top-k pulls its outputs toward the center. Right: Energy
T-JEPA keeps their spread in four lobes, one per group of UPOS tags: nouns (NOUN, PROPN, NUM, ADJ), verbs
(VERB, AUX), function words (ADP, ADV, CCONJ, SCONJ, PART, PUNCT) and pronouns with determiners (PRON, DET).
Naive T-JEPA collapses to a point (next figure). Checkpoints after 10 epochs on 1M sentences.*

**Geometry by part of speech.** The same data with Naive T-JEPA added. The two right spheres are those of the
figure above: same projection, rotation, density and iso-density lines, and one scale for the map from the LDA
plane to the sphere (the RMS target radius of the two models that do not collapse; the collapsed targets of
Naive T-JEPA would only shrink it). The arrows are placed by computation, not by eye: each points to the density
peak of the outputs of one group of gold UPOS tags.

<p align="center"><img src="assets/fig_sphere_annotated.png" width="100%"></p>

| In the LDA plane (outputs, and in parentheses the model's own targets) | Naive T-JEPA | MSE top-k | Energy T-JEPA |
|---|---|---|---|
| Radius (RMS distance from the mean target, units of the target norm) | 0.000 (0.000) | 0.192 (0.241) | 0.233 (0.237) |
| Median angle from the pole (°) | 0.0 (0.0) | 33.3 (40.6) | 38.6 (40.4) |
| Smallest angle between two group peaks (°) | 0.0 (0.0) | 35.4 (34.9) | **53.0 (50.9)** |
| Nearest-group-centroid accuracy (%; always "noun": 38.6) | 16.6 (22.6) | 58.6 (68.0) | **65.3 (88.2)** |

Both levels of centroid degeneracy are visible. Naive T-JEPA has collapsed at both: targets and outputs sit at
the pole. T-JEPA MSE top-k shows both in milder form: at the predictor, its outputs are pulled toward the pole
(radius 0.80 of its targets'); at the encoder, its targets already merge the groups (closest peaks 35° apart
against 51° for Energy T-JEPA; 68% against 88% of targets nearest their group's centroid). Energy T-JEPA keeps
the spread of its targets and four lobes at least 53° apart. Angles depend on the scale of the map; radii and
accuracies, measured in the plane, do not. These are 1M runs of 10 epochs, and the encoder-level gap closes with
full training (89.5% against 89.1% at 1M after 50 epochs, 88.6% against 87.4% at 10M, in the full dimension;
[parts of speech without labels](#geometry-of-the-last-layer-token-against-latent-prediction-10m)); the
predictor-level difference persists at 10M. Figure and numbers:
`python src/plot_sphere_slide.py --npz <sphere_embeddings_pos.npz> --out <fig.png> --paper` (CPU; writes
`stats.json` next to the figure).

### Ablations

Target and objective at 10M (×100). Gap: centroid gap on the ambiguous probes (> 0: output at the centroid).
Spread: distance between plausible completions in target space (low: merged). § Collapsed; gap and spread
undefined.

| Target | Objective | GLUE | SQuAD F1 | Gap | Spread |
|---|---|---|---|---|---|
| last layer, visible only | MSE (Naive T-JEPA) § | 31.5 | 1.9 | – | – |
| last layer | MSE | 48.2 | 10.5 | −0.016 | 0.23 |
| last layer | energy, K=4, β=1 § | 47.2 | 3.9 | −0.022 | 0.17 |
| top-8 | MSE | **67.1** | 16.4 | +0.022 | 0.66 |
| top-8 | energy, K=4, β=1 | 65.1 | 12.7 | −0.014 | 0.64 |
| top-8 | energy, K=16, β=1.5 | 67.0 | **17.6** | −0.005 | 0.65 |

The target guards the encoder, the objective guards the predictor: last-layer targets let the encoder merge
the completions under either objective; top-8 targets keep them apart, and only then does the predictor-level
centroid appear, under squared error but not under the energy score.

![Mechanism ablations](assets/fig_abl_mechanism.png)

*(a) Completions matched by at least one sample grow with the number of samples K (2.2 at K = 4 to 4.7 at
K = 32, out of eight). (b) The centroid gap rises with β toward the squared error at β = 2. (a, b): 1M
sentences, ambiguous half of the probes. (c, d) At 10M, on the less (faded) and more (solid) ambiguous half:
the squared-error output moves to the centroid only where the context is ambiguous, while the energy samples
cover more completions there.*

<table><tr>
<td width="62%"><img src="assets/fig_abl_merge.png"><br><em>Distance between plausible completions
relative to unrelated tokens at 10M, (a) in target space and (b) at the encoder output. Low: the encoder has
merged the completions.</em></td>
<td width="38%"><img src="assets/fig_abl_compute.png"><br><em>GLUE average after 10, 20 and 30 epochs at
10M against pretraining GPU-hours. K = 16 makes Energy T-JEPA 2.8× slower to pretrain than T-JEPA MSE top-k
(37.6 against 13.3 GPU-hours; BERT 9.5).</em></td>
</tr></table>

Masking 40% instead of 25% (10M; GLUE average and SQuAD F1 at 25 / 40%):

| Model | GLUE 25 / 40 | SQuAD 25 / 40 | Mean Δ (12 metrics) | Better / worse |
|---|---|---|---|---|
| MSE, last layer | 48.2 / 48.7 | 10.5 / 6.5 | −3.22 | 0 / 7 |
| Energy, last layer § | 47.2 / 42.5 | 3.9 / 2.2 | −7.17 | 0 / 9 |
| MSE, top-8 | 67.1 / 65.8 | 16.4 / 8.0 | −0.88 | 1 / 2 |
| Energy, K=4, β=1 † | 65.1 / 62.7 | 12.7 / 13.1 | −1.29 | 1 / 4 |
| Energy, K=8, β=1.2 | 65.9 / 65.2 | 15.0 / 10.0 | −2.70 | 0 / 4 |
| Energy, K=16, β=1.2 | 66.3 / 65.5 | 17.6 / 14.6 | −1.11 | 0 / 4 |
| Energy, K=16, β=1.5 | 67.0 / 66.0 | 17.6 / 15.9 | −0.86 | 0 / 2 |

† Diverged at 40%, reported at epoch 6. § Collapsed at both ratios. With more context missing, squared error
loses 8.4 points of SQuAD F1, Energy T-JEPA with β = 1.5 only 1.7.

#### Every T-JEPA variant at 10M (all metrics)

The sixteen T-JEPA variants of the 10M run, with the protocol of the main table (frozen encoder, linear head;
×100). Target: averaged top-8 layers of the target encoder, its last layer, or (Naive T-JEPA) its last layer on the
visible tokens only. K, β: samples and exponent of the energy score. Ep: epoch reported.

| Mask | Model | Target | K | β | Ep | POS | NER | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI-m/mm | QNLI | RTE | GLUE avg | SQuAD F1 | SQuAD EM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| – | *Random initialization* | – | – | – | 0 | 72.1 | 26.1 | 2.6 | 65.5 | 73.9 | 60.7 | 62.9 | 53.2 / 54.8 | 70.7 | 53.8 | 55.8 | 6.7 | 0.8 |
| 25% | *BERT* | – | – | – | 30 | 94.6 | 68.0 | 36.3 | 81.7 | 76.8 | 52.5 | 67.2 | 57.7 / 59.2 | 70.6 | 57.0 | 62.8 | 12.3 | 5.9 |
| 25% | Naive T-JEPA § | last, visible | – | – | 10 | 16.0 | 0.0 | 3.3 | 47.1 | 0.0 | 4.1 | 24.8 | 34.7 / 34.6 | 52.0 | 50.9 | 31.5 | 1.9 | 0.3 |
| 25% | T-JEPA MSE | last layer | – | – | 30 | 72.0 | 41.0 | 21.0 | 60.0 | 68.3 | 21.0 | 57.3 | 45.4 / 46.7 | 61.8 | 46.9 | 48.2 | 10.5 | 4.5 |
| 25% | Energy T-JEPA § | last layer | 4 | 1 | 3 | 55.5 | 25.7 | 9.8 | 60.0 | 68.9 | 23.2 | 54.7 | 43.1 / 44.8 | 60.0 | 53.4 | 47.2 | 3.9 | 0.8 |
| 25% | T-JEPA MSE top-k | top-8 | – | – | 30 | 94.9 | 67.8 | **43.8** | **83.4** | 78.1 | <ins>66.5</ins> | <ins>69.8</ins> | <ins>61.8</ins> / <ins>63.3</ins> | 74.1 | 57.0 | **67.1** | <ins>16.4</ins> | 9.8 |
| 25% | Energy T-JEPA | top-8 | 4 | 1 | 30 | 95.2 | 66.0 | 37.6 | 83.0 | 76.2 | 62.4 | 68.6 | 60.2 / 61.7 | 73.5 | 57.0 | 65.1 | 12.7 | 6.9 |
| 25% | Energy T-JEPA | top-8 | 8 | 1.2 | 30 | 95.6 | **70.0** | 39.2 | 83.0 | <ins>79.2</ins> | 65.5 | 69.2 | 60.7 / 63.0 | 73.5 | 54.2 | 65.9 | 15.0 | 8.9 |
| 25% | Energy T-JEPA | top-8 | 16 | 1.2 | 30 | 95.1 | 67.7 | 41.1 | <ins>83.3</ins> | 77.4 | 65.9 | 69.6 | 61.1 / 63.1 | <ins>74.3</ins> | 55.6 | 66.3 | **17.6** | **11.1** |
| 25% | Energy T-JEPA | top-8 | 16 | 1.5 | 30 | **95.8** | 68.8 | <ins>42.0</ins> | 82.5 | 77.3 | 66.2 | <ins>69.8</ins> | **62.1** / **63.5** | 73.5 | **60.6** | <ins>67.0</ins> | **17.6** | <ins>10.9</ins> |
| 40% | Naive T-JEPA § | last, visible | – | – | 10 | 16.0 | 0.0 | 0.0 | 49.9 | 62.1 | 3.3 | 23.6 | 34.3 / 35.3 | 51.6 | 44.8 | 35.6 | 2.2 | 0.3 |
| 40% | T-JEPA MSE | last layer | – | – | 30 | 51.9 | 29.1 | 14.6 | 63.5 | 69.9 | 29.2 | 58.2 | 44.3 / 43.9 | 58.7 | 48.4 | 48.7 | 6.5 | 1.2 |
| 40% | Energy T-JEPA § | last layer | 4 | 1 | 3 | 29.7 | 13.7 | 0.6 | 56.7 | 68.3 | 15.5 | 47.9 | 40.8 / 40.9 | 55.6 | 49.1 | 42.5 | 2.2 | 0.4 |
| 40% | T-JEPA MSE top-k | top-8 | – | – | 30 | <ins>95.7</ins> | 68.9 | 35.8 | 82.5 | 74.4 | **70.1** | **70.3** | 61.0 / 62.8 | 74.2 | 56.3 | 65.8 | 8.0 | 4.3 |
| 40% | Energy T-JEPA † | top-8 | 4 | 1 | 6 | 95.0 | 68.8 | 29.5 | 78.3 | 77.6 | 62.0 | 67.4 | 58.5 / 59.8 | 72.4 | 53.4 | 62.7 | 13.1 | 7.2 |
| 40% | Energy T-JEPA | top-8 | 8 | 1.2 | 30 | 94.0 | 56.3 | 36.9 | 82.0 | 77.0 | 65.6 | 68.6 | 60.1 / 61.6 | 71.8 | <ins>57.4</ins> | 65.2 | 10.0 | 5.0 |
| 40% | Energy T-JEPA | top-8 | 16 | 1.2 | 30 | 95.1 | 67.5 | 39.7 | 82.2 | **79.8** | 66.1 | 66.8 | 60.4 / 62.7 | 70.9 | 54.9 | 65.5 | 14.6 | 8.8 |
| 40% | Energy T-JEPA | top-8 | 16 | 1.5 | 30 | 94.6 | <ins>69.9</ins> | 39.4 | 81.9 | 77.4 | 65.0 | 69.5 | 61.4 / 62.8 | **74.5** | 57.0 | 66.0 | 15.9 | 9.9 |

§ Collapsed, reported at epoch 10 (Naive T-JEPA) or 3. † Diverged after epoch 6, reported at epoch 6. BERT and
the random initialization are for reference. **Bold**: best of the sixteen variants; <ins>underline</ins>:
second (both when tied).

- **The target decides more than the objective.** Last-layer targets stay at a GLUE average of 42.5–48.7 under
  either objective; with top-8 targets every variant reaches 62.7–67.1, and every top-8 variant trained to the
  end is above the best baseline of the main table (SpanBERT, 64.7).
- **Single-task highs.** NER 70.0 (Energy, K = 8, β = 1.2) and 69.9 (K = 16, β = 1.5, 40% masking), against
  68.8 at best in the main table; MRPC 79.8 (K = 16, β = 1.2, 40%, against 78.1); QQP 70.3 (T-JEPA MSE top-k,
  40%, against 70.0).
- **SQuAD.** Every energy variant with top-8 targets at 25% masking is ahead of BERT (12.7–17.6 F1, against
  12.3). T-JEPA MSE top-k falls from 16.4 to 8.0 at 40%, below BERT; the energy score with K = 16 keeps
  14.6–15.9.
- **More samples when more is masked.** At 40%, K = 8 loses 13.7 points of NER and 5.0 of SQuAD F1 against 25%,
  K = 16 with β = 1.5 gains 1.1 points of NER and loses 1.7 of SQuAD F1, and K = 4 diverges.
- Each number is one pretraining run and one head seed. At 1M, the GLUE average varies by 0.6–0.7 points over
  pretraining seeds and single tasks vary more, so the single-task highs are not claimed as gains over the
  main-table models.

#### Distribution or loss shape? (1M × 50 epochs)

Without noise the K samples coincide and the energy score becomes a point regression with loss d<sup>β</sup>.

| Model | GLUE | POS | SQuAD F1 | Gap | Norm | Covered |
|---|---|---|---|---|---|---|
| energy, β = 1.5, K = 16 | 63.6 | 94.8 | 12.3 | −0.008 | 1.00 | 4.75 |
| without noise | 62.4 | 94.6 | 12.3 | +0.025 | 0.79 | 1.00 |
| energy, β = 1.2, K = 16 | 63.7 | 94.7 | 12.8 | −0.012 | 1.00 | 4.80 |
| without noise | 63.3 | 94.8 | 12.6 | +0.026 | 0.78 | 1.00 |
| T-JEPA MSE top-k (β = 2) | 63.7 | 94.6 | 12.5 | +0.031 | 0.77 | 1.00 |

The **distribution**, not the loss shape, removes the centroid: a point loss d<sup>β</sup> is minimized by a
generalized median, which still lies inside the convex hull of the completions. Downstream at 1M no paired
difference among the three survives Holm correction (52 tests).

#### Pretraining seeds (1M × 50 epochs, 3 seeds, mean ± sd)

| Model | GLUE | POS | SQuAD F1 | Δ GLUE vs BERT (same seed) | Better / worse than BERT (seeds 0, 1, 2) |
|---|---|---|---|---|---|
| BERT | 64.1 ± 0.6 | 93.8 ± 0.1 | 11.7 ± 0.2 | – | – |
| T-JEPA MSE top-k | 63.0 ± 0.7 | 94.7 ± 0.1 | 12.4 ± 0.1 | −1.1 ± 1.3 | 3/1, 2/2, 2/2 |
| Energy, K = 16, β = 1.5 | 63.1 ± 0.6 | 94.8 ± 0.1 | 12.5 ± 0.3 | −1.0 ± 1.1 | 2/1, 3/2, 3/2 |

In every seed both objectives are significantly better than BERT on POS (+0.6 to +1.1) and SQuAD exact match
(+1.1 to +1.6) and worse on MNLI mismatched (−1.6 to −2.7). At 1M they trail BERT on the GLUE average by about
one point, within the seed variation; at 10M the advantage (+4.3) is over three times the standard deviation of
this difference (seeds were not repeated at 10M).

#### Predictor: transformer or Data2vec's linear head (1M × 50 epochs)

Replacing the transformer predictor of T-JEPA MSE top-k by a linear head on the encoder's last layer lowers the
GLUE average from 63.7 to 60.6; the transformer is significantly better on POS (+0.5), MNLI (+1.8, +2.6) and
QNLI (+2.8). With a linear head the encoder must itself produce the average at every masked position.

#### Linear or MLP probe (10M backbones)

| Model | POS | NER | GLUE avg |
|---|---|---|---|
| BERT | 94.6 → 96.1 | 68.0 → **80.4** | 62.8 → 68.4 |
| SpanBERT | 92.7 → 94.7 | 64.0 → 75.8 | 64.7 → 69.3 |
| Data2vec | 93.9 → 95.0 | 64.7 → 75.0 | 63.0 → 67.2 |
| T-JEPA MSE top-k | 94.9 → 96.1 | 67.8 → 78.6 | 67.1 → **71.7** |
| Energy, K = 16, β = 1.5 | 95.8 → **96.7** | 68.8 → 79.4 | 67.0 → 71.4 |
| Energy, K = 16, β = 1.2 | 95.1 → 96.0 | 67.7 → 79.6 | 66.3 → 71.1 |

Linear → two-layer MLP head (hidden 512). Every encoder gains; the T-JEPA models still lead the GLUE average and
POS, while BERT moves ahead on NER. All ten models: [docs/ABLATIONS_EXTRA.md](docs/ABLATIONS_EXTRA.md).

#### Frozen features and full fine-tuning (10M backbones)

Every weight of the encoder fine-tuned with a linear head, one recipe for every model and no search (AdamW
2e-5, 3e-5 for SQuAD; batch 32; 3 epochs, 2 for SQuAD; 10% warmup then linear decay), three seeds, dev sets,
the final model scored. SQuAD keeps the 128-token windows of the frozen evaluation.

| Model | CoLA | SST-2 | MRPC | STS-B | RTE | Fine-tuned avg | SQuAD F1 / EM | Frozen avg (same 5) | Frozen SQuAD F1 |
|---|---|---|---|---|---|---|---|---|---|
| BERT | 48.6 | 90.6 | 83.0 | 80.3 | 56.3 | 71.8 | 80.4 / 71.8 | 60.9 | 12.3 |
| Data2vec | 49.6 | 89.8 | 81.1 | 70.7 | 54.3 | 69.1 | 79.3 / 70.8 | 59.9 | 13.1 |
| T-JEPA MSE top-k | 51.7 | 90.3 | 84.5 | 79.4 | 54.8 | 72.1 | 80.8 / 71.8 | 65.8 | 16.4 |
| Energy T-JEPA | 49.6 | 90.5 | 84.3 | 79.3 | 55.6 | 71.8 | 80.3 / 71.5 | 65.7 | 17.6 |

- **Fine-tuned, representation prediction alone matches masked language modeling**, without reconstructing a
  single token: seed by seed, no difference from BERT exceeds 1.1 average points or 1.8 SQuAD F1. Data2vec
  stays below.
- **With frozen features it leads**: 4.8 to 4.9 points on these five tasks and 4.1 to 5.3 SQuAD F1, 2.7 to 3.3
  GLUE points with an MLP probe, 27 to 29 points of zero-shot STS-B at the last layer. Frozen features are what
  embeddings for similarity search and retrieval, encoders shared across tasks, probing, and adaptation that
  trains only a small head use.
- **The same split as on images**: I-JEPA reports its gains over pixel reconstruction with frozen features,
  while masked autoencoders are much stronger fine-tuned than linearly probed. The anisotropy study suggests
  what fine-tuning repairs in BERT: the arrangement of its last layer, not what it encodes.

`python src/finetune.py export …` (encoder weights only), `run`, `summarize` (about 2 GPU-hours on A100s for all
four models).

#### Qualitative predictions (10M)

| Context | Oracle top 5 | T-JEPA MSE top-k: 3 nearest (cosine) | Energy T-JEPA: share of 1,000 samples |
|---|---|---|---|
| she drank a cup of [MASK], which is hot and smells good. | coffee, tea, water, milk, wine | coffee, beer, wine (0.95 each; centroid 0.96) | beer 24%, wine 18%, coffee 15%, cocoa 11%, tea 9% |
| we took a [MASK] to the airport this morning. | flight, plane, taxi, cab, bus | ride (0.92), taxi (0.91), flight (0.89) | flight 18%, taxi 12%, car 10%, ride 10%, cab 6% |
| she opened the [MASK] and let the cat in. | door, window, gate, fridge, refrigerator | gate (0.92), window (0.92), curtains (0.91) | window 33%, door 15%, gate 13%, blinds 6%, doorway 4% |

The squared-error output lies between the candidates, equally close to several of them; the energy samples
spread over several completions of the right kind. Their shares reflect the geometry of a small encoder's target
space rather than calibrated word probabilities. Five sentences: [docs/ABLATIONS_EXTRA.md](docs/ABLATIONS_EXTRA.md).

### Uncertainty of the predictions (1M and 10M)

Does the predictor learn a distribution, or a point with noise on it? The test scores the 1M checkpoints (epoch
50) and the 10M checkpoints of the main table on 8,192 masked words in sentences of **C4's validation split**,
which neither training corpus contains, so no checkpoint has seen them. Each probe has the eight completions of an
oracle masked language model; the ambiguous half is the half with the larger oracle entropy. Design and every
number: [docs/UNCERTAINTY.md](docs/UNCERTAINTY.md).

<p align="center"><img src="assets/fig_uncertainty_scales.png" width="55%"></p>

*(a) ECE on the ambiguous half. (b) Energy T-JEPA: spread of the samples against their error, per decile of
spread; on the diagonal, the samples are as spread as they err. (c) Share of the plausible completions of
ambiguous probes nearest to at least one output (BERT predicts words, not representations).*

| Question | 1M | 10M |
|---|---|---|
| Does the spread of the samples match their error? (spread / skill, 1 = calibrated) | 0.991; deciles 0.98–1.00 | 1.008; deciles 0.99–1.05 |
| Do the samples point to distinct completions? (recall: Energy / isotropic noise / MSE top-k) | **0.66** / <ins>0.36</ins> / 0.18 | **0.64** / <ins>0.36</ins> / 0.20 |
| ECE on the ambiguous half (Energy / BERT; difference not significant) | 0.059 / 0.053 | 0.023 / 0.019 |

Calibration over the eight completions (one fitted temperature per model; NLL of the written word, ECE of the
most probable completion, top-1 in %; amb.: ambiguous half):

| Model | NLL amb. 1M | ECE amb. 1M | ECE other 1M | top-1 amb. 1M | NLL amb. 10M | ECE amb. 10M | ECE other 10M | top-1 amb. 10M |
|---|---|---|---|---|---|---|---|---|
| BERT | **1.692** | **0.053** | <ins>0.063</ins> | **42.5** | **1.368** | **0.019** | **0.024** | **52.7** |
| Data2vec | 2.127 | <ins>0.054</ins> | 0.163 | 16.7 | 1.924 | 0.070 | 0.157 | 28.7 |
| T-JEPA MSE top-k | 1.963 | <ins>0.054</ins> | 0.074 | <ins>25.8</ins> | 1.793 | 0.041 | 0.085 | 35.1 |
| Energy T-JEPA | <ins>1.951</ins> | 0.059 | **0.062** | 25.7 | <ins>1.767</ins> | <ins>0.023</ins> | <ins>0.077</ins> | <ins>36.4</ins> |

**Bold**: best of each scale; <ins>underline</ins>: second (both when tied at the shown precision).

- **A real distribution, at both scales.** The spread of the samples equals their error in every decile, and the
  samples land on about two thirds of the plausible completions, against one third for isotropic noise of the
  same mean and spread and at most one for a point predictor.
- **As well calibrated as BERT where the context is open.** On the ambiguous half, Energy T-JEPA's ECE does not
  differ significantly from BERT's at either scale, falls significantly from 1M to 10M (−0.036), and at 10M is
  significantly below Data2vec's (−0.047).
- **BERT knows better which word is written** (lower NLL, higher top-1) and, at 10M, is better calibrated on the
  less ambiguous half. Against T-JEPA MSE top-k, calibration differences are small and mostly not significant.
- **A result that did not replicate.** A first probe set, drawn from the validation split of the 1M corpus and
  therefore inside the 10M training data, gave Energy T-JEPA half of BERT's ECE on the ambiguous half at 1M (0.032
  against 0.065). On the held-out probes the difference disappears, and it is not claimed.

### Geometry of the last layer: token against latent prediction (10M)

Frozen evaluation reads the last layer. Under masked language modeling that layer feeds a softmax over the
vocabulary; under representation prediction it feeds no readout. Prior work on token-level models finds the
readout costly: tied output embeddings degenerate into a narrow cone, BERT's states are anisotropic, and its
frozen sentence embeddings are poor at semantic similarity. This test asks whether latent prediction avoids that
cost. Details, expectations written before the run, and commands: [docs/ANISOTROPY.md](docs/ANISOTROPY.md).

- **Anisotropy** of a layer: the mean cosine between the states of two tokens of different sentences (0 when the
  directions spread, 1 when every state points the same way). Writing each state as a shared mean μ plus a
  residual, it is about ‖μ‖² / (‖μ‖² + E‖r‖²), the share of the squared norm in one direction common to all
  tokens.
- **Why a vocabulary readout produces it.** The softmax must reproduce how frequent each surface form is in any
  context, which a component shared by every position does at no cost; and each step pushes the embeddings of
  non-target words away from the hidden state, gathering rare words in a cone that the states are drawn toward.
  Both act on the last layer. A latent target has no vocabulary and no frequency prior.
- **Setup.** The encoders evaluated downstream (EMA target encoders for the latent models) of the 10M checkpoints
  of the main table, and an untrained BERT-base, encode 2,000 sentences of C4's validation split (held out). Per
  layer: anisotropy over 50,000 random token pairs, the median angle of a token to the mean direction, and
  **zero-shot STS-B** (Spearman between the cosine of mean-pooled embeddings and the human score, 1,500 dev
  pairs, no training), also after subtracting the mean C4 sentence embedding (centered). At layer 12 it
  reproduces the values logged during pretraining. Three samples of sentences.

<p align="center"><img src="assets/fig_cone.png" width="100%"></p>

*Layer 12 as a cone around the mean direction of the token states. Each state is a unit ray at its exact angle
to the axis; only this angle is measured, so its density is swept evenly around the axis. Orange where the rays
bundle, dark purple where there are none; the cone holds 95% of the states, and a bright shell shows as two bands
at its sides.*

<p align="center"><img src="assets/fig_anisotropy.png" width="60%"></p>

*By layer: (a) anisotropy, mean ± sd over three samples of sentences (too narrow to see); (b) zero-shot STS-B
with 95% bootstrap bands over the pairs; dashed: BERT centered.*

| Layers 11 / 12 | Anisotropy L11 | Anisotropy L12 | Median angle L12 | STS-B L11 | STS-B L12 | STS-B L12 centered |
|---|---|---|---|---|---|---|
| Untrained | 0.598 | 0.619 | 38° | 54.2 | 54.3 | 47.9 |
| BERT | 0.766 | 0.934 | 11° | 62.8 | 30.4 | 61.7 |
| Data2vec | 0.566 | 0.028 | 80° | 56.4 | 50.4 | 48.7 |
| T-JEPA MSE top-k | 0.358 | 0.431 | 44° | 56.8 | 57.1 | 52.6 |
| Energy T-JEPA | 0.323 | 0.220 | 61° | 58.5 | 59.6 | 55.0 |

Mean over three samples of sentences (sd ≤ 0.002 for the anisotropy, ≤ 0.3° for the angle, ≤ 0.1 for STS-B).

- **BERT's last layer lies in a narrow cone; those of the latent models do not.** Its anisotropy rises from 0.43
  at layer 10 to 0.77 and 0.93; the mean state holds 91% of the squared norm of layer 12.
- **The cone costs similarity, at that layer only.** BERT's zero-shot STS-B falls from 62.8 to 30.4 (−32.5,
  95% paired bootstrap [−36.4, −28.6]), below the untrained encoder; Energy T-JEPA leads it at layer 12 by
  +29.2 [+24.8, +33.7]. From layer 2 to 11 BERT is on par or ahead.
- **The similarity is hidden, not lost.** Subtracting the mean direction restores BERT's layer 12 to 61.7: the
  dominant direction is what raw cosines and a frozen probe on the last layer must work around.

Not shown:

- **An advantage of energy over squared error.** T-JEPA MSE top-k shows no drop either; Energy T-JEPA is
  slightly ahead of it at layer 12 (+2.5 [+0.7, +4.4]), one pretraining run each.
- **That every BERT run forms the cone.** Each model is one 10M run, and the cone forms late: BERT's last-layer
  zero-shot STS-B is 65.4, 61.2 and 30.4 after 10, 20 and 30 epochs (logged), while Energy T-JEPA's rises (56.8,
  59.0, 59.6). Masking and the target encoder also differ between BERT and our models and are not isolated.
- **That low anisotropy suffices.** Data2vec's last layer is nearly isotropic (0.03) yet scores 50.4.

**Parts of speech without labels** (`src/clustering.py`): k-means (k = 17) on the L2-normalized last-layer states
of 14,708 one-piece words of UD English EWT (sentences unmasked), against the gold UPOS tags; five k-means seeds.

| 10M, epoch 30 | NMI | ARI | Silhouette | NMI centered | ARI centered | POS (linear probe) |
|---|---|---|---|---|---|---|
| BERT | 0.28 | 0.11 | −0.111 | 0.38 | 0.19 | 94.6 |
| Data2vec | 0.45 | 0.23 | 0.025 | 0.44 | 0.22 | 93.9 |
| T-JEPA MSE top-k | 0.53 | 0.40 | 0.031 | 0.53 | 0.36 | 94.9 |
| Energy T-JEPA | 0.53 | 0.36 | 0.045 | 0.52 | 0.34 | 95.8 |

- **BERT's last layer does not arrange its tokens by part of speech.** Its clusters recover the tags far less
  than those of the latent models, with a negative silhouette; subtracting the mean state raises it to 0.38 only.
  A linear probe still reads the tags from every model: the information is there.
- **The two T-JEPA objectives tie once fully trained.** The encoder-level gap of the sphere table (nearest group
  centroid 88.0% against 69.1%) belongs to the 1M runs of 10 epochs; it is 89.5% against 89.1% at 1M after 50
  epochs and 88.6% against 87.4% at 10M.

### Frozen encoders without fine-tuning (10M)

Sentence embeddings with no training: the last layer is mean-pooled and compared by cosine (MTEB-style).
- STS12–16 and SICK-R (mean Spearman).
- SprintDuplicateQuestions (average precision).
- 20 Newsgroups titles (k-means NMI).

Each is scored raw and after subtracting the mean embedding (cent.). Few labels: linear probes on 100 or 1,000
examples of SST-2 and QNLI, with 10 draws shared by every model. `src/frozen_uses.py`.

| Model | STS raw | STS cent. | Dup. raw | Dup. cent. | Clust. raw | Clust. cent. | SST-2 n=100 | n=1000 | QNLI n=100 | n=1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| BERT | 26.1 | 48.3 | 8.6 | 16.1 | 20.8 | 22.8 | 71.7 | 79.1 | 55.7 | 62.3 |
| Data2vec | 41.9 | 43.4 | 28.9 | 35.2 | 14.9 | 14.4 | 67.0 | 75.9 | 59.9 | 64.8 |
| T-JEPA MSE top-k | 48.3 | 52.0 | 32.8 | 44.6 | 19.8 | 20.5 | 72.0 | 80.6 | 58.6 | 64.7 |
| Energy T-JEPA | **50.7** | **53.1** | **34.1** | **47.6** | **23.4** | **23.6** | 71.8 | 79.8 | 58.4 | 64.8 |

All numbers are means over three evaluation seeds: the seeds change the k-means initializations and the few-label
pool and draws; STS and duplicates are deterministic.

Energy T-JEPA minus BERT (95% paired bootstrap):
- STS: +24.6 [+23.1, +26.1] raw, +4.8 [+3.9, +5.6] centered.
- Duplicates: +25.6 raw, +31.5 centered.
- Clustering: +2.6 [+2.1, +3.3] raw.
- QNLI: +2.7 at n=100 and +2.5 at n=1000.
- SST-2: tie at n=100; +0.7 [+0.1, +1.3] at n=1000.

Energy T-JEPA minus T-JEPA MSE top-k:
- STS: +2.4 [+1.7, +3.1] raw, +1.1 centered.
- Clustering: +3.6 [+3.1, +4.0].
- Duplicates: +1.4 [−0.8, +3.5] raw (not significant), +3.0 centered.
- Few labels: equal, with MSE slightly ahead on SST-2 at n=1000.

Energy T-JEPA is best in every zero-shot column. T-JEPA MSE top-k and Data2vec fall below BERT on clustering. The
expectations were written in the script header before the run, and all were met.

### Hubness of the last layer (10M)

Setup:
- k = 10 nearest neighbors under cosine.
- 8,000 sentences (STS sentences and 20 Newsgroups titles) and 8,000 tokens (UD EWT).
- Mean over 5 random draws of the points.
- Code: `src/hubness.py`.

Measures (lower is better):
- Skew: skewness of the k-occurrence (0 means no hubs).
- top 1%: share of all neighbor slots taken by the 1% of points that appear most often (%).

| Model | Sentences skew raw | cent. | top 1% | Tokens skew raw | cent. | top 1% |
|---|---|---|---|---|---|---|
| BERT | 5.57 | 4.86 | 8.9 | 37.2 | 1.29 | 20.9 |
| Data2vec | **2.22** | 1.84 | **5.4** | **0.75** | **0.74** | **2.8** |
| T-JEPA MSE top-k | 3.25 | 2.09 | 7.0 | 1.92 | 0.83 | 4.6 |
| Energy T-JEPA | 2.54 | **1.73** | 6.0 | 1.01 | 0.79 | 3.2 |

BERT has the most hubs in every column, and every latent model has fewer in all 5 draws. Among tokens, the top 1% take
20.9% of BERT's neighbor slots against 3.2% for Energy T-JEPA. Centering removes most of this for tokens but not for
sentences (skew 4.86 against 1.73). Energy T-JEPA has fewer hubs than T-JEPA MSE top-k on every measure and in every
draw. Data2vec, whose last layer is the most isotropic, has the fewest hubs, and Energy T-JEPA the second fewest.
Antihubs do not follow the pattern among sentences: T-JEPA MSE top-k has 6.1% against BERT's 5.6% raw.

### Alignment with vision encoders (10M)

Which latent-prediction objective keeps more of the scene a sentence describes? The test of the Platonic
Representation Hypothesis (Huh et al., 2024; used by Balestriero & LeCun, 2026): WIT image–caption pairs of the
PRH benchmark (1,024 and 4,096), captions through the frozen last layer, images through DINOv2 ViT-B/14 and CLIP
ViT-L/14, mutual k-nearest-neighbour alignment with no map fitted; plus image→caption retrieval after a ridge map
fitted on 1,000 pairs. `src/platonic.py`.

| Model | WIT-1024 DINOv2 | WIT-1024 CLIP | WIT-4096 DINOv2 | WIT-4096 CLIP | R@1 DINOv2 (1,000 pairs) | R@1 CLIP |
|---|---|---|---|---|---|---|
| Untrained | 0.028 | 0.030 | 0.015 | 0.019 | 0.018 | 0.021 |
| BERT (tokens) | 0.065 | 0.089 | 0.043 | 0.058 | 0.061 | 0.130 |
| Data2vec | 0.051 | 0.063 | 0.030 | 0.038 | 0.031 | 0.057 |
| T-JEPA MSE top-k | 0.062 | 0.080 | 0.039 | 0.052 | 0.047 | 0.104 |
| Energy T-JEPA | 0.074 | 0.092 | 0.045 | 0.060 | 0.048 | 0.107 |

Mutual 10-NN of the last layer (chance 0.010 and 0.002).

- **Among latent objectives, the distributional one aligns best.** Energy T-JEPA > T-JEPA MSE top-k > Data2vec in
  all 32 settings (two sets, two vision encoders, k = 5, 10, 20, 50, raw and centered), every paired bootstrap
  interval excluding zero; on WIT-4096 at k = 10, Energy minus MSE top-k is +0.0057 [+0.0038, +0.0075] with DINOv2
  and +0.0078 [+0.0059, +0.0100] with CLIP, and the gap widens with k.
- **Not beyond token prediction.** BERT is on par with Energy T-JEPA at k = 10 and slightly below it at k = 50;
  with a ridge map fitted on 1,000 pairs, Energy and MSE top-k retrieve equally and BERT retrieves more.
- Alignment is low for every model (small encoders, 10M sentences, masked spans); one pretraining run each.

### Image experiment: the energy score as the context leaves more open

I-JEPA ViT-S/16 is pretrained on ImageNet-1K for 100 epochs as three models that differ only in the objective:
**I-JEPA** (smooth ℓ1, the loss of the official code), **I-JEPA MSE** (squared error) and **Energy I-JEPA** (energy
score, K = 16, β = 1.5). All three predict the last layer of the target encoder, as I-JEPA does (no top-k targets), so
I-JEPA MSE is the image counterpart of T-JEPA MSE top-k in its objective, not in its targets. Larger target blocks
make the image task more ambiguous; I-JEPA MSE and Energy I-JEPA see the same masks. Top-1 of the frozen encoder, mean over three head seeds. Design and hypotheses:
[docs/IMAGE_EXPERIMENT.md](docs/IMAGE_EXPERIMENT.md).

| Blocks (% of image) | Model | Linear | 1% labels | k-NN |
|---|---|---|---|---|
| 15–20 (I-JEPA default) | I-JEPA | 43.3 | 19.0 | 31.9 |
| | I-JEPA MSE | 45.4 | 21.5 | 34.5 |
| | Energy I-JEPA | 44.8 | 20.3 | 33.4 |
| 25–30 | I-JEPA MSE | 46.4 | 20.4 | 33.7 |
| | Energy I-JEPA | **49.7** | **23.8** | **39.1** |
| 35–40 | I-JEPA MSE | 33.5 | 11.8 | 17.3 |
| | Energy I-JEPA | 43.2 | 17.9 | 27.3 |

Energy I-JEPA minus I-JEPA MSE (linear probe): −0.6 → +3.3 → +9.8 points as the blocks grow; k-NN: −1.1 → +5.5 →
+10.0. All intervals exclude zero (exact McNemar over 50,000 validation images, Holm).

Against the hypotheses written before the run:
- **H1 missed narrowly.** At the default masking, Energy I-JEPA is 0.6 points below I-JEPA MSE, just outside the
  ±0.5 equivalence margin.
- **H2 refuted.** The oracle-free measures show images leaving as much of the target open as text: squared-error norm
  shrinkage 0.43 against 0.31, sample spread 0.67 against 0.71.
- **H3 holds strongly.** The gain of Energy I-JEPA grows monotonically as the context leaves more open.

On text, the gain also grows with ambiguity: from 25% to 40% masked tokens, the SQuAD F1 lead of Energy T-JEPA over
T-JEPA MSE top-k grows from +1.3 to +7.9. Paper: appendix "The Energy Score as the Context Leaves More Open". Figure:
`src/plot_ambiguity.py`.

### Small-scale study: 1M sentences × 50 epochs

Every model completes training at this scale, including VICReg and Barlow Twins.

| Method | POS | NER | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI-m/mm | QNLI | RTE | GLUE avg | SQuAD F1 | SQuAD EM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Random initialization* | 72.1 | 26.1 | 2.6 | 65.5 | 73.9 | 60.7 | 62.9 | 53.2 / 54.8 | 70.7 | 53.8 | 55.8 | 6.7 | 0.8 |
| BERT | 93.9 | 62.7 | 26.7 | 78.3 | 76.9 | **69.9** | **68.0** | **59.5** / **61.9** | **73.8** | 53.4 | 63.6 | 11.9 | 5.5 |
| SpanBERT | 91.8 | 60.9 | 21.3 | **79.0** | **78.3** | 65.5 | 67.5 | 57.8 / 58.8 | 73.1 | 56.0 | 62.6 | 11.7 | 4.7 |
| ELECTRA | 90.6 | 60.7 | **39.2** | 72.2 | 75.6 | 42.4 | 62.8 | 52.4 / 54.6 | 66.9 | **57.4** | 59.1 | 11.9 | 5.0 |
| Data2vec | 88.4 | 50.0 | 16.0 | 73.6 | 73.8 | 40.1 | 62.8 | 54.7 / 56.5 | 68.5 | 50.9 | 55.4 | 10.5 | 4.1 |
| BootBERT ‡ | 16.0 | 0.0 | −1.2 | 51.0 | 1.4 | 0.1 | 20.5 | 35.1 / 34.4 | 51.2 | 50.9 | 30.7 | 2.5 | 0.4 |
| VICReg | 50.3 | 20.1 | 4.3 | 65.3 | 65.8 | 25.6 | 60.1 | 45.1 / 45.4 | 60.4 | 47.3 | 47.0 | 4.4 | 1.4 |
| Barlow Twins | 30.5 | 7.0 | 3.6 | 60.4 | 68.7 | 20.6 | 56.6 | 42.4 / 41.4 | 54.6 | 43.0 | 44.0 | 1.7 | 0.2 |
| Naive T-JEPA (I-JEPA style) | 15.9 | 0.0 | −2.2 | 52.8 | 0.7 | 1.7 | 21.0 | 34.2 / 34.4 | 51.3 | 49.5 | 30.7 | 2.4 | 0.4 |
| **T-JEPA MSE top-k (ours)** | 94.6 | **65.8** | 28.7 | 77.9 | 76.7 | **69.9** | 67.8 | 58.1 / 60.0 | 73.2 | 54.5 | **63.7** | **12.5** | **7.0** |
| **Energy T-JEPA, K=16, β=1.5 (ours)** | **94.8** | 64.7 | 26.1 | **79.0** | 76.7 | 68.8 | 67.4 | 58.5 / 59.6 | 73.4 | 57.0 | 63.6 | 12.3 | 6.6 |

‡ Shared AdamW recipe; BootBERT collapses at this scale under both AdamW and its original LAMB recipe. Linear
head of seed 0.

![Small-scale dynamics](assets/fig_small_dynamics.png)

*Small-scale study over pretraining. (a, b) GLUE average and POS accuracy with the frozen linear probe; the
dotted line is the untrained encoder. (c, d) Effective rank and mean pairwise cosine of the sentence
embeddings on 2048 held-out sentences (cosine near 1: collapse).*

![Small-scale centroid](assets/fig_small_centroid.png)

*Centroid degeneracy over training at 1M, on the more ambiguous half of the probes: (a) centroid gap, (b)
output norm relative to the target, (c) completions matched (T-JEPA MSE predicts one point; Energy T-JEPA
draws K = 16 samples).*

### Divergence of VICReg and Barlow Twins at 10M

![Divergence](assets/fig_divergence.png)

*VICReg and Barlow Twins at 10M under the shared optimizer. (a) Gradient norm (running median, log scale);
(b) training loss relative to its value in the epoch before the onset; (c) effective rank and (d) mean
pairwise cosine of the sentence embeddings. Dotted lines: onset under the pre-specified divergence rule;
hollow rings: the checkpoints reported in the main table.*

### Machine-checked theory (Lean 4)

The theory appendices are formalized in Lean 4 with Mathlib in [`lean/`](lean/README.md). The check was run on
2026-12-18 with Lean v4.38.0-rc1 and Mathlib commit `2d8fc53`. The build succeeds, and the 9 results of the paper (with the pairwise form of V)
map to 17 theorems. Each theorem depends only on Lean's standard axioms, with no `sorry` and no added `axiom`. The
one result taken from the literature is the characterization of the energy distance (Székely and Rizzo, 2013). It
is an explicit hypothesis, `EnergyDistanceCharacterization`, of `score_min`, `score_eq_min_iff` and
`point_strictly_suboptimal`.

| Paper | Statement | Lean theorem |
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

**Not formalized:**
- Lemma `lem:dpi` (prior work) and `prop:info-residual`, which need entropy and mutual information.
- The unbiasedness of the estimator (`rem:estimator`).
- The qualitative image/text discussion.

## Layout

Run every command **from the repository root**. The scripts in `scripts/` `cd` to the root and put `src/`
on `PYTHONPATH`. If you call `python src/<file>.py …` yourself, Python finds the sibling modules in `src/`.

```
README.md  requirements.txt
configs/default.yaml   every hyper-parameter (overridable from the command line)
src/                   Python modules (flat: they import each other by name)
src/image/             the official I-JEPA code with flag-gated changes (image experiment)
scripts/               the studies (run_*.sh, study_lib.sh) and make_figures.sh
docs/                  one document per study and the baseline settings
assets/                figures shown in this README
```

Created at run time (not part of the release): `data/` (corpus and benchmark cache), `runs/` (checkpoints),
`results/` (reports and figures), `fonts/` (Times New Roman, see below).

**src/**, by role:

```
# models and training
tjepa.py               EnergyTJEPA: encoders + NoisyPredictor (ε) + EMA
energy_loss.py         energy_score()
baselines.py           BERT, SpanBERT, ELECTRA, BootBERT, VICReg, Barlow Twins on one BERT-base → docs/BASELINES.md
lamb.py                LAMB optimizer copied from the BootBERT repository (BootBERT only, original recipe)
data.py                dataset, length-grouped sampler, masking collators
prepare_data.py        English sentences from C4 → pre-tokenized arrays (.npy); --split validation: held-out probes
pretrain.py            stage 1 (+ stage 2 every 10 epochs)
# evaluation and diagnostics
downstream.py          stage 2: frozen backbone, trained head (POS, NER, GLUE, SQuAD)
paired_test.py         paired tests (McNemar / bootstrap) between two backbones over several head seeds
diagnostics.py         collapse diagnostics (eval mode, fixed sentences, masks and noise)
centroid.py            probe set (MLM oracle) and the centroid-degeneracy metrics
divergence.py          pre-specified divergence rule: onset, reported epoch (last checkpoint before onset)
# study reports
analyze_run.py         figures of one run + the parts shared by every figure (font, print size, finish)
compare_runs.py        compare runs that differ in one setting
plot_diagnostics.py    diagnostics / downstream over time (several runs)
collect_downstream.py  markdown tables of the downstream results at the last epoch
analyze_scale.py       scale study: benchmark, paired tests, 2×2 grid, centroid mechanism, baselines
analyze_full_metric.py full-metric study: downstream tables, tests per family, mechanism, masking figure
analyze_ablation.py    ablation study: downstream tables, tests against K = 4, setting selection, mechanism, cost
analyze_extra.py       additional ablations (noise, predictor, seeds) → docs/ABLATIONS_EXTRA.md
analyze_scale_beyond.py  the 1M → 10M → 100M trend (scores, Δ against BERT, steps, figure) → docs/SCALE_BEYOND.md
# paper figures (CPU, from finished runs; all of them with scripts/make_figures.sh)
plot_main_results.py   Δ against BERT (paired CIs) and the centroid metrics over training, 10M
plot_divergence.py     divergence of VICReg / Barlow Twins (appendix)
plot_ablations.py      mechanism (K, β, ambiguity), encoder-level merging, cost
plot_small_scale.py    1M appendix: downstream dynamics + collapse, centroid MSE vs energy
plot_scale_beyond.py   100M appendix: GLUE, SQuAD, sentence cosine and centroid gap, 10M against 100M
plot_point_clouds.py   2×5 point clouds (GPU: needs checkpoints)
sphere_embeddings.py   real embeddings for the sphere figure (GPU)
plot_sphere.py         sphere figure (CPU, from the .npz of sphere_embeddings.py)
plot_sphere_video.py   the three spheres on a three-body orbit: looping MP4 + GIF (CPU, ffmpeg)
qualitative_neighbors.py  qualitative examples: nearest completions of the predictor outputs (GPU)
plot_sphere_slide.py   the three spheres side by side, with arrows to the POS-group density peaks (+ stats.json)
uncertainty.py         uncertainty of the predictions: collect (GPU), analyze, compare scales → docs/UNCERTAINTY.md
anisotropy.py          geometry of the last layer: collect (GPU), analyze, cone, summarize → docs/ANISOTROPY.md
clustering.py          parts of speech without labels: k-means on token states against gold UPOS (GPU)
finetune.py            full fine-tuning on five GLUE tasks and SQuAD: export, run (GPU), summarize
platonic.py            alignment with vision encoders on the PRH benchmark (WIT): mutual k-NN, few-pair retrieval
frozen_uses.py         frozen encoders without fine-tuning: zero-shot embeddings (STS, duplicates, clustering), few-label probes (GPU)
hubness.py             hubness of the last layer: k-occurrence on sentences and tokens, raw and centered (GPU)
plot_ambiguity.py      images and text as the context leaves more open (CPU, from runs/image_in1k)
plot_uq_slide.py       Energy T-JEPA against BERT, confidence bins of the ambiguous half (one metrics.json)
# image experiment (docs/IMAGE_EXPERIMENT.md)
mechanism.py           oracle-free mechanism metrics (norm shrinkage, FVU, sample spread), text and image
analyze_image.py       report of the image experiment (paired tests, equivalence test, dose-response)
image/                 I-JEPA (train.py: objective smooth_l1 | mse | energy; probe.py: linear, 1%, kNN)
```

**lean/**: the theory appendices in Lean 4 + Mathlib. The propositions on centroid degeneracy, the energy
score, `β = 2` and the collision-entropy floor are machine-checked; the only result taken from the literature, the
characterization of the energy distance, is an explicit hypothesis. See [lean/README.md](lean/README.md).

**scripts/**:

```
study_lib.sh           shared parts: budget, folders, GPU queue, data, arm table, re-use of finished arms
run_scale.sh           scale study (12 arms, one budget) → docs/SCALE.md
run_full_metric.sh     every baseline + every T-JEPA variant (25% and 40% masking) → docs/FULL_METRIC.md
run_ablation.sh        K and β ablation of Energy T-JEPA → docs/ABLATION.md
run_ablation_extra.sh  additional ablations: noise, linear head, seeds → docs/ABLATIONS_EXTRA.md
run_scale_beyond.sh    BERT, T-JEPA MSE top-k and Energy T-JEPA on 100M sentences, same steps as 10M → docs/SCALE_BEYOND.md
run_image.sh           image experiment: 7 arms on ImageNet-1K, probes, mechanism, report → docs/IMAGE_EXPERIMENT.md
make_figures.sh        redraw every paper figure (see below)
```

## Quick start

```bash
pip install -r requirements.txt

# 0. data: 1M training + 20k validation sentences (streams C4, about 10 minutes)
python src/prepare_data.py --out_dir data/c4_sentences

# 1. check that the batch fits on the GPU (worst case: every sentence as long as the longest one, ≤ 128 tokens)
python src/pretrain.py --setting ema --probe_memory

# 2. stage 1 + periodic stage 2 (eval every 10 epochs)
python src/pretrain.py --setting ema
python src/pretrain.py --setting ema --resume          # resume from runs/ema/last.pt

# 3. plots
python src/analyze_run.py runs/ema                     # → runs/ema/figures/fig_{loss,downstream,representation}.png
python src/plot_diagnostics.py runs/ema runs/ema_beta2 --out diagnostics.png
python src/compare_runs.py runs/ema:β=1 runs/ema_beta2:β=2 --out_dir figures/beta1_vs_beta2
```

Change any hyper-parameter without editing a file: `--set optim.batch_size=640 loss.beta=0.5 eval.head=mlp`.

**Batch size.** The default micro-batch is 512 sentences. Measured on an A100-80GB, the peak is about 44 GB in
the worst case (L = 128). `max_length` is 128; C4 sentences have a 99th percentile of about 70 tokens, so
almost none are truncated. Run `--probe_memory` on your own hardware first. The study scripts choose the number
of gradient-accumulation steps automatically (`optim.grad_accum=auto`).

## Reproducing the paper

| Paper | Command | Document |
|---|---|---|
| Main results (10M sentences × 30 epochs), masking 40%, divergence of VICReg / Barlow Twins | `bash scripts/run_full_metric.sh` | [docs/FULL_METRIC.md](docs/FULL_METRIC.md) |
| Small-scale study (1M × 50 epochs, appendix) | `NUM_TRAIN_SENTENCES=1000000 EPOCHS=50 bash scripts/run_full_metric.sh` | [docs/FULL_METRIC.md](docs/FULL_METRIC.md) |
| Ablations of K and β | `NUM_TRAIN_SENTENCES=1000000 EPOCHS=50 bash scripts/run_ablation.sh` | [docs/ABLATION.md](docs/ABLATION.md) |
| Noise, linear head, pretraining seeds, MLP probe | `bash scripts/run_ablation_extra.sh` | [docs/ABLATIONS_EXTRA.md](docs/ABLATIONS_EXTRA.md) |
| Beyond 10M: 100M sentences (BERT, MSE top-k, Energy) | `GPUS=0,1,2 bash scripts/run_scale_beyond.sh` | [docs/SCALE_BEYOND.md](docs/SCALE_BEYOND.md) |
| 2×2 grid (objective × target) and the centroid criteria | `bash scripts/run_scale.sh` | [docs/SCALE.md](docs/SCALE.md) |
| Uncertainty of the predictions (1M and 10M checkpoints, held-out probes) | see [docs/UNCERTAINTY.md](docs/UNCERTAINTY.md) | [docs/UNCERTAINTY.md](docs/UNCERTAINTY.md) |
| Geometry of the last layer: anisotropy and zero-shot STS-B (10M checkpoints) | see [docs/ANISOTROPY.md](docs/ANISOTROPY.md) | [docs/ANISOTROPY.md](docs/ANISOTROPY.md) |
| Image experiment (I-JEPA ViT-S/16, ImageNet-1K) | `IMAGENET_ROOT=<path> bash scripts/run_image.sh` | [docs/IMAGE_EXPERIMENT.md](docs/IMAGE_EXPERIMENT.md) |
| Machine-checked theory (Lean 4 + Mathlib) | `cd lean && lake exe cache get && lake build && lake env lean Check.lean` | [lean/README.md](lean/README.md) |
| Baseline settings | | [docs/BASELINES.md](docs/BASELINES.md) |

Use `GPUS=0,1,2,3` to run one arm per GPU from a shared queue. Re-running the same command resumes where it
stopped.

### Paper figures

```bash
bash scripts/make_figures.sh            # every figure but the sphere: a few minutes, CPU only
SPHERE=1 bash scripts/make_figures.sh   # also the sphere figure (CPU heavy, about 5-10 minutes)
```

Figures are written to `results/paper_figures/{main,ablations,small_scale,sphere}/`, and the PDFs the paper
includes are also copied, flat, to `results/paper_figures/overleaf/`. Input paths are set with environment
variables (`RUN_10M`, `RUN_1M`, `ABL_1M`, `DIV_LOGS`, `SPHERE_NPZ`): see the header of `scripts/make_figures.sh`.

**Font.** Every figure uses Times New Roman. The font is proprietary and not distributed here: copy the
`Times New Roman*.ttf` files into `fonts/` at the repository root (on macOS they are in
`/System/Library/Fonts/Supplemental/`). Without them the scripts print a warning and fall back to Liberation Serif.

### Stage 2 on its own

```bash
python src/downstream.py --ckpt runs/ema/backbone_ep030.pt --out results.jsonl
```

**Chance level.** `chance_acc` is the accuracy of always predicting the most frequent class (≈ 1/C on a
balanced task). It is logged next to every result and drawn as a dotted line on the plots. Epoch 0 in
`downstream.jsonl` is the randomly initialized backbone of the same run.

The benchmark (frozen backbone, linear head, 5 epochs):

| Group | Task | Split used as test | Primary metric |
|---|---|---|---|
| Token | POS (UD English-EWT, UPOS) | test | accuracy |
| | NER (CoNLL-2003) | test | entity-level F1 |
| GLUE | CoLA · SST-2 · MRPC · STS-B · QQP · MNLI (m/mm) · QNLI · RTE | dev | MCC · acc · F1 · Spearman · F1 · acc · acc · acc |
| QA | SQuAD v1.1 | dev | F1 (and EM) |

- Single-sentence tasks use the mean-pooled last layer.
- Sentence pairs are encoded separately and combined as `[u, v, |u−v|, u·v]`.
- Token tasks use the first sub-word of each word.
- SQuAD encodes `[CLS] question [SEP] context window [SEP]` (sliding windows of 128 tokens) and trains a
  linear start/end head on the frozen encoder.
- Every task logs `test_score` (primary metric), `chance_score` (majority class of the training set) and
  `n_test`. Older logs with `test_acc` are still read.

## Output (`runs/<setting>/`)

| File | Content |
|---|---|
| `logs/train.jsonl` | every 50 steps: `loss`, `energy_score`, `attraction`, `pair`, `disp_ratio`, `pred_cos`, `target_std`, `grad_norm`, `lr`, `tau`, throughput; also `es_b1`, `es_b2`, `attraction_b1`, `pair_b1` (scores at β = 1 and 2 whatever the training β), to compare runs across β |
| `logs/diag.jsonl` | every 1000 steps (eval mode, 2048 fixed validation sentences): loss terms + collapse statistics + `collapse_flag` |
| `logs/val.jsonl` | end of every epoch: loss on the whole validation set (fixed masks) |
| `logs/downstream.jsonl` | epochs 0 (random init), 10, 20, 30: train / test / chance scores per task; one extra line with `prediverge: true` for the epoch before a divergence, if any |
| `backbone_epXXX.pt` | encoder used for evaluation (the EMA target encoder). Saved every epoch; only the evaluated epochs, the 2 most recent ones and the epoch before a divergence are kept |
| `divergence.json` | only if the run diverged (`divergence.py`): onset step, reason, reported epoch |
| `last.pt` | full checkpoint for `--resume` |

### Reading the collapse diagnostics

Statistics are computed for `target_tok` (the target space the predictor regresses to), `backbone_tok` /
`backbone_sent` (the features used downstream, at token and sentence level) and `context_tok`:

- `norm_rank` = effective rank / D (exponential of the entropy of the covariance spectrum) and `pr`
  (participation ratio). A sharp drop means **dimensional collapse**.
- `std`: per-dimension standard deviation of the L2-normalized embeddings, times √D. ≈ 1 is isotropic,
  → 0 is **complete collapse**.
- `cos`: mean cosine between random pairs; → 1 is collapse.
- `disp_ratio` = E d(X, X′) / E d(X, z*). → 0 means the predictor **ignores ε** (it falls back to a point
  predictor); ≈ 1 means the spread of the samples is calibrated.
- `collapse_flag`: set when a rank or std metric drops below 25% of its value at step 0. It is a heuristic;
  read the curves over time as well.

## Design notes

- The distance in the energy score is the RMS distance (‖u‖/√D). This positive rescaling keeps the score
  strictly proper and makes the loss independent of D.
- `predictor_dropout = 0`, so that ε is the only source of diversity among the samples and `disp_ratio`
  measures whether the predictor uses ε. With `visible_only`, ε is added only at the mask tokens.
- `visible_only` (Naive T-JEPA) is implemented by blocking attention (keys) to the spans: every context token
  then has exactly the output it would have if the encoder ran on the sentence with the spans removed and the
  original `position_ids` (checked, error ~1e-7). The outputs at the removed positions are replaced by the
  predictor's mask token. All spans are predicted in one predictor pass (I-JEPA runs the predictor once per
  block).
- Masking: about 25% of the real tokens of each sentence, in non-overlapping spans of length U[1, 5];
  `[CLS]`, `[SEP]` and `[PAD]` are never masked. The random generator is seeded per data-loader worker.

## Licenses of third-party parts

`src/lamb.py` is copied from the public BootBERT repository (see [docs/BASELINES.md](docs/BASELINES.md)).
`src/image/` is the official I-JEPA code (`facebookresearch/ijepa`), released under CC BY-NC 4.0
([src/image/LICENSE](src/image/LICENSE)); our changes are marked `[Energy T-JEPA]`.
Datasets (C4, UD English-EWT, CoNLL-2003, GLUE, SQuAD) and the `bert-base-uncased` tokenizer and oracle are
downloaded from the Hugging Face Hub under their own licenses.

## Citation

```bibtex
@misc{dinh2027energytjepa,
  title  = {Energy T-JEPA: Making Joint-Embedding Predictive Architectures Work for Text,
            and What They Gain over Masked Language Modeling},
  author = {Anh Trac Duc Dinh and Khang Hoang Nhat Vo},
  note   = {Under review},
  url    = {https://github.com/TracDucAnh/Energy-T-JEPA},
  year   = {2027}
}
```
