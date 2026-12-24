# QQP — LSTM attention research handoff

**Updated:** 2026-12-24 · **Phase:** architecture screening · **Progress:** 19 of 22 runs complete (three remain).  
**Next:** 9D (PAD-only four-query global SDPA pooling), 9E (matched StopMask), then 10 (transfer the best #9 variant to WordPiece).

This is a consolidated, current-state handoff, not a chronological transcript. It replaces the prior accumulated version; the previous detailed revision is retained in Library version history. No new training was performed for this rewrite.

## 1. Research goal and current decisions

Task: Quora Question Pairs binary duplicate-question classification. Screen independent, cross and joint attention with an initially shared BiLSTM encoder, compare Bahdanau versus scaled dot-product attention (SDPA), and test final pooling, masks and tokenization. After screening, tune shortlisted families on a matched budget, repeat seeds and evaluate an independent held-out test set.

**Current leaders (validation F1, not test results):**

| Category | Experiment | F1 |
|---|---|---:|
| Overall / best GloVe / best joint attention | #5A | **0.8388** |
| Cross-attention | #3C | 0.8332 |
| SDPA and experiment #9 so far | #9A | 0.8330 |
| Separate additive StopMask | #9B | 0.8323 |
| SDPA cross-attention | #7B | 0.8321 |
| WordPiece | #4B | 0.8273 |

#6 has the highest AUROC **at the selected F1 checkpoint** (0.9362). Keep #5A as the leading architecture on main; #9A is the leading SDPA baseline. Do not select solely on AUROC or the first few epochs.

The approved remaining schedule supersedes older variant numbering. #9C has already completed and is not to be repeated. #9D has **no StopMask**; #9E adds StopMask only to final pooling. The discarded separate SDPA and single-query global-pool alternatives are not scheduled. Experiment #10 is still undecided until #9D/E are measured. No additional runs, training launches or architecture redesign without agreement.

## 2. Experiment registry (single source of truth)

Best F1, loss at that checkpoint, best/stopping epoch and total parameters. All scores are validation results. A dash means not recorded in the existing handoff; planned rows have no results. Projection is disabled. #6 parameter count is inferred, not printed.

| ID | Tokenizer / embedding | Interaction and pooling | Best val F1 | Loss at best F1 | Best / stopped | Total parameters |
|---|---|---|---|---|---|---|
| #1 | Whitespace/GloVe | Independent additive pooling | 0.82616 | — | 14 / 15 | — |
| #2 | WordPiece/trainable | Independent additive pooling | 0.8208 | 0.3630 | 14 / 15 | — |
| #3A | Whitespace/GloVe | Additive cross + PAD-only additive pool | 0.8285 | 0.3389 | 14 / 15 | 13,209,161 |
| #3B | Whitespace/GloVe | Additive cross + StopMask additive pool | 0.8297 | 0.3383 | 14 / 14 | 13,209,161 |
| #3C | Whitespace/GloVe | Additive cross + PAD-only MeanMax | 0.8332 | 0.3350 | 13 / 14 | 15,174,473 |
| #4A | WordPiece/trainable | Additive cross + PAD-only additive pool | 0.8234 | 0.3791 | 13 / 13 | 14,209,161 |
| #4B | WordPiece/trainable | Additive cross + StopMask additive pool | 0.8273 | 0.3668 | 18 / 18 | 14,209,161 |
| #4C | WordPiece/trainable | Additive cross + PAD-only MeanMax | 0.8249 | 0.3667 | 12 / 12 | 16,174,473 |
| #5A | Whitespace/GloVe | Additive joint + separate PAD-only MeanMax | 0.8388 | 0.3327 | 16 / 17 | 15,174,473 |
| #5B | Whitespace/GloVe | Additive joint + separate StopMask additive pool | 0.8287 | 0.3404 | 14 / 15 | 13,209,161 |
| #5C | Whitespace/GloVe | Additive joint + joint PAD-only MeanMax | 0.8161 | 0.3701 | 14 / 15 | 10,454,857 |
| #6 | WordPiece/trainable | Additive joint + separate PAD-only MeanMax | 0.8266 | 0.3826 | 15 / 15 | 16,174,473 (expected from architecture; count cell skipped) |
| #7A | Whitespace/GloVe | SDPA cross + separate PAD-only MeanMax | 0.8295 | 0.3388 | 12 / 12 | 15,962,953 |
| #7B | Whitespace/GloVe | SDPA cross + separate additive StopMask pool | 0.8321 | 0.3448 | 17 / 17 | 13,997,641 |
| #7C | Whitespace/GloVe | SDPA cross + separate learned-query SDPA StopMask pool | 0.8320 | 0.3474 | 17 / 17 | 15,178,825 |
| #8 | WordPiece/trainable | SDPA cross + separate additive StopMask pool | 0.8270 | 0.3570 | 18 / 19 | 14,997,641 |
| #9A | Whitespace/GloVe | SDPA joint + separate PAD-only MeanMax | 0.8330 | 0.3365 | 14 / 16 | 15,962,953 |
| #9B | Whitespace/GloVe | SDPA joint + separate additive StopMask pool | 0.8323 | 0.3543 | 18 / 18 | 13,997,641 |
| #9C | Whitespace/GloVe | SDPA joint + joint additive StopMask pool | 0.8073 | 0.3841 | 16 / 16 | 11,637,321 |
| #9D | Whitespace/GloVe | SDPA joint + joint 4-query SDPA; PAD-only | Pending | — | — | 15,180,105 (expected) |
| #9E | Whitespace/GloVe | SDPA joint + joint 4-query SDPA; StopMask | Pending | — | — | 15,180,105 (expected) |
| #10 | WordPiece/trainable | Transfer best #9A–E pooling after joint SDPA | Pending | — | — | TBD |

### Supporting metrics

One row per completed experiment. Acc/precision/recall/AUROC/AP refer to the **best-F1 checkpoint**, not the highest value at another epoch. Minimum validation loss and best F1 are separate; parentheses indicate epoch where known. Thresholds are validation-calibrated. Wall time is notebook worker-cell elapsed including setup and finalization, not exact training-only duration or billed Kaggle GPU quota. Dashes are unavailable in the previous consolidated record.

| ID | Acc | Precision | Recall | AUROC | AP | Min val loss (epoch) | Threshold | Initially trainable | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| #1 | — | — | — | — | — | — | — | — | — |
| #2 | — | — | — | — | — | — | — | — | — |
| #3A | — | — | — | — | — | — | — | — | — |
| #3B | — | — | — | — | — | — | — | — | — |
| #3C | 0.8719 | 0.8023 | 0.8667 | 0.9255 | 0.8733 | 0.3242 | 0.360498 | — | 106m 59.9s |
| #4A | 0.8636 | 0.7886 | 0.8614 | 0.9197 | 0.8410 | 0.3599 (8) | 0.623318 | 14,209,161 (expected) | — |
| #4B | 0.8657 | 0.7876 | 0.8712 | 0.9171 | 0.8438 | 0.3554 (13) | 0.6666874289512634 | 14,209,161 | 136m 55.0s |
| #4C | 0.8622 | 0.7767 | 0.8795 | 0.9341 | 0.8799 | 0.3568 (7) | 0.683417 | 16,174,473 | ~78m20s |
| #5A | 0.8766 | 0.8105 | 0.8691 | 0.9172 | 0.8843 | 0.3213 (12) | 0.4285000264644623 | 13,174,473 | 96m 55.6s |
| #5B | 0.8710 | 0.8131 | 0.8448 | 0.9248 | 0.8702 | 0.3293 (10) | 0.3884371519088745 | 11,209,161 | ~93m16s |
| #5C | 0.8588 | 0.7859 | 0.8487 | 0.9201 | 0.8454 | 0.3442 (10) | 0.6276464462280273 | 8,454,857 | ~85m24s |
| #6 | 0.8668 | 0.7955 | 0.8603 | 0.9362 | 0.8849 | 0.3761 (epoch 10) | 0.8106124401092529 | 16,174,473 (expected) | ~117m52s |
| #7A | 0.8692 | 0.7996 | 0.8619 | 0.9264 | 0.8799 | 0.3284 (epoch 7) | 0.41739213466644287 | 13,962,953 | 55m 25.7s |
| #7B | 0.8720 | 0.8067 | 0.8591 | 0.9251 | 0.8689 | 0.3285 (epoch 12) | 0.46413546800613403 | 11,997,641 | 82m 54.4s |
| #7C | 0.8725 | 0.8105 | 0.8546 | 0.9237 | 0.8601 | 0.3306 (12) | 0.3325696885585785 | 13,178,825 | 89m 35.6s |
| #8 | 0.8657 | 0.7884 | 0.8696 | 0.9160 | 0.8279 | 0.3474 (14) | 0.6434613466262817 | 14,997,641 | 133m 56.0s |
| #9A | 0.8738 | 0.8145 | 0.8523 | 0.9219 | 0.8761 | 0.3237 (11) | 0.5127607583999634 | 13,962,953 | 77m 57.0s |
| #9B | 0.8704 | 0.7969 | 0.8710 | 0.9116 | 0.8405 | 0.3316 (13) | 0.2505542039871216 | 11,997,641 | 91m31.4s |
| #9C | 0.8547 | 0.7911 | 0.8242 | 0.9135 | 0.8515 | 0.3573 (11) | 0.5539116263389587 | 9,637,321 | 82m28.9s |

### Interpretation — what the screening establishes

- **Independent to cross:** #1 and #2 are independent learned pooling, not token-to-token self-attention. #3C (0.8332) leads the GloVe cross variants. #2 used an older non-packed encoder, so the #1/#2 comparisons against later models are not isolated interaction comparisons.
- **Direct StopMask comparisons:** #3A→#3B 0.8285→0.8297 (+0.12 pp); #4A→#4B 0.8234→0.8273 (+0.39 pp). Both pairs keep additive pooling and parameter count; #4A uses one GPU and #4B two, so hardware/training strategy confounds that pair. #5A/B, #7A/B, #9A/B change pooling and classifier dimension along with mask; do not call those mask-only tests. #9D/E will directly test StopMask with the same four-query SDPA architecture.
- **Joint attention vs cross:** #5A exceeds #3C by 0.56 pp at equal parameter count, with DDP vs single-GPU caveat. #9A exceeds #7A (matched SDPA/MeanMax) by 0.35 pp at equal count and both dual T4. #9B exceeds #7B by 0.02 pp (matched SDPA/additive StopMask)—effectively a tie, not universal superiority.
- **Bahdanau vs SDPA:** #9A vs #5A loses 0.58 pp but is faster in observed wall time; #9B vs #5B gains 0.36 pp with +788,480 projection parameters. #7A vs #3C loses 0.37 pp but has shorter wall time; single-GPU vs DDP and stopping epoch differ. `need_weights=False` permits optimized SDPA; actual CUDA fused backend, throughput and peak memory are not independently measured. No causal kernel benchmark.
- **Separate vs joint readout:** #5C loses 2.27 pp vs #5A while removing 4,719,616 parameters (31.10%); #9C loses 2.50 pp vs #9B while removing 2,360,320 parameters (16.86%). #9C is also 0.88 pp below #5C with different attention/pooling/mask. Both global single-vector runs underperform their separate references; explicit question-level evidence and capacity may matter. Pooling, pair-feature removal, capacity and (#9B/C) fallback granularity change together. #9D/E test multiple global summaries, not a pure query-count ablation.
- **Learned SDPA pool:** #7C has one shared learned query applied separately to each question and StopMask, F1 0.8320. #7B additive StopMask scores 0.8321, saves 1,181,184 parameters and has lower measured wall time; selected for #8. Both beat #7A by observed F1. #7A has stronger selected AUROC/AP and shortest wall time in #7.
- **WordPiece:** #4B (0.8273) beats #4C by 0.24 pp, #6 by 0.07 pp and #8 by 0.03 pp. #6 improves #4C by 0.17 pp and leads selected AUROC/AP; its export issue is separate from training quality. #8 is effectively tied with #4B by F1 while adding 788,480 parameters. GloVe/WordPiece differences include vocabulary, segmentation, max length, embedding initialization/freeze/dropout; not a tokenization-only ablation.
- **Efficiency and generalization:** #9B removes 1,965,312 parameters (12.31%) vs #9A with only 0.07 pp F1 loss, but lower precision/AUROC/AP, more epochs and longer end-to-end wall time. #9C saves more weights but does not demonstrate a per-epoch speedup. Late validation loss/AUROC/AP degradation despite increasing train F1 warrants regularization/HPO and repeated seeds. Single-run validation F1 selection and calibration do not establish statistical significance or held-out test quality.

### Checkpoint and training-log caveats

| ID | LR reduction epochs (main group) | Significant observations |
|---|---|---|
| #4C | Logged reductions to 1.5e-4, 7.5e-5 | Successful dual-GPU modular pipeline |
| #5A | 12, 15 | Best epoch 16 train F1 0.9754 vs val 0.8388 |
| #5B | 12, 15 | Best epoch 14 train F1 0.9535 |
| #5C | 13 | Best epoch 14 train F1 0.9432; val loss 0.3786 at epoch 15 |
| #6 | 13 | Train F1 0.8924/loss 0.2951 at epoch 15; finite-forward/count preview skipped |
| #7A | 10 | Train F1 0.9426; peak val AUROC 0.9335 (10), AP 0.8861 (9) |
| #7B | 15 | Train F1 0.9626; peak val AUROC 0.9322 (11/12), AP 0.8850 (12) |
| #7C | 14, 17 | Train F1 0.9559; peak val AUROC 0.9314 (11), AP 0.8867 (12) |
| #8 | 9, 13, 17 | Best epoch 18 train F1 0.9303; peak val AUROC 0.9277 (10), AP 0.8730 (8) |
| #9A | 12, 15 | Best epoch 14 train F1 0.9608; peak val AUROC 0.9361, AP 0.8922 (11) |
| #9B | 11, 14, 16 (visible) | Best epoch 18 train F1 0.9767; peak visible AUROC/AP 0.9333/0.8876 (13); **epoch 17 absent** from saved text, epoch 16 F1 0.8310 without save message. Do not reconstruct missing history. |
| #9C | 14 | Best epoch 16 train F1 0.9483 / loss 0.2687 vs val F1 0.8073 / loss 0.3841; peak AUROC/AP 0.9175/0.8675 (11). All 16 epoch blocks visible. |

Early learning (training / validation F1): #5A epoch 1 0.6692/0.7542, epoch 3 0.7801/0.7946; #9A 0.6743/0.7618, 0.7714/0.7963; #9B 0.6748/0.7444, 0.7629/0.7825; #9C 0.5895/0.6992, 0.7327/0.7434. Early F1 alone is not a selection rule.

All saved dual-T4 runs from #4C and later completed training, checkpoint selection and registered-model logging, with #6 ZIP failure recorded separately in Section 6. #4B and later screening runs use native DDP; #3C and #4A are single-GPU references. Do not infer direct CUDA gradient equality, actual CUDA kernel, peak memory, exact throughput or physical ZIP/import checks from displayed progress/export messages.

## 3. Shared model design and masking

### Inputs and encoder

| Setting | Whitespace / GloVe | WordPiece |
|---|---|---|
| Vocabulary | 20,000; PAD 0, UNK 1 | Custom uncased fast tokenizer 30,000; PAD 0, UNK 1 |
| Max sequence length | 50 | 64, no added special tokens |
| Embedding | GloVe 6B 100d, 18,604/20,000 = 93.02% coverage | 100d trained from scratch |
| Embedding dropout | 0 | 0.2 |
| Training | Frozen epochs 1–3, unfreeze start of epoch 4 | Trainable from epoch 1 |
| Data | Competition raw; deterministic stratified 90/10 split, seed 28; three empty rows removed | Prepared CSVs; 404,287 pairs before filtering, one train empty row removed, zero val |
 
Shared 2-layer BiLSTM, hidden 384 per direction (768 total), dropout 0.35, packed nonempty right-padded sequences using true non-PAD length. Optional embedding/LSTM/pool norms and final projection off; residual plus norm after joint/cross attention on. Attention dropout 0, 4 attention heads. Classifier MLP 1024 → 256 → 1, GELU, dropout .4, one logit. Use original data split, train-only vocabulary fitting and both family-specific defaults. Exact cross-family split equivalence must be verified by row IDs.

### Token interaction (before final pooling)

- **Independent:** encode and pool each question separately; no token-to-token attention.
- **Cross:** Q1 queries Q2 keys/values and vice versa, shared attention module. Additive Bahdanau score `v^T tanh(Wq*h_i + Wk*h_j)`; four heads, score dimension 64 and projected values 192/head. For SDPA use `nn.MultiheadAttention(768,4,batch_first=True,dropout=0.0)`, opposite-question K/V, `key_padding_mask=~mask`, `need_weights=False`, padded query outputs zeroed. Residual and norm.
- **Joint:** encode each question before concatenation. Combine H1/H2 and original PAD masks; Q/K/V from same combined tensor [B,100,768] for GloVe or [B,128,768] WordPiece. Apply Bahdanau or SDPA attention, then residual and joint norm; zero padded attention query outputs. Separate pooling splits by actual input lengths using `joint.split([h1.size(1), h2.size(1)], dim=1)`; joint pooling keeps combined tensor. Do not add CLS, segment/position embeddings or FFN or concatenate before BiLSTM without approval. Joint attention is self-attention over both encoded questions, not a full Transformer layer. At max length 50 it computes 10,000 token-pair scores/head vs 5,000 for two cross directions; additive score intermediates can be memory-heavy.

### Final readout and dimensions

With projection off:

| Pool / representation | Output | MLP input |
|---|---|---:|
| Separate additive, or #7C separate one-query SDPA | Two 768d vectors | 3073 |
| Separate MeanMax | Two 1536d vectors | 6145 |
| #5C joint MeanMax | One 1536d vector | 1536 |
| #9C joint additive | One 768d vector | 768 |
| #9D/E joint four-query SDPA | Four 768d vectors | 3072 |

Separate comparison features are `[v1, v2, abs(v1-v2), v1*v2, cosine_similarity]` concatenated. Joint pooling has no separate v1/v2, so removes the explicit comparison features, not the MLP. MeanMax is parameterless: masked mean with count clamped to 1, feature-wise masked max using dtype min and zero for all-masked rows. Learned additive pooling uses four 192d projected values and learned scores with concatenation/output projection to 768. Optional projection/norm input must match pre-projection dimension; an older dormant #3C optional projection mismatch was fixed in #4C. Global readout without question segment embeddings is expected to be swap invariant in eval mode (up to floating-point rounding); separate ordered features are not guaranteed invariant. Test swap behavior rather than asserting it.

### StopMask (only final pooling)

Token-level cross/joint attention and BiLSTM always use PAD-only. Stopwords remain in contextual representations, including NLTK negations. Keep punctuation and UNK eligible. Reject empty encoded questions; all-masked pooling protection does not fix a zero-length packed sequence.

- **Whitespace:** build vocabulary-indexed Boolean lookup from `QuoraTokenizer.build_pooling_mask(set(stopwords.words("english")))`. Force PAD false; clone bool and register persistent `pooling_keep_mask` buffer; validate length equals vocab size. Construct in CPU preview and worker `build_model()`. Default constructor can accept no mask for model/state-dict reload, but trained buffer is authoritative and requires the matching vocabulary. NLTK corpus prepared once in parent; workers read it. No change to dataset or `prepare_data`.
- **WordPiece:** preserve original-word spans and fast-tokenizer offsets; mask every subword of an original stopword, not IDs whose isolated strings appear in a stopword set. Dataset returns position masks `pool_mask1/2` and Trainer/inference forwards them. Persist exact `stopwords.json`. #8 reuses #4B semantics with modular orchestration.
- Fallback to PAD-only when all tokens would be excluded; per question in separate pooling, across both in global pooling. For GloVe:

```python
pool_mask = mask & self.pooling_keep_mask[tokens]
pool_mask = torch.where(
    pool_mask.any(dim=1, keepdim=True), pool_mask, mask
)
pooled = self.pooling(hidden, pool_mask)
```

- #9B split joint context and applies this to each matching q1/q2; #9C concatenates original IDs and PAD masks and calls `self._pool(joint, joint_mask, joint_tokens)` once. Export exact state including mask buffer. #7C uses this same StopMask with SDPA pooling, not with token cross-attention. #9D omits the lookup entirely; #9E uses it with the same multi-query SDPA pool.

## 4. Remaining experiments — implementation contract

### #9D — four-query SDPA global pooling, PAD-only

**Base:** genuine executed #9A `02e-lstm-sdpa-jointattn-glove-split-meanmax-train(1).ipynb` (not earlier stale unsuffixed snapshot). More economical than #9C because it already has no NLTK/StopMask lookup, buffer or initialization. Borrow #7C's learned-query MHA pool and #9C's joint-only readout. Preserve #9A model/data/Trainer/DDP, existing migration/ZIP and preview/build_model. Rename copy list, PathConfig, attention identity and Markdown; clear outputs before publishing.

- `NUM_HEADS=4` (internal attention heads), `NUM_POOL_QUERIES=4` (independent learned full-dimensional vectors).
- `POOL_DIM=PROJECT_DIM if ATTENTION_PROJECTION else LSTM_OUT`; `ENC_DIM=NUM_POOL_QUERIES*POOL_DIM`; `INPUT_FC_DIM=ENC_DIM`; remove Siamese comparison config. Projection remains off. Classifier 3072 → 1024 → 256 → 1.
- Replace `MaskedMeanMaxPool` with:

```python
# worker
class MultiHeadSDPAPooling(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_queries, dropout=0.0):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, num_queries, hidden_dim))
        nn.init.xavier_uniform_(self.query)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )

    def forward(self, hidden, mask):
        query = self.query.expand(hidden.size(0), -1, -1)
        pooled, _ = self.attention(
            query=query, key=hidden, value=hidden,
            key_padding_mask=~mask, need_weights=False
        )
        return pooled
```

- Model constructor: `self.pooling=MultiHeadSDPAPooling(config.LSTM_OUT,config.NUM_HEADS,config.NUM_POOL_QUERIES,config.ATTENTION_DROPOUT)`. Attention norm and optional projection take 768 features per query, not 3072 or 1536: `self.attn_norm=nn.LayerNorm(config.LSTM_OUT)`; projection is Identity unless enabled. Apply optional norm then project per query, return `self.proj(pooled).flatten(1)` in `_pool()`.
- Forward: encode both questions, concatenate contexts and PAD masks; joint SDPA and residual/norm unchanged; remove split and explicit features; `features=self._pool(joint,joint_mask)`; `return self.fc_dims(features).squeeze(-1)`. No stopwords, lookup buffer or mask fallback needed for PAD-only nonempty inputs.
- Queries [1,4,768] expand to [B,4,768]; keys/values [B,100,768]; output [B,4,768] → [B,3072]. These query vectors are distinct from the MHA's four internal heads, learned by backprop and shared across all pairs. There is no guaranteed semantic role per query.
- Expected total **15,180,105**, initially trainable **13,180,105**. Count is calculated, not yet verified by preview. This includes MHA weight/bias matrix, 4 learned queries, per-query 768 norm, unchanged hidden classifier layers.

Exporter classes: TokenConfig, ModelConfig, MultiHeadJointAttention, MultiHeadSDPAPooling, QuoraSiameseClassifier. Replace old MeanMax class/check. Start from #9A's nine launcher checks (Section 5), adding `"Learnable pooling query": "self.query = nn.Parameter("` and `"Joint pooling": "features = self._pool(joint, joint_mask)"` (match actual whitespace) for eleven total. No StopMask checks.

### #9E — identical #9D plus pooling StopMask

Base the new notebook on the actual completed #9D. Retain everything trainable, including the same number of queries, shape, pooling class, 768-wide optional norm/projection and 3072 classifier input. Train a new run from the same initialization procedure/seed, **not** from #9D's trained weights. Introduce only the Whitespace masking approach in Section 3: NLTK, mask builder and buffer, parent preview and worker model mask construction, concatenated q1/q2 token IDs and `_pool(joint,joint_mask,joint_tokens)` with whole-pair fallback. Project/flatten exactly as in #9D. Neither joint attention nor encoder uses StopMask. Add StopMask buffer/fallback worker checks, adapt joint-pool substring. Same expected parameter count as #9D; buffer is not trainable. Match vocabulary, splits, seed, architecture and hyperparameters. Compare both masking variants on F1, accuracy, precision, recall, AUROC, AP, loss/threshold, wall time and MLflow efficiency logs.

### #10 — WordPiece transfer

After both new runs, select highest observed #9 F1 considering efficiency and stability, transfer that pooling/interaction design to the existing WordPiece pipeline (latest #8/#6 reference according to selected variant). Preserve 30k trained tokenizer, max length 64, trainable 100d embedding from initialization, dropout and prepared splits. If StopMask wins, use WordPiece original-span position masks, not a GloVe vocabulary mask. No GloVe unfreeze/rewrap or embedding-specific optimizer group. #4B is still the WordPiece F1 baseline. Do not assume the GloVe winner is optimal for WordPiece, or relabel #10 as completed.

### New canonical paths and identities

| Variant | Notebook basename | Artifact directory (under artifacts/) | ATTENTION_TYPE |
|---|---|---|---|
| #9D | `02e-lstm-sdpa-jointattn-glove-jointpool-sdpa-multiquery-train.ipynb` | `lstm_sdpa_jointattn_glove_jointpool_sdpa_multiquery` | `MultiHead-SDPA-Joint-JointPool-SDPA-MultiQuery` |
| #9E | `02e-lstm-sdpa-jointattn-glove-jointpool-sdpa-multiquery-stopmask-train.ipynb` | `lstm_sdpa_jointattn_glove_jointpool_sdpa_multiquery_stopmask` | `MultiHead-SDPA-Joint-JointPool-SDPA-MultiQuery-StopMask` |

For each set the dynamic MODEL_SCRIPT suffix from the canonical name registry (Section 7) using `f"{NOTEBOOK_PATH.stem.split('-')[0]}"` and distinct suffix. MODEL_TYPE remains LSTM_attention, tokenizer Whitespace, shared MLflow experiment Quora-Question-Pairs/LSTM_attention.

## 5. Reusable training and execution workflow

### Training policy

AdamW 3e-4, weight decay 1e-3; GloVe embedding group 3e-5 (all other parameters 3e-4), BCE with logits label smoothing .05, gradient clipping 1.5, max 50 epochs, ReduceLROnPlateau on validation loss (factor .5, patience 2, relative threshold .01), early stopping on loss (patience 5, min delta 1e-4). Best checkpoint chosen by validation F1. Reload then calibrate threshold from global validation PR curve. Training metric threshold starts .5, uses previous validation threshold afterward. Prototyping mode IS_DETERMINISTIC=False, seed 28, scaler off. Preserve accepted defaults unless explicit changes.

### Native DDP

- SystemConfig.configure reads WORLD_SIZE/RANK/LOCAL_RANK (1/0/0 defaults); set each CUDA device and initialize NCCL with `device_id=cls.DEVICE`. Direct Python for CPU/single GPU; multi-GPU with `torchrun --standalone --nnodes=1 --nproc-per-node=N`. Each rank executes main. Fixed global 128: 2 GPUs → 64 per rank, 4→32; select available count dividing global batch (e.g. 3→2). Fixed local keeps 128 per GPU and increases global. Do not change silently.
- DistributedSampler train (shuffle, seed 28, set_epoch); padded train sampler may duplicate a few items. Disjoint validation `Subset(range(rank,len(dataset),world_size))`; evaluate unwrapped base_model to avoid unequal-count forward synchronization. DDP syncs gradients; never average rank-local F1/AUROC. Global weighted loss/samples via all_reduce, TorchMetrics synchronizes global metrics/PR curve. All ranks make same scheduler/stop decision, barrier before best-checkpoint reload. Rank 0 alone writes/logs/registers. Preserve find_unused_parameters=True for dormant optional LayerNorm weights; destroy process group in finally.
- #4C/#5A and later dual T4 PyTorch 2.8.0+cu126; most GloVe runs have 2,843 train and 316 validation iterations per rank. Log GPU count/type/world size, batch strategy and sizes, steps, samples, wall time, samples/sec, max memory allocated across ranks and GPU-hours (not billed quota). Use actual MLflow summary/DB, not notebook interval, for precise efficiency metrics.

### GloVe unfreeze (one-time DDP rewrap)

Copy pretrained vectors, initially require_grad false on embedding. DDP registers hooks only for trainable parameters at construction; simply toggling a frozen parameter is insufficient. Build AdamW with original embedding parameter in its own group (3e-5), other parameters 3e-4, even while frozen. No filtering by requires_grad. Preserve optimizer/scheduler objects/state.

At zero-based UNFREEZE_EPOCH=3 (start epoch 4), on every rank: if already trainable return; DDP barrier; zero_grad(set_to_none=True); `self.model=self.base_model` to release old wrapper; embedding.requires_grad_(True); `self.model=wrap_model_for_ddp(self.base_model,sys_cfg)`. Single-GPU/CPU just enables gradients. Main drops redundant old wrapper reference via `del model` after creating Trainer, not weights. Rank 0 prints. Prior CPU/Gloo tests and completed dual-T4 runs verify implementation/progression; CUDA cross-rank equality not directly measured. WordPiece trains embedding from the start; no rewrap.

### Reusable modular functions

| Worker-side (top-level cell begins with # worker) | Responsibility |
|---|---|
| initialize_training | Device/rank config, batch, seed, scaler |
| prepare_data | Prepared splits/raw preprocess, tokenizer, datasets, loaders |
| build_model | Construct matching config and mask/embedding if needed; device, DDP wrapper |
| initialize_tracker | Rank-0 config, vocabulary, label mapping, MLflow tracker |
| build_trainer | History, BCE, optimizer and Trainer |
| main | Orchestrate in order, fit, log final URIs and cleanup |

WordPiece #4B original main is monolithic; use the approved modular #4C/#8 pattern, not a return to a procedural launch cell. GloVe builds vocabulary and split identically on every rank; use common split seed 28, rank-specific training seed. DDP initial model sync aligns initial unmatched random embeddings. Keep data model/MLflow interfaces stable. User prefers small targeted changes and reusable functions; do not refactor Trainer unnecessarily.

| Parent-side (no worker marker) | Responsibility |
|---|---|
| generate_worker | Extract code cells whose first non-whitespace line is # worker, append main guard, compile and write temporary script |
| validate_worker | Check required snippets before launch |
| build_launch_command | Choose replicas and command |
| run_worker | Subprocess stdout/progress and propagate nonzero exit |

Rank 0 Trainer `_progress()` emits `@@QQP_PROGRESS@@` + JSON start/update/end, throttled (0.1s) and final batch; parent uses tqdm.notebook widgets. Keep ipywidgets and OMP_NUM_THREADS=1 default if unset. Do not create worker-side widgets or redesign protocol. Use 9A's worker checks: `def _progress(`, `device_id=cls.DEVICE`, `@@QQP_PROGRESS@@`, `class MultiHeadJointAttention(`, `need_weights=False`, pool class name, `def initialize_training(`, `def _unfreeze_embedding(`, `self.model = wrap_model_for_ddp(`. For StopMask check buffer registration substring `'"pooling_keep_mask",'` (multiline safe) and `pool_mask.any(dim=1, keepdim=True)`. Add joint pooling/learnable query checks for new architecture. Checks are source pattern validation, not functional or source-identity proof.

## 6. Kaggle assets, MLflow and delivery

### Assets and environment

| Family | Input dataset | Required assets |
|---|---|---|
| GloVe | `/kaggle/input/datasets/amirmohamadaskari/quera-questions-pairs-whitespace-training-assets` (actual spelling) | Canonical clean notebook, requirements.py, latest shared mlflow-quora-questions-pairs.db; additionally competition train.csv.zip and glove.6B.100d.txt |
| WordPiece | `/kaggle/input/datasets/amirmohamadaskari/quora-question-pairs-wordpiece-training-assets` | Canonical notebook, requirements.py, latest DB, data/processed/train_split.csv and valid_split.csv, five tokenizer files under artifacts/tokenizers/wordpiece_uncased_30k/ |

Copy read-only attached assets into `/kaggle/working/qqp`, chdir before configs. GloVe parent attached_file requires exactly one match, exports QQP_TRAIN_PATH and QQP_GLOVE_PATH; avoid duplicate assets. Keep parent setup outside marked worker cells. Fresh session imports latest DB; existing working DB is reused, not overwritten, so confirm source/current version. The worker, %updatereqs and architecture exporter read the **copied static notebook at NOTEBOOK_PATH**, not live editor. Synchronize exact clean source and attach updated dataset before training; retain genuine executed snapshot separately. A suffix (1)/(2) can be local copy, not another experimental run.

Matched environment known working: torch 2.8.0+cu126, torchvision 0.23.0+cu126, torchaudio 2.8.0. If torchvision extension _HAS_OPS import error (experienced #4C), install matched Torch family together, restart kernel as needed. Historical compatible setup used `%pip install mlflow ipywidgets` and the matching cu126 PyTorch index. NLTK only for StopMask. Verify runtime GPU compatibility (T4; historically P100 had architecture support issue with different wheel). MLflow may strip +cu126 local labels for logged requirements; reproduce CUDA packages explicitly. Generated requirements import scan is not a CUDA reproducibility guarantee.

### Artifact workflow — current policy

1. Run existing parent MLflow migration cell **before training**. Import latest working DB, identify existing experiment, save original Windows and Kaggle root plus experiment ID in `mlflow-path-map.json`, redirect experiment artifact_location. Keep existing cell checks. **User declined separate extra launch-time MLflow guard; do not add it.**
2. Export actual notebook model definitions once, retain correct requirements.py/%updatereqs. Exporter extracts named classes, imports torch/nn/F/inspect/packed RNN, creates token_cfg/model_cfg as required. Exported class names depend on architecture; ensure new pool classes included. Preview parameters/forward; compile generated worker/export; run synthetic forward/backward, nonempty/padded unequal lengths, mask fallback, state-dict roundtrip if possible before GPU launch.
3. Trainer saves local checkpoint and MLflow artifacts and registers model at rank 0. Keep all three existing save mechanisms during training. Log actual history dict, metrics, configs, vocab/tokenizer/label mapping and requirements. For lightweight later inference use existing portable state dict/model architecture without requiring MLflow in deployment; do not remove MLflow models merely to shrink ZIP.
4. Existing final cell restores Windows experiment root and Kaggle-root URIs in runs.artifact_uri, logged_models.artifact_location, model_versions.source and storage_location where columns exist. Ensure original root is expected; use consistent SQLite backup to export DB (original DB basename). Include architecture .py at ZIP root. Use corrected loops from #9A onward:

```python
for file in path_cfg.MLFLOW_DIR.rglob("*"):
    if file.is_file():
        archive.write(file, arcname=file.relative_to(WORK_ROOT).as_posix())

for file in path_cfg.ARTIFACT_DIR.rglob("*"):
    if file.is_file() and file.name != "state_dict.pth":
        archive.write(file, arcname=file.relative_to(WORK_ROOT).as_posix())
```

All MLflow files retained, duplicate local state_dict.pth omitted only in package, **not deleted** from Kaggle. No additional checks/skip logging in ZIP loop requested. Return `/kaggle/working/qqp-transfer.zip`; no temp worker in package. WordPiece use correct model artifact directory/tokenizer; do not delete persistent tokenizer. Download and inspect ZIP, back up local DB, merge new files in correct branches, verify Windows URIs/reload, update asset dataset for subsequent run. Save executed notebook.
5. The local DB/MLflow version must match: historic Windows 3.16.1 vs Kaggle 3.18.0 Alembic mismatch (b7e2c1a4d9f3 vs f4a9b2c7d1e6). #9A auto-upgraded existing Kaggle SQLite from f4a9b2c7d1e6; export succeeded but older local MLflow may not open it. Actual installed Kaggle MLflow version not printed; record before import, pin compatible version, keep pre-upgrade backup and use supported migrations only. Never manually stamp schema. Local historical root C:/Users/98922/Documents/python_scripts/AI/projects/quora-questions-pairs; run artifact path mlruns/Quora-Question-Pairs/LSTM_attention/<run_id>/artifacts/.

### Open artifact issue and verified status

#6 training/registration succeeded; export failed with PATH_MAP_FILE NameError. Parent migration cell 47 had no execution count, worker launch cell 54 ran, final cell 56 failed. Existing working DB reused; actual experiment/run URIs remained Windows, not Kaggle. Do not assume configured MLFLOW_DIR proves actual artifact location. Recovery: preserve session/files, inspect actual DB URIs, resolve local paths and verify run, registered model, checkpoint and architecture; if URI already Windows no Kaggle rewrite is needed. SQLite backup and package existing physical files preserving relative paths; validate ZIP and DB before import. Recovery/import unverified; do not rerun training solely to fix export if files exist.

#4C, #5A/B/C, #7A/B/C, #8 and #9A/B/C saved outputs report successful registration and ZIP export (including restoration). #7A/B/C/#8/#9A/B/C restored 1 run URI, 1 logged-model location, 0 model-version source URIs and 1 storage location. No independent physical ZIP/download/Windows import/model reload verification; #6 recovery may still be missing from latest imported DB. #9B epoch 17 text missing, not a missing-training claim; consult run history. The user rejected a separate migration guard after #6; keep only the original migration cell.

## 7. Source and filename registry

Executed snapshots identify observed results. Canonical clean notebook names below are the ones copied from assets; do not use parenthetical/local snapshot suffixes in PathConfig. Save source and executed outputs separately. Existing registered model versions reported as 1 in #4C and #5A–#9C; run IDs are enough to find metrics in MLflow. Dates are UTC in prior notes.

| ID | Executed source / run label | MLflow run ID | Date / note |
|---|---|---|---|
| #1 | `Corrected MultiHead-Bahdanau-v10` | `ef0dd36d4f7745ae996f1e8709bf7a92` | Historical corrected baseline |
| #2 | `02a-lstm-bahdanau-indepattn-wordpiece-train-kaggle.ipynb` | `32d196f3656d4a059580837ababd38cb` | Historical |
| #3A | `02b-lstm-bahdanau-crossattn-glove-train(8).ipynb` | — | Corrected GloVe |
| #3B | `02b-lstm-bahdanau-crossattn-glove-stopmask-train(3).ipynb` | — | Corrected GloVe |
| #3C | `02b-lstm-bahdanau-crossattn-glove-meanmax-train(4).ipynb` | — | Corrected GloVe; 1 GPU |
| #4A | `02b-lstm-bahdanau-crossattn-wordpiece-additivepool-train(1).ipynb` | `29155b8950634fcd8e5a7a55b58d9524` | 1 T4 |
| #4B | `02b-lstm-bahdanau-crossattn-wordpiece-stopmask-train(4).ipynb` | `a0fc1d0e694d4ab6958cf2730fa93293` | Same run as (3); user-designated reference |
| #4C | `02b-lstm-bahdanau-crossattn-wordpiece-meanmax-train(2).ipynb` | `a88eb61d92df45d68da217ac1c59e04a` | Nov 29 |
| #5A | `02c-lstm-bahdanau-jointattn-glove-split-meanmax-train(1).ipynb` | `cbe71989421c421a97a62339ecd844ca` | Dec 1 |
| #5B | `02c-lstm-bahdanau-jointattn-glove-split-stopmask.ipynb` | `e0e29da29d1341dca1a0d0a7ff97e4ed` | Dec 5 |
| #5C | `02c-lstm-bahdanau-jointattn-glove-jointpool-meanmax-train(1).ipynb` | `f0254b1f46ee46e98f69ebd0178fba2a` | Dec 6 |
| #6 | `02c-lstm-bahdanau-jointattn-wordpiece-split-meanma.ipynb` | `e4d82191720a4f559a6a4a6011855797` | Dec 9; export recovery unverified |
| #7A | `02d-lstm-sdpa-crossattn-glove-meanmax-train(1).ipynb` | `5e565eeca8ea4767b1d25ceeaddc9740` | Dec 11 |
| #7B | `02d-lstm-sdpa-crossattn-glove-stopmask-train(2).ipynb` | `f89940647ff84674b14e5e985962d97e` | Dec 13 |
| #7C | `02d-lstm-sdpa-crossattn-glove-sdpapool-stopmask.ipynb` | `f2ba0fcb3a6545969b84dd6a87d99445` | Dec 15 |
| #8 | `02d-lstm-sdpa-crossattn-wordpiece-stopmask-train(1).ipynb` | `4daac7310c0c4cfdbb0928222fe09bd9` | Dec 20 |
| #9A | `02e-lstm-sdpa-jointattn-glove-split-meanmax-train(1).ipynb` | `3603147e8b2b4160a52c61caff05bbb2` | Dec 21 |
| #9B | `02e-lstm-sdpa-jointattn-glove-split-stopmask-train(1).ipynb` | `a8bcf66ff9c947dfb1915289ff4307ae` | Dec 23 |
| #9C | `02e-lstm-sdpa-jointattn-glove-jointpool-stopmask.ipynb` | `53acb93f8c5b49ca9ea7b9dfab186171` | Dec 24 |

Latest Library source IDs for precise retrieval: #9A `libfile_595373cf6c948191b794d04d45a7f02c`; #9B `libfile_9491b8a250bc819197d93044ad4f8f5f`; #9C `libfile_ef6bed0d6f448191b402a81a352962d6`; #9C clean preflight `libfile_100cb90bd49c8191bf09da5dc9f225d6`. Earlier #5A/#9A unsuffixed uploads contained stale outputs; #9B/C clean preflight notebooks are not additional results. #3C source (6) used as #5A implementation base; reported metrics from genuine (4) snapshot.

### Canonical notebook and architecture names

| ID | Notebook basename | Architecture script |
|---|---|---|
| #1 | `02a-lstm-bahdanau-indepattn-glove-train.ipynb` | Inspect historical source |
| #2 | `02a-lstm-bahdanau-indepattn-wordpiece-train.ipynb` | `02a_model_architecture.py` |
| #3A | `02b-lstm-bahdanau-crossattn-glove-train.ipynb` | `02b_model_architecture.py` |
| #3B | `02b-lstm-bahdanau-crossattn-glove-stopmask-train.ipynb` | `02b_stopmask_model_architecture.py` |
| #3C | `02b-lstm-bahdanau-crossattn-glove-meanmax-train.ipynb` | `02b_meanmax_model_architecture.py` |
| #4A | `02b-lstm-bahdanau-crossattn-wordpiece-additivepool-train.ipynb` | `02b_additivepool_model_architecture.py` |
| #4B | `02b-lstm-bahdanau-crossattn-wordpiece-stopmask-train.ipynb` | `02b_stopmask_model_architecture.py` |
| #4C | `02b-lstm-bahdanau-crossattn-wordpiece-meanmax-train.ipynb` | `02b_meanmax_model_architecture.py` |
| #5A | `02c-lstm-bahdanau-jointattn-glove-split-meanmax-train.ipynb` | `02c_glove_joint_split_meanmax_model_architecture.py` |
| #5B | `02c-lstm-bahdanau-jointattn-glove-split-stopmask-train.ipynb` | `02c_glove_joint_split_stopmask_model_architecture.py` |
| #5C | `02c-lstm-bahdanau-jointattn-glove-jointpool-meanmax-train.ipynb` | `02c_glove_jointpool_meanmax_model_architecture.py` |
| #6 | `02c-lstm-bahdanau-jointattn-wordpiece-split-meanmax-train.ipynb` | `02c_wordpiece_joint_split_meanmax_model_architecture.py` |
| #7A | `02d-lstm-sdpa-crossattn-glove-meanmax-train.ipynb` | `02d_glove_sdpa_cross_meanmax_model_architecture.py` |
| #7B | `02d-lstm-sdpa-crossattn-glove-stopmask-train.ipynb` | `02d_glove_sdpa_cross_stopmask_model_architecture.py` |
| #7C | `02d-lstm-sdpa-crossattn-glove-sdpapool-stopmask-train.ipynb` | `02d_glove_sdpa_cross_sdpapool_stopmask_model_architecture.py` |
| #8 | `02d-lstm-sdpa-crossattn-wordpiece-stopmask-train.ipynb` | `02d_wordpiece_sdpa_cross_stopmask_model_architecture.py` |
| #9A | `02e-lstm-sdpa-jointattn-glove-split-meanmax-train.ipynb` | `02e_glove_joint_split_meanmax_model_architecture.py` |
| #9B | `02e-lstm-sdpa-jointattn-glove-split-stopmask-train.ipynb` | `02e_glove_joint_split_stopmask_model_architecture.py` |
| #9C | `02e-lstm-sdpa-jointattn-glove-jointpool-stopmask-train.ipynb` | `02e_glove_joint_jointpool_stopmask_model_architecture.py` |
| #9D | `02e-lstm-sdpa-jointattn-glove-jointpool-sdpa-multiquery-train.ipynb` | `02e_glove_joint_jointpool_sdpa_multiquery_model_architecture.py` |
| #9E | `02e-lstm-sdpa-jointattn-glove-jointpool-sdpa-multiquery-stopmask-train.ipynb` | `02e_glove_joint_jointpool_sdpa_multiquery_stopmask_model_architecture.py` |
| #10 | Decide after #9A–E | Decide after #9A–E |

Use existing branch-local names; avoid collisions when extracting GloVe and WordPiece scripts to a common directory. New script paths use prefix from `NOTEBOOK_PATH.stem.split('-')[0]` plus distinct suffix. For WordPiece model directories historically `artifacts/models/lstm_...`, for GloVe `artifacts/lstm_...`. Keep shared experiment identity.

### Registered-model names recorded in the previous handoff

| ID | Registered model / run name |
|---|---|
| #4C | `LSTM_attention-MultiHead-Bahdanau-Cross-Pool-MeanMax-Wordpiece-v1` |
| #5A | `LSTM_attention-MultiHead-Bahdanau-Joint-Split-Pool-MeanMax-Whitespace-v1` |
| #5B | `LSTM_attention-MultiHead-Bahdanau-Joint-Split-Pool-StopMask-Whitespace-v1` |
| #5C | `LSTM_attention-MultiHead-Bahdanau-Joint-Pool-MeanMax-Whitespace-v1` |
| #6 | `LSTM_attention-MultiHead-Bahdanau-Joint-Split-Pool-MeanMax-Wordpiece-v1` |
| #7A | `LSTM_attention-MultiHead-SDPA-Cross-Pool-MeanMax-Whitespace-v1` |
| #7B | `LSTM_attention-MultiHead-SDPA-Cross-Pool-StopMask-Whitespace-v1` |
| #7C | `LSTM_attention-MultiHead-SDPA-Cross-SDPAPool-StopMask-Whitespace-v1` |
| #8 | `LSTM_attention-MultiHead-SDPA-Cross-AdditivePool-StopMask-Wordpiece-v1` |
| #9A | `LSTM_attention-MultiHead-SDPA-Joint-Split-Pool-MeanMax-Whitespace-v1` |
| #9B | `LSTM_attention-MultiHead-SDPA-Joint-Split-Pool-StopMask-Whitespace-v1` |
| #9C | `LSTM_attention-MultiHead-SDPA-Joint-JointPool-StopMask-Whitespace-v1` |

## 8. Lessons, Git and next-run checklist

### Lessons that prevent repeat failures

- **GloVe lookup bug in early research:** historical cross/self+cross/ESIM variants checked string words in integer→word idx2word rather than word→ID vocabs; no pretrained vectors loaded, random embeddings initially frozen. Corrected independent v9/v10 0.81552/0.82616 using 93.02% actual vectors; #3A/B/C corrected. Historical bugged runs kept for provenance only.
- **All-masked safety:** finite mask fill alone yields uniform softmax with no valid keys; -inf can give NaN, -1e10 unsafe for float16. Ensure nonempty lengths; pad query outputs zero; StopMask fallback. Packed BiLSTM avoids padding contaminating recurrent states. Earlier config strings sometimes disagreed with actual forward; inspect actual execution.
- **#5A worker marker:** missing # worker on MaskedMeanMaxPool corrected; generate worker from exact attached source. #5B multiline register_buffer pattern false-negative fixed by checking `'"pooling_keep_mask",'`. #7B missing worker class/syntax issues corrected in executed notebook; stale asset mismatch was suspected, not proven.
- **#7C initialization error:** nn.Parameter before nn.Module.__init__ caused both DDP ranks to abort before training. Always call super().__init__ first. The completed one-query SDPA pool works; use it for #9D.
- **#4B/C source/logging:** previous duplicate progress/terminal tqdm/NCCL issues consistent with stale generated worker; exact source and parent widgets resolved. #4C moved to modular helpers; #8 uses this refactor while retaining #4B StopMask. Check generated script compilation and required class definitions before using quota.
- **#6 path-map and DB/schema**: follow Section 6. Do not claim recovery without checking files. Preserve prior metrics/artifacts; old history serialization stored object descriptions rather than actual history, now fixed.

### Git and research direction

User cherry-picked #5A commit `65c2053` from experiment/lstm-attention-whitespace to promote/experiment-5a; PR #1 in a1mohamad/quora-questions-pairs-research promoted its notebook and architecture. Handoff conflict resolved retaining deletion on main. User wanted canonical `LSTM-attention-train.ipynb` and `model_architecture.py` to hold #5A, eliminating duplicate names on main while preserving branch history. Completion of canonical file rename/refactor and error-analysis compatibility not verified. Protect unfinished WordPiece notebook when staging, verify diff, use PR/merge as needed. No Git change requested here.

After #10, select finalists by validation F1 with supporting metrics, fair same-budget HPO/repeats (e.g. 3–5 seeds if affordable), held-out test and error analysis before moving to ESIM or scratch BERT-style encoder/pretrained BERT. Optional future research (not scheduled): independent token-to-token self-attention, self+cross, one-direction cross, stopwords in attention K/V, mean-only pool, scratch word-level embeddings, joint input before BiLSTM, deeper attention, CNN/freeze changes. Historical ESIM was ESIM-inspired, not exact-paper reproduction, and inherited GloVe bug. Resumable training and Accelerate migration deferred.

### Before each remaining run

- [ ] Use actual relevant executed base; apply only approved changes and first Markdown introduction.
- [ ] Confirm canonical copied notebook, current attached DB and dataset, source and export names, family split/vocab, package versions, masks/shape/freeze, rank invariance, no stale outputs.
- [ ] Preview model and parameter counts, run finite forward/backward, unequal nonempty padded lengths, all-stopword fallback for masked variant; check exported class import/state-dict and worker compile.
- [ ] Execute existing URI migration, then launcher. No additional migration guard. Verify rank-0 logs, epoch-4 unfreeze for GloVe and all worker source checks. Save genuine executed notebook.
- [ ] Inspect best-F1 and minimum-loss epochs, supporting metrics and wall time; archive consistently. Keep local checkpoint, omit duplicate only from ZIP. Verify physical export/local DB before relying on it.
- [ ] Update existing registry row and supporting/provenance tables, revise conclusions and roadmap in place, **do not append another duplicate experiment section**. Preserve detailed raw logs in original notebooks/MLflow. Pending results stay pending.

## Appendix — compact historical run inventory

These pre-current results are retained for provenance only. All F1 values are historical validation scores; earlier configurations differ. The corrected v9/v10 independent baselines are valid GloVe-loading references; the eight cross/self+cross/ESIM rows below have the lookup bug. Full artifacts are identifiable by the run IDs in the local MLflow history.

| Historical run | Run ID | Best / total epochs | F1 |
|---|---|---|---:|
| `OneHead-Bahdanau-v1` | `2d484d08a85248e693e67cdf74493652` | 6 / 13 | 0.76769 |
| `OneHead-Bahdanau-v6` | `89a817511b734e1abd735c4f5e3d4050` | 7 / 14 | 0.78093 |
| `MultiHead-Bahdanau-v1` | `f3572bb9feca4f348686372594fcb767` | 7 / 9 | 0.77613 |
| `MultiHead-Bahdanau-v2` | `faef31782a0f4b02b6448aab392a24e5` | 9 / 9 | 0.77527 |
| `MultiHead-Bahdanau-v3` | `08743c6873cf492682be47888737f248` | 9 / 12 | 0.77342 |
| `MultiHead-Bahdanau-v4` | `591e35cbb334420db7303a53d435009c` | 6 / 6 | 0.79996 |
| `MultiHead-Bahdanau-v5` | `868c3da1a9a844ceb8021c71c17c0147` | 8 / 8 | 0.80524 |
| `MultiHead-Bahdanau-v6` | `c3f2f9597fb94be29d8068e86166a519` | 9 / 9 | 0.81312 |
| `MultiHead-Bahdanau-v7` | `3fa2430b031340148fc73b00128aa4ba` | 10 / 10 | 0.81731 |
| `MultiHead-Bahdanau-v8` | `8e6697103ec04066aa25bfde4a4431e9` | 10 / 10 | 0.80641 |
| `MultiHead-CrossAttention-Bahdanau-v1` | `1fdc7ccd9f854ccb961a593faeb7bd96` | 9 / 11 | 0.81238 |
| `MultiHead-CrossAttention-Bahdanau-v2` | `c14abfbd8c044f1299385b7b6982aacb` | 7 / 8 | 0.81061 |
| `MultiHead-CrossAttention-Bahdanau-v3` | `f8eea01e92544e91bd5cd5e34fca6f3c` | 12 / 12 | 0.81156 |
| `Self+CrossAttn-MultiHead-v1` | `dab57bae733545aeb256c1b5e66bfea8` | 10 / 11 | 0.80876 |
| `MultiHead-CrossAttention-Bahdanau-v4` | `0f769eba629540708924aee38d304101` | 10 / 10 | 0.80611 |
| `MultiHead-CrossAttention-Bahdanau-v5` | `5ddfb6d332fc402a915ae39ec54aa4d1` | 11 / 12 | 0.79426 |
| `MultiHead-CrossAttention-Bahdanau-v6` | `7790cb095fe0455d9d9011b9187b2114` | 13 / 13 | 0.79663 |
| `ESIM_Style-MultiHead-CrossAttention-Bahdanau-v1` | `5bfde7c7f40d4620aa9c05a19de695cb` | 10 / 10 | 0.79235 |
| `MultiHead-Bahdanau-v9` | `43315c63c4324b7eab42124068ce4e3a` | 8 / 8 | 0.81552 |
| `MultiHead-Bahdanau-v10` | `ef0dd36d4f7745ae996f1e8709bf7a92` | 14 / 15 | 0.82616 |

Reference documentation: [GloVe](https://nlp.stanford.edu/projects/glove/), [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html), [PyTorch TransformerEncoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html), [ESIM paper](https://aclanthology.org/P17-1152.pdf).
