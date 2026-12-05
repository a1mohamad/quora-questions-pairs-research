# QQP — LSTM–attention experiment handoff

**Updated: 2026-12-01 (v2). Status: #1–#4 screening complete; #5A training in progress (user-reported). #5B and adaptive #5C agreed, not yet trained.**

This consolidated handoff supersedes the older November 22 and November 29 handoffs. It preserves the established research design, important historical lessons and reusable implementation, without retaining obsolete step-by-step debugging or duplicate instructions. Results refer to saved notebook outputs or explicitly identified historical records; no new training was launched for this update.

## 1. Research goal and working principles

Explore how the attention scoring mechanism, location of question interaction and final pooling affect duplicate-question classification, initially with a shared BiLSTM backbone. Maintain controlled comparisons where possible and ultimately compare model families, not just individual runs.

- Use the latest relevant **tokenizer-family notebook** as the starting point. Inspect actual code before changing it; historical config labels and Markdown are not proof of executed behavior.
- Preserve the existing `Trainer`, `TrainingHistory`, `MLflowTracker`, automated architecture/requirements export, per-experiment artifacts and shared MLflow history. The modular refactor introduced in #4C is approved and should be reused; avoid unrelated redesigns.
- Prefer focused changes, concise explanations and reusable functions. Preserve original experiment results and source notebooks. Resumable training and migration to Accelerate remain deferred unless explicitly requested.
- The experiment matrix is a research plan, not permission to automatically launch all remaining runs.

## 2. Current results and provenance

All scores are **validation** scores selected during training, not independent test performance. Best F1 checkpoint and minimum validation loss may occur at different epochs. Loss in the table is the loss at the best-F1 epoch, not minimum loss.

| ID | Tokenizer/embedding | Interaction and final pooling | Best F1 | Loss at best F1 | Best / stopped epoch | Total parameters |
|---|---|---|---:|---:|---|---:|
| #1 | Whitespace/GloVe | Independent additive pooling | 0.82616 | — | 14 / 15 | — |
| #2 | WordPiece/trainable | Independent additive pooling | 0.8208 | 0.3630 | 14 / 15 | — |
| #3A | Whitespace/GloVe | Additive cross + PAD-only additive pool | 0.8285 | 0.3389 | 14 / 15 | 13,209,161 |
| #3B | Whitespace/GloVe | Additive cross + StopMask additive pool | 0.8297 | 0.3383 | 14 / 14 | 13,209,161 |
| #3C | Whitespace/GloVe | Additive cross + PAD-only MeanMax | **0.8332** | 0.3350 | 13 / 14 | 15,174,473 |
| #4A | WordPiece/trainable | Additive cross + PAD-only additive pool | 0.8234 | 0.3791 | 13 / 13 | 14,209,161 |
| #4B | WordPiece/trainable | Additive cross + StopMask additive pool | **0.8273** | 0.3668 | 18 / 18 | 14,209,161 |
| #4C | WordPiece/trainable | Additive cross + PAD-only MeanMax | 0.8249 | 0.3667 | 12 / 12 | 16,174,473 |
| #5A | Whitespace/GloVe | Additive joint + separate PAD-only MeanMax | Pending | — | In progress (reported) | 15,174,473 expected |

**Source snapshots:** #1 corrected v10 historical audit (run `ef0dd36d4f7745ae996f1e8709bf7a92`); #2 `02a-lstm-bahdanau-indepattn-wordpiece-train-kaggle.ipynb` (run `32d196f3656d4a059580837ababd38cb`, F1 independently rechecked in saved output); #3A/B/C executed `02b-lstm-bahdanau-crossattn-glove-train(8).ipynb`, `...-glove-stopmask-train(3).ipynb`, `...-glove-meanmax-train(4).ipynb`; #4A/B/C executed `02b-lstm-bahdanau-crossattn-wordpiece-additivepool-train(1).ipynb`, `...-wordpiece-stopmask-train(3).ipynb`, `...-wordpiece-meanmax-train(2).ipynb`. Parenthesized suffixes are local snapshot identifiers, not canonical filenames. Do not count duplicate copies as independent runs.

### #4 comparison and final #4C result

| Validation metric | #4A | #4B | #4C |
|---|---:|---:|---:|
| F1 at best checkpoint | 0.8234 | **0.8273** | 0.8249 |
| Accuracy | 0.8636 | **0.8657** | 0.8622 |
| Precision | **0.7886** | 0.7876 | 0.7767 |
| Recall | 0.8614 | 0.8712 | **0.8795** |
| AUROC | 0.9197 | 0.9171 | **0.9341** |
| Average precision | 0.8410 | 0.8438 | **0.8799** |
| Calibrated threshold | 0.623318 | 0.666687 | 0.683417 |
| Minimum validation loss (epoch) | 0.3599 (8) | **0.3554 (13)** | 0.3568 (7) |
| Hardware | 1 T4 | 2 T4, DDP | 2 T4, DDP |

#4C executed November 29, 2026, from the latest supplied `(2)` notebook. MLflow run `LSTM_attention-MultiHead-Bahdanau-Cross-Pool-MeanMax-Wordpiece-v1`, ID `a88eb61d92df45d68da217ac1c59e04a`, registered model version 1. Early stopping triggered at epoch 12 (loss patience 5), F1 checkpoint saved at epoch 12, and reloaded checkpoint calibration reproduced F1 0.8249. LR reduced from 3e-4 to 1.5e-4 to 7.5e-5. The notebook printed 16,174,473 total/trainable parameters, 6145 classifier input, finite predictions, and `[128,64]` preview inputs. All five worker validation checks passed. Saved output has no cell errors, contains 25 widget views (12 train/validation pairs plus final validation), and confirms registration, Windows URI restoration and ZIP export.

#4B run ID `a0fc1d0e694d4ab6958cf2730fa93293`; #4A run ID `29155b8950634fcd8e5a7a55b58d9524`. #4C subprocess cell elapsed approximately 78m20s; #4B approximately 2h17m. These are notebook wall-clock intervals including initialization/finalization, not exact logged training time or billed GPU hours. Both used PyTorch 2.8.0+cu126, fixed global batch 128 (64/rank), seed 28 + rank and no gradient scaler. Saved widget output confirms creation, not independent observation of live animation. Physical ZIP contents, Windows import, standalone inference and exact MLflow execution statistics have not been independently checked.

**Interpretation:** #3C is the best observed validation-F1 run overall; #4B is the best WordPiece run. MeanMax wins for GloVe (+0.0047 vs #3A), while StopMask wins for WordPiece (+0.0039 vs #4A; +0.0024 vs #4C). #4C has stronger AUROC/AP and recall than #4B and reaches its best checkpoint in fewer epochs, but has lower F1 and higher parameter count. Neither pooling method is established as universally optimal. Single-run differences this small are uncertain; #4A used one GPU and #4B/C used DDP, and MeanMax increases classifier capacity. Do not treat the results as a strictly isolated pooling effect.

## 3. Complete architecture roadmap and adaptive selection

| Core ID | Tokenization / embeddings | Interaction after independent shared BiLSTM encoding | Status / pool selection |
|---|---|---|---|
| #1 | Word-level + GloVe | Independent additive attention pooling | Completed |
| #2 | Custom WordPiece + trainable embeddings | Independent additive attention pooling | Completed |
| #3 | Word-level + GloVe | Custom additive bidirectional cross-attention | A/B/C completed |
| #4 | WordPiece + trainable embeddings | Custom additive bidirectional cross-attention | A/B/C completed |
| #5 | Word-level + GloVe | Custom additive joint attention | A: separate MeanMax (running); B: joint MeanMax; C: StopMask on preferred A/B representation |
| #6 | WordPiece + trainable embeddings | Custom additive joint attention | Transfer preferred #5 representation and pool as first screen |
| #7 | Word-level + GloVe | PyTorch scaled dot-product bidirectional cross-attention | Two candidate pools, pending |
| #8 | WordPiece + trainable embeddings | PyTorch scaled dot-product bidirectional cross-attention | #7 winner as first screen |
| #9 | Word-level + GloVe | PyTorch scaled dot-product joint attention | Two candidate pools, pending |
| #10 | WordPiece + trainable embeddings | PyTorch scaled dot-product joint attention | #9 winner as first screen |

### Agreed December 1 revision: #5 representation and pooling screening

The user prefers **joint pooling (Approach B)**, but explicitly agreed to test separate pooling first for a controlled comparison with #3C. Joint attention does not require splitting its output; splitting versus retaining one combined representation is now an experimental variable.

| Variant | Representation after the same joint attention | Final pooling | Classifier input (projection off) | Status |
|---|---|---|---:|---|
| #5A (Approach A) | Split at original Q1/Q2 boundary; two vectors with pair comparison features | PAD-only MeanMax | 6145 | Implemented; training started per user |
| #5B (Approach B) | Keep the combined sequence; one vector for the entire question pair, no explicit pair comparison features | PAD-only MeanMax | 1536 | Agreed next |
| #5C | Use preferred representation strategy from #5A/#5B | Learned additive pooling + StopMask | 3073 if A wins; 768 if B wins | Adaptive, pending A/B results |

Decision procedure:
- Compare #3C vs #5A to assess cross vs joint token interaction with matched parameter count, separate MeanMax and pair classifier. DDP versus single-GPU is a remaining training confound.
- Compare #5A vs #5B to assess separate versus joint summarization and classification. #5B removes absolute difference, elementwise product and cosine features and reduces the first FC layer from 6145 to 1536 inputs. With the same remaining widths, that saves 4,719,616 weights (analytical estimate); this is a complete representation/classifier comparison, not a pure pooling-only isolation. If close in quality, consider the smaller model's efficiency rather than automatically selecting the highest single-run F1.
- Test #5C only on the preferred A/B representation, keeping its joint token attention PAD-only. Use #3B's whitespace vocabulary keep mask at final learned pooling, with PAD-only fallback for all-masked pooling. Do not mask stopwords in the joint token-attention keys/values. If B wins, pool over the combined sequence once; if A wins, pool each question separately.
- Compare the two pooling configurations on the chosen representation, considering validation F1, supporting loss/AUROC/AP, parameter count, memory/runtime and uncertainty; transfer the preferred complete configuration to #6 (WordPiece), using position-aligned StopMask if that pool wins. This adaptive screen does not exhaust the factorial combinations or prove a universal winner. The user has not yet selected #5C's representation or #6's exact configuration.

**Budget:** The old plan for #4–#10 was 3+2+1+2+1+2+1 = 12 runs. The agreed #5 revision adds one, giving **3+3+1+2+1+2+1 = 13**. Three #4 runs are complete; **10 runs remain to finish, including #5A currently running (nine not yet started)**, before repeats/HPO. #7/#9 still screen two candidates each; choose them afresh based on evidence, not an automatic reuse of #5's plan. #6/#8/#10 each transfer the preceding preferred configuration as a practical first screen. Revisit close/unexpected results if justified. Preserve the 10 core IDs; variant letters now distinguish representation as well as pooling within #5.

**Overall project stages:** (1) screen LSTM–attention architectures, shortlist roughly 2–4 promising configurations, tune each fairly, compare repeated fixed seeds and evaluate on an untouched test set; (2) ESIM-style models (separate family, distinguish inspired variants from the original); (3) custom BERT-style bidirectional Transformer classifier from scratch with the existing WordPiece tokenizer; (4) fine-tune pretrained Hugging Face BERT with its matching pretrained tokenizer; (5) final comparison of quality, stability, parameter count and train/inference cost. Training a scratch QQP Transformer is not MLM pretraining; no separate MLM phase was agreed. Pretrained BERT and scratch models need different sensible HPO ranges.

## 4. Established architecture and masking decisions

### Family-specific inputs

- **GloVe:** whitespace vocabulary 20,000, max length 50, 100d pretrained GloVe 6B vectors. Corrected loader uses word→ID `tokenizer.vocabs`; #3 reports 18,604/20,000 vectors (93.02%). Preserve the verified preprocessing, split and freeze/unfreeze policy (initially frozen for epochs 1–3, unfreeze at start of epoch 4; inspect actual trainer for embedding LR). Do not use the historical buggy loader.
- **WordPiece:** custom trained uncased 30k tokenizer (`PreTrainedTokenizerFast`), PAD=0, UNK=1, max length 64, no added special tokens in current LSTM input. 100d trainable embeddings from scratch; no GloVe weights or BERT weights. Preserve existing prepared train/validation split CSVs and tokenizer artifacts; do not retrain the tokenizer during architecture screening. Current preprocessing removes empty question rows. #4C reports 404,287 pairs before filtering, one removed train row, zero removed validation rows.
- #3/#4 have shared two-layer packed BiLSTM (384 hidden units/direction, 768 output); lengths are non-PAD counts, right padding, `padding_idx` and `pack_padded_sequence`/`pad_packed_sequence`. All model inputs need at least one valid token; all-masked pooling safeguards do not solve an empty packed sequence. #2 had an older non-packed encoder, so comparisons against it do not isolate interaction alone.

### Meaning of each attention architecture

- **Independent additive pooling (#1/#2):** each question is encoded and compressed independently before pair comparison. Learned token importance is not token-to-token self-attention.
- **Additive cross (#3/#4):** Q1 queries Q2 keys/values and Q2 queries Q1 keys/values, both within one model forward using shared attention weights. Score `v^T tanh(Wq*h_i + Wk*h_j)` produces one score per token pair; softmax over valid source tokens. Four heads, score dimension 64/head, value dimension 192/head, concatenate/project to 768, residual and `cross_norm`. Masks remain PAD-only for recurrence and token interaction; padded query outputs zeroed by the attention module. Both directions do not guarantee swap-invariant predictions (ordered classifier inputs).
- **Joint attention (#5/#6/#9/#10):** concatenate the separately encoded BiLSTM outputs and masks and allow every valid token to attend to both questions. Either split at original boundaries and pool separately (#5A), or retain the combined sequence and pool once (#5B). Both are self-attention over a combined sequence, not independent self-attention blocks. #6 inherits the preferred #5 design; later joint dot-product designs are not yet selected. Do not concatenate *before* BiLSTM or add FFN, segment/position embeddings or a CLS token unless explicitly agreed. Joint attention alone is not a full Transformer layer.
- **PyTorch dot-product (#7–#10):** scaled dot-product scoring, rather than additive/Bahdanau scoring. Latest roadmap specifies PyTorch SDPA; earlier roadmap discussed `nn.MultiheadAttention`. Confirm exact API, mask convention, dropout and head projection policy before implementation. Match surrounding blocks so the comparison concerns scoring and interaction rather than extra Transformer modules. The additive joint score tensor scales quadratically with combined sequence length, so smoke-test memory and speed before a long run.

### Pooling variants (A/B/C in both #3 and #4)

| Variant | Final pooling | Mask | Per-question output / pair input (projection off) |
|---|---|---|---|
| A | Learned multihead additive pooling | PAD-only | 768 / 3073 |
| B | Learned multihead additive pooling | PAD + stopword exclusion | 768 / 3073 |
| C | Dedicated `MaskedMeanMaxPool` | PAD-only | 1536 / 6145 |

StopMask only changes **final learned pooling**; stopwords still influence BiLSTM and cross/joint contextual representations. #3B uses a registered vocabulary-level Boolean keep lookup (`pooling_keep_mask`) built after whitespace vocab creation. #4B uses **original-word-aligned, position-level masks**, with original word spans from regex and NLTK English stopwords plus fast tokenizer offsets on the same text. Exclude every subpiece of an original stopword, not all token IDs whose isolated strings look like stopwords. Keep punctuation and UNK, exclude PAD, and fall back to PAD-only when no eligible token remains. Dataset returns `pool_mask1/2` for WordPiece StopMask; Trainer and inference pass both masks to the model. Save exact `stopwords.json`. NLTK includes negations such as `no` and `not`; this is an ablation, not a universal cleaning rule.

MeanMax uses `valid = mask.unsqueeze(-1)`, masked sum / valid count clamped to 1, and feature-wise max after filling PAD with `torch.finfo(x.dtype).min`. Return zero max for an all-masked row and concatenate mean/max. The pool has no trainable weights. Keep optional normalization at pre-projection width 1536 and `ENC_DIM = PROJECT_DIM if ATTENTION_PROJECTION else 2 * LSTM_OUT` when projection output is `PROJECT_DIM`. The older #3C optional projection had a dormant dimension mismatch; #4C corrects it, with projection disabled in both completed runs. The wider classifier is a capacity confound.

For separate pooling (#1–#4, #5A), pair comparison remains `[v1, v2, abs(v1-v2), v1*v2, cosine_similarity]` → MLP `3073 or 6145 → 1024 → 256 → 1`, GELU, dropout, one logit. Shared defaults in #4: embedding dropout .2, LSTM dropout .35, FC dropout .4, cross-attention dropout 0; optional embedding/LSTM/pooling LayerNorm and final projection off, cross residual/norm on.

### #5A implementation (latest uploaded source, before final marker correction)

Base: `02b-lstm-bahdanau-crossattn-glove-meanmax-train(6).ipynb` (#3C data/model) plus completed #4C modular DDP/Trainer infrastructure. Latest reviewed #5A source: `02c-lstm-bahdanau-jointattn-glove-split-meanmax-train.ipynb`. The uploaded copy contains stale #3C outputs; these are not #5A results. User reports #5A has started training after review; no executed #5A notebook, live run ID, metrics or final artifacts supplied yet.

```text
Q1 [B,50] -> shared GloVe + packed BiLSTM -> H1 [B,50,768]
Q2 [B,50] -> shared GloVe + packed BiLSTM -> H2 [B,50,768]
cat(H1,H2, dim=1) and cat(mask1,mask2, dim=1) -> [B,100,768]
4-head additive joint attention -> residual + joint_norm
split at original H1/H2 lengths -> separate masked MeanMax [B,1536] each
pair features [B,6145] -> 1024 -> 256 -> 1 logit
```

- `AdditiveJointAttentionHead.forward(x, mask)` derives Q/K/V from the same concatenated sequence; `MultiHeadJointAttention` concatenates four 192d contexts and projects to 768. PAD-only key mask; zero padded query outputs. `joint_norm` after residual. `joint.split([h1.size(1), h2.size(1)], dim=1)` preserves boundaries even for unequal lengths. `MaskedMeanMaxPool` and pair comparison unchanged. GloVe `EMB_DP=0.0` (not the WordPiece .2); LSTM dropout .35, FC .4, attention dropout 0; optional projection/norms disabled. Corrected optional `ENC_DIM` formula from #4C is retained.
- Expected parameter count matches #3C: 15,174,473 total; 13,174,473 initially trainable, all trainable after epoch 4. Prior review reported successful local model/export checks, not a completed GPU run. Joint attention has 100×100=10,000 token-pair scores per head versus two 50×50=5,000 for #3C; same weights, twice as many token pairs at matched batch. The `[B,L,L,64]` additive score intermediates can increase GPU memory substantially. Keep batch 128 fixed-global for comparison unless actual memory forces a documented change.
- For #5B, start from the corrected #5A notebook; preserve joint attention and GloVe/DDP pipeline. Remove split and separate pair-feature assembly; apply `_pool(joint, joint_mask)` once and set classifier input to `ENC_DIM=1536` with projection off. Keep hidden widths 1024/256 for the planned comparison. Update `ModelConfig` pair-feature metadata, run/file identity, export paths, Markdown, preview and diagnostics; do not silently reuse #5A checkpoint or introduce segment/position embeddings. Names for #5B/#5C not yet agreed.

## 5. Training and distributed infrastructure to reuse

### Training policy

AdamW LR 3e-4, weight decay 1e-3, BCE with logits label smoothing .05, gradient clipping 1.5, maximum 50 epochs, ReduceLROnPlateau on validation loss (factor .5, patience 2, relative threshold .01), early stopping on loss (patience 5, min delta 1e-4), best checkpoint selected by validation F1. Calibrate threshold using validation PR curve, reload best model and recalibrate. Training metrics in #4C/#5A start at threshold .5 and use the previously selected validation threshold in subsequent epochs (`_update_threshold`); evaluation recalibrates on global validation predictions. Do not confuse minimum loss, best F1 and final epoch. Current #4 prototyping mode `IS_DETERMINISTIC=False`, seed 28, scaler disabled. Preserve existing family-specific settings and report any intentional changes.

### Native DDP design (verified #4B and #4C on two T4s)

- `SystemConfig.configure()` reads WORLD_SIZE/RANK/LOCAL_RANK (defaults 1/0/0), sets device per process and initializes NCCL with `device_id=cls.DEVICE`. CPU or one GPU uses direct Python, not DDP; `torchrun --standalone --nnodes=1 --nproc-per-node=N` for multi-GPU. Each rank runs its own `main()`.
- `LoaderConfig.configure()` supports fixed global and fixed local. Current batch 128 fixed global; 2 GPUs means 64 per replica, 4 means 32. For fixed global choose the largest available GPU count dividing the batch (e.g. 3 available → use 2). Fixed local keeps 128 per GPU and grows global batch. Log both sizes, do not silently change optimizer schedule.
- Train uses `DistributedSampler(shuffle=True, seed=28)` and `set_epoch(epoch)`; a few duplicated train samples can be introduced for divisibility. Validation uses disjoint `Subset(range(rank, len(dataset), world_size))` instead of padded distributed sampling. Each rank evaluates the same trained underlying `base_model` (unwrapped DDP) on its subset, avoiding DDP forward synchronization with unequal validation batch counts.
- DDP synchronizes gradients; no manual gradient averaging. Loss uses global weighted sum and sample count via `all_reduce`; TorchMetrics synchronizes global metric states, including PR curve/threshold. Never average local F1/AUROC. All ranks make the same scheduler/early-stop decisions and reload the rank-0 best checkpoint after barrier. Rank 0 alone logs, saves and registers `base_model` state/model. `find_unused_parameters=True` is retained for disabled optional norms. Always destroy initialized process group in `finally`.
- MLflow records strategy, GPU count/type/world size, available GPUs, batch strategy/sizes, optimizer steps, samples processed, training wall time, samples/sec, max allocated memory across ranks (MiB), GPU-hours (GPU count × elapsed hours, not billed quota). Use actual MLflow summary/DB for values; do not substitute notebook elapsed times. Compare on matched hardware and clarify whether times include validation.

### GloVe freeze/unfreeze under DDP (implemented in #5A)

DDP registers reducer hooks for parameters that require gradients when wrapped. A frozen embedding excluded at construction cannot safely be made trainable simply by toggling `requires_grad` and assuming gradient sync. The agreed #5A solution is a **one-time DDP rewrap**, not manual gradient averaging.

- Initially copy GloVe weights and set `embedding.weight.requires_grad_(False)` as before. `wrap_model_for_ddp(model, sys_cfg)` uses DDP only for multi-GPU and keeps `find_unused_parameters=True` (disabled optional norm parameters). The helper is defined in a marked worker cell before `Trainer`.
- `build_trainer` constructs AdamW with two parameter groups using the **underlying model**: all parameters except `embedding.weight` at 3e-4; the original embedding parameter at 3e-5, even while frozen. No filtering by `requires_grad`. AdamW skips parameters with no gradient. Preserve the optimizer and scheduler, including any LR reductions before unfreezing. Current scheduler is ReduceLROnPlateau; alternative scheduler behavior is not established for both groups.
- `main()` calls `del model` after building the Trainer and before `trainer.fit()`. This drops its redundant reference to the old wrapper; `Trainer.model`, `Trainer.base_model` and the optimizer retain the actual model/parameters. It is not a generic DDP requirement or deletion of model weights.
- At zero-based `UNFREEZE_EPOCH=3` (start of epoch 4), every rank calls `_unfreeze_embedding()`: if already trainable return; DDP barrier, `optimizer.zero_grad(set_to_none=True)`, assign `self.model = self.base_model` to release old wrapper, `embedding.requires_grad_(True)`, reassign `self.model = wrap_model_for_ddp(self.base_model, sys_cfg)`. The underlying parameters and optimizer/scheduler objects are unchanged. Only rank 0 prints. CPU/single GPU simply enables gradients on the same base model.
- Prior #5A review reported successful two-process CPU/Gloo tests of frozen weights, equal gradients and weights after rewrap, preserved optimizer/scheduler and continued training/validation. **CUDA/NCCL behavior at epoch 4, actual embedding synchronization, GPU memory and complete #5A run remain unverified from genuine saved outputs.** Do not represent the previous CPU test as an end-to-end Kaggle result. At completion inspect the epoch-4 unfreezing log and errors; equal weights/gradients require a dedicated check if not already measured. Do not rerun or alter an ongoing successful training solely for new diagnostics.

### Modular implementation (completed and exercised in #4C)

The design is function-based modular decomposition alongside existing OOP classes, not closures or pure functional programming. Keep genuinely reusable parent launcher utilities separate from the model/data-specific worker orchestration.

| Worker-side (`# worker` marker required) | Responsibility |
|---|---|
| `initialize_training(sys_cfg, loader_cfg)` | Device/DDP config, batch config, rank seed, scaler |
| `prepare_data(path_cfg, token_cfg, loader_cfg)` | Read and preprocess prepared splits; tokenizer, datasets, loaders |
| `build_model(tokenizer, model_cfg, sys_cfg)` | Construct model on assigned device, optional DDP wrapper |
| `initialize_tracker(tokenizer, path_cfg, sys_cfg)` | Rank-0 config/label mapping persistence and MLflow tracker |
| `build_trainer(...)` | History, BCE, AdamW, Trainer construction |
| `main()` | Call these helpers in order, fit, rank-0 final URIs, cleanup in finally |

| Parent-side (no `# worker` marker) | Responsibility |
|---|---|
| `generate_worker(notebook_path, worker_path)` | Extract marked code cells, append main guard, compile and write temporary script |
| `validate_worker(worker_path, required_checks)` | Check externally specified source patterns and fail before launch |
| `build_launch_command(worker_path, batch_size, batch_size_strategy)` | Select replicas, return command and replica count |
| `run_worker(command, work_dir, replicas, progress_prefix=...)` | Start subprocess, relay logs, render graphical progress, propagate nonzero exit |

These functions are reusable in later notebooks, but `prepare_data`, model and tracker construction remain QQP-specific; some helpers reference global config. #4C source contains all five worker helpers, `main`, the four parent helpers and a final execution cell. #5A adapts the same pattern for GloVe: `prepare_data` preprocesses raw competition CSV, stratifies at common seed 28 on every rank (not rank-offset seed), builds identical vocabulary on train data, loads GloVe independently and constructs distributed loaders. DDP initial model sync aligns initial weights, including random unmatched vectors. `build_model` takes `embedding`, then calls the wrapper helper; rank-0 `initialize_tracker` saves `vocabs.json`, configs and label mapping. `Trainer.fit` logs `VOCABS_PATH` rather than the WordPiece tokenizer folder. Preserve rank-0 writes. Reuse these functions instead of restoring procedural launch cells. A separate shared module is optional, not implemented.

**Graphical progress:** rank 0's Trainer `_progress()` yields batches and sends `@@QQP_PROGRESS@@` + JSON `start/update/end` events via stdout, throttled by elapsed time (0.1s in the uploaded #5A Trainer) and final batch. Parent `run_worker` reads lines with `Popen`, creates/updates/closes `tqdm.notebook` widgets; other logs printed normally. Keep `ipywidgets` installed, rank-0-only print guards (`getattr(sys_cfg, 'IS_MAIN', True)` for previews), and `OMP_NUM_THREADS=1` default if unset for DDP. Do not revert to terminal tqdm in the worker while using this receiver. #4C imports notebook tqdm in a marked imports cell, but widget creation occurs in parent-side `run_worker`, not in worker training. No graphical-protocol redesign is needed.

## 6. Kaggle, environment, MLflow and artifact workflow

### Assets and source synchronization

| Family | Input dataset and extra files |
|---|---|
| WordPiece | `/kaggle/input/datasets/amirmohamadaskari/quora-question-pairs-wordpiece-training-assets`; notebook sources, `requirements.py`, latest `mlflow-quora-questions-pairs.db`, prepared `data/processed/train_split.csv` and `valid_split.csv`, five tokenizer files under `artifacts/tokenizers/wordpiece_uncased_30k/` |
| GloVe | `/kaggle/input/datasets/amirmohamadaskari/quera-questions-pairs-whitespace-training-assets` (actual historical spelling); notebook sources, `requirements.py`, latest shared DB, plus competition `train.csv.zip` and `glove.6B.100d.txt` from attached inputs |

WordPiece can attach the official QQP competition for association but must train on the prepared splits. GloVe uses the existing 90/10 stratified split (seed 28) from the competition data; verify row IDs before claiming exact cross-family split equivalence. GloVe helper `attached_file` requires exactly one match; avoid duplicate input files. In #5A the parent resolves those attachments and exports `QQP_TRAIN_PATH` and `QQP_GLOVE_PATH` environment variables, inherited by worker processes. `PathConfig.TRAIN_CSV_PATH` and `EMB_PATH` use those variables. Keep setup/DB copy outside marked worker cells.

Copy assets from read-only input into `/kaggle/working/qqp` and `os.chdir(WORK_ROOT)` before configs. Use fresh working directory/DB or verify the copied DB is the latest (existing DB is not automatically overwritten). Parent performs requirements/export, data/model previews and URI migration; worker performs actual training. Keep previews on CPU, not DDP.

**Critical source rule:** `NOTEBOOK_PATH` is the copied static notebook from the assets dataset, not the live editor. Worker extraction, `%updatereqs` and model export read that file. Previous duplicate prints, NCCL warning and stacked tqdm were consistent with a stale worker source; resolved in completed #4B. Publish the exact clean source and attach latest dataset version before training. #4C checks `def _progress(`, `device_id=cls.DEVICE`, `@@QQP_PROGRESS@@`, `class MaskedMeanMaxPool(` and `def initialize_training(` before launch. #5A additionally checks `class MultiHeadJointAttention(`, `def _unfreeze_embedding(` and `self.model = wrap_model_for_ddp(` (eight checks total). The uploaded #5A source was missing `# worker` on `MaskedMeanMaxPool`; this was identified before launch, and the user was instructed to add the marker and clear stale outputs. User now reports training is in progress, but the corrected live source is not supplied; verify the exact published dataset notebook if problems occur. Adapt pool/attention checks for each new model. These substring checks detect known omissions, not full source identity. Clear previous execution outputs before publishing source; genuine executed notebook should be saved separately via Kaggle Save Version.

### Environment lesson

#4C encountered `ImportError: cannot import name '_HAS_OPS' from torchvision.extension` through TorchMetrics' image imports, despite using classification metrics. Exact root cause was not established; inconsistent Torch/TorchVision installations or a stale kernel were plausible. The completed #4C notebook used:

```python
%pip install mlflow ipywidgets
%pip install --upgrade torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

Install matched Torch-family packages together, restart kernel after replacing imports if required, verify versions and GPU support. NLTK needed only for stopword variants. PyTorch 2.8.0+cu126 worked for T4 and historically P100 (sm_60); a different build had lacked P100 support. Do not upgrade blindly. #4C succeeded with the matching install; MLflow warnings about stripping local `+cu126` version labels are environment-reproduction cautions, not training failures. Generated `requirements.txt` import scan is not a substitute for matched CUDA install instructions.

### Canonical naming and export

| ID | Notebook basename (clean source) | Architecture script |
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

Names are branch-local; avoid collisions when extracting GloVe/WordPiece artifacts into a common directory. For new architectures agree on distinct canonical names, `ATTENTION_TYPE`, notebook path/setup copy list, run and artifact directories. Keep `MODEL_TYPE='LSTM_attention'` and `Quora-Question-Pairs/LSTM_attention` shared experiment. #4C artifacts in `artifacts/models/lstm_bahdanau_crossattn_wordpiece_meanmax`; #4B uses `..._stopmask`. GloVe #3/#5A use `ARTIFACT_DIR` for per-run output, WordPiece `MODEL_ARTIFACT_DIR`. #5A uses `artifacts/lstm_bahdanau_jointattn_glove_split_meanmax`, `ATTENTION_TYPE="MultiHead-Bahdanau-Joint-Split-Pool-MeanMax"`. Its automatic architecture export selects `TokenConfig`, `ModelConfig`, `AdditiveJointAttentionHead`, `MultiHeadJointAttention`, `MaskedMeanMaxPool`, `QuoraSiameseClassifier` and creates the config instances; ZIP explicitly includes the script at root. #5B/#5C need separate paths and run names.

Automatic exporter reads notebook class definitions; #4C exports five cells (`ModelConfig`, `AdditiveCrossAttentionHead`, `MultiHeadCrossAttention`, `MaskedMeanMaxPool`, `QuoraSiameseClassifier`), injects imports for torch/nn/F/inspect/packed RNN and creates `model_cfg`. Other variants may need `TokenConfig` and additional classes; inspect dependencies, not just class names. Always add new attention/pool class to exporter, test exported class import/forward and state-dict roundtrip, keep same source as executed worker. Preserve `%updatereqs` and architecture/requirements artifacts.

### MLflow migration and return ZIP

1. Import a backup of the latest shared SQLite DB to working root; look up existing experiment, save Windows/Kaggle path roots in `mlflow-path-map.json`, temporarily redirect experiment artifact location to working `mlruns` root before tracker initialization. Preserve guards for missing/mismatched map state.
2. Training logs genuine configs, metrics, history dictionary, checkpoints, model architecture, requirements and registered model. Use rank 0 for shared artifacts. Do not serialize `TrainingHistory` as an object-description string or fabricate executed notebook outputs. Static source copy is not the genuine executed notebook.
3. Restore original Windows experiment URI and only current-session Kaggle-root URIs in `runs.artifact_uri`, `logged_models.artifact_location`, `model_versions.source` and `model_versions.storage_location` where columns exist. Take consistent SQLite `.backup()`, create `/kaggle/working/qqp-transfer.zip` containing original DB basename, newly generated `mlruns/`, correct model artifact directory and explicit architecture `.py` at ZIP root. Do not include temporary worker or regenerate/delete persistent tokenizer.
4. Download and inspect ZIP, back up local DB, merge new files in correct branch locations without deleting history, verify Windows URIs and update versioned assets dataset for next run. Save genuine executed Kaggle notebook separately; optionally add it to corresponding MLflow run artifacts manually. Do not overwrite another run's notebook/output or treat failed test DBs as authoritative.

Historical Windows MLflow 3.16.1 vs Kaggle 3.18.0 caused Alembic revision mismatch (`b7e2c1a4d9f3` vs `f4a9b2c7d1e6`). Use compatible versions, back up first and use supported migration tooling; never manually stamp schema revision. Local project historical root: `C:/Users/98922/Documents/python_scripts/AI/projects/quora-questions-pairs`; DB `mlflow-quora-questions-pairs.db`, run artifacts `mlruns/Quora-Question-Pairs/LSTM_attention/<run_id>/artifacts/`.

## 7. Historical findings and optional research ideas

Keep these lessons from the earlier architecture audit; they are not current #3/#4 bugs unless independently reproduced.

- Eight old cross/self+cross/ESIM-style runs had a GloVe lookup bug: checking string words in integer→word `idx2word` instead of word→ID vocabulary meant no pretrained vectors loaded, despite GloVe metadata. They initially froze random embeddings. Do not use these as valid pretrained-GloVe benchmarks or controlled random-embedding baselines. Corrected independent v9/v10 achieved F1 0.81552/0.82616 with actual 93.02% coverage; corrected #3A/B/C are the relevant cross models.
- Older cross heads correctly aligned opposite-question keys/values; however, all-masked finite logits produced uniform softmax and all-invalid values. `finfo.min` alone does not solve all-masked softmax, and `-inf` can produce NaNs. `-1e10` is unsafe for float16. Preserve nonempty inputs and define all-masked behavior explicitly. Old un-packed BiLSTMs allowed padding to influence recurrence; masking only later was insufficient.
- Earlier config flags sometimes claimed self-attention or residual settings not executed by forward; inspect actual calls. Historical ESIM implementation is ESIM-inspired (alignment, difference/product, composition BiLSTM, average/max) rather than exact original-paper reproduction, and shares the GloVe bug. Old `training_history.json` serialized object descriptions; log actual history dictionary.
- Optional later ablations (not part of initial 10 IDs): within-question token-to-token self-attention (distinct from independent pooling), self+cross, one-direction cross, stopword masking in attention keys/values, mean-only pool, word-level random embeddings to isolate pretraining, joint input before BiLSTM, attention depth/freeze schedule/CNN. Revisit only when evidence warrants. Do not assume bidirectional shared cross-attention ensures symmetric classifier predictions; test swapping questions and decide explicit policy.

## 8. Fair comparison, preflight and next action

- Use same splits, label semantics, train-only tokenizer/vocab fitting and comparable selection/calibration rules. WordPiece and GloVe change both segmentation and initialization, and lengths differ; report truncation/coverage and verify split comparability. Do not interpret single-run small F1 gaps as statistically conclusive.
- Match backbone, pooling, masks, residual/norm/projection and reasonable hyperparameters where possible. Record parameter and compute differences, seed, best/stopping epoch, loss, accuracy, precision, recall, F1, AUROC, AP, threshold, runtime/throughput and memory. Compare finalists over multiple seeds (e.g. 3–5 if affordable), use fair HPO budgets and reserve independent held-out test evaluation. Validation threshold selection and checkpoint selection are not held-out test results.
- Before new long run: verify family data and actual GloVe coverage/freeze policy; test padded unequal-length forward/backward, masks, nonempty lengths, joint boundaries and valid attention keys, parameter/shape counts, architecture export/state-dict reload, worker source sync and compile. For GloVe DDP specifically validate embedding unfreeze and gradient synchronization; for joint attention assess GPU memory (combined length). Confirm unique paths, matched package versions, rank-0 writes, global validation and consistent ZIP export.
- **Next step:** finish the user-reported #5A run and review the genuine executed notebook (especially epoch-4 unfreeze, checkpoint/threshold, DDP logs and artifact export). Record actual metrics and efficiency from available evidence; then implement and train #5B with combined MeanMax and the smaller classifier. Choose A/B using quality and cost, then implement #5C StopMask only on the selected representation. Do not choose #5C or start #6 prematurely. Keep GloVe-specific data/optimizer handling and the modular DDP infrastructure. Preserve existing #4 results and all previous runs.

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
