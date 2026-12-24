# QQP — LSTM–attention experiment handoff

**Updated: 2026-12-24 (post-#9B; run executed December 23 UTC). Status: #1–#8 and #9A/B complete. #9B achieves F1 0.8323 with 13,997,641 parameters, narrowly behind #9A (0.8330, 15,962,953). #9A remains the best observed SDPA F1 and third overall; #9B is fourth overall and the highest-F1 separate additive StopMask configuration. #5A remains the overall F1 leader (0.8388); #3C remains the cross-attention leader (0.8332); #7B remains the SDPA cross leader (0.8321); #4B remains the WordPiece F1 leader (0.8273); #6 retains the highest selected-checkpoint AUROC (0.9362). #9B registration and notebook-reported ZIP export succeeded. #6 recovery/import and #7A/B/C/#8/#9A/B physical ZIP and Windows imports remain unverified. Next: #9C, joint SDPA + joint additive StopMask. User-approved #9D joint four-query SDPA StopMask follows, then #10 transfers the #9 winner to WordPiece. Three screening runs remain.**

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
| #5A | Whitespace/GloVe | Additive joint + separate PAD-only MeanMax | **0.8388** | 0.3327 | 16 / 17 | 15,174,473 |
| #5B | Whitespace/GloVe | Additive joint + separate StopMask additive pool | 0.8287 | 0.3404 | 14 / 15 | 13,209,161 |
| #5C | Whitespace/GloVe | Additive joint + joint PAD-only MeanMax | 0.8161 | 0.3701 | 14 / 15 | 10,454,857 |
| #6 | WordPiece/trainable | Additive joint + separate PAD-only MeanMax | 0.8266 | 0.3826 | 15 / 15 | 16,174,473 (expected from architecture; count cell skipped) |
| #7A | Whitespace/GloVe | SDPA cross + separate PAD-only MeanMax | 0.8295 | 0.3388 | 12 / 12 | 15,962,953 |
| #7B | Whitespace/GloVe | SDPA cross + separate additive StopMask pool | **0.8321** | 0.3448 | 17 / 17 | 13,997,641 |
| #7C | Whitespace/GloVe | SDPA cross + separate learned-query SDPA StopMask pool | 0.8320 | 0.3474 | 17 / 17 | 15,178,825 |
| #8 | WordPiece/trainable | SDPA cross + separate additive StopMask pool | 0.8270 | 0.3570 | 18 / 19 | 14,997,641 |
| #9A | Whitespace/GloVe | SDPA joint + separate PAD-only MeanMax | **0.8330** | 0.3365 | 14 / 16 | 15,962,953 |
| #9B | Whitespace/GloVe | SDPA joint + separate additive StopMask pool | 0.8323 | 0.3543 | 18 / 18 | 13,997,641 |

**Source snapshots:** #1 corrected v10 historical audit (run `ef0dd36d4f7745ae996f1e8709bf7a92`); #2 `02a-lstm-bahdanau-indepattn-wordpiece-train-kaggle.ipynb` (run `32d196f3656d4a059580837ababd38cb`, F1 independently rechecked in saved output); #3A/B/C executed `02b-lstm-bahdanau-crossattn-glove-train(8).ipynb`, `...-glove-stopmask-train(3).ipynb`, `...-glove-meanmax-train(4).ipynb`; #4A/B/C executed `02b-lstm-bahdanau-crossattn-wordpiece-additivepool-train(1).ipynb`, `...-wordpiece-stopmask-train(3).ipynb`, `...-wordpiece-meanmax-train(2).ipynb`.  #5A executed `02c-lstm-bahdanau-jointattn-glove-split-meanmax-train(1).ipynb` (December 1 run); #5B executed `02c-lstm-bahdanau-jointattn-glove-split-stopmask.ipynb` (December 5 run; canonical worker source retains `-train`); #5C executed `02c-lstm-bahdanau-jointattn-glove-jointpool-meanmax-train(1).ipynb` (December 6 run, reviewed December 9). #6 executed `02c-lstm-bahdanau-jointattn-wordpiece-split-meanma.ipynb` (uploaded December 9; configured clean source is `02c-lstm-bahdanau-jointattn-wordpiece-split-meanmax-train.ipynb`). #7A executed `02d-lstm-sdpa-crossattn-glove-meanmax-train(1).ipynb` (December 11 run, reviewed December 12). #7B executed `02d-lstm-sdpa-crossattn-glove-stopmask-train(2).ipynb` (December 13 UTC, reviewed December 14). #7C executed `02d-lstm-sdpa-crossattn-glove-sdpapool-stopmask.ipynb` (December 15 UTC, reviewed December 20; canonical worker source includes `-train`). #8 executed `02d-lstm-sdpa-crossattn-wordpiece-stopmask-train(1).ipynb` (December 20 UTC, reviewed December 21). #9A executed `02e-lstm-sdpa-jointattn-glove-split-meanmax-train(1).ipynb` (December 21 UTC, reviewed December 22); the earlier unsuffixed uploaded notebook contains stale #5A outputs and is not an independent training result. #9B executed `02e-lstm-sdpa-jointattn-glove-split-stopmask-train(1).ipynb` (December 23 UTC, reviewed December 24); the unsuffixed December 23 attachment was the clean preflight source, not a separate run. The user-designated #4B reference notebook is now `02b-lstm-bahdanau-crossattn-wordpiece-stopmask-train(4).ipynb`, confirmed to contain the same run ID and metrics as the earlier (3) snapshot, not an additional run. Parenthesized suffixes are local snapshot identifiers, not canonical filenames. Do not count duplicate copies as independent runs.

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

**Interpretation:** #5A is now the best observed validation-F1 run overall; #3C remains the best cross-attention run and #4B remains the best WordPiece run by F1, narrowly ahead of completed #8 and #6. MeanMax leads the earlier GloVe pooling comparisons (+0.0047 vs #3A; +0.0101 vs #5B), while StopMask wins for WordPiece (+0.0039 vs #4A; +0.0024 vs #4C). #4C has stronger AUROC/AP and recall than #4B and reaches its best checkpoint in fewer epochs, but has lower F1 and higher parameter count. Neither pooling method is established as universally optimal. Single-run differences this small are uncertain; #4A used one GPU and #4B/C used DDP, and MeanMax increases classifier capacity. Do not treat the results as a strictly isolated pooling effect.

### #5A completed — joint attention result (executed December 1, reviewed December 5)

| Validation metric | #3C cross MeanMax | #5A joint separate MeanMax |
|---|---:|---:|
| F1 at best checkpoint | 0.8332 | **0.8388** |
| Accuracy | 0.8719 | 0.8766 |
| Precision | 0.8023 | 0.8105 |
| Recall | 0.8667 | 0.8691 |
| AUROC | 0.9255 | 0.9172 |
| Average precision | 0.8733 | 0.8843 |
| Loss at best F1 | 0.3350 | 0.3327 |
| Calibrated threshold | 0.360498 | 0.4285000264644623 |
| Best / stopping epoch | 13 / 14 | 16 / 17 |
| Total parameters | 15,174,473 | 15,174,473 |

#5A source: executed `02c-lstm-bahdanau-jointattn-glove-split-meanmax-train(1).ipynb`. Run/model name `LSTM_attention-MultiHead-Bahdanau-Joint-Split-Pool-MeanMax-Whitespace-v1`, run ID `cbe71989421c421a97a62339ecd844ca`, registered version 1. Minimum validation loss 0.3213 at epoch 12; early stop at epoch 17. LR reduced at epochs 12 and 15 (3e-4 → 1.5e-4 → 7.5e-5, with separate embedding group). Best checkpoint reloaded and calibrated F1 reproduced. Epoch 16 train F1 0.9754 vs val 0.8388; watch overfitting in later tuning.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global 128/local 64, seed 28 + rank, scaler off, 2,843 train and 316 validation iterations per rank. Three empty rows removed; 18,604/20,000 GloVe vectors (93.02%). 13,174,473 initially trainable parameters. All eight worker checks passed, including the corrected MeanMax worker marker; logs explicitly confirm epoch-4 unfreezing and DDP rewrap and successful subsequent epochs. No saved cell errors; 35 widget views (17 pairs plus final validation). Model registration, Windows URI restoration and ZIP export reported. Worker launch cell elapsed ~96m56s (includes initialization, training and finalization; not exact training duration or quota). Exact logged throughput, peak memory, GPU-hours, ZIP contents and Windows import not provided. Direct cross-rank embedding-gradient equality was not measured in the saved GPU run; previous CPU/Gloo tests were reported separately.

**Interpretation:** F1 improved by 0.0056 (0.56 percentage points) at the same parameter count. Joint attention is the current leading candidate, not proven universally superior: AUROC at the best-F1 checkpoint decreased, DDP vs single-GPU is a confound, and these are single-run validation selections. Continue the agreed screening before HPO/repeats/test. No new training was run for this handoff update.

### #5B completed — separate StopMask (executed December 5, reviewed December 6)

| Validation metric | #5A separate MeanMax | #5B separate StopMask |
|---|---:|---:|
| F1 at best checkpoint | **0.8388** | 0.8287 |
| Accuracy | 0.8766 | 0.8710 |
| Precision | 0.8105 | 0.8131 |
| Recall | 0.8691 | 0.8448 |
| AUROC | 0.9172 | 0.9248 |
| Average precision | 0.8843 | 0.8702 |
| Loss at best F1 | 0.3327 | 0.3404 |
| Minimum validation loss (epoch) | 0.3213 (12) | 0.3293 (10) |
| Calibrated threshold | 0.4285000264644623 | 0.3884371519088745 |
| Best / stopping epoch | 16 / 17 | 14 / 15 |
| Total parameters | 15,174,473 | 13,209,161 |
| Initially trainable | 13,174,473 | 11,209,161 |

Source: executed `02c-lstm-bahdanau-jointattn-glove-split-stopmask.ipynb`; run/model `LSTM_attention-MultiHead-Bahdanau-Joint-Split-Pool-StopMask-Whitespace-v1`, ID `e0e29da29d1341dca1a0d0a7ff97e4ed`, registered version 1. Best checkpoint calibration reproduced F1 0.8287. Early stop on loss at epoch 15; LR reductions at epochs 12 and 15 (3e-4 → 1.5e-4 → 7.5e-5 for main group). Epoch 14 training F1 0.9535 versus validation 0.8287. Dual T4, PyTorch 2.8.0+cu126, fixed global 128/local 64, scaler off, same training/loader config, Trainer, joint-attention classes, optimizer builder and main as #5A (source cells compared directly). Three empty rows removed; 18,604/20,000 GloVe vectors, 93.02% coverage. All 11 worker checks passed, epoch-4 unfreeze/rewrap logged, 31 widget views (15 pairs plus final validation), no saved cell errors. Registration, Windows URI restoration and ZIP export confirmed by saved output. Launch cell elapsed ~93m16s, including setup/finalization, not exact logged training time or billed quota. ZIP contents, exact efficiency metrics, Windows import and direct cross-rank CUDA gradient equality remain unverified.

**Interpretation:** #5B trails #5A by 0.0101 F1 (1.01 percentage points); recall is 0.0243 lower, despite slightly higher precision and AUROC. It uses 1,965,312 fewer parameters (12.95%). Against matched-size #3B (F1 0.8297), #5B is lower by 0.0010, so joint attention does not improve every pooling configuration. MeanMax is preferred for the next GloVe screen, not proven universally superior. The comparison changes learned pooling, stopword eligibility and classifier capacity together; do not attribute the entire F1 gap to stopwords. Single-run validation and cross-family/hardware confounds still apply.

### #5C completed — joint MeanMax (executed December 6, reviewed December 9)

| Validation metric | #5A separate MeanMax | #5B separate StopMask | #5C joint MeanMax |
|---|---:|---:|---:|
| F1 at best checkpoint | **0.8388** | 0.8287 | 0.8161 |
| Accuracy | 0.8766 | 0.8710 | 0.8588 |
| Precision | 0.8105 | 0.8131 | 0.7859 |
| Recall | 0.8691 | 0.8448 | 0.8487 |
| AUROC | 0.9172 | 0.9248 | 0.9201 |
| Average precision | 0.8843 | 0.8702 | 0.8454 |
| Loss at best F1 | 0.3327 | 0.3404 | 0.3701 |
| Minimum validation loss (epoch) | 0.3213 (12) | 0.3293 (10) | 0.3442 (10) |
| Calibrated threshold | 0.4285000264644623 | 0.3884371519088745 | 0.6276464462280273 |
| Best / stopping epoch | 16 / 17 | 14 / 15 | 14 / 15 |
| Total parameters | 15,174,473 | 13,209,161 | 10,454,857 |
| Initially trainable | 13,174,473 | 11,209,161 | 8,454,857 |
| Worker-cell elapsed time (approx.) | 96m56s | 93m16s | 85m24s |

Source: executed `02c-lstm-bahdanau-jointattn-glove-jointpool-meanmax-train(1).ipynb`; run/model `LSTM_attention-MultiHead-Bahdanau-Joint-Pool-MeanMax-Whitespace-v1`, run ID `f0254b1f46ee46e98f69ebd0178fba2a`, registered version 1. F1 checkpoint at epoch 14 (train F1 0.9432, validation F1 0.8161); reloaded calibration reproduces F1 0.8161. Early stopping at epoch 15, five epochs after minimum loss at epoch 10. Main LR reduced at epoch 13 (3e-4 to 1.5e-4). Validation loss subsequently rose to 0.3786 at epoch 15 while training loss fell to 0.2622: evidence of overfitting despite reduced capacity. #5A had higher validation F1 at every shared epoch 1–15; #5C did not overtake #5A or #5B at any shared epoch.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global 128/local 64, seed 28 + rank, scaler off, 2,843 train and 316 validation iterations per rank. Three empty rows removed; 18,604/20,000 GloVe vectors (93.02%). All nine worker checks passed, including joint-pooling forward call. Saved output confirms epoch-4 unfreezing/rewrap, 31 widget views, no saved cell errors, successful registration, Windows URI restoration and ZIP export. Direct comparison of #5A and #5C source cells confirms identical Trainer, TrainConfig, LoaderConfig, tokenizer, preprocessing, `prepare_data`, `build_trainer`, `main`, additive joint attention classes and MeanMax pool class. ModelConfig changes the attention identity and input-width calculation; classifier forward removes split and comparison features. Actual model preview reports 10,454,857 total and 8,454,857 initially trainable parameters. Worker launch cell ran from 09:59:42 to 11:25:07 UTC on December 6; elapsed time includes initialization and finalization, not exact training duration, throughput or quota. Direct GPU gradient equality, exact MLflow efficiency metrics, physical ZIP contents and Windows import remain unverified. No new training or runtime tests were launched for this handoff update.

**Final #5 interpretation:** #5A wins by 0.0227 F1 (2.27 percentage points) over #5C and by 0.0101 over #5B. #5C reduces total parameters by 4,719,616 (31.10%) but performs worse on F1, accuracy, precision, recall, AP and both loss comparisons versus #5A; AUROC is slightly higher. It is also below the corrected GloVe independent baseline (#1, 0.82616). The compact, evaluation-mode swap-invariant joint representation remains a valid architecture, but is not the preferred accuracy-first configuration from this screen. The shorter worker-cell duration partly reflects fewer epochs; it does not establish a per-step speedup. Joint attention itself is not the failed component: #5A uses the same interaction module and is the overall F1 leader. The result supports retaining separate pooled vectors and explicit comparison features as a complete configuration. It does not isolate whether the main cause is loss of question identity in global pooling, removal of pair features, smaller classifier capacity, or their combination. These are single-run validation results; do not claim statistical significance or that joint pooling is inherently ineffective. No extra hybrid or capacity-matched run is currently authorized; reserve optional ablations for later if useful.

### #6 completed — WordPiece joint attention, separate MeanMax (December 9)

| Validation metric | #4B cross StopMask | #4C cross MeanMax | #5A GloVe joint MeanMax | #6 WordPiece joint MeanMax |
|---|---:|---:|---:|---:|
| F1 at best checkpoint | 0.8273 | 0.8249 | **0.8388** | 0.8266 |
| Accuracy | 0.8657 | 0.8622 | **0.8766** | 0.8668 |
| Precision | 0.7876 | 0.7767 | **0.8105** | 0.7955 |
| Recall | 0.8712 | 0.8795 | 0.8691 | 0.8603 |
| AUROC | 0.9171 | 0.9341 | 0.9172 | **0.9362** |
| Average precision | 0.8438 | 0.8799 | 0.8843 | **0.8849** |
| Loss at best F1 | 0.3668 | 0.3667 | 0.3327 | 0.3826 |
| Minimum validation loss | 0.3554 | 0.3568 | 0.3213 | 0.3761 (epoch 10) |
| Calibrated threshold | 0.666687 | 0.683417 | 0.428500 | 0.8106124401092529 |
| Best / stopping epoch | 18 / 18 | 12 / 12 | 16 / 17 | 15 / 15 |

**Provenance:** executed notebook `02c-lstm-bahdanau-jointattn-wordpiece-split-meanma.ipynb`; run ID `e4d82191720a4f559a6a4a6011855797`, run/model `LSTM_attention-MultiHead-Bahdanau-Joint-Split-Pool-MeanMax-Wordpiece-v1`, registered version 1. Best epoch 15, loss-based early stopping at epoch 15, LR reduced at epoch 13 (3e-4 to 1.5e-4); reloaded-checkpoint threshold calibration reproduced F1 0.8266, precision 0.7955 and recall 0.8603. Epoch-15 training F1 0.8924, training loss 0.2951. Minimum validation loss and best F1 are separate observations.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global batch 128/local 64, seed 28 + rank, scaler off. Custom tokenizer 30,000 IDs, max length 64, PAD 0, UNK 1; removed one empty training row and zero validation rows. All seven worker checks passed: graphical progress, NCCL device, progress messages, joint attention, separate pooling, MeanMax and modular main. Model preview printed the expected four-head joint attention and 6145-input classifier; the separate finite-forward and parameter-count preview cells were not executed. Parameter count 16,174,473 is the expected count from matching #4C dimensions, not a printed runtime measurement. Architecture exporter reported five cells exported. Worker cell wall time ~117m52s (12:34:51–14:32:43 UTC; includes setup and finalization), 31 saved widget views. Exact logged GPU-hours, memory and throughput are not supplied.

**Interpretation:** #6 improves F1 over matched WordPiece #4C by 0.0017 (+0.17 percentage points), with higher precision and lower recall, higher AUROC/AP and higher validation loss. It trails #4B by 0.0007 (0.07 pp) and #5A by 0.0122 (1.22 pp). #4B remains the WordPiece F1 leader; #5A remains overall F1 leader. #6 has the highest AUROC at the selected F1 checkpoint among the current screening runs, not necessarily every historical epoch/run. These are single-run differences, not statistical proof; #5A versus #6 additionally changes tokenization, sequence length, embedding initialization/freeze policy and embedding dropout. Do not select solely on AUROC or assume a higher calibrated threshold is inherently better. Joint MeanMax remains a useful candidate for later repeated-seed/HPO comparison.

**Artifact status:** training and registration completed, but the original final export cell raised `NameError: name 'PATH_MAP_FILE' is not defined`. See Section 6 for verified cause and recovery/preflight. Physical artifact recovery, ZIP download and Windows import are not yet confirmed. No new training is required merely to address this export error if the files remain available.

### #7A completed — PyTorch SDPA cross-attention, MeanMax (December 11; reviewed December 12)

| Validation metric | #3C additive cross MeanMax | #5A additive joint MeanMax | #7A SDPA cross MeanMax |
|---|---:|---:|---:|
| F1 at best checkpoint | 0.8332 | **0.8388** | 0.8295 |
| Accuracy | 0.8719 | **0.8766** | 0.8692 |
| Precision | 0.8023 | **0.8105** | 0.7996 |
| Recall | 0.8667 | **0.8691** | 0.8619 |
| AUROC | 0.9255 | 0.9172 | **0.9264** |
| Average precision | 0.8733 | **0.8843** | 0.8799 |
| Loss at best F1 | 0.3350 | **0.3327** | 0.3388 |
| Minimum validation loss | 0.3242 | **0.3213** | 0.3284 (epoch 7) |
| Calibrated threshold | 0.360498 | 0.428500 | 0.41739213466644287 |
| Best / stopping epoch | 13 / 14 | 16 / 17 | 12 / 12 |
| Total parameters | 15,174,473 | 15,174,473 | 15,962,953 |
| Worker-cell elapsed time | 106m 59.9s | 96m 55.6s | 55m 25.7s |
| Elapsed time / completed epoch (rough proxy) | 7.64 min | 5.70 min | 4.62 min |

**Provenance:** executed `02d-lstm-sdpa-crossattn-glove-meanmax-train(1).ipynb`; run ID `5e565eeca8ea4767b1d25ceeaddc9740`, run/model `LSTM_attention-MultiHead-SDPA-Cross-Pool-MeanMax-Whitespace-v1`, registered model version 1. Best epoch 12, early stop epoch 12 (loss patience 5 after epoch 7); one scheduler reduction at epoch 10 (3e-4 to 1.5e-4). Reloaded best-checkpoint calibration reproduced F1 0.8295, precision 0.7996, recall 0.8619; threshold printed as 0.4174. Train F1 at epoch 12 was 0.9426, loss 0.2750. AUROC at epoch 11 was 0.9328 and at epoch 10 was 0.9335 (highest logged validation AUROC); neither belongs to the selected epoch-12 F1 checkpoint. Best-checkpoint AUROC is 0.9264. Highest logged AP 0.8861 at epoch 9 is also distinct from selected-checkpoint AP 0.8799.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global batch 128/local 64, seed 28 + rank, scaler off; 2,843 train and 316 validation iterations per rank. Three empty rows removed; 18,604/20,000 pretrained vectors loaded (93.02%). Preview reports 15,962,953 total and 13,962,953 initially trainable parameters; finite two-example logits and five exported architecture cells. All nine worker substring checks passed; epoch-4 GloVe unfreezing and DDP rebuild are explicitly logged. Worker-cell timing 16:58:24.820713–17:53:50.476123 UTC on December 11, 2026 (55m25.7s), 25 saved widget views, no saved cell errors. This is wall-clock time including initialization/finalization, not exact logged training duration or billed quota. Exact throughput, peak GPU memory, actual CUDA SDPA kernel/backend and cross-rank gradient equality are not independently measured here.

**Interpretation:** #7A trails #3C by 0.0037 F1 (0.37 pp) and #5A by 0.0093 (0.93 pp), but slightly improves AUROC and AP over #3C at the selected checkpoint. It adds 788,480 parameters (+5.20%) through different Q/K/V projection dimensions/biases. End-to-end worker-cell time is about 48.2% lower than #3C and 42.8% lower than #5A. The rough elapsed-time-per-epoch proxy is also lower, about 39.6% vs #3C and 19.0% vs #5A. These comparisons are not a controlled kernel benchmark: #3C uses single-GPU training, #5A/#7A use DDP, interaction type and stopping epochs differ, and hardware utilization/throughput and memory are not measured. `need_weights=False` enables optimized SDPA paths where supported, but no particular fused kernel was verified. The #7A result is a promising quality/cost trade-off, not proof that dot-product scoring alone caused the speedup or that it outperforms Bahdanau. #5A remains overall F1 leader; #3C remains cross-attention F1 leader. Keep #7A for potential later repeated-seed/HPO screening.

**Artifact status:** migration executed (cell 49), actual experiment/run URIs point to Kaggle, model version 1 registered, and cell 65 reports restoration of 1 run URI, 1 logged-model location, 0 model-version source URIs and 1 model-version storage location, followed by `/kaggle/working/qqp-transfer.zip`. Unlike #6, there is no saved export error. The physical ZIP, its contents, downloaded DB and Windows import have not been independently inspected. The uploaded executed notebook does **not** contain the separately discussed launch-time migration guard; its migration cell ran correctly this time. The completed #7B, #7C, #8 and #9A also omitted it; user explicitly declined the extra launch-time guard for future runs. Keep the existing migration cell. The stale joint-attention residual comment was corrected in #7C. #7A succeeding does not confirm #6 recovery or its presence in the imported database.

### #7B completed — PyTorch SDPA cross-attention, additive StopMask pooling (December 13; reviewed December 14)

| Validation metric | #7A MeanMax | #7B Additive StopMask |
|---|---:|---:|
| F1 at best checkpoint | 0.8295 | **0.8321** |
| Accuracy | 0.8692 | **0.8720** |
| Precision | 0.7996 | **0.8067** |
| Recall | **0.8619** | 0.8591 |
| AUROC | **0.9264** | 0.9251 |
| Average precision | **0.8799** | 0.8689 |
| Loss at best F1 | **0.3388** | 0.3448 |
| Minimum validation loss | 0.3284 (epoch 7) | 0.3285 (epoch 12) |
| Calibrated threshold | 0.41739213466644287 | 0.46413546800613403 |
| Best / stopping epoch | 12 / 12 | 17 / 17 |
| Total parameters | 15,962,953 | 13,997,641 |
| Initially trainable parameters | 13,962,953 | 11,997,641 |
| Worker-cell elapsed time | 55m 25.7s | 82m 54.4s |
| Elapsed time / completed epoch (rough proxy) | 4.62 min | 4.88 min |

**Provenance:** executed `02d-lstm-sdpa-crossattn-glove-stopmask-train(2).ipynb`, zero-based worker cell 66, run ID `f89940647ff84674b14e5e985962d97e`, run/model `LSTM_attention-MultiHead-SDPA-Cross-Pool-StopMask-Whitespace-v1`, registered model version 1. Best epoch 17; early stopping at epoch 17 after five epochs without sufficient improvement from epoch 12 (min loss 0.3285). Scheduler reduced LR from 3e-4 to 1.5e-4 at epoch 15. Final checkpoint recalibration reproduced F1 0.8321, precision 0.8067, recall 0.8591 and threshold 0.4641 (rounded). At epoch 17 training loss was 0.2497 and training F1 0.9626; the widening train/validation gap after epoch 12 indicates overfitting despite continued improvement in selected F1. Peak validation AUROC 0.9322 at epochs 11/12 and AP 0.8850 at epoch 12 are not the metrics at the selected checkpoint.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global batch 128/local 64, seed 28 + rank, scaler off; 2,843 training and 316 validation iterations per rank. Three empty rows removed; 18,604/20,000 GloVe vectors loaded (93.02%). Both parameter counts are printed in cell 48. All 11 worker substring checks passed; epoch-4 GloVe unfreezing and DDP rebuild are logged. Worker-cell timing 09:37:17.475965–11:00:11.837392 UTC on December 13 (82m54.4s), 35 saved widget views, no saved cell errors. This elapsed time includes initialization and finalization; it is not exact training duration or billed quota. Peak GPU memory, actual CUDA SDPA backend, exact throughput and cross-rank gradient equality are not measured here.

**Interpretation:** #7B improves F1 by 0.0026 (0.26 percentage points) vs #7A and 0.0024 vs #3B (F1 0.8297), while trailing #3C by 0.0011 and #5A by 0.0067. It ranks third overall by observed F1. It removes 1,965,312 parameters (12.31%) compared with #7A; learned pooling adds weights, but the classifier input falls from 6145 to 3073. Precision improves while recall, AUROC and AP decrease slightly compared with #7A. Total worker-cell time rises ~49.6% (17 vs 12 epochs); the rough per-epoch proxy is ~5.6% slower. Compared with #3B, #7B has 788,480 more parameters due to the cross-attention projection design. Do not isolate a stopword effect from this comparison: both pooling type and classifier width change between #7A/B. Single-run differences and selection on validation data do not establish statistical superiority. #7C subsequently completed that comparison at the same classifier width (see next section).

**Implementation audit:** Comparing AST definitions in `# worker` cells of executed #7A/B shows changes only to PathConfig, ModelConfig, QuoraTokenizer, QuoraSiameseClassifier and build_model, plus replacing MaskedMeanMaxPool with AdditivePoolingHead and MultiHeadAdditivePooling. Trainer, cross-attention, optimizer and distributed helpers match. GloVe vocabulary-based `build_pooling_mask` excludes PAD and English NLTK stopword IDs; it is a persistent model buffer. Cross-attention remains PAD-only. Final `_pool` intersects token-validity and keep masks, then falls back to original valid tokens if all would be excluded. Pooling uses four heads, projected values of 192 features/head, nonlinear additive scoring, concatenation and output projection to 768. Separate Q1/Q2 representations and all pair features remain. The earlier failed #7B attempt had a missing `# worker` marker and a reported syntax error from the Kaggle-generated script; the completed notebook marks both pooling classes and includes the mask in the preview and worker model constructors. Source/attached asset mismatch was suspected, not independently proven.

**Artifact status:** migration ran in cell 51; actual experiment and run artifact URIs point to Kaggle. Exporter in cell 45 reports six architecture cells exported. Registration succeeded. Cell 67 reports restoration of 1 run URI, 1 logged-model location, 0 model-version source URIs and 1 model-version storage location, followed by `/kaggle/working/qqp-transfer.zip`. The ZIP itself and Windows import remain unverified. The executed launch cell 66 still does NOT contain the proposed MLflow preflight guard; successful export does not establish that it exists. The #7C, #8 and #9A runs also omitted the extra guard; user declined it. Synchronize uploaded source and use the latest recovered DB. The stale ModelConfig comment was corrected in #7C.

### #7C completed — PyTorch SDPA cross-attention, learned-query SDPA StopMask pooling (December 15; reviewed December 20)

| Validation metric | #7A MeanMax | #7B Additive StopMask | #7C SDPA StopMask |
|---|---:|---:|---:|
| F1 at best checkpoint | 0.8295 | **0.8321** | 0.8320 |
| Accuracy | 0.8692 | 0.8720 | **0.8725** |
| Precision | 0.7996 | 0.8067 | **0.8105** |
| Recall | **0.8619** | 0.8591 | 0.8546 |
| AUROC | **0.9264** | 0.9251 | 0.9237 |
| Average precision | **0.8799** | 0.8689 | 0.8601 |
| Loss at best F1 | **0.3388** | 0.3448 | 0.3474 |
| Minimum validation loss (epoch) | 0.3284 (7) | 0.3285 (12) | 0.3306 (12) |
| Calibrated threshold | 0.41739213466644287 | 0.46413546800613403 | 0.3325696885585785 |
| Best / stopping epoch | 12 / 12 | 17 / 17 | 17 / 17 |
| Total parameters | 15,962,953 | 13,997,641 | 15,178,825 |
| Initially trainable parameters | 13,962,953 | 11,997,641 | 13,178,825 |
| Worker-cell elapsed time | 55m 25.7s | 82m 54.4s | 89m 35.6s |
| Elapsed time / completed epoch (rough proxy) | 4.62 min | 4.88 min | 5.27 min |

**Provenance:** executed `02d-lstm-sdpa-crossattn-glove-sdpapool-stopmask.ipynb`, worker cell 65 (zero-based), run ID `f2ba0fcb3a6545969b84dd6a87d99445`, run/model `LSTM_attention-MultiHead-SDPA-Cross-SDPAPool-StopMask-Whitespace-v1`, registered model version 1. Best epoch 17; early stopping at epoch 17 (loss patience 5 after epoch 12). LR reductions at epochs 14 and 17 (3e-4 to 1.5e-4 to 7.5e-5). Reloaded best-checkpoint calibration reproduced F1 0.8320, precision 0.8105 and recall 0.8546; threshold printed 0.3326. At epoch 17 train F1 0.9559 and loss 0.2516 vs validation F1 0.8320 and loss 0.3474, indicating a generalization gap. Peak logged AUROC 0.9314 at epoch 11 and AP 0.8867 at epoch 12 are distinct from selected-checkpoint metrics.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global batch 128/local 64, seed 28 + rank, scaler off, 2,843 training and 316 validation iterations per rank. Three empty rows removed; 18,604/20,000 GloVe vectors (93.02%). Preview printed the expected parameter counts, 3073-wide classifier input and finite two-example logits. All 12 worker substring checks passed; epoch-4 GloVe unfreezing and DDP rebuild are logged. Worker-cell timing 14:00:49.066556–15:30:24.678942 UTC on December 15 (89m35.6s); 35 saved widget views, no saved cell errors. Elapsed time includes initialization and finalization; it is not exact training duration or billed GPU hours. Peak memory, exact throughput, CUDA SDPA backend and direct cross-rank gradient equality remain unmeasured.

**Implementation audit:** Comparing AST definitions in the executed #7B and #7C `# worker` cells shows changes only to PathConfig, ModelConfig and QuoraSiameseClassifier; AdditivePoolingHead/MultiHeadAdditivePooling were replaced by MultiHeadSDPAPooling. The classifier differs only in the pooling constructor; mask, fallback, pair features, cross-attention, tokenizer, Trainer, optimizer and DDP helpers match. ModelConfig changes only run identity and a residual comment. The shared learnable query has shape (1, 1, 768), Xavier-uniform initialization, batch expansion and standard MHA Q/K/V projections into four 192-dimensional heads; keys/values are the contextualized tokens and `key_padding_mask=~mask`, `need_weights=False`. Squeezing the query dimension yields a separate 768d vector per question, pair classifier width 3073. Earlier failed #7C attempt assigned `nn.Parameter` before `nn.Module.__init__`, aborting both ranks before training. The completed notebook has `super().__init__()` before parameter/layer registration and the successful run confirms this issue did not recur.

**Interpretation:** #7C trails #7B by only 0.0001 F1 (0.01 percentage points), improves slightly in accuracy and precision, and decreases recall, AUROC and AP at the chosen F1 checkpoint. It adds 1,181,184 parameters (8.44%) and takes ~8.1% longer in worker-cell wall time, with the same 17 epochs. Both learned StopMask configurations outperform #7A by observed F1, but #7A remains fastest and leads selected AUROC/AP within #7. #7C trails #3C by 0.0012 and #5A by 0.0068. The #7B/C comparison controls pooling mask and classifier width, but is not parameter-matched and uses single-run validation selection. The tiny F1 difference is effectively a tie, not evidence that additive scoring is statistically superior. The #7B configuration was selected for #8 because it is marginally ahead by F1, has fewer parameters and is faster than #7C; retain #7C as an alternative for future repeats if warranted. #5A remains the overall observed F1 winner and #3C remains the cross-attention F1 leader.

**Artifact status:** migration ran in cell 50; experiment and actual run URIs point to Kaggle. Exporter in cell 44 reports five architecture cells exported. Registration succeeded. Cell 66 reports restoration of 1 run URI, 1 logged-model location, 0 model-version source URIs and 1 model-version storage location, followed by `/kaggle/working/qqp-transfer.zip`. ZIP contents/download and Windows import remain unverified. Launch cell 65 lacks the proposed parent-side MLflow preflight guard despite successful migration/export. The subsequent #8 and #9A runs also omitted this guard; user declined it. Verify the latest DB includes #6 recovery and previous runs. No new training was launched for this handoff update.

### #8 completed — WordPiece SDPA cross-attention, additive StopMask (December 20; reviewed December 21)

| Validation metric | #4B WordPiece Bahdanau cross + StopMask | #7B GloVe SDPA cross + StopMask | #8 WordPiece SDPA cross + StopMask |
|---|---:|---:|---:|
| F1 at best checkpoint | 0.8273 | **0.8321** | 0.8270 |
| Accuracy | 0.8657 | **0.8720** | 0.8657 |
| Precision | 0.7876 | **0.8067** | 0.7884 |
| Recall | **0.8712** | 0.8591 | 0.8696 |
| AUROC | 0.9171 | **0.9251** | 0.9160 |
| Average precision | 0.8438 | **0.8689** | 0.8279 |
| Loss at best F1 | 0.3668 | 0.3448 | 0.3570 |
| Minimum validation loss (epoch) | 0.3554 (13) | 0.3285 (12) | 0.3474 (14) |
| Calibrated threshold | 0.6666874289512634 | 0.46413546800613403 | 0.6434613466262817 |
| Best / stopping epoch | 18 / 18 | 17 / 17 | 18 / 19 |
| Total parameters | 14,209,161 | 13,997,641 | 14,997,641 |
| Initially trainable parameters | 14,209,161 | 11,997,641 | 14,997,641 |
| Worker-cell elapsed time | 136m 55.0s | 82m 54.4s | 133m 56.0s |
| Elapsed time / completed epoch (rough proxy) | 7.61 min | 4.88 min | 7.05 min |

**Provenance:** executed `02d-lstm-sdpa-crossattn-wordpiece-stopmask-train(1).ipynb`, zero-based worker cell 62, run ID `4daac7310c0c4cfdbb0928222fe09bd9`, run/model `LSTM_attention-MultiHead-SDPA-Cross-AdditivePool-StopMask-Wordpiece-v1`, registered model version 1. Best epoch 18 (F1 0.8270), early stop epoch 19 based on validation loss (patience 5 after epoch 14). LR reductions at epochs 9, 13 and 17 (3e-4 to 1.5e-4 to 7.5e-5 to 3.75e-5; printed values are rounded). Reloaded best-checkpoint calibration reproduced F1 0.8270, precision 0.7884, recall 0.8696 and rounded threshold 0.6435. At epoch 18 training loss 0.2881 and train F1 0.9303 vs validation loss 0.3570 and F1 0.8270. Peak logged AUROC 0.9277 at epoch 10 and AP 0.8730 at epoch 8 are distinct from the selected checkpoint; deterioration in AUROC/AP while train F1 rises is an overfitting warning, not proof of a statistically significant difference.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global batch 128/local 64, seed 28 + rank, scaler off; 2,843 training and 316 validation iterations per rank. Prepared WordPiece splits contain 404,287 pairs before filtering; one removed train row and zero removed validation rows. Vocabulary 30,000, PAD=0, UNK=1, max length 64. Preview confirms [128,64] questions and masks, finite two-example logits, 3073 classifier width, and 14,997,641 total and initially trainable parameters. All nine worker substring checks passed. Worker-cell timing 10:47:05.859325–13:01:01.886724 UTC on December 20 (133m56.0s); 39 saved widget views (19 pairs plus final validation), no saved cell errors. Elapsed time includes initialization and finalization, not exact logged training duration or billed quota. Exact throughput, peak memory and actual CUDA SDPA kernel/backend were not measured here.

**Implementation audit:** the user-designated #4B (4) notebook contains a monolithic `main()`; its original checkpoint, run ID and metrics match the previous (3) snapshot. The user explicitly requested the standard modular refactor for #8 and subsequent experiments. AST comparison of marked worker definitions confirms only PathConfig, ModelConfig, MultiHeadCrossAttention, QuoraSiameseClassifier and main changed; AdditiveCrossAttentionHead was removed and the five orchestration helpers were added. MultiHeadCrossAttention is identical in AST to #7B's implementation. All other definitions, including tokenizer, dataset, Trainer, additive pool classes and data loader, match #4B. Model constructor changes only the cross-attention parameters; the forward masks/pooling, residual, separate vectors and pair comparison features are preserved. The stale Bahdanau cross-attention comment was corrected in the executed snapshot. As in #4B, final StopMask is built from original-word spans and tokenizer offsets, sent as Boolean `pool_mask1/2` through the data and training paths; fallback is to PAD-only when no token remains. Parent generates and persists `stopwords.json`; `prepare_data` extracts the original main's stopword loading and dataset construction into the modular helper. WordPiece embeddings are trainable from epoch 1, so native DDP does not need GloVe freeze/unfreeze/rewrap or a separate embedding optimizer LR. Four parent-side GPU launcher utilities match the established reusable approach.

**Interpretation:** #8 trails #4B by 0.0003 F1 (0.03 percentage points), essentially a tie across single runs; it improves loss at selected F1 by 0.0098 and minimum validation loss by 0.0080, but does not improve F1, AUROC or AP, and adds 788,480 parameters (+5.55%). Accuracy is identical at logged precision, and precision/recall changes are small. Total worker-cell elapsed time is ~2.18% lower than #4B despite one more epoch, and elapsed-time-per-epoch proxy is ~7.33% lower. Both use dual T4 with matched WordPiece pipeline, but the timings include setup/finalization and hardware utilization is unmeasured; not a controlled kernel benchmark. #8 trails #7B by 0.0051 F1 (0.51 pp) and #5A by 0.0118 (1.18 pp), and slightly exceeds #6's F1 by 0.0004. #4B remains the observed WordPiece F1 leader and preferred parameter-efficient F1 baseline; no statistically decisive quality gap is established. #7B vs #8 changes tokenizer, sequence length, embedding initialization/freeze, embedding dropout and vocabulary size, not only tokenization. No cross-attention variant has surpassed #5A.

**Artifact status:** fresh existing DB copy reported in setup, migration ran in cell 48, and actual experiment/run artifact URIs point to Kaggle. Exporter in cell 42 reports five architecture cells exported. Registration succeeded. Cell 63 reports restoration of 1 run URI, 1 logged-model location, 0 model-version source URIs and 1 model-version storage location, followed by `/kaggle/working/qqp-transfer.zip`. ZIP contents/download and Windows import remain unverified. Launch cell 62 still lacks the proposed parent-side MLflow preflight despite successful migration/export. The user subsequently declined the extra launch guard. Keep the migration cell and confirm latest DB includes #6 recovery and previous runs. No new training was launched for this handoff update.

### #9A completed — PyTorch SDPA joint attention, separate MeanMax (December 21 UTC; reviewed December 22)

| Validation metric | #5A Bahdanau joint MeanMax | #7A SDPA cross MeanMax | #9A SDPA joint MeanMax |
|---|---:|---:|---:|
| F1 at best checkpoint | **0.8388** | 0.8295 | 0.8330 |
| Accuracy | 0.8766 | 0.8692 | 0.8738 |
| Precision | 0.8105 | 0.7996 | 0.8145 |
| Recall | 0.8691 | 0.8619 | 0.8523 |
| AUROC | 0.9172 | 0.9264 | 0.9219 |
| Average precision | 0.8843 | 0.8799 | 0.8761 |
| Loss at best F1 | 0.3327 | 0.3388 | 0.3365 |
| Minimum validation loss (epoch) | 0.3213 (12) | 0.3284 (7) | 0.3237 (11) |
| Calibrated threshold | 0.4285000264644623 | 0.41739213466644287 | 0.5127607583999634 |
| Best / stopping epoch | 16 / 17 | 12 / 12 | 14 / 16 |
| Total parameters | 15,174,473 | 15,962,953 | 15,962,953 |
| Initially trainable | 13,174,473 | 13,962,953 | 13,962,953 |
| Worker-cell elapsed time | 96m 55.6s | 55m 25.7s | 77m 57.0s |
| Rough elapsed time / completed epoch | 5.70 min | 4.62 min | 4.87 min |

**Provenance:** executed `02e-lstm-sdpa-jointattn-glove-split-meanmax-train(1).ipynb`, Library source ID `libfile_595373cf6c948191b794d04d45a7f02c`. Run ID `3603147e8b2b4160a52c61caff05bbb2`, run/model `LSTM_attention-MultiHead-SDPA-Joint-Split-Pool-MeanMax-Whitespace-v1`, registered version 1. Best epoch 14 (train F1 0.9608, val F1 0.8330); early stopping at epoch 16, five epochs after minimum loss (epoch 11). LR reduced at epochs 12 and 15 (3e-4 → 1.5e-4 → 7.5e-5 for main group). Reloaded checkpoint calibration reproduced F1, precision and recall at threshold 0.5128 (rounded). At epoch 16 train F1 0.9766 and train loss 0.2323 vs validation F1 0.8326 and loss 0.3476 indicate generalization gap. Peak logged validation AUROC 0.9361 and AP 0.8922 at epoch 11 differ from selected F1-checkpoint metrics.

**Early learning comparison:** #9A epoch 1 training/validation F1 = 0.6743/0.7618; epoch 3 = 0.7714/0.7963. #5A epoch 1 = 0.6692/0.7542; epoch 3 = 0.7801/0.7946. Do not select architecture using early validation F1 alone.

Dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global 128/local 64, seed 28 + rank, scaler off, three empty rows removed, GloVe coverage 18,604/20,000 (93.02%). Preview [128,50] input, finite two-example logits and expected parameter counts. Exporter in cell 43 reports five architecture cells, all nine worker checks pass; epoch-4 GloVe unfreezing and DDP rebuild explicitly logged; 33 saved widget views, no saved cell errors. Worker-cell timing 18:10:41.575543–19:28:38.601050 UTC on December 21, 2026 (77m57s including initialization/finalization, not exact logged training time or billed quota). Peak memory, hardware throughput, actual CUDA SDPA kernel/backend and direct cross-rank CUDA gradient equality remain unmeasured.

**Implementation audit:** Comparing AST definitions of executed #9A and user-supplied #5A (2) finds only PathConfig, ModelConfig, MultiHeadJointAttention and QuoraSiameseClassifier changed; AdditiveJointAttentionHead removed. Shared encoder, tokenization, data split, Trainer, DDP, optimizer, MeanMax and modular worker infrastructure preserved. Joint input [B,100,768] forms Q/K/V from the same sequence via `nn.MultiheadAttention(768,4,dropout=0.0,batch_first=True)`; `key_padding_mask=~mask`, `need_weights=False`, padded query outputs zeroed. No additive score bottleneck. Retain residual and joint LayerNorm, split back to original lengths, pool each with original PAD mask, 1536 per question and 6145 classifier width. Attention parameter count rises by 788,480 relative to #5A (5.20% total). This equals #7A's parameter count.

**Interpretation:** #9A is currently the best SDPA run by observed F1, third overall behind #5A and #3C. It improves on matched-pooling #7A by 0.0035 (0.35 percentage points) with equal parameters; improves on #7B by 0.0009 (0.09 pp) but pooling and capacity differ. It trails #5A by 0.0058 (0.58 pp), #3C by 0.0002 (0.02 pp), and is not a decisive winner. Relative to #5A, worker-cell elapsed time is about 19.6% lower, rough per-epoch proxy about 14.5% lower. Relative to #7A end-to-end time is higher (~40.6%) with four extra epochs and rough per-epoch proxy ~5.5% higher. F1, parameter counts and elapsed time are observed screening outcomes; no statistically decisive difference or isolated kernel benchmark is established. Keep #5A as overall leader. #9B has since completed (next section).

**Artifact status:** fresh existing DB copied, path migration cell 49 executed, successful registration and final cell 65 reports restoration of 1 run URI, 1 logged-model location, 0 model-version source URIs and 1 model-version storage location, then `/kaggle/working/qqp-transfer.zip`. Actual executed final ZIP source correctly preserves every file under `MLFLOW_DIR`, excludes only files named `state_dict.pth` in the local `ARTIFACT_DIR` loop; no deletion, duplicate-copy existence check or skip logging. Physical ZIP contents, download/import and model reload are not independently inspected. No additional launch-time migration guard by explicit user decision; keep existing migration and restoration cells. MLflow automatically upgraded the imported working SQLite schema from revision `f4a9b2c7d1e6`; registration/export succeeded, but older local MLflow may not open upgraded DB. Exact installed Kaggle MLflow version not printed: record it, back up Windows DB before replacement and use matching versions/pin future install. Do not manually stamp DB revisions. Physical #6 recovery still unverified. No new training launched for this handoff update.

### #9B completed — PyTorch SDPA joint attention, separate additive StopMask (December 23 UTC; reviewed December 24)

| Validation metric | #5B Bahdanau joint StopMask | #7B SDPA cross StopMask | #9A SDPA joint MeanMax | #9B SDPA joint StopMask |
|---|---:|---:|---:|---:|
| F1 at best checkpoint | 0.8287 | 0.8321 | **0.8330** | 0.8323 |
| Accuracy | 0.8710 | 0.8720 | 0.8738 | 0.8704 |
| Precision | 0.8131 | 0.8067 | 0.8145 | 0.7969 |
| Recall | 0.8448 | 0.8591 | 0.8523 | 0.8710 |
| AUROC | 0.9248 | 0.9251 | 0.9219 | 0.9116 |
| Average precision | 0.8702 | 0.8689 | 0.8761 | 0.8405 |
| Loss at best F1 | 0.3404 | 0.3448 | 0.3365 | 0.3543 |
| Minimum visible validation loss (epoch) | 0.3293 (10) | 0.3285 (12) | 0.3237 (11) | 0.3316 (13) |
| Calibrated threshold | 0.3884371519088745 | 0.46413546800613403 | 0.5127607583999634 | 0.2505542039871216 |
| Best / stopping epoch | 14 / 15 | 17 / 17 | 14 / 16 | 18 / 18 |
| Total parameters | 13,209,161 | 13,997,641 | 15,962,953 | 13,997,641 |
| Initially trainable | 11,209,161 | 11,997,641 | 13,962,953 | 11,997,641 |
| Worker-cell elapsed time | ~93m16s | 82m54.4s | 77m57.0s | 91m31.4s |

**Provenance:** executed `02e-lstm-sdpa-jointattn-glove-split-stopmask-train(1).ipynb`, Library source ID `libfile_9491b8a250bc819197d93044ad4f8f5f`. Run ID `a8bcf66ff9c947dfb1915289ff4307ae`, run/model `LSTM_attention-MultiHead-SDPA-Joint-Split-Pool-StopMask-Whitespace-v1`, registered version 1. Best epoch 18, early stopping at epoch 18. Reloaded checkpoint calibration reproduced F1 0.8323, precision 0.7969 and recall 0.8710 at rounded threshold 0.2506. Visible LR reductions at epochs 11, 14 and 16 (3e-4 → 1.5e-4 → 7.5e-5 → approximately 3.75e-5). Saved textual metrics omit epoch 17 entirely (35 saved widget views, consistent with 17 visible epoch pairs plus final validation). Epoch 16 logs F1 0.8310 without a corresponding best-save message; retain that observation rather than reconstruct missing events. Minimum visible validation loss is 0.3316 at epoch 13, consistent with loss-based early stopping five epochs later; highest visible AUROC/AP are 0.9333/0.8876, both at epoch 13. Exact missing epoch metrics and checkpoint history require the MLflow run's saved metrics/history, which were not supplied. At epoch 18 train F1 0.9767 and train loss 0.2332 vs val F1 0.8323 and val loss 0.3543; the growing gap and degrading validation AUROC/AP indicate overfitting even as selected validation F1 improves.

**Early learning:** #9B epoch 1 training/validation F1 = 0.6748/0.7444; epoch 3 = 0.7629/0.7825. #9A epoch 1 validation F1 was 0.7618 and epoch 3 was 0.7963; #5A 0.7542 and 0.7946. #9B improved to visible F1 0.8199 at epoch 10, 0.8283 at epoch 12 and 0.8323 at epoch 18. Do not select or terminate the architecture solely on early F1.

**Training and implementation:** dual Tesla T4, native DDP, PyTorch 2.8.0+cu126, fixed global batch 128/local 64, seed 28 + rank, scaler off; 2,843 training and 316 validation iterations per rank. Three empty rows removed; 18,604/20,000 GloVe vectors (93.02%); unknown ratio 0.0049. Preview confirms [128,50] per question, finite logits for two pairs, 3073 classifier width and exact printed parameter counts. All 11 worker checks and epoch-4 unfreeze/DDP rebuild observed; no saved cell errors. Worker-cell timing 13:07:24.803952–14:38:56.206066 UTC on December 23 (91m31.4s including setup and finalization). Compare against #9A 77m57s: ~17.4% longer end-to-end, 18 vs 16 reported epochs, rough per-epoch elapsed proxy ~4.3% higher (5.08 vs 4.87 min). Timing does not establish exact throughput, peak memory, actual CUDA kernel choice or billed quota. AST comparison of marked definitions with genuine #9A confirms changes restricted to PathConfig, ModelConfig, QuoraTokenizer, QuoraSiameseClassifier and build_model, replacing MaskedMeanMaxPool with AdditivePoolingHead/MultiHeadAdditivePooling. Joint attention, shared encoder, Trainer, optimizer, split and DDP helpers unchanged. Marked definitions also match the clean #9B preflight source. The pool uses four additive heads, a persistent vocabulary keep-mask buffer, per-question PAD-and-stopword intersection/fallback, output 768 per question, explicit pair features and 3073 classifier width; joint attention itself is PAD-only.

**Interpretation:** #9B trails #9A by 0.0007 F1 (0.07 percentage points) while removing 1,965,312 parameters (12.31%); it has higher recall by 1.87 pp but lower precision by 1.76 pp, accuracy by 0.34 pp, AUROC by 1.03 pp and AP by 3.56 pp at the selected checkpoint, plus higher validation loss. Thus #9A remains the observed #9 and overall SDPA F1 leader; #9B is a competitive smaller model but did not improve F1 or wall time. #9B beats comparable #5B by 0.0036 F1 (0.36 pp), with 788,480 additional parameters; it narrowly exceeds #7B by 0.0002 (0.02 pp) with the same parameter count and same separate StopMask pooling. This is effectively a tie, not evidence that SDPA joint attention always beats SDPA cross-attention. #9B trails overall leader #5A by 0.0065 (0.65 pp). MeanMax vs additive StopMask is a whole-pooling/representation/capacity comparison, not a mask-only experiment. All comparisons are single-run validation selections. Continue approved #9C with the executed #9B base; do not discard #9C/D based on this result.

**Artifacts:** setup reports importing the existing DB; parent migration ran in cell 51; exporter cell 45 reports six architecture cells and correct `02e_glove_joint_split_stopmask_model_architecture.py`. Registration succeeded, actual run URI uses Kaggle. Cell 67 restored 1 run URI, 1 logged-model location, 0 model-version source URIs and 1 storage location, then reported `/kaggle/working/qqp-transfer.zip`. ZIP source preserves all MLflow artifacts and excludes local `state_dict.pth` only from ARTIFACT_DIR, as requested, without deleting it or adding existence checks/skip logging. Actual ZIP contents, physical download and Windows import/model reload remain unverified. Torch/torchvision CUDA local-version labels were stripped in MLflow's inferred pip requirements (warnings, not failures); explicitly pin compatible runtime packages when needed. No new schema migration warning visible in #9B, but installed MLflow version not printed and DB compatibility remains important. Keep existing migration cell; no extra launch-time guard. No new training launched for this update.

## 3. Complete architecture roadmap and adaptive selection

| Core ID | Tokenization / embeddings | Interaction after independent shared BiLSTM encoding | Status / pool selection |
|---|---|---|---|
| #1 | Word-level + GloVe | Independent additive attention pooling | Completed |
| #2 | Custom WordPiece + trainable embeddings | Independent additive attention pooling | Completed |
| #3 | Word-level + GloVe | Custom additive bidirectional cross-attention | A/B/C completed |
| #4 | WordPiece + trainable embeddings | Custom additive bidirectional cross-attention | A/B/C completed |
| #5 | Word-level + GloVe | Custom additive joint attention | A: separate MeanMax (complete); B: separate additive StopMask (complete); C: joint MeanMax (complete); A is F1 winner |
| #6 | WordPiece + trainable embeddings | Custom additive joint attention | Completed: #5A separate PAD-only MeanMax; F1 0.8266; export recovery pending verification |
| #7 | Word-level + GloVe | PyTorch scaled dot-product bidirectional cross-attention | #7A MeanMax complete (0.8295); #7B additive StopMask complete (0.8321); #7C SDPA StopMask complete (0.8320); #7B observed F1 winner |
| #8 | WordPiece + trainable embeddings | PyTorch scaled dot-product bidirectional cross-attention | Completed: #7B additive StopMask with WordPiece position masks; F1 0.8270 |
| #9 | Word-level + GloVe | PyTorch scaled dot-product joint attention | #9A complete (0.8330); #9B separate additive StopMask complete (0.8323); #9C joint additive StopMask next, #9D joint four-query SDPA StopMask approved/pending |
| #10 | WordPiece + trainable embeddings | PyTorch scaled dot-product joint attention | #9 winner as first screen |

### Final #5 decisions (December 6–9)

The user originally preferred joint pooling (Approach B) but agreed to test separate pooling first. After #5A finished with the best F1 so far, the user explicitly requested StopMask next under the #5B label. This supersedes the December 1 order (joint MeanMax as #5B, then StopMask on the A/B winner). After reviewing #5B, the user agreed to test joint MeanMax for #5C using #5A as the base. All three selected variants have now completed. #5A is the observed F1 winner; retain the historical numbering below.

| Variant | Representation after the same joint attention | Final pooling | Classifier input (projection off) | Status |
|---|---|---|---:|---|
| #5A | Separate Q1/Q2 vectors + pair features | PAD-only MeanMax | 6145 | Complete, F1 0.8388 |
| #5B | Separate Q1/Q2 vectors + pair features | Learned additive StopMask | 3073 | Complete, F1 0.8287 |
| #5C | One joint vector, no explicit pair features | PAD-only MeanMax | 1536 | Complete, F1 0.8161 |

Decision procedure:
- #3C vs #5A: cross vs joint interaction with matched parameter count, separate MeanMax and pair classifier. DDP vs single-GPU remains a confound.
- #3B vs #5B: cross vs joint interaction with matched separate StopMask and parameter count (13,209,161). #5A vs #5B compares whole pooling configurations, not pure stopword masking; MeanMax and learned additive pooling differ in representation dimension and model capacity.
- #5A vs #5C: preserve joint attention and PAD-only MeanMax, but pool the entire sequence directly rather than splitting. Remove explicit Q1/Q2 pair features because there is only one joint vector; retain the complete three-layer MLP, changing only first-layer input width from 6145 to 1536. This removes 4,719,616 weights (31.10% of total #5A parameters). Hypothesis: learned token interactions may suffice without engineered comparison features; pooling may also discard differences needed for duplicate classification. The experiment jointly tests representation strategy, explicit-feature removal and classifier capacity, not an isolated single-factor ablation. Compare F1, supporting metrics and efficiency. No joint StopMask run is planned in this initial screen.
- All three #5 runs complete: #5A preferred for F1. #6 has now implemented and trained the winner-transfer configuration: additive joint attention with **separate PAD-only MeanMax and explicit pair features** using the #4C WordPiece pipeline. Retained the custom 30k tokenizer, max length 64, scratch embeddings trainable from epoch 1, prepared splits and DDP/modular pipeline. No GloVe loader, embedding freeze/rewrap or GloVe optimizer group. Joint sequence `[B,128,768]`, pooled vector 1536 per question and classifier input 6145 with projection disabled. Joint scoring has 128×128=16,384 token pairs/head vs two 64×64=8,192 in #4C. The completed dual-T4 run demonstrates feasibility at global 128/local 64, not a measured peak-memory bound. The transferred pool is not proven optimal for WordPiece; #4B still leads by F1.

### #7 final adaptive selection (December 20)

- All three #7 variants have completed. The user chose additive StopMask for #7B instead of the initially proposed PAD-only additive pool, then explicitly approved #7C. #7B leads by observed F1 (0.8321); #7C (0.8320) is effectively tied with #7B but uses more parameters and takes longer. #7A (0.8295) offers better elapsed time and selected-checkpoint AUROC/AP among #7 runs.
- #7C implemented the approved learned-query multi-head SDPA pooling design on the executed #7B base. Retain the verified implementation for potential reuse: `super().__init__()` first; `self.query = nn.Parameter(torch.empty(1,1,hidden_dim))`, Xavier-uniform initialization, `nn.MultiheadAttention(hidden_dim,num_heads,dropout=dropout,batch_first=True)`. Forward expands the shared query to batch size, attends to each question's hidden tokens as keys/values with `key_padding_mask=~mask` and `need_weights=False`, and returns `pooled.squeeze(1)`. Retain StopMask/fallback; four heads, 768 pooled features, 3073 classifier input, shared pooling across Q1/Q2. The query is learned by backpropagation, shared between questions and fixed at inference; projected keys/values depend on the input. No extra Transformer FFN, self-attention or learned query tokens in the BiLSTM. Verified counts: 15,178,825 total and 13,178,825 initially trainable.
- **#8 completed:** the user approved transferring #7B's SDPA cross-attention and learned additive StopMask pool to WordPiece, using the user-designated #4B (4) notebook as the base and the modular worker/main and launcher functions. The original #4B StopMask, tokenizer, dataset, Trainer and pooling classes remain unchanged; the `prepare_data` helper simply extracts the original main's data logic. #8 uses scratch embeddings from epoch 1; keep original-word offset masks, separate 768d vectors, explicit pair features and 3073 classifier input. F1 0.8270 is close to #4B's 0.8273 but slightly lower, with a larger model and a modestly lower elapsed time.
### #9 finalized adaptive selection (December 21–24)

User finalized four variants: discard the initially discussed separate SDPA StopMask, joint MeanMax and single-query joint SDPA StopMask candidates to conserve Kaggle quota. Renumber old proposed #9E → #9C and old proposed #9G → #9D. Do not revive the discarded candidates without agreement.

| Variant | Joint token attention | Pooling / representation | Status |
|---|---|---|---|
| #9A | Four-head SDPA | Separate PAD-only MeanMax, explicit pair features | Completed, F1 0.8330 |
| #9B | Same SDPA | Separate additive StopMask, explicit pair features | Completed, F1 0.8323 |
| #9C | Same SDPA | Joint additive StopMask, one 768d pair vector, no separate comparison features | Next, approved |
| #9D | Same SDPA | Joint multi-query SDPA StopMask, four learned pooling queries, four attention heads, concatenate to 3072d | Approved, pending |
| #10 | Same SDPA, WordPiece | Transfer best #9 pooling/representation configuration | Pending #9 selection |

Only #3A/B and #4A/B directly compare PAD-only versus StopMask in the same learned additive pooling family: F1 rose 0.8285→0.8297 (+0.12 pp) and 0.8234→0.8273 (+0.39 pp). Same parameter count in each pair, but #4A vs #4B hardware/DDP differs; single-run results not conclusive. #5A/B, #7A/B and #9A/B change pooling and classifier width simultaneously. #9B nearly matches #9A F1 with fewer parameters, but does not surpass it; #9A remains the SDPA baseline. #7C (0.8320) was essentially tied with #7B (0.8321) but more expensive; #5C joint MeanMax (0.8161) lost to #5A (0.8388) while also removing pair features and shrinking classifier. These observations motivate pruning, not proof the discarded variants cannot win. #9C/D test the still-unexplored learned global readout; #9D uses four independent learnable queries, distinct from the four internal heads, each attends to the entire joint contextual tensor. With `query.shape=[1,4,768]`, expand to [B,4,768], keys/values [B,100,768], PAD+StopMask as above, output [B,4,768] flattened to [B,3072]. Initialize learned queries (e.g. Xavier uniform) after `super().__init__()`. Different summary roles are possible but not guaranteed. No single-query run under this design is planned, so #9D does not alone isolate the query-count effect.

**Budget:** #4–#10 plan is now 16 runs (3+3+1+3+1+4+1); thirteen completed, three remain: #9C/D and #10. Overall 18 of 21 planned screening runs completed including #1/#2/#3A/B/C. Eight of ten core IDs fully screened; #9 partially completed. No extra runs without agreement.

## 4. Established architecture and masking decisions

### Family-specific inputs

- **GloVe:** whitespace vocabulary 20,000, max length 50, 100d pretrained GloVe 6B vectors. Corrected loader uses word→ID `tokenizer.vocabs`; #3 reports 18,604/20,000 vectors (93.02%). Preserve the verified preprocessing, split and freeze/unfreeze policy (initially frozen for epochs 1–3, unfreeze at start of epoch 4; inspect actual trainer for embedding LR). Do not use the historical buggy loader.
- **WordPiece:** custom trained uncased 30k tokenizer (`PreTrainedTokenizerFast`), PAD=0, UNK=1, max length 64, no added special tokens in current LSTM input. 100d trainable embeddings from scratch; no GloVe weights or BERT weights. Preserve existing prepared train/validation split CSVs and tokenizer artifacts; do not retrain the tokenizer during architecture screening. Current preprocessing removes empty question rows. #4C reports 404,287 pairs before filtering, one removed train row, zero removed validation rows.
- #3/#4 have shared two-layer packed BiLSTM (384 hidden units/direction, 768 output); lengths are non-PAD counts, right padding, `padding_idx` and `pack_padded_sequence`/`pad_packed_sequence`. All model inputs need at least one valid token; all-masked pooling safeguards do not solve an empty packed sequence. #2 had an older non-packed encoder, so comparisons against it do not isolate interaction alone.

### Meaning of each attention architecture

- **Independent additive pooling (#1/#2):** each question is encoded and compressed independently before pair comparison. Learned token importance is not token-to-token self-attention.
- **Additive cross (#3/#4):** Q1 queries Q2 keys/values and Q2 queries Q1 keys/values, both within one model forward using shared attention weights. Score `v^T tanh(Wq*h_i + Wk*h_j)` produces one score per token pair; softmax over valid source tokens. Four heads, score dimension 64/head, value dimension 192/head, concatenate/project to 768, residual and `cross_norm`. Masks remain PAD-only for recurrence and token interaction; padded query outputs zeroed by the attention module. Both directions do not guarantee swap-invariant predictions (ordered classifier inputs).
- **Joint attention (#5/#6/#9/#10):** concatenate the separately encoded BiLSTM outputs and masks and allow every valid token to attend to both questions. Either split at original boundaries and pool separately (#5A), or retain the combined sequence and pool once (completed #5C, lower F1). Both are self-attention over a combined sequence, not independent self-attention blocks. #6 implemented the preferred #5 design; #9A has now verified SDPA joint attention with separate MeanMax; #9B has also verified separate additive StopMask pooling; #9C/D remain selected above. Do not concatenate *before* BiLSTM or add FFN, segment/position embeddings or a CLS token unless explicitly agreed. Joint attention alone is not a full Transformer layer.
- **PyTorch dot-product (#7–#10):** scaled dot-product scoring, rather than additive/Bahdanau scoring. Implemented in #7A using `nn.MultiheadAttention(embed_dim=768, num_heads=4, dropout=0.0, batch_first=True)` with 192 dimensions/head, shared for both directions, `key_padding_mask=~context_mask` (True means ignore), `need_weights=False`, and explicit zeroing of padded query outputs. PyTorch handles Q/K/V and output projections; no custom Bahdanau score dimension. Residual `cross_norm` and separate PAD-only MeanMax retain 1536 per question and 6145 classifier inputs. Preserve nonempty inputs; do not assume this alone handles all-masked contexts. Use matching mask conventions for subsequent joint SDPA designs. Match surrounding blocks so the comparison concerns scoring and interaction rather than extra Transformer modules. The additive joint score tensor scales quadratically with combined sequence length, so smoke-test memory and speed before a long run.

### Pooling variants (A/B/C in both #3 and #4)

| Variant | Final pooling | Mask | Per-question output / pair input (projection off) |
|---|---|---|---|
| A | Learned multihead additive pooling | PAD-only | 768 / 3073 |
| B | Learned multihead additive pooling | PAD + stopword exclusion | 768 / 3073 |
| C | Dedicated `MaskedMeanMaxPool` | PAD-only | 1536 / 6145 |

StopMask only changes **final learned pooling**; stopwords still influence BiLSTM and cross/joint contextual representations. #3B uses a registered vocabulary-level Boolean keep lookup (`pooling_keep_mask`) built after whitespace vocab creation. #4B uses **original-word-aligned, position-level masks**, with original word spans from regex and NLTK English stopwords plus fast tokenizer offsets on the same text. Exclude every subpiece of an original stopword, not all token IDs whose isolated strings look like stopwords. Keep punctuation and UNK, exclude PAD, and fall back to PAD-only when no eligible token remains. Dataset returns `pool_mask1/2` for WordPiece StopMask; Trainer and inference pass both masks to the model. Save exact `stopwords.json`. NLTK includes negations such as `no` and `not`; this is an ablation, not a universal cleaning rule.

MeanMax uses `valid = mask.unsqueeze(-1)`, masked sum / valid count clamped to 1, and feature-wise max after filling PAD with `torch.finfo(x.dtype).min`. Return zero max for an all-masked row and concatenate mean/max. The pool has no trainable weights. Keep optional normalization at pre-projection width 1536 and `ENC_DIM = PROJECT_DIM if ATTENTION_PROJECTION else 2 * LSTM_OUT` when projection output is `PROJECT_DIM`. The older #3C optional projection had a dormant dimension mismatch; #4C corrects it, with projection disabled in both completed runs. The wider classifier is a capacity confound.

For separate pooling (#1–#4, #5A/#5B), pair comparison remains `[v1, v2, abs(v1-v2), v1*v2, cosine_similarity]` → MLP `3073 or 6145 → 1024 → 256 → 1`, GELU, dropout, one logit. Shared defaults in #4: embedding dropout .2, LSTM dropout .35, FC dropout .4, cross-attention dropout 0; optional embedding/LSTM/pooling LayerNorm and final projection off, cross residual/norm on.

### #5A implementation (completed GPU run)

Base: `02b-lstm-bahdanau-crossattn-glove-meanmax-train(6).ipynb` (#3C data/model) plus completed #4C modular DDP/Trainer infrastructure. Latest genuine executed #5A snapshot: `02c-lstm-bahdanau-jointattn-glove-split-meanmax-train(1).ipynb`; canonical clean source has no `(1)` suffix. The earlier unexecuted copy's stale #3C outputs are not #5A results. See Section 2 for the actual metrics and provenance.

```text
Q1 [B,50] -> shared GloVe + packed BiLSTM -> H1 [B,50,768]
Q2 [B,50] -> shared GloVe + packed BiLSTM -> H2 [B,50,768]
cat(H1,H2, dim=1) and cat(mask1,mask2, dim=1) -> [B,100,768]
4-head additive joint attention -> residual + joint_norm
split at original H1/H2 lengths -> separate masked MeanMax [B,1536] each
pair features [B,6145] -> 1024 -> 256 -> 1 logit
```

- `AdditiveJointAttentionHead.forward(x, mask)` derives Q/K/V from the same concatenated sequence; `MultiHeadJointAttention` concatenates four 192d contexts and projects to 768. PAD-only key mask; zero padded query outputs. `joint_norm` after residual. `joint.split([h1.size(1), h2.size(1)], dim=1)` preserves boundaries even for unequal lengths. `MaskedMeanMaxPool` and pair comparison unchanged. GloVe `EMB_DP=0.0` (not the WordPiece .2); LSTM dropout .35, FC .4, attention dropout 0; optional projection/norms disabled. Corrected optional `ENC_DIM` formula from #4C is retained.
- Verified parameter count matches #3C: 15,174,473 total; 13,174,473 initially trainable, all trainable after epoch 4 under the implemented schedule. The completed GPU run succeeded, including rewrap. Joint attention has 100×100=10,000 token-pair scores per head versus two 50×50=5,000 for #3C; same weights, twice as many token pairs at matched batch. The `[B,L,L,64]` additive score intermediates can increase GPU memory substantially. Keep batch 128 fixed-global for comparison unless actual memory forces a documented change.
### #5B implementation (completed December 5)

Start from the completed #5A notebook, preserving joint token attention, splitting, the pair-feature formula, whitespace data/embedding pipeline and the entire Trainer/DDP/modular launch implementation. Reuse #3B's learned pooling classes and vocabulary-indexed mask. A new clean notebook `02c-lstm-bahdanau-jointattn-glove-split-stopmask-train.ipynb` was generated and syntax/CPU tested in the earlier review. The user subsequently corrected the validation string and completed the Kaggle run (Section 2).

- Add NLTK and English stopwords import. Ensure the corpus is available in the parent once (download only when missing; offline attach if necessary), not concurrently in DDP workers. `QuoraTokenizer.build_pooling_mask(stop_words)` builds a boolean vector of actual vocabulary size, excludes PAD and known English stopword IDs. UNK and punctuation remain eligible. Create the mask in CPU preview and in worker `build_model()` from the identical rank-local training vocabulary. No dataset schema, tokenizer encoding, or `prepare_data()` change.
- Replace `MaskedMeanMaxPool` with the #3B `AttentionHead` and `MultiHeadAttention` learned pooling classes (four heads, each projecting 768→192, score from tanh projection, weighted projected values, output projection 768). Both classes in one marked worker cell. `QuoraSiameseClassifier` accepts optional `pooling_keep_mask`, checks vocabulary shape, registers a persistent boolean buffer (PAD false). Default constructor mask permits checkpoint reload without NLTK; load trained state dict, which restores the true keep mask. Do not treat default mask as trained StopMask.
- `_pool(hidden, mask, tokens)` computes `mask & self.pooling_keep_mask[tokens]`, falls back to original PAD-only mask for each row with no eligible tokens, then applies shared learned pooling. Forward splits joint sequence and passes original q1/q2 IDs to `_pool`; leave joint key/query masking PAD-only. Stopwords remain in recurrent and joint context, including negation words in NLTK list. This is #3B semantics, not an isolated stopword-only ablation.
- Set `ATTENTION_TYPE="MultiHead-Bahdanau-Joint-Split-Pool-StopMask"`, `ENC_DIM=PROJECT_DIM if ATTENTION_PROJECTION else LSTM_OUT`. Pool norm/projection use 768 inputs, MLP 3073→1024→256→1. Expected/CPU-verified total 13,209,161, initially trainable 11,209,161; 1,965,312 fewer than #5A, identical total to #3B. Joint scoring cost remains unchanged.
- Update notebook source copy/path, artifact folder, architecture exporter class list, preview, worker checks and first Markdown. Preserve #5A Trainer, rank-0 logging, optimizer groups, unfreeze/rewrap, `del model`, and ZIP migration. No separate stopwords JSON needed for inference because the exact keep mask is persisted in the model checkpoint (use matching vocabulary). The NLTK corpus itself is an environment dependency; compare list versions for strict reproducibility.
- Local tests on generated notebook: all non-magic Python cells and generated worker compile; 11 source checks passed; CPU forward/backward with unequal lengths, final-pool mask invariance and all-stopword fallback passed; exporter/import and state-dict prediction/keep-mask roundtrip passed using synthetic data. Full Kaggle execution has now succeeded (Section 2). In the executed notebook the StopMask-buffer validation substring is `'"pooling_keep_mask",'`, matching the multiline registration call; the previous single-line search caused a false failure. No new direct CUDA gradient equality test is claimed.

### #5C implementation (completed December 6; executed source reviewed December 9)

Use the completed #5A notebook, not #5B. Preserve GloVe, all data and training settings, shared packed BiLSTM, additive joint attention, residual/norm, PAD-only masking, `MaskedMeanMaxPool`, optional projection/norm settings, DDP rewrap and optimizer groups. No NLTK or stopword buffer is needed.

- `ModelConfig.ATTENTION_TYPE = "MultiHead-Bahdanau-Joint-Pool-MeanMax"`; retain `ENC_DIM = PROJECT_DIM if ATTENTION_PROJECTION else 2 * LSTM_OUT`. Replace the separate-pair dimension calculation with `INPUT_FC_DIM = ENC_DIM`; remove `SIAMESE_SIMILARITY_PARM` and `MULTIPLE_FC_PARAM`. Retain `FC_DIMS=[1024,256]`, GELU, FC dropout .4 and the final one-logit layer. No classifier layer is removed.
- `QuoraSiameseClassifier.forward()` retains encoding, concatenation of H1/H2 and masks, joint attention, and residual/norm. Remove `joint.split`, separate pooling, cosine and concatenated pair features; finish with:

```python
features = self._pool(joint, joint_mask)
return self.fc_dims(features).squeeze(-1)
```

- Combined sequence `[B,100,768]` → masked joint MeanMax `[B,1536]` → 1024 → 256 → 1. `_pool`, `_encode`, `__init__`, `_build_fc_layers` and attention/pool classes remain unchanged from #5A. Mean is over all valid tokens across both questions (longer questions contribute more tokens); max is feature-wise over both. No explicit `v1`, `v2`, absolute difference, product or cosine because there are no separate pooled vectors. The classifier must learn pair information already present in the joint contextual states. Joint attention still has the same 10,000 token-pair scores/head as #5A; fewer FC parameters do not imply an equal percentage reduction in attention compute or runtime.
- Verified parameter count from saved #5C model preview and #5A dimensions: `15,174,473 - (6145-1536)*1024 = 10,454,857`, initially trainable 8,454,857 with 2M frozen embedding parameters. This is a 31.10% reduction. Previous review reported CPU forward/backward, unequal-length and swap checks. The final executed notebook now confirms the actual parameter count and completed dual-T4 run; prior CPU tests were not repeated in this update.
- Evaluation-mode swap invariance is expected (up to floating-point rounding) because shared encoders, concatenated self-attention without new positional/segment embeddings, and global pooling are equivariant/invariant to exchanging the question blocks. This is not a claim about identical independent stochastic training forwards. Previous local review reported swap agreement within floating-point precision; this update verifies the source design but does not rerun the swap test. #5A's ordered pair features do not guarantee this property.
- Update first Markdown, source-copy filename, `PathConfig.NOTEBOOK_PATH`, `ARTIFACT_DIR`, `MODEL_SCRIPT` and attention/run identity (Section 6). Keep the architecture exporter class list and the entire Trainer/modular initialization unchanged. Add ninth worker check `"Joint pooling": "features = self._pool(joint, joint_mask)"` to #5A checks. The final executed notebook contains the ninth check and all nine passed. The canonical clean source and genuine executed snapshot should be retained separately; historical metadata is not evidence of run status.

### #9B verified implementation — completed December 23; reusable base for #9C

The completed #9B used actual #9A (1) as its base and the #7B GloVe additive StopMask design, with #5B as a comparison reference. Joint SDPA, residual and split code remained intact; main/Trainer/data-loader/split and optimizer definitions unchanged. The following implementation checklist is retained for reuse.

- Update canonical notebook filename, first Markdown cell, dataset copy list, PathConfig artifact path, dynamic MODEL_SCRIPT suffix, and ModelConfig attention identity as in Section 6. Keep MODEL_TYPE and experiment name. Remove stale outputs. Confirmed preview: 11,997,641 initially trainable and 13,997,641 total (same as #7B). No change to embedding freeze/unfreeze, training hyperparameters or joint SDPA four heads.
- Add NLTK and `from nltk.corpus import stopwords` to marked imports, install NLTK if needed, prepare English corpus once in parent before preview/worker launch (see #7B cell 3); if unavailable, attach corpus rather than downloading multiple times from worker ranks. Add #7B's `QuoraTokenizer.build_pooling_mask(stop_words)` vocabulary-indexed Boolean lookup. PAD false, stopword IDs false; UNK and punctuation remain eligible. No WordPiece position masks, no change to dataset or prepare_data. Keep rank-consistent vocabulary.
- Replace MaskedMeanMaxPool with #7B's exact `AdditivePoolingHead` and `MultiHeadAdditivePooling` (four learned additive heads, projected values, output 768). Add optional `pooling_keep_mask` constructor argument, validate shape, cast to cloned bool, force PAD false, register persistent buffer. Constructor default permits reload with matching vocab; saved buffer is authoritative for inference. Both parent preview and worker `build_model()` must pass tokenizer-generated mask.
- Change `ENC_DIM = PROJECT_DIM if ATTENTION_PROJECTION else LSTM_OUT`; optional projection and attention LayerNorm input now 768, not 1536. Keep pair-feature formula/FC layers, classifier width 3073. Pool separately after the same joint split: `v1=self._pool(h1,mask1,q1)`, `v2=self._pool(h2,mask2,q2)`. Inside pool compute `pool_mask = mask & self.pooling_keep_mask[tokens]`; fallback per question using `torch.where(pool_mask.any(dim=1, keepdim=True), pool_mask, mask)`; then shared additive pool and optional norm/projection. Only final pooling has StopMask; joint self-attention and BiLSTM still use PAD-only.
- Export TokenConfig, ModelConfig, MultiHeadJointAttention, AdditivePoolingHead, MultiHeadAdditivePooling and QuoraSiameseClassifier. Keep every worker definition required by export/worker marked. Adapt #9A nine checks to #7B style: replace MeanMax check with `class MultiHeadAdditivePooling(`, add `'"pooling_keep_mask",'` and `pool_mask.any(dim=1, keepdim=True)` (11 checks), keep the joint attention check and SDPA check. Do not add the extra MLflow migration guard.
- Reuse the exact corrected #9A ZIP code: all MLflow artifacts, local artifacts excluding `state_dict.pth`, no verification or additional skip logging. Keep local checkpoint during training. Use updated DB with compatible MLflow versions. Match canonical attached source; compile worker/exporter, smoke-test forward/backward, varying lengths and all-stopword fallback before consuming Kaggle quota.
- Compare #9B vs #9A (whole pooling configuration, not mask-only), #5B (same joint separate additive StopMask with Bahdanau), and #7B (same SDPA additive StopMask pool but cross-token interaction). Preserve genuine executed notebook and report metrics/parameters/time, not only F1.
- **#9C next:** start from actual executed #9B (1), retain shared BiLSTM, SDPA joint attention, residual and LayerNorm, additive pooling classes and vocabulary keep buffer. Replace separate split/pooling and four vector comparison components plus cosine with one pooled joint vector: use `joint_tokens = torch.cat([q1, q2], dim=1)` with the original concatenated PAD mask, call `self._pool(joint, joint_mask, joint_tokens)` once; fallback to PAD-only across the full pair if all eligible tokens would be excluded. Retain the complete MLP but set first input width to 768 (projection off). Expected total 11,637,321 and initially trainable 9,637,321 if no other parameter changes (subtract (3073−768)×1024 weights); verify preview. Use distinct joint-pool names/paths/Markdown, and worker joint-pool check matching actual forward. Keep export classes, data/worker/Trainer/DDP and packaging as in #9B. This jointly tests global pooling, explicit comparison feature removal and capacity, not StopMask alone. 
- #9D subsequently replaces that joint additive pool with four learned query vectors attending to the whole joint contextual sequence; four internal heads, flatten to 3072 features. These are approved designs but #9C/D have not been implemented or trained for this update.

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
- Prior #5A review reported successful two-process CPU/Gloo tests of frozen weights, equal gradients and weights after rewrap, preserved optimizer/scheduler and continued training/validation. The genuine #5A dual-T4 run confirms epoch-4 rewrap and subsequent successful training, calibration and export. Direct gradient/weight equality across CUDA ranks and exact GPU memory remain unmeasured in the saved output; do not infer direct checks from the log message. #5B and #5C also completed with the same code and logged the epoch-4 rewrap. Preserve this approach for future GloVe experiments; #6 WordPiece uses trainable embeddings from the start and does not need it. Do not rerun successful #5 variants solely for new diagnostics.

### Modular implementation (completed and exercised since #4C; retained in #8)

The design is function-based modular decomposition alongside existing OOP classes, not closures or pure functional programming. Keep genuinely reusable parent launcher utilities separate from the model/data-specific worker orchestration.

| Worker-side (`# worker` marker required) | Responsibility |
|---|---|
| `initialize_training(sys_cfg, loader_cfg)` | Device/DDP config, batch config, rank seed, scaler |
| `prepare_data(path_cfg, token_cfg, loader_cfg)` | Read and preprocess prepared splits; tokenizer, datasets, loaders; read saved stopwords for WordPiece StopMask (#8) |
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

**Critical source rule:** `NOTEBOOK_PATH` is the copied static notebook from the assets dataset, not the live editor. Worker extraction, `%updatereqs` and model export read that file. Previous duplicate prints, NCCL warning and stacked tqdm were consistent with a stale worker source; resolved in completed #4B. Publish the exact clean source and attach latest dataset version before training. #4C checks `def _progress(`, `device_id=cls.DEVICE`, `@@QQP_PROGRESS@@`, `class MaskedMeanMaxPool(` and `def initialize_training(` before launch. #5A additionally checks `class MultiHeadJointAttention(`, `def _unfreeze_embedding(` and `self.model = wrap_model_for_ddp(` (eight checks total). The earlier #5A source missed `# worker` on `MaskedMeanMaxPool`; the executed snapshot contains the correction and all eight checks pass. #5B replaces the MeanMax check with checks for both additive pooling classes, the mask builder and persistent buffer (11 checks in total, passed in the executed notebook). Use the formatting-compatible buffer substring noted in Section 4. #5C keeps #5A checks and adds the joint-pooling forward call (nine checks, all passed in the executed snapshot). Adapt pool/attention checks for each new model. These substring checks detect known omissions, not full source identity. Clear previous execution outputs before publishing source; genuine executed notebook should be saved separately via Kaggle Save Version.

**From #9A:** the joint SDPA worker check is `"PyTorch SDPA": "need_weights=False"` with `"Joint attention": "class MultiHeadJointAttention("`; the remaining checks mirror #5A. All nine passed. #9B replaced MeanMax with additive-pooling and StopMask checks; all 11 passed. For #9C/D keep the joint check, use pool/representation checks matching the actual forward, verify formatting-compatible StopMask buffer/fallback substrings; clear stale results before publishing.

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
| #5B | `02c-lstm-bahdanau-jointattn-glove-split-stopmask-train.ipynb` | `02c_glove_joint_split_stopmask_model_architecture.py` |
| #5C | `02c-lstm-bahdanau-jointattn-glove-jointpool-meanmax-train.ipynb` | `02c_glove_jointpool_meanmax_model_architecture.py` |
| #6 | `02c-lstm-bahdanau-jointattn-wordpiece-split-meanmax-train.ipynb` | `02c_wordpiece_joint_split_meanmax_model_architecture.py` |
| #7A | `02d-lstm-sdpa-crossattn-glove-meanmax-train.ipynb` | `02d_glove_sdpa_cross_meanmax_model_architecture.py` |
| #7B | `02d-lstm-sdpa-crossattn-glove-stopmask-train.ipynb` | `02d_glove_sdpa_cross_stopmask_model_architecture.py` |
| #7C | `02d-lstm-sdpa-crossattn-glove-sdpapool-stopmask-train.ipynb` | `02d_glove_sdpa_cross_sdpapool_stopmask_model_architecture.py` |
| #8 | `02d-lstm-sdpa-crossattn-wordpiece-stopmask-train.ipynb` | `02d_wordpiece_sdpa_cross_stopmask_model_architecture.py` |
| #9A | `02e-lstm-sdpa-jointattn-glove-split-meanmax-train.ipynb` | `02e_glove_joint_split_meanmax_model_architecture.py` |
| #9B | `02e-lstm-sdpa-jointattn-glove-split-stopmask-train.ipynb` | `02e_glove_joint_split_stopmask_model_architecture.py` |

Names are branch-local; avoid collisions when extracting GloVe/WordPiece artifacts into a common directory. For new architectures agree on distinct canonical names, `ATTENTION_TYPE`, notebook path/setup copy list, run and artifact directories. Keep `MODEL_TYPE='LSTM_attention'` and `Quora-Question-Pairs/LSTM_attention` shared experiment. #4C artifacts in `artifacts/models/lstm_bahdanau_crossattn_wordpiece_meanmax`; #4B uses `..._stopmask`. GloVe #3/#5A use `ARTIFACT_DIR` for per-run output, WordPiece `MODEL_ARTIFACT_DIR`. #5A uses `artifacts/lstm_bahdanau_jointattn_glove_split_meanmax`, `ATTENTION_TYPE="MultiHead-Bahdanau-Joint-Split-Pool-MeanMax"`. Its automatic architecture export selects `TokenConfig`, `ModelConfig`, `AdditiveJointAttentionHead`, `MultiHeadJointAttention`, `MaskedMeanMaxPool`, `QuoraSiameseClassifier` and creates the config instances; ZIP explicitly includes the script at root. #5B uses `artifacts/lstm_bahdanau_jointattn_glove_split_stopmask` and its distinct StopMask run identity; exporter selects the two learned pool classes instead of MeanMax. #5C uses `artifacts/lstm_bahdanau_jointattn_glove_jointpool_meanmax` and `ATTENTION_TYPE="MultiHead-Bahdanau-Joint-Pool-MeanMax"` (registered run/model `LSTM_attention-MultiHead-Bahdanau-Joint-Pool-MeanMax-Whitespace-v1`, version 1); same exporter class list as #5A.

#6 uses `artifacts/models/lstm_bahdanau_jointattn_wordpiece_split_meanmax` and `ATTENTION_TYPE="MultiHead-Bahdanau-Joint-Split-Pool-MeanMax"`; `TOKENIZER_TYPE="Wordpiece"`. Exporter selects `ModelConfig`, `AdditiveJointAttentionHead`, `MultiHeadJointAttention`, `MaskedMeanMaxPool`, `QuoraSiameseClassifier` (five cells, confirmed exported). The worker uses the same WordPiece model/data interfaces as #4C.

#7A uses `artifacts/lstm_sdpa_crossattn_glove_meanmax`, `ATTENTION_TYPE="MultiHead-SDPA-Cross-Pool-MeanMax"`, `TOKENIZER_TYPE="Whitespace"`. Exporter selects `TokenConfig`, `ModelConfig`, `MultiHeadCrossAttention`, `MaskedMeanMaxPool`, `QuoraSiameseClassifier` (five cells, confirmed exported). The nine worker checks cover progress, NCCL device, progress messages, cross attention, `need_weights=False`, MeanMax, modular main, embedding unfreeze and DDP rewrap. These substring checks are not functional tests.

#7B uses `artifacts/lstm_sdpa_crossattn_glove_stopmask`, `ATTENTION_TYPE="MultiHead-SDPA-Cross-Pool-StopMask"`, `TOKENIZER_TYPE="Whitespace"`. Exporter selects TokenConfig, ModelConfig, MultiHeadCrossAttention, AdditivePoolingHead, MultiHeadAdditivePooling and QuoraSiameseClassifier (six cells exported). Eleven worker substring checks cover #7A infrastructure, replacing MeanMax with learned pooling and adding StopMask buffer/fallback checks. NLTK stopwords prepared once in parent; workers read the corpus and construct identical masks. All class definition cells needed by the worker must begin with `# worker`.

#7C uses `artifacts/lstm_sdpa_crossattn_glove_sdpapool_stopmask`, `ATTENTION_TYPE="MultiHead-SDPA-Cross-SDPAPool-StopMask"`, `TOKENIZER_TYPE="Whitespace"`. Exporter selects TokenConfig, ModelConfig, MultiHeadCrossAttention, MultiHeadSDPAPooling and QuoraSiameseClassifier (five cells exported). Twelve worker substring checks include learnable query and SDPA pooling, StopMask buffer/fallback and the existing shared infrastructure. The actual canonical worker source ends in `-train.ipynb`; the executed snapshot supplied here does not. Synchronize exact source and paths before subsequent runs.

#8 uses `artifacts/models/lstm_sdpa_crossattn_wordpiece_stopmask`, `ATTENTION_TYPE="MultiHead-SDPA-Cross-AdditivePool-StopMask"`, `TOKENIZER_TYPE="Wordpiece"`. Preserve the existing dynamic naming style (prefix from `NOTEBOOK_PATH.stem.split("-")[0]`, then the distinct suffix). Exporter selects ModelConfig, MultiHeadCrossAttention, AttentionHead, MultiHeadAttention and QuoraSiameseClassifier (five cells exported). Nine worker checks include progress, NCCL device, progress messages, cross-attention, `need_weights=False`, additive pooling, WordPiece offsets, StopMask fallback and refactored main. Keep the same source in the attached WordPiece assets as in the actual training notebook.

#9A uses `artifacts/lstm_sdpa_jointattn_glove_split_meanmax`, `ATTENTION_TYPE="MultiHead-SDPA-Joint-Split-Pool-MeanMax"`, `TOKENIZER_TYPE="Whitespace"`. The five exported classes are TokenConfig, ModelConfig, MultiHeadJointAttention, MaskedMeanMaxPool and QuoraSiameseClassifier. #9B uses distinct artifact path `artifacts/lstm_sdpa_jointattn_glove_split_stopmask` and identity `MultiHead-SDPA-Joint-Split-Pool-StopMask`; use the verified dynamic `MODEL_SCRIPT = ROOT_DIR / (f"{NOTEBOOK_PATH.stem.split('-')[0]}" "_glove_joint_split_stopmask_model_architecture.py")` style.

Automatic exporter reads notebook class definitions; #4C exports five cells (`ModelConfig`, `AdditiveCrossAttentionHead`, `MultiHeadCrossAttention`, `MaskedMeanMaxPool`, `QuoraSiameseClassifier`), injects imports for torch/nn/F/inspect/packed RNN and creates `model_cfg`. Other variants may need `TokenConfig` and additional classes; inspect dependencies, not just class names. Always add new attention/pool class to exporter, test exported class import/forward and state-dict roundtrip, keep same source as executed worker. Preserve `%updatereqs` and architecture/requirements artifacts.

### MLflow migration and return ZIP

1. Import a backup of the latest shared SQLite DB to working root; look up existing experiment, save Windows/Kaggle path roots in `mlflow-path-map.json`, temporarily redirect experiment artifact location to working `mlruns` root before tracker initialization. Preserve checks already in the existing path-migration cell. Do not add a separate launch-time migration guard (user explicitly requested omission on December 21).
2. Training logs genuine configs, metrics, history dictionary, checkpoints, model architecture, requirements and registered model. Use rank 0 for shared artifacts. Do not serialize `TrainingHistory` as an object-description string or fabricate executed notebook outputs. Static source copy is not the genuine executed notebook.
3. Restore original Windows experiment URI and only current-session Kaggle-root URIs in `runs.artifact_uri`, `logged_models.artifact_location`, `model_versions.source` and `model_versions.storage_location` where columns exist. Take consistent SQLite `.backup()`, create `/kaggle/working/qqp-transfer.zip` containing original DB basename, newly generated `mlruns/`, correct model artifact directory and explicit architecture `.py` at ZIP root. From #9A onward, omit redundant local `state_dict.pth` only from the `ARTIFACT_DIR` loop (keep local checkpoint in Kaggle); preserve every file in `MLFLOW_DIR`, including logged portable weights and the registered model. No extra file-existence/duplication verification or skip log requested. Do not include temporary worker or regenerate/delete persistent tokenizer.
4. Download and inspect ZIP, back up local DB, merge new files in correct branch locations without deleting history, verify Windows URIs and update versioned assets dataset for next run. Save genuine executed Kaggle notebook separately; optionally add it to corresponding MLflow run artifacts manually. Do not overwrite another run's notebook/output or treat failed test DBs as authoritative.

#9A warning: schema revision `f4a9b2c7d1e6` was automatically upgraded in place on the Kaggle working DB; run and export succeeded. Record the actual Kaggle `mlflow.__version__`, match Windows version before using the exported DB, retain a pre-upgrade backup and pin MLflow in future notebooks once the compatible version is known. Do not infer the current version from the warning. Historical Windows MLflow 3.16.1 vs Kaggle 3.18.0 caused Alembic revision mismatch (`b7e2c1a4d9f3` vs `f4a9b2c7d1e6`). Use compatible versions, back up first and use supported migration tooling; never manually stamp schema revision. Local project historical root: `C:/Users/98922/Documents/python_scripts/AI/projects/quora-questions-pairs`; DB `mlflow-quora-questions-pairs.db`, run artifacts `mlruns/Quora-Question-Pairs/LSTM_attention/<run_id>/artifacts/`.

### #6 export incident — skipped parent-side migration (December 9)

The uploaded notebook contains the migration cell (`# Identify the existing experiment`, zero-based cell 47), but its execution count is `None`. The worker-generation/launch cell ran (execution count 54) and registration succeeded. The final ZIP cell (execution count 56) failed immediately when reading `PATH_MAP_FILE`. The worker logs explicitly show the experiment artifact URI still pointing at the Windows root `file:///C:/Users/98922/Documents/python_scripts/AI/projects/quora-questions-pairs/mlruns/Quora-Question-Pairs/LSTM_attention` and the run URI beneath it at `e4d82191720a4f559a6a4a6011855797/artifacts`. Printing the configured Kaggle `MLFLOW_DIR` does not prove that MLflow used it. The setup also reused an existing working database rather than importing a fresh one; do not assume the working DB matches the newest attached dataset.

- **Recovery:** preserve the existing Kaggle session; do not rerun training, clean the model artifact directory or change the experiment location after training just to create the missing map. Read run/experiment URIs from the actual DB, resolve the local paths on Linux (e.g. `mlflow.utils.file_utils.local_file_uri_to_path` then `Path.resolve()`), and verify that the run artifacts, registered model files, checkpoint and architecture script exist. The Windows-looking URI may resolve to an unexpected Linux directory; verify instead of guessing. If the files and DB already point to the original Windows URIs, no normal Kaggle→Windows rewrite is needed for those entries. Inspect registered-model URI fields as well; do not assume every DB field is correct. Take a consistent SQLite backup and package actual MLflow files under `mlruns/Quora-Question-Pairs/LSTM_attention/`, preserving relative paths; include the run-specific model artifact directory and architecture at ZIP root. Inspect ZIP entries, SQLite integrity and run/model references before importing. If any physical artifacts are absent, do not claim a complete recovery. A recovery cell was supplied in chat, but its execution/download/import is not verified by the supplied notebook.
- **Prevent recurrence (user's final workflow):** run the existing parent-side MLflow path-migration cell before tracker initialization and training, then restore paths and export as usual. The extra parent launch-time map/DB guard was previously recommended but explicitly rejected by the user on December 21; do not reintroduce it. Existing migration cell retains its own checks. #7A/B/C, #8 and #9A/B saved outputs confirm migration/export success without the extra guard. Keep path migration in parent, not DDP ranks; synchronize canonical notebook and latest DB. Check imported database compatibility and preserve earlier history. Do not add a `# worker` marker to the parent launch cell.


### Git promotion and canonical main filenames

User reported cherry-picking #5A commit `65c2053` from `experiment/lstm-attention-whitespace` into `promote/experiment-5a`, resolving the modify/delete handoff conflict by retaining its deletion on main. PR #1 in `a1mohamad/quora-questions-pairs-research` contained the two #5A source files; subsequent user terminal listing on `main` showed both #5A files alongside the legacy files. User wants `LSTM-attention-train.ipynb` and `model_architecture.py` to become the canonical #5A versions, removing the duplicate experiment-named files from main while retaining experiment history on its branch. The proposed separate refactor branch uses copy, explicit `git rm`, updates internal notebook/architecture export paths, explicit staging, PR and review; protect the unfinished WordPiece notebook from accidental staging. Canonical refactor completion and error-analysis compatibility have not been verified. This Git change does not change experimental scores or MLflow identities.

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
- **Next step:** prepare #9C from genuine executed #9B (1), preserve joint SDPA and learned additive StopMask, use one joint pair vector (768 features, no separate comparison features) as described in Section 4. Keep #9A as the leading SDPA F1 baseline and #5A as overall leader. Verify #9B exported DB uses compatible local MLflow; preserve backups and confirm previous #6 recovery and #7A/B/C/#8/#9A/B physical ZIP/Windows imports when available. Run existing migration cell, no additional launch guard; keep corrected two ZIP loops (exclude only local redundant state_dict.pth). Clear old outputs, synchronize canonical source with assets, validate architecture/worker then train. Proceed with approved #9D, then #10 transfers the best #9 configuration to WordPiece. Three screening runs remain. Shortlist finalists for matched HPO, repeated seeds and held-out testing before ESIM/scratch BERT-style encoder/pretrained BERT fine-tuning. #9C/D not implemented or trained for this update.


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
