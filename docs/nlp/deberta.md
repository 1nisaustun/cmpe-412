# Validation errors and the incomplete DeBERTa experiment

The winning DistilBERT checkpoint from the 3e-5 run (epoch 4) reproduced **0.638794 Macro F1** on the original 525 validation emails. It routed 335 correctly and missed 190. Reaching 0.70 requires a gain of 6.12 percentage points. The initial test scores were already known. This diagnosis and the final experiment use the training and validation splits. [Reproduced metrics](../../results/nlp/deberta_v3_small/diagnosis/summary.json)

## Where routing breaks down

| True queue | Emails | Predicted in queue | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Technical Support | 105 | 88 | 0.534 | 0.448 | 0.487 |
| Billing and Payments | 105 | 77 | 0.870 | 0.638 | 0.736 |
| Returns and Exchanges | 105 | 131 | 0.511 | 0.638 | 0.568 |
| Service Outages and Maintenance | 105 | 115 | 0.739 | 0.810 | 0.773 |
| Sales and Pre-Sales | 105 | 114 | 0.605 | 0.657 | 0.630 |

DistilBERT recovered only 47 of 105 Technical Support emails. It sent 21 to Returns and Exchanges and 20 to Sales and Pre-Sales. Returns attracted 64 false positives. The two largest bidirectional confusions were Technical Support ↔ Returns (21 + 14 = 35) and Sales ↔ Returns (20 + 13 = 33). Together they accounted for 68 of the 190 errors. [Confusion counts](../../results/nlp/deberta_v3_small/diagnosis/confusion.csv) · [Class metrics](../../results/nlp/deberta_v3_small/diagnosis/per_class.csv)

The same two pairs had the highest lexical similarity in the **training** emails. Cosine similarity between class means was 0.834 for Technical Support and Returns, and 0.822 for Sales and Returns. We fitted TF–IDF on the 2,450 training texts, using word unigrams and bigrams, English stop-word removal, minimum document frequency two and sublinear term frequency. The means summarize shared wording. [Training class similarities](../../results/nlp/deberta_v3_small/diagnosis/train_class_cosines.csv)

| Validation row, zero-based | Supplied queue → predicted queue | What the email says |
|---:|---|---|
| 1 | Returns → Technical Support | A sound card has an Ubuntu driver compatibility problem. The text describes an actionable technical issue and gives no explicit return request. |
| 6 | Technical Support → Sales | The sender asks about CRM integration, available tools, setup costs and training. Both technical and purchasing cues appear in the same request. |
| 15 | Billing → Returns | The sender explicitly reports being charged twice during renewal. The billing cue is present and the model still misroutes the email. |

The first two cases illustrate how an assigned queue can depend on routing context beyond the visible text. The third shows a model error on a clear request. These examples were selected for illustration. They do not establish a dataset-wide annotation error rate. [Ordered validation predictions](../../results/nlp/deberta_v3_small/diagnosis/validation_rows.csv)

## Other data checks

- **Class support and length.** Each queue has 490 training and 105 validation examples. Only two validation emails exceeded the incumbent's 256-WordPiece limit. One was misrouted. The other 189 errors occurred within the limit.
- **Missing subjects.** There were 21 errors among 64 emails with a blank subject (32.8%) and 169 among 461 with a subject (36.7%). Missing subjects did not coincide with a higher observed error rate on this split.
- **Templates.** Normalized full text and body had zero exact matches across train and validation. At a prespecified lexical cosine cutoff of 0.85, 36 validation emails had a close training neighbor. All qualifying pairs shared the queue label. The model missed 2 of those 36, compared with 188 of the other 489. Similar wording may make a small subset easier. This threshold can miss paraphrases.
- **Repeated subjects.** Seven of 2,094 distinct nonempty training subjects appeared under multiple queues. None of those seven matched a validation subject. These checks provide stronger evidence for overlap in intent and vocabulary than for contradictory near-duplicate labels at the chosen cutoff. [Diagnostic counts](../../results/nlp/deberta_v3_small/diagnosis/summary.json)

## Attempted protocol

The attempted run used the original Microsoft checkpoint at revision `a36c739020e01763fe789b4b85e2df55d6180012`. DeBERTa-v3 uses replaced-token detection during pretraining. This experiment asks whether its representations improve separation between queues. The installed Transformers version loads the small checkpoint through the DeBERTa-v2 architecture with native SentencePiece tokenization and eager attention. [Microsoft model card](https://huggingface.co/microsoft/deberta-v3-small) · [DeBERTaV3 paper](https://arxiv.org/abs/2111.09543)

Use seed 42, float32 on MPS, batch size 16, dynamic padding to at most 256 tokens and full fine-tuning. Keep AdamW weight decay 0.01, peak learning rate 2e-5, linear warmup for 77 of the planned 770 updates and linear decay. Evaluate after each epoch, keep the earliest maximum validation Macro F1, and stop after two consecutive epochs without strict improvement or after epoch five. The matched 2e-5 control scores were 0.622043 for DistilBERT and 0.606574 for BERT. The incumbent to beat is the 3e-5 DistilBERT at 0.638794. An exact tie retains the incumbent. [Prior validation comparison](../../results/nlp/followup/validation_comparison.csv)

## Historical preflight timing

On the M4 Pro with 24 GiB unified memory, the original model completed native MPS forward, backward and AdamW updates with CPU fallback disabled. The first encoder layer had a finite nonzero gradient and the classifier weights changed. Saving and reloading the model and tokenizer reproduced probabilities for three training emails with maximum absolute difference 0.0.

| Local measurement | Result |
|---|---:|
| Weighted training seconds per update, first / repeat pass | 0.361 / 0.302 |
| Weighted validation seconds per batch, first / repeat pass | 0.124 / 0.096 |
| Benchmark elapsed time | 13.09 s |
| Projected five-epoch run including setup, saves and reload | 4.34 min |
| Budget projection including benchmark and 10% compute allowance | **4.99 min of 15 min** |

The benchmark used 12 strata of real shuffled training batches and eight strata of ordered validation batches, ranked by padded positions. After two warm-ups per mode it timed two passes over a representative batch per stratum with MPS synchronization. The estimate weights by the number of batches represented, projects one first pass and four repeat passes, and includes up to five best-checkpoint writes. The benchmark's temporary weights are discarded. [Raw samples and timing calculation](../../results/nlp/deberta_v3_small/benchmark.json)

## Observed termination

The full run stopped during `loss.backward()` in epoch one. The last printed progress update was 50 of 154. The allocator reported 10.09 GiB for MPS tensors, 19.79 GiB in other allocations and a 30.19 GiB limit when requesting another 375.29 MiB. The short preflight did not capture this sustained-training memory behavior. The run completed zero epochs, produced no validation-selected checkpoint and has no final performance score. The workstream closed with the successful BERT and DistilBERT experiments. [Recorded outcome](../../results/nlp/deberta_v3_small/status.json) · [Final Transformer results](../../results/nlp/optimized/report.md)
