# Misinformation Detection in Human- and AI-Written News

This project builds an English news classification system with four model options: logistic regression (LR), linear SVM, XGBoost, and supervised fine-tuned BERT. The goal is to compare prediction quality and inference time on the same data.

**Task:** predict the dataset's source label, **True (0)** or **False (1)**. AI authorship alone does not make an article false. We use misinformation to mean false or misleading claims presented as facts. The model learns benchmark labels from article text; it does not retrieve external evidence to verify each claim.

## Models

All models use `BertTokenizerFast` from `bert-base-uncased` and at most 512 tokens, including special tokens.

| Model | Article representation | Training |
|---|---|---|
| BERT table + LR | Mean of content-token vectors from the pretrained BERT word-embedding table, then training-fitted standardization | Binary log loss and L2 regularization |
| BERT table + SVM | The same 768-dimensional word-table means and standardization | Squared hinge loss and L2 regularization |
| BERT table + XGBoost | The same word-table means and training-fitted scaling | Boosted decision trees with binary log loss |
| SFT BERT | Full 12-layer BERT encoder and its pooled `[CLS]` vector | One output logit, `BCEWithLogitsLoss`, two epochs |

The three baselines use only the word-embedding lookup table. They do not run the Transformer encoder or use position/segment embeddings. SFT BERT trains the encoder, pooler, and classification layer together. A positive score predicts False; for LR, XGBoost, and BERT this is equivalent to a False probability greater than 0.5. SVM returns a decision score, not a calibrated probability.

## Dataset

The dataset is derived from [GossipCop++](https://huggingface.co/datasets/Jinyan1/GossipCop). It contains 10,480 English articles, grouped into 5,240 human-AI story pairs. Both versions of a story, and detected duplicate relatives, remain in the same split.

| Split | Articles | True | False |
|---|---:|---:|---:|
| Train | 7,336 | 3,668 | 3,668 |
| Validation | 1,572 | 786 | 786 |
| Test | 1,572 | 786 | 786 |

Each label also has equal human and AI counts. Only article text enters the models. Read [the dataset description](dataset_595/README.md) for cleaning, grouping, and label details. The repository stores the source hashes and split assignments. News text, downloads, model weights, and feature caches are created locally.

## Reported test results

Rows are ordered from lowest to highest F1. Precision, recall, and F1 are calculated for each label and averaged across True and False. AUC treats False as positive. Recall and accuracy are equal here because the test labels are balanced.

| Model | Precision | Recall | Accuracy | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| BERT table + XGBoost | 83.73% | 83.65% | 83.65% | 83.64% | 92.39% |
| BERT table + LR | 84.51% | 84.35% | 84.35% | 84.33% | 92.11% |
| BERT table + SVM | 84.77% | 84.41% | 84.41% | 84.38% | 92.13% |
| SFT BERT (BCE) | 87.36% | 87.21% | 87.21% | 87.20% | 95.60% |

![Test score comparison](report_595/figures/encoder_comparison.png)

Selected LR/SVM settings are `C=0.001` and `C=0.0001`. XGBoost uses depth 4, learning rate 0.05, and 614 trees. Settings are selected on validation data. SFT BERT reports the checkpoint after exactly two epochs.

### Inference time

These are medians of three full test passes after warmup, with batch size 16. Timing starts from cleaned text and includes tokenization, feature construction, prediction, and BERT's CPU/GPU transfers. Model loading and disk access are excluded. The baselines use four CPU threads; BERT uses GPU inference with bfloat16 computation. The per-article value is an average cost during batch processing.

| Model | Device | 1,572 articles (s) | ms/article |
|---|---|---:|---:|
| BERT table + XGBoost | CPU | 1.79 | 1.14 |
| BERT table + LR | CPU | 2.05 | 1.31 |
| BERT table + SVM | CPU | 2.03 | 1.29 |
| SFT BERT (BCE) | GPU | 7.11 | 4.52 |

These times depend on hardware and batch size. They describe this CPU/GPU deployment setup. The word-table models give fast inference, while SFT BERT gives the highest measured classification scores.

## Repository contents

- `dataset_595/`: source downloader, dataset builder, split metadata, and data checks.
- `models_595/scripts/`: word-table baselines, one-logit BERT training, article inference, and timing code.
- `results/`: the reported scores, timing repetitions, and test predictions without article text.
- `report_595/`: ACL LaTeX source, figure files, and [the compiled report](report_595/report.pdf). Some writing sections are still drafts.

## Setup

Use Python 3.11 or newer; the recorded experiments used Python 3.13. Create the environment below, then install a PyTorch build for your platform from [the official installation page](https://pytorch.org/get-started/locally/) in that environment. BERT training uses CUDA, bfloat16, and fused AdamW. The three baselines can train on CPU.

```bash
git clone https://github.com/demodemo1357/595project.git
cd 595project
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
# Install PyTorch here using the command from the official selector.
python -m pip install -r requirements.txt
```

## Reproduce the experiments

Run all commands from the repository root. The source downloader checks the exact upstream file hashes, and the builder preserves the saved story-based construction. The original source audit is retained; model experiments use only the main train/validation/test files.

```bash
python dataset_595/scripts/download_sources.py
python dataset_595/scripts/build_dataset.py
python models_595/scripts/verify_data.py
python -m unittest discover -s dataset_595/tests -v
python -m unittest discover -s models_595/tests -v
python models_595/scripts/download_pretrained.py
```

Train LR and SVM, then XGBoost. These commands create the 768-dimensional means from BERT's word table; they do not need a trained BERT classifier.

```bash
python models_595/scripts/train_embedding_table.py
python models_595/scripts/train_xgboost_table.py
```

Train the one-logit BERT classifier for two epochs, then measure inference time:

```bash
python models_595/scripts/train_bert_bce.py
python models_595/scripts/benchmark_inference.py
```

BERT uses a microbatch of 4 and an effective batch of 16. Validation F1 selects the linear classifiers and XGBoost settings; validation log loss controls XGBoost early stopping. The test set is used for the final comparison. Completed runs are protected against accidental overwriting. Fresh training can vary with the software and hardware environment; the original reported predictions remain in `results/predictions/`.

## Classify an article

After training the selected model, save the article as UTF-8 text and run:

```bash
python models_595/scripts/predict.py --model lr --input article.txt
python models_595/scripts/predict.py --model svm --input article.txt
python models_595/scripts/predict.py --model xgb --input article.txt
python models_595/scripts/predict.py --model bert --input article.txt
```

You can also pass `--text "Article text here"`. BERT uses GPU when available and supports `--device cpu`. The command returns the predicted label and False-class score. LR, XGBoost, and BERT also return a False probability. Checkpoints are local outputs of the training commands; they are not included in Git.

## Figures and report

Compile the existing report without downloading data or training:

```bash
cd report_595
latexmk -pdf main.tex
```

After reproducing all model runs, regenerate the figures and result blocks from the repository root:

```bash
python report_595/scripts/make_dataset_figures.py
python report_595/scripts/make_embedding_pca.py
python report_595/scripts/make_model_results.py
```

The PCA is fitted on training word-table vectors and then applied to all splits. Report updates keep the model rows in ascending F1 order. References start on a separate page.

## References

Full entries are in [references.bib](report_595/references.bib). The source dataset is described by [Su et al. (NAACL Findings 2024)](https://aclanthology.org/2024.findings-naacl.95/). Recent related work includes [Wang et al. (NAACL 2025)](https://aclanthology.org/2025.naacl-long.142/), [Peng et al. (ACL 2025)](https://aclanthology.org/2025.acl-long.674/), [Farhangian et al. (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.1013/), and [Xu et al. (ACL 2026)](https://aclanthology.org/2026.acl-long.546/).

Upstream data, pretrained models, and ACL style files retain their original terms. No additional rights to third-party news text or model weights are granted by this repository.
