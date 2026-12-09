# Misinformation Detection

Binary classification of English news: **True (0)** or **False (1)**.

LR, SVM, and XGBoost use BERT embedding-table lookup and mean pooling. SFT BERT fine-tunes the full encoder with one output logit and BCE loss. Qwen3.5-0.8B uses a LoRA-adapted text backbone and a refitted linear head using last-token and mean-pooled features. Qwen uses its own tokenizer; the other models use `bert-base-uncased`.

Use Python 3.11+ and a CUDA build of PyTorch for neural training. Run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python dataset_595/scripts/download_sources.py
python dataset_595/scripts/build_dataset.py
python models_595/scripts/download_pretrained.py
python models_595/scripts/train_embedding_table.py
python models_595/scripts/train_xgboost_table.py
python models_595/scripts/train_bert_bce.py
python models_595/scripts/predict.py --model bert --input article.txt
```

For the first prediction script, choose `lr`, `svm`, `xgb`, or `bert`.

Qwen uses Transformers 5, so install its requirements in a separate Python environment. Its training has a two-epoch budget with validation-based early stopping. The refit stage chooses pooling and regularization on validation data, then evaluates the selected head on the test set.

```bash
python -m pip install -r models_595/qwen_lora/requirements.txt
python models_595/scripts/download_qwen.py
python models_595/scripts/train_qwen_lora.py --epochs 2 --triangular-kernel
python models_595/scripts/refit_qwen_head.py --stage fit
python models_595/scripts/refit_qwen_head.py --stage test
python models_595/scripts/predict_qwen.py --input article.txt
```

Qwen requires a CUDA GPU with bfloat16 support. `--triangular-kernel` uses the included PyTorch DeltaNet fallback. Data preparation is shared with the other models. Data comes from [GossipCop++](https://huggingface.co/datasets/Jinyan1/GossipCop). Model weights, data, and training outputs are generated locally.
