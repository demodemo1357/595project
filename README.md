# Misinformation Detection

Binary classification of English news: **True (0)** or **False (1)**.

LR, SVM, and XGBoost use averaged BERT word-table embeddings. SFT BERT uses the full encoder with one output logit and BCE loss, trained for two epochs. All models share the `bert-base-uncased` tokenizer.

Use Python 3.11+ and PyTorch. BERT training requires a CUDA GPU.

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

For prediction, choose `lr`, `svm`, `xgb`, or `bert`. Data comes from [GossipCop++](https://huggingface.co/datasets/Jinyan1/GossipCop). Downloads and training outputs are generated locally.
