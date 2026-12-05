# English news dataset

The prediction task has two labels: **0 = True** and **1 = False**. The labels come from GossipCop++ and describe the article's main claim. Misinformation means false or misleading claims presented as facts; writer intent is not annotated. Both human and AI articles can have either label.

The benchmark has 10,480 English articles in 5,240 human-AI story pairs. Train, validation, and test contain 7,336, 1,572, and 1,572 articles. Each split has equal True/False counts and equal human/AI counts within each label. Only `text` is a model input. Writer and story metadata describe the data and keep related articles together; they are not extra prediction targets.

Cleaning removes HTML, links, repeated website lines, error pages, and refusals. Articles must contain 750-5,000 characters and at least 100 words. English checks use a language score of at least 0.99 and at least 98% ASCII letters among alphabetic characters. Names, punctuation, dates, and negation are retained. Exact matches, matching titles, and verified near duplicates are grouped before the story-based 70/15/15 split.

`reports/dataset_audit.json` records the source URLs, hashes, and construction counts. `reports/release_manifest.json` identifies the published CSVs. `metadata/split_assignments.csv` records the selected articles and splits without redistributing news text. Download and build with the commands in the root README. The original builder retains its source-level duplicate audit; the model code uses only the three main GossipCop++ splits.

The source labels are benchmark annotations. This project does not manually verify each claim. The study covers entertainment news and one upstream generator family.

Sources: [GossipCop++](https://huggingface.co/datasets/Jinyan1/GossipCop), [Su et al., NAACL Findings 2024](https://aclanthology.org/2024.findings-naacl.95/), and [FakeNewsNet](https://doi.org/10.1089/big.2020.0062). Upstream terms continue to apply to news text; this repository does not grant additional rights to it.
