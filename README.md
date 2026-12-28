# LLM Architecture and Inference Assignment

A notebook that works through the core steps of a large language model using small examples: tokenization, next-token prediction, sampling and causal self-attention. Everything after tokenization is written in plain NumPy.

Notebook: [`Koteswara rao_LLM_Assignment.ipynb`](Koteswara%20rao_LLM_Assignment.ipynb)

## Tasks

| Task | What it does |
|---|---|
| 1. Tokenization | Splits three prompts with the `distilbert-base-uncased` tokenizer and compares word and token counts |
| 2. Next-token prediction | Turns logits into probabilities with a numerically stable softmax, then picks the greedy token |
| 3. Sampling | Compares temperature values, top-k and top-p on the same logits |
| 4. Causal self-attention | Computes scaled dot-product attention with a mask that hides future tokens |
| 5. Debugging | A corrected inference program with a stable softmax, a temperature check and a probability-sum check |

## Results

**Tokens are not words.** Punctuation and hyphens become separate tokens, so "Transformers use self-attention mechanisms." has 4 words but 7 tokens.

**Temperature controls how concentrated the probabilities are.** Lower values favour the top token; higher values spread probability out.

| Token | T = 0.5 | T = 1.0 | T = 1.5 |
|---|---|---|---|
| Python | 0.8650 | 0.5999 | 0.4632 |
| Java | 0.0958 | 0.1997 | 0.2225 |
| SQL | 0.0289 | 0.1096 | 0.1491 |
| Excel | 0.0071 | 0.0544 | 0.0935 |
| Power BI | 0.0032 | 0.0365 | 0.0716 |

**Top-k and top-p can agree.** Here top-k (k = 3) and top-p (p = 0.9) both keep Python, Java and SQL, because those three tokens together hold about 91% of the probability.

**The causal mask blocks future tokens.** Each row of attention weights only covers the current and earlier positions:

```
[[1.     0.     0.    ]
 [0.3302 0.6698 0.    ]
 [0.2483 0.2483 0.5035]]
```

## Setup

```bash
git clone https://github.com/nani42346/LLM-Architecture-Inference-Assignment.git
cd LLM-Architecture-Inference-Assignment
pip install -r requirements.txt
jupyter notebook
```

The first run downloads the tokenizer from Hugging Face, so it needs an internet connection. No GPU or API key is required.
