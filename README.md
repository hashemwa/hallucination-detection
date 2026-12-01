# Detecting Hallucinations in AI-Generated News Summaries

Final project for CSE 842 (Natural Language Processing) at Michigan State University.

Aryan Sharma, Yernar Bakatay, Wahid Hashem, Fiesal Aloud

## What this is

LLMs sometimes put things in a summary that the article never said. We try to catch that automatically: given a news article and an LLM summary of it, predict whether the summary contains a hallucination.

We use the news summarization part of [RAGTruth](https://github.com/ParticleMedia/RAGTruth) (5,658 summaries written by six LLMs, with human-annotated hallucination spans) and compare three models:

- Logistic Regression on 5 word-overlap features
- DeBERTa NLI, zero-shot
- The same DeBERTa NLI model fine-tuned on RAGTruth

## Files

- `eda.ipynb`: data exploration on the training split
- `analysis.ipynb`: all models, validation results, test results, and error analysis
- `response.jsonl`, `source_info.jsonl`: the RAGTruth data, unchanged

## Running it

You need Python with `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `torch`, and `transformers`.

The fine-tuned model is not in this repo because it is about 700 MB. Section 7 of `analysis.ipynb` trains it and saves it to `models/deberta-nli-ragtruth`. Training needs a GPU with around 9 GB of memory. Sections 1 to 6 run fine without one, just slowly for the zero-shot part.

Two things to know:

- Section 7 retrains and overwrites the saved model every time it runs. GPU training is not exactly repeatable, so a new run will give slightly different numbers than the ones below (validation F1 moved by about 0.006 when we tried it).
- Sections 8 and 9 load the model from `models/deberta-nli-ragtruth`. If you already have it there, run everything above section 8 except the training cell in section 7 (the one that calls `fine_tune`).

## Results

Official RAGTruth test split, 900 news summaries. Hallucinated is the positive class.

| Model | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.336 | 0.647 | 0.442 | 0.678 |
| DeBERTa zero-shot | 0.300 | 0.848 | 0.443 | 0.680 |
| DeBERTa fine-tuned | 0.357 | 0.789 | 0.492 | 0.750 |

The thresholds for both DeBERTa models were picked on a dev set held out from training, not on test.

For reference, the RAGTruth paper reports F1 of 0.476 for prompting GPT-4-turbo and 0.591 for a fine-tuned Llama-2-13B on summarization. We copied those from the paper and did not rerun them.

## Limitations

DeBERTa only reads 512 tokens, so most articles get cut off. This is the main weakness: on truncated articles the fine-tuned model flags 65% of clean summaries, compared to 13% when the whole article fits. Splitting long articles into chunks is the obvious next step and we did not get to it.

We also only predict whether a summary has a hallucination, not which words are hallucinated.
