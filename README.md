# AI_powered_paraphrasing_tool

A console-based paraphrasing tool built with Hugging Face Transformers. It generates paraphrased text using a fine-tuned T5 model, automatically selects the most meaning-preserving candidate, applies grammar correction, and evaluates output quality using semantic similarity, ROUGE-L, and BLEU.

## Overview

This tool takes a block of input text and:
- Generates multiple paraphrase candidates using **T5 (`ramsrigouthamg/t5_paraphraser`)**
- Filters out candidates that are near-identical to the original
- Selects the candidate with the highest semantic similarity to the original meaning
- Falls back to the (grammar-corrected) original if no candidate meets a minimum quality bar — protecting against hallucinated or off-topic output
- Applies grammar and spelling correction (`language_tool_python`)
- Evaluates the final output using semantic similarity (Sentence-BERT), ROUGE-L, and BLEU

## Tech Stack

- **Transformers (Hugging Face)** — T5 model for paraphrase generation
- **PyTorch** — model inference backend
- **language-tool-python** — grammar and spelling correction
- **sentence-transformers** — semantic similarity scoring (`all-MiniLM-L6-v2`)
- **rouge-score / sacrebleu** — standard NLP evaluation metrics
- **pandas** — results tabulation

## Installation

```bash
pip install transformers sentencepiece torch language-tool-python sentence-transformers rouge-score sacrebleu
```

## Project Structure (Notebook Blocks)

### Step 1 — Install Dependencies
Installs all required libraries: `transformers` and `sentencepiece` for the T5 model, `torch` as the deep learning backend, `language-tool-python` for grammar checking, `sentence-transformers` for similarity scoring, and `rouge-score`/`sacrebleu` for evaluation metrics.

### Step 2 — Imports
Imports the model classes (`AutoTokenizer`, `AutoModelForSeq2SeqLM`), the grammar checker, similarity model, and evaluation metric libraries used throughout the pipeline.

### Step 3 — Load the Paraphrasing Model
Loads the T5 tokenizer and model (`ramsrigouthamg/t5_paraphraser`) from the Hugging Face Hub, and moves the model to GPU if available, otherwise CPU. Model weights are cached locally after the first download.

### Step 4 — Paraphrase Generation
Defines `generate_paraphrases()`, which tokenizes the input with the required `"paraphrase: "` prefix and generates multiple candidates using **sampling-based generation** (`do_sample=True`, `top_k=50`, `top_p=0.92`, `temperature=0.8`, `repetition_penalty=1.2`) rather than deterministic beam search. Sampling was chosen after testing showed beam search tends to return output nearly identical to the input on simple sentences.

### Step 5 — Load Quality-Check Tools
Initializes the three tools used to evaluate output quality: `LanguageTool` (grammar/spelling), a Sentence-BERT model (semantic similarity), and a ROUGE scorer.

### Step 6 — Quality-Check Functions
Defines the evaluation functions:
- `check_grammar()` — detects grammar/spelling issues and returns a corrected version of the text
- `semantic_similarity()` — cosine similarity between sentence embeddings of the original and paraphrase (0–1; higher = meaning better preserved)
- `rouge_l_score()` — longest common subsequence overlap between original and paraphrase
- `bleu_score()` — standard n-gram precision metric

### Step 7 — Pipeline Execution and Evaluation
Runs the full pipeline across a set of test sentences: generates 5 candidates per sentence, filters out exact copies of the original, selects the candidate with highest semantic similarity, applies a **minimum similarity threshold (0.75)** with fallback to the corrected original if no candidate qualifies, grammar-corrects the result, and scores it. Results are compiled into a pandas summary table with per-example and averaged metrics.

## Sample Results

| Original (shortened) | Semantic Similarity | ROUGE-L | BLEU | Grammar Issues |
|---|---|---|---|---|
| Researchers observed that certain genetic variations increase diabetes likelihood... | 0.9459 | 0.6154 | 34.99 | 0 |
| The study found that regular exercise significantly reduces cardiovascular risk... | 0.9865 | 0.9143 | 69.34 | 0 |
| Despite facing several technical setbacks during development, the team... | 0.8562 | 0.4000 | 25.96 | 0 |
| He didn't want to go to the party but his friends convinced him... | 0.9667 | 0.8649 | 48.81 | 0 |
| **Average** | **0.9388** | **0.6987** | **44.78** | **0** |

## Design Decisions

- **Sampling over beam search**: beam search initially produced near-copies of the input on simple sentences (similarity ≈ 1.0), which fails the "originality" requirement despite scoring well on meaning preservation.
- **Similarity-based candidate selection with a quality gate**: pure sampling occasionally hallucinates unrelated content (observed similarity as low as 0.24 in testing). Rather than trusting any generated output, the pipeline only accepts a candidate if it clears a minimum similarity threshold; otherwise it falls back to the corrected original. This prioritizes reliability over always forcing a "creative" rewrite.
- **Grammar correction applied after paraphrase selection**, not before — corrections are evaluated against the final output shown to the user, not an intermediate draft.

## Known Limitations
- Some paraphrases may contain redundant wording or repeated ideas.
- General-purpose grammar correction may incorrectly modify domain-specific terminology or scientific abbreviations.
- Semantic similarity models may overlook subtle logical changes despite high similarity scores.
- Short, already well-written sentences often receive only minor edits.

## Conclusion


This project demonstrates a complete transformer-based paraphrasing pipeline that combines modern NLP generation with automated quality control.

Rather than accepting the first generated sentence, the system evaluates multiple paraphrases, selects the one that best preserves meaning, applies grammar correction, and validates the result using Semantic Similarity, ROUGE-L, and BLEU.

The project also documents practical limitations such as hallucination risk, conservative rewriting of simple sentences, and challenges with domain-specific vocabulary. These observations informed design choices such as candidate filtering, similarity-based ranking, and a quality threshold with fallback, making the pipeline more reliable for real-world use.

