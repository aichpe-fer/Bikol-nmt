# Bikol-nmt: Low-Resource Neural Machine Translation for Northern & Southern Catanduanes Bikol

Capstone project (CSTRACKC2, Data Mining). A LoRA-fine-tuned NLLB-200 model that translates **Northern Bikol and Southern Bikol → English**, served through a FastAPI backend and a Bootstrap web interface.

- **Author:** [TODO: your name]
- **Adapter on Hugging Face:** [TODO: paste your Hugging Face link]
- **Live demo:** run `notebooks/03_run_demo_colab.ipynb` (creates a temporary public link on a Colab T4 GPU)

## Summary of results

| Model | BLEU ↑ | chrF++ ↑ | TER ↓ |
|---|---|---|---|
| Zero-shot NLLB-200-distilled-600M | 18.75 | 38.18 | 74.30 |
| **Fine-tuned LoRA (this project)** | **33.82** | **51.74** | **51.61** |

Test set: 231 held-out sentence pairs, each in both dialects (462 translations). Mean API latency: **190 ms** per request on a Colab T4 GPU (target: under 300 ms).

## Repository structure
```
Bikol-nmt/
├── README.md
├── requirements.txt
├── train.py                 LoRA fine-tuning script (command line)
├── main.py                  FastAPI service (POST /api/v1/translate, POST /api/v1/feedback)
├── web/index.html           Web interface
├── adapter/best/            LoRA adapter (about 10 MB)
├── data/                    Cleaned corpus and train / validation / test splits
├── results/                 Evaluation tables, loss curve, latency tables, error analysis
└── notebooks/
    ├── 01_data_cleaning.ipynb
    ├── 02_baseline_and_lora.ipynb     training and evaluation (training code)
    └── 03_run_demo_colab.ipynb        runs the API and web app
```

## Data

| Item | Value |
|---|---|
| Aligned sentence pairs | 1,543 (English, Northern Bikol, Southern Bikol) |
| Train / validation / test | 1,080 / 232 / 231 (70% / 15% / 15%) |
| Training examples | 2,160 (each pair used once per dialect) |
| Exact or near-duplicate overlap between splits | none found (`results/leakage_and_overlap.json`) |

**Source and creation.** The English sentences were generated with an AI tool. The Northern and Southern Bikol translations were written by the author, a speaker of Catanduanes Bikol. [TODO: add your validation, for example "A native speaker reviewed 150 randomly chosen rows and corrected X (Y%)."]

**Cleaning.** HTML and special characters removed, Unicode and quotes normalised, empty rows and duplicates checked, missing category filled, personal-information check run. Every step and its row counts are in `results/cleaning_log.csv`. [TODO: mention whether you standardised the `l`/`r` spelling variants.]

**Known issues.** About 22% of rows have identical Northern and Southern text, sentences are short (about 6 words on average), and many follow similar templates.

## Method

- **Base model:** `facebook/nllb-200-distilled-600M`
- **Source language code:** NLLB has no Bikol code, so Tagalog (`tgl_Latn`) is used as the nearest source code. A prefix (`north:` or `south:`) tells the model which dialect it is reading.
- **LoRA:** r = 16, alpha = 32, dropout = 0.05, target modules `q_proj` and `v_proj`, about 2.4M trainable parameters (under 1% of the model)
- **Training:** 20 epochs, AdamW, learning rate 3e-4, linear decay with 10% warmup, batch size 16, fp16 mixed precision, seed 42
- **Checkpoint selection:** validation loss was lowest at **epoch 5** (about 1.05) and then rose while training loss kept falling, which is overfitting on a small dataset. The epoch-5 adapter is the one used for all results (`results/loss_curve.png`, `results/train_log.csv`).

## Evaluation

### Benchmark (test set, SacreBLEU, chrF++ with word order 2, TER)

| Model | Subset | BLEU ↑ | chrF++ ↑ | TER ↓ |
|---|---|---|---|---|
| Zero-shot | All | 18.75 | 38.18 | 74.30 |
| Zero-shot | Northern | 19.02 | 38.48 | 74.62 |
| Zero-shot | Southern | 18.45 | 37.87 | 73.99 |
| Fine-tuned LoRA | All | 33.82 | 51.74 | 51.61 |
| Fine-tuned LoRA | Northern | 35.18 | 52.80 | 50.63 |
| Fine-tuned LoRA | Southern | 32.28 | 50.67 | 52.59 |

After merging the adapter into the base model and converting to fp16 (used by the API), scores are unchanged within rounding: BLEU 33.81, chrF++ 51.74, TER 51.64.

Rows where Northern and Southern text differ only: [TODO: paste the output of section 8b of notebook 02.]

### Latency

**Model only, one sentence at a time, 150 test sentences, Colab T4:**

| Source length (tokens) | n | Greedy (ms) | Beam 4 (ms) |
|---|---|---|---|
| 9–12 | 50 | 171 | 213 |
| 13–16 | 72 | 207 | 259 |
| over 16 | 27 | 238 | 320 |
| All (mean 13.8 tokens) | 150 | 200 | 254 |

Before merging the adapter and converting to fp16, the same test gave 385 ms (greedy) and 520 ms (beam 4) on average, so merging gave roughly a 2× speed-up. (The 1 sentence in the 8-token-or-shorter group is omitted.)

**End-to-end API calls (beam 4, 80 requests):**

| Source length (words) | Total time (ms) | Model time (ms) |
|---|---|---|
| 1–4 | 148 | 146 |
| 5–6 | 174 | 171 |
| 7–8 | 249 | 245 |
| 9 or more | 242 | 238 |
| **All** | **190 (median 180)** | **187** |

Fastest request 112 ms, slowest 538 ms. [TODO: add the share of requests over 300 ms from `print((d.http_ms > 300).mean() * 100)`.] All timings were measured on a shared Colab T4 GPU and will differ on other hardware.

### Error analysis (50 lowest-scoring test translations, 33 unique sentences)

*Draft labels, [TODO: confirm after you verify them in `results/error_analysis_DRAFT.csv`].*

| Category | Rows |
|---|---|
| Lexical mistranslation (wrong or unknown word) | 35 |
| Idiom / fixed expression | 6 |
| Morphology / affix | 4 |
| Acceptable paraphrase (not a true error) | 3 |
| Word order / syntax | 1 |
| Reference / data issue | 1 |

Main findings:
1. The model rarely leaves a word untranslated. It replaces unknown words with a fluent but wrong sentence.
2. Some errors reverse the meaning, for example *barato* (cheap) translated as "expensive".
3. Most failing sentences fail in both dialects, so the main cause is unseen vocabulary, not the dialect.
4. The same word is spelled differently with `l` and `r` in places (for example `ulunan` and `urunan`), and the model translates the variants differently.
5. Bikol *sya* has no gender, so he/she mismatches with the reference are partly unavoidable.

## How to run

```bash
git clone https://github.com/aichpe-fer/Bikol-nmt.git
cd Bikol-nmt
pip install -r requirements.txt
```

1. **Clean the data:** open `notebooks/01_data_cleaning.ipynb` in Google Colab (the notebook explains each step).
2. **Train and evaluate** on a Colab T4 GPU:
   ```bash
   pip uninstall -y torchao   # Colab only: avoids a PEFT version error
   python train.py --data_dir data --epochs 20 --rank 16 --alpha 32 --lr 3e-4
   ```
   This writes the adapter to `adapter/best/` and the loss curve and metric tables to `results/`. The same steps, cell by cell, are in `notebooks/02_baseline_and_lora.ipynb`.
3. **Run the API and web app:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```
   Then open `http://localhost:8000`. Without a GPU the model is much slower, and `MOCK=1 uvicorn main:app` runs the interface without the model for layout testing.
4. **Example request:**
   ```bash
   curl -X POST http://localhost:8000/api/v1/translate \
     -H "Content-Type: application/json" \
     -d '{"source_text": "Madyag na aga.", "source_lang": "bcl_North", "target_lang": "eng_Latn"}'
   ```
   Response fields: `status`, `translated_text`, `confidence_score`, `inference_latency_ms`.

Feedback from the "Report inaccurate translation" button is saved to a local SQLite file, `feedback.db`.

## Limitations

- The source sentences were AI-generated and translated by one person, so the Bikol may differ from natural speech. [TODO: add your validation result.]
- The dataset is small and the sentences are short and templated, so scores will probably be lower on real-world text.
- The confidence score is the model's own probability, not a measure of correctness. Some wrong translations have high confidence.
- Only translation into English is supported.
- NLLB has no Bikol language code, so Tagalog is used as a proxy for the source language.

## AI tool disclosure

[TODO: edit this to match exactly what happened.] An AI assistant (Claude, by Anthropic) was used for: planning the project steps; drafting the notebooks, `main.py` and the web interface code; drafting a first-pass labelling of the error-analysis table; and drafting this README. [TODO: describe how you reviewed, tested and changed the AI output, and which parts (data, translations, results interpretation) are your own work.]
