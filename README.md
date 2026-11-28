# Bikol-nmt: Low-Resource NMT for Northern & Southern Catanduanes Bikol

Capstone project, CSTRACKC2 Data Mining. Fine-tunes NLLB-200 (distilled 600M) with LoRA to translate
Northern / Southern Catanduanes Bikol to English, with a FastAPI backend and a Bootstrap web interface.

## Repository structure
```
data/        cleaned corpus + train/validation/test CSVs
results/     cleaning log, split table, vocabulary stats, evaluation and latency tables
notebooks/   01_data_cleaning.ipynb, 02_baseline_and_lora.ipynb
train.py     LoRA fine-tuning script
main.py      FastAPI service (POST /api/v1/translate)
web/         front-end (index.html)
```

## Data
- 1,5xx aligned sentence pairs: English, Northern Bikol, Southern Bikol.
- Source: English sentences generated with an AI tool, translated into both Bikol variants by the author. (Update with validation details.)
- Split: 70 / 15 / 15 (train / validation / test), seed 42, no exact or near-duplicate overlap (see `results/leakage_and_overlap.json`).

## Setup (tested on a clean Google Colab T4 notebook)
```bash
git clone https://github.com/aichpe-fer/Bikol-nmt.git
cd Bikol-nmt
pip install -r requirements.txt
```

## Reproduce
1. Data cleaning: run `notebooks/01_data_cleaning.ipynb`
2. Training: `python train.py --epochs 20 --rank 16 --alpha 32 --lr 3e-4`
3. Evaluation: see `results/`
4. API: `uvicorn main:app --host 0.0.0.0 --port 8000`
5. Web UI: open `web/index.html` (or the URL served by the app)

## Results
(Table: zero-shot baseline vs LoRA on BLEU, chrF++, TER; latency by token length.)

## AI tool disclosure
(Name the tool, what you asked it, and which files it affected.)

## Limitations
Synthetic source sentences, single translator, short and templated sentences.
