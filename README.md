# Energy-Accuracy Tradeoffs in Low-Resource Indic NLP

Code and results for the paper **"Energy-Accuracy Tradeoffs in Low-Resource Indic NLP: A Comparative Study of IndicBERT, MuRIL, and mBERT"**, submitted to I-SMAC 2026.

**Authors:** Siddhi Milind Indapurkar, Dipti D. Patil (MKSSS's Cummins College of Engineering for Women, Pune)

## What this is

We fine-tune three transformer models for binary sentiment classification (Positive/Negative) on 13 Indic languages and measure both accuracy and training/inference energy and CO2 emissions with [CodeCarbon](https://github.com/mlco2/codecarbon).

- **Models:** IndicBERT (`ai4bharat/indic-bert`), MuRIL (`google/muril-base-cased`), mBERT (`bert-base-multilingual-cased`)
- **Dataset:** [AI4Bharat IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment), 13 languages (Assamese, Bodo, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu, Urdu), 15,002 examples
- **Split:** stratified 80/20 (12,001 train / 3,001 test), `random_state=42`
- **Hyperparameters (identical for all models):** 4 epochs, train batch 16, eval batch 32, learning rate 2e-5, max length 128
- **Seeds:** 42, 123, 2024
- **Hardware:** single NVIDIA T4 GPU

## Main results (13 languages, mean ± std over 3 seeds)

| Model | Accuracy | Train emissions (kg CO2) |
|---|---|---|
| IndicBERT | 0.8130 ± 0.0060 | 0.008518 ± 0.00003 |
| MuRIL | 0.9699 ± 0.0031 | 0.009331 ± 0.000004 |
| mBERT | 0.8903 ± 0.0016 | 0.009249 ± 0.000002 |

Source: `results/multiseed_final_summary.csv`.

Other checks:
- **Original dataset splits** (train on 2,028 validation examples, test on 12,974): MuRIL 0.896, mBERT 0.751, IndicBERT 0.721 (`results/original_protocol_results.csv`)
- **Inference at scale** (60,020 inferences per model): about 7.5e-5 kg CO2 per 1,000 queries for all three models, about 137-139 queries/s (`results/inference_at_scale_results.csv`)
- **Per language:** see `results/multilingual_per_language_results.csv` and `results/per_language_accuracy_bars.png`

## Repository layout

```
notebooks/   step1 to step8, in the order they were run
results/     CSV outputs and figures
requirements.txt
```

| Notebook | Purpose |
|---|---|
| `step1_setup_and_data_inspection` | Install, GPU check, inspect the dataset |
| `step2_train_and_measure_energy` | Hindi-only pilot with energy tracking |
| `step3_multiseed_significance` | Early multi-seed version (superseded by step6) |
| `step4_expand_languages` | Load and validate all 13 languages |
| `step5_train_multilingual` | 13-language experiment with per-language breakdown |
| `step6_multiseed_13lang` | 3 models x 3 seeds, mean ± std |
| `step7_original_split_check` | Train/test on the dataset's original splits |
| `step8_inference_at_scale` | Energy and throughput over 60,020 inferences |

## How to run

1. Install dependencies: `pip install -r requirements.txt`
2. `ai4bharat/indic-bert` is a gated model on Hugging Face. Accept its terms on the model page, then log in with your own token (`huggingface-cli login`). Do not commit your token.
3. A GPU is needed to reproduce training times and energy numbers. Run the notebooks in order from `notebooks/`.

Energy figures depend on hardware and the regional carbon intensity CodeCarbon detects, so absolute values will differ on other machines.

## Notes and limitations

- IndicSentiment is n-way parallel (the same reviews translated into every language), so it adds linguistic diversity but not content diversity.
- Per-language test sets are small (199-252 examples).
- Only three seeds were run per model.

## Paper

I-SMAC 2026 (IEEE). Add the paper link here once it is published.
