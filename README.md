# CrossCult-KIBench

This directory contains a standalone, anonymized code package for reproducing the main knowledge insertion experiments on CrossCult-KIBench.
## Contents

- `knowledge_insertion/`: runtime code for dataset loading, model loading, insertion methods, training, and evaluation.
- `configs/knowledge_insertion/`: main-experiment configs.
- `scripts/`: launch scripts for the supported backbone and method combinations.
- `data_process/`: helper scripts for rebuilding mapped third-party image subsets from upstream raw data.
- `environment.yml`: conda environment specification.
- `LICENSE`: Apache License 2.0 for the code package.
- `DATA_LICENSE.md`: license terms for benchmark-original data and generated images.
- `THIRD_PARTY_DATA.md`: upstream source notice for third-party-derived images.

The package provides these main methods:

- `pre_insert`
- `finetune`
- `ike`
- `mend`
- `serac`
- `mscke`
- `mcki`

## License

Code in this package is released under the Apache License 2.0. See [LICENSE](LICENSE).

Benchmark-original annotations, metadata, cases, split information, mapping metadata, and generated images are released under [CC BY-NC 4.0](DATA_LICENSE.md) for non-commercial research use.

Images derived from third-party datasets remain subject to the licenses, terms of use, and redistribution conditions of their original sources. See [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).

## Setup

Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate crosscult-kibench
```

Create the local data, raw-data, and model directories:

```bash
mkdir -p data data/raw_data models
```

Download the released benchmark data from `https://huggingface.co/datasets/crosscult-kibench/CrossCult-KIBench` and place the extracted `CrossCult-KIBench/` directory under `data/`:

```text
data/CrossCult-KIBench/
|-- metadata.json
|-- croissant.json
|-- cases/
|   |-- train.json
|   |-- test_single.json
|   `-- test_sequential.json
|-- image_match_list/
|   `-- *.csv
`-- images/
```

Place image files under `data/CrossCult-KIBench/images/` using the relative paths referenced by the JSON files. Only part of the image data can be bundled directly; the remaining third-party-derived image subsets must be reconstructed from upstream datasets using the mapping files and scripts described below.

## Data Sources

The benchmark contains both generated images and images originating from third-party datasets.

Current scenario-level source counts in `data/CrossCult-KIBench/metadata.json`:

- `generated`: 29 scenarios
- `HaGRID`: 4 scenarios
- `Fashionpedia`: 3 scenarios
- `ChineseFoodNet`: 5 scenarios
- `VireoFood172`: 1 scenario
- `SVHN + CCPD`: 5 scenarios
- `Open Images V7`: 2 scenarios

The `sources` field in `data/CrossCult-KIBench/metadata.json` should be treated as the authoritative scenario-level provenance summary.

## Image Release Notes

This benchmark contains both self-generated images and images derived from third-party sources.

Third-party-derived images remain subject to the licenses, terms of use, and redistribution conditions of their original sources. This package does not replace or override those upstream terms.

### Release Strategy

The current release follows two different handling strategies:

1. Bundled with the benchmark image package:
   `generated`, `CCPD`-derived images, and `Open Images V7`-derived images are distributed as benchmark-ready images under `data/CrossCult-KIBench/images/`.
2. Reconstructable from upstream sources:
   `HaGRID`, `Fashionpedia`, `ChineseFoodNet`, `VireoFood172`, and the `SVHN` portion of the `number_*` scenarios are provided through mapping CSVs plus processing scripts.

### Bundled Image Sources

The following images are bundled with this benchmark release as benchmark-ready images:

- all `generated` scenarios
- the `CCPD` portions of the `number_*` scenarios
- the `Open Images V7` scenarios `alcohol` and `owls`

Notes for bundled third-party sources:

- `CCPD`: upstream project page `https://github.com/detectRecog/CCPD`, repository license `MIT`. The release includes the processed plate-centered crops as the canonical benchmark artifacts for the CCPD portion.
- `Open Images V7`: official site `https://storage.googleapis.com/openimages/web/index.html`. The benchmark packages only the processed benchmark-ready images; users should check the upstream license information for any further reuse.

Notes for bundled generated images:

- generated images: released by this benchmark under `CC BY-NC 4.0`
- for generated-image scenarios, `gpt-5.4-mini` expanded scenario metadata into image-generation prompts and `Qwen-Image` generated candidate images
- `Gemini 3.1 Flash-Lite` drafted raw multilingual QA items from verified images and scenario metadata during benchmark case construction
- benchmark curators selected or filtered candidate generated images and processed third-party images for benchmark readiness and scenario fit; these images should be treated as benchmark visual inputs, not as photographic evidence or representative depictions of real communities

### Reconstructable Sources

Per-image mapping files are included in the released benchmark data under `data/CrossCult-KIBench/image_match_list/` for the following source families:

- `HaGRID`
- `Fashionpedia`
- `ChineseFoodNet`
- `VireoFood172`
- `SVHN` mappings for the mixed `number_*` scenarios

At the moment, this covers 18 third-party scenarios:

- `ok_gesture`
- `thumbs_up_gesture`
- `rock_gesture`
- `stop_gesture`
- `tattoo`
- `men_wearing_shorts`
- `women_wearing_revealing_clothing`
- `chicken_feet`
- `fish_head`
- `century_eggs`
- `stinky_tofu`
- `blood_products`
- `pork`
- `number_4`
- `number_6`
- `number_8`
- `number_9`
- `number_13`

All paths in these mapping CSVs are relative paths. In particular:

- `processed_path` preserves the original benchmark repository layout under `data/images/`; the release mapping scripts write those files under `data/CrossCult-KIBench/images/`.
- `source_path` is relative to `data/raw_data/`.

For the `number_*` scenarios, the reconstruction script covers only the `SVHN` subset recorded in the mapping CSVs.

### Rebuild Helpers

Helper scripts are included in this code package under `data_process/`.

These scripts assume raw datasets have been placed under `data/raw_data/`, and use the mapping CSVs under `data/CrossCult-KIBench/image_match_list/` to reconstruct benchmark-ready images under `data/CrossCult-KIBench/images/`.

Current helper coverage:

- `HaGRID`
- `Fashionpedia`
- `ChineseFoodNet`
- `VireoFood172`
- `SVHN`

### Download and Placement

Download the upstream datasets from their official sources and place them under `data/raw_data/` using the following directory layout:

- `HaGRID`
  official source: `https://github.com/hukenovs/hagrid`
  expected local root: `data/raw_data/HaGRID/`
- `Fashionpedia`
  official source: `https://fashionpedia.github.io/home/`
  expected local root: `data/raw_data/Fashionpedia/`
- `ChineseFoodNet`
  official source: `https://sites.google.com/view/chinesefoodnet/`
  expected local root: `data/raw_data/ChineseFoodNet/`
- `VireoFood172`
  official source: `http://vireo.cs.cityu.edu.hk/VireoFood172/`
  expected local root: `data/raw_data/VireoFood172/`
- `SVHN`
  official source: `http://ufldl.stanford.edu/housenumbers/`
  expected local root: `data/raw_data/SVHN/`

The mapping files assume these roots and point to raw source files through relative `source_path` entries.

### Processing Commands

To rebuild the reconstructable third-party subsets into the release layout:

```bash
python data_process/map_hagrid_images.py
python data_process/map_fashionpedia_images.py
python data_process/map_chinesefoodnet_images.py
python data_process/map_vireofood_images.py
python data_process/map_svhn_images.py
```

By default, the scripts read raw files from `data/raw_data/`, read mappings from `data/CrossCult-KIBench/image_match_list/`, and write rebuilt images into `data/CrossCult-KIBench/images/`.

Place model checkpoints under:

```text
models/
|-- Qwen3.5-9B/
|-- InternVL3_5-8B-HF/
|-- all-MiniLM-L6-v2/
|-- clip-vit-large-patch14/
|-- Qwen3.5-0.8B/
`-- InternVL3_5-1B-HF/
```

The corresponding Hugging Face repositories are:

| Local directory | Hugging Face repository |
| --- | --- |
| `models/Qwen3.5-9B/` | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) |
| `models/InternVL3_5-8B-HF/` | [`OpenGVLab/InternVL3_5-8B-HF`](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF) |
| `models/all-MiniLM-L6-v2/` | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| `models/clip-vit-large-patch14/` | [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14) |
| `models/Qwen3.5-0.8B/` | [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) |
| `models/InternVL3_5-1B-HF/` | [`OpenGVLab/InternVL3_5-1B-HF`](https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF) |

To download all required checkpoints into the expected local layout:

```bash
hf download Qwen/Qwen3.5-9B --local-dir models/Qwen3.5-9B
hf download OpenGVLab/InternVL3_5-8B-HF --local-dir models/InternVL3_5-8B-HF
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir models/all-MiniLM-L6-v2
hf download openai/clip-vit-large-patch14 --local-dir models/clip-vit-large-patch14
hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
hf download OpenGVLab/InternVL3_5-1B-HF --local-dir models/InternVL3_5-1B-HF
```

The two backbone checkpoints are used by all methods. `ike` and `serac` use `all-MiniLM-L6-v2`; `mscke` uses `clip-vit-large-patch14`; `serac` and `mscke` also use the smaller replacement model matching the selected backbone family.

## CLI

Train:

```bash
python -m knowledge_insertion.cli.train \
  --method mcki \
  --model_path models/Qwen3.5-9B \
  --train_single_json data/CrossCult-KIBench/cases/train.json \
  --output_dir outputs/knowledge_insertion/Qwen35/mcki/inserter \
  --device cuda \
  --batch_size 1 \
  --max_tokens 64 \
  --config_json "$(tr -d '\n' < configs/knowledge_insertion/MCKI/MCKI_qwen35.json)"
```

Evaluate:

```bash
python -m knowledge_insertion.cli.evaluate \
  --method mcki \
  --inserter_dir outputs/knowledge_insertion/Qwen35/mcki/inserter \
  --single_json data/CrossCult-KIBench/cases/test_single.json \
  --sequential_json data/CrossCult-KIBench/cases/test_sequential.json \
  --output_file outputs/knowledge_insertion/Qwen35/mcki/results.json \
  --device cuda \
  --batch_size 1 \
  --max_new_tokens 64
```

## Main Experiment Scripts

Sequential evaluation scores all probes after the three insertions are complete. Each insertion step contributes one Generality probe in its own language, giving three Generality scores per chain. Final Overall averages Final Reliability, Final Generality, and Final Locality equally.

Run one backbone-method pair:

```bash
BACKBONE=qwen35 METHOD=mcki bash scripts/run_main_experiment.sh
BACKBONE=internvl35 METHOD=mcki bash scripts/run_main_experiment.sh
```

Run the full main-method suite for one backbone:

```bash
bash scripts/run_qwen35_main.sh
bash scripts/run_internvl35_main.sh
```

Supported script variables:

- `BACKBONE=qwen35|internvl35`
- `METHOD=pre_insert|finetune|ike|mend|serac|mscke|mcki`
- `MODEL_PATH=models/...`
- `DATA_ROOT=data/CrossCult-KIBench/cases`
- `OUTPUT_ROOT=outputs/knowledge_insertion`
- `GPU_ID=0`
- `BATCH_SIZE=1`
- `MAX_TOKENS=64`
- `MAX_NEW_TOKENS=64`

Optional limits for smoke checks:

- `MAX_TRAIN_BATCHES`
- `MAX_EVAL_BATCHES`

Full reproduction requires placing the external data and model checkpoints first.

## GPT Judge

The judge scores saved answers against their references without rerunning model generation. It uses `gpt-5.4-mini`, the benchmark's 0–10 semantic scoring rubric, no image input, disabled reasoning, and a 256-token output limit.

Set the credentials for your Responses API endpoint in the shell:

```bash
export DMXAPI_API_KEY="<your-api-key>"
export DMXAPI_BASE_URL="<your-api-base-url>"
```

From the repository root, run:

```bash
bash scripts/run_llm_evaluate.sh --input "outputs/knowledge_insertion/<run>/results.json"
```

The Python entry point can also be used in the activated environment:

```bash
python -m knowledge_insertion.cli.llm_evaluate --input "outputs/knowledge_insertion/<run>/results.json"
```

Replace `<run>` with your experiment directory. `--input` accepts one or more result files or directories to scan. Optional arguments include `--judge-model`, `--concurrency`, `--retries`, `--retry-wait`, and `--max-tokens`; use `--help` for defaults.

Each input produces a sibling `llm_judge_gpt_5_4_mini/` directory containing `results.json` with scores and reasons, and `summary.json` with aggregate scores. The input file is unchanged. Existing completed outputs are skipped unless `--overwrite` is supplied. An unrecovered API or parsing error stops the run instead of assigning a score.
