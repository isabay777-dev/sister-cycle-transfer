# Rights and attribution

See the [repository licence](../LICENSE) for the terms covering this project's own contributions. It grants no rights to independently obtained data, models, dependencies or trade marks. Source and model names identify the materials used. No endorsement is implied.

## What the package contains

The analysis code, reproducibility metadata, figures and numerical results include simulation summaries and statistics calculated across lineages at each observation cutoff. The [source index](sources.tsv) gives locations, checksums and byte ranges for separate acquisition. It contains no source payloads. See [Data](DATA.md) for transformations and [the user guide](../USER_GUIDE.md) for replay instructions.

No biological records, images, model weights, third-party libraries, filled prompts or raw model scores accompany the package. Obtain inputs separately under the applicable terms, including any item-specific credits.

## Lineage sources

The following studies supplied data for the calculations. The results reflect filtering, grouping, censoring and statistical analysis by this project. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) refers to the Creative Commons Attribution 4.0 International licence.

| Source and attribution | Material analysed and upstream terms |
|---|---|
| [Kuchen, Becker, Claudino and Höfer, eLife](https://doi.org/10.7554/eLife.51002) | Version 2 source workbooks for Figures 1 and 4. The article carries a CC BY notice. Check separate credits for each workbook. |
| [Mohammadi et al.](https://doi.org/10.1038/s42003-022-04208-9), [tHMM archive](https://doi.org/10.5281/zenodo.7195355) | AU565 control and treated wells from one study. The [tHMM project](https://github.com/meyer-lab/tHMM#license) states MIT. Separate workbook redistribution terms were not established. |
| [Hawkins et al.](https://doi.org/10.1073/pnas.0905629106), [Cheon et al., Cyton2 reanalysis](https://doi.org/10.3389/fbinf.2021.723337) | Two CpG recordings enter the estimates. Other event files were used for structural checks. No separate redistribution licence for the [MAT records](https://github.com/hodgkinlab/cyton2-paper) was established. |
| [Gradeci et al., UCL archive](https://doi.org/10.5522/04/12287465.v1), [study](https://doi.org/10.7554/eLife.61011) | MDCK tracking outputs for a separate stress test. The project recorded the archive label as CC BY 4.0. |
| [Gachloo et al., LFCT](https://doi.org/10.5281/zenodo.20186357) | Curated XML tracks and timing metadata. The [authors' data availability statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC13251996/) specifies CC BY 4.0 for the dataset. |
| [Bürger et al., Large-Scale Time-Lapse Microscopy Dataset for Cell Tracking](https://doi.org/10.4126/FRL01-006526608), [TransientTrack](https://arxiv.org/abs/2512.01885) | Annotation JSON only. The [Bozek Lab repository](https://github.com/bozeklab/TransientTrack) identifies the dataset licence as CC BY 4.0. |
| [Digital Development](https://digital-development.org/download.html), [Du et al.](https://doi.org/10.1016/j.devcel.2015.07.014), [Natesan et al.](https://doi.org/10.1371/journal.pcbi.1011733) | AB-lineage lifetime summaries use the [reported nominal sampling interval](https://doi.org/10.1093/nar/gkv1119). No explicit redistribution licence for the lineage archives was established. |

## Language controls

The [ten numerical tables](../reference/adapter/) record eight conditional choice probabilities per row. Local scoring used binned training frequencies in forward and reversed label order. Each row averages the two probability vectors after restoring the label order. The tables allow replay without loading a language model.

[File names and SHA-256 digests](weights.tsv) identify the local GGUF files. These are the upstream model publishers' terms. The file inventory does not identify every quantization provider or establish separate distributor terms.

| Model and publisher | Upstream licence |
|---|---|
| [Liquid AI, LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE). Review sections 1 and 5 on commercial use and the annual revenue threshold before running the model. |
| [Alibaba Qwen, Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE) |
| [DeepSeek, DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | [MIT](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/blob/main/LICENSE). [DeepSeek credits the Qwen 2.5 base](https://github.com/deepseek-ai/DeepSeek-R1#7-license) under Apache 2.0. |
| [Mistral AI, Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [Google DeepMind, Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |

The optional [scoring program](../v2/src/logits.cpp) references external headers from [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) (MIT). Dependencies retain their own licences.
