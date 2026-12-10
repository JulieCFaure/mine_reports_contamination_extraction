# Extracting water-quality concerns from mine reports

This repository contains the code used to identify and characterize water-quality concerns reported in mine monitoring documents. It includes the extraction pipeline, model evaluation scripts, and analyses used to produce the manuscript figures and tables. Development and testing was performed on British Columbia (Canada) mines, and the Cadia mine (Australia). It is possible to use this pipeline with other datasets (see manuscript).

Each extracted record represents a contaminant mention in a report. Several mentions can describe the same concern, so record counts reflect how often a concern was reported.

## Data access

Download the **final dataset** from Zenodo: https://doi.org/10.5281/zenodo.24203157.

The source reports for British Columbia are available through the [BC Mine Information site](https://mines.nrs.gov.bc.ca/). To work with the published dataset, you can start directly with the Zenodo files. The source PDFs are needed to rerun the extraction pipeline.

## Extraction workflow

The pipeline uses two passes. The **Identification Pass** extracts contaminant mentions, classifies the type of concern, and records supporting evidence. The **Characterization Pass** describes each mention across six fields: measurement type, sample medium, environmental or facility location, source context, seasonality, and year of concern. A retrieval-augmented generation (RAG) step retrieves additional passages from the reports to refine the characterization.

The numbered scripts follow the workflow from report download to dataset compilation.

| Step | Single-mine script | Batch script |
| --- | --- | --- |
| 1. Download report PDFs | `1b_single_download_datasets.py` | `1a_batch_download_datasets_all_BC_mines.py` |
| 2. Split reports into text chunks and build a FAISS search index for each mine | `2a_single_build_and_save_retrievers.py` | `2b_batch_build_and_save_retrievers_all_mines.py` |
| 3. Identify contaminant mentions | `3a_single_run_pass1_DSPy.py` | `3b_batch_run_pass1_DSPY.py` |
| 4. Consolidate contaminant names | `4a_single_consolidate_contaminants_names.py` | `4b_batch_consolidate_contaminants_names.py` |
| 5. Characterize mentions and refine predictions using retrieved context | `5a_single_run_pass2.py`, then `5b_single_pass2_update_outputs_w_RAG.py` | `5c_run_pass2_batch.sh` |

After the batch runs, `6a_compile_final_dataset.py` combines the extracted records with mine metadata and writes the occurrence table, mine summaries, annual trends, and map outputs.

To rerun extraction, work from the repository root and configure the mine, file paths, and model endpoint in the relevant scripts. The pipeline uses DSPy, LangChain, FAISS, and an embedding model. The hosted-model configuration reads credentials from the `HUGGINGFACE_API_KEY` environment variable.

## Manuscript analyses and model evaluation

The [Manuscript/](Manuscript/) folder contains the scripts used to produce the main figures and tables. Scripts beginning with `si_` produce results for the supplementary information. Each script specifies its required inputs. 

| Directory | Contents |
| --- | --- |
| [Manuscript/source_data/](Manuscript/source_data/) | Aggregate data supplied for manuscript outputs |
| [Model_dev_eval/Pass_1/](Model_dev_eval/Pass_1/) | Sampling, dataset splits, and evaluation of contaminant identification |
| [Model_dev_eval/Pass_2/](Model_dev_eval/Pass_2/) | Sampling, dataset splits, and evaluation of contaminant characterization |
| [Helper_functions/](Helper_functions/) | Shared functions for retrieval, extraction, and scoring, along with the DSPy signatures that define the extraction tasks |

## Manual annotation

The annotation dictionary used for manual annotation by the researchers is saved in annotation_dictionary.docx in this repository.

The [Pass 1](Model_dev_eval/Pass_1/) and [Pass 2](Model_dev_eval/Pass_2/) folders contain the manually annotated datasets for contaminant identification and characterization, respectively. They include the Highland Valley Copper training, development, and test splits, as well as the all-BC-mines and Cadia test sets. The manual annotation dictionary explains the labels used in these datasets.

## Citation

If you use the extracted records, please cite the version of the dataset you downloaded from Zenodo and the accompanying manuscript. For the extraction and evaluation methods, please cite the accompanying manuscript.

**Dataset DOI:** [10.5281/zenodo.24203157](https://doi.org/10.5281/zenodo.24203157)

## Accompanying manuscript

Faure, J. C., Kunz, N., Mhanna, S., & Müller, M. F. *An LLM-derived dataset of contamination evidence from environmental reports for 78 mines in British Columbia*.
DOI: TBD

