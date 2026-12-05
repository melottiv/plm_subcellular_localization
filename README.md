# Protein Subcellular Localization Prediction

This repository provides guidelines, resources and practical instructions for the protein subcellular localization prediction project.

The project focuses on predicting protein subcellular localization from amino acid sequences by investigating different input representations and machine learning approaches.

## Demo Files

Two example files are provided in this repository to help you submit a test job.

Before running the job, make sure to update the Python environment path in `test.sh` to match your own environment.

The provided `requirements.txt` contains only the packages needed to run the test.

To submit the job, run:

```bash
sbatch test.sh
```

## Project overview

The project involves comparing three types of protein representations:

- **Traditional sequence features:** handcrafted features extracted from amino acid sequences.
- **Protein Language Model (PLM) embeddings:** representations extracted using pretrained protein language models, namely ESM-2 and ProtT5.
- **Combined representations:** integration of traditional features and PLM embeddings.

Different classifiers, data splitting strategies and experimental configurations will be investigated to assess model performance and generalization.

## Resources

- [DeepLoc 2.0](https://services.healthtech.dtu.dk/services/DeepLoc-2.0/): dataset and provided data splits.
- [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D): pretrained protein language model.
- [ProtT5](https://huggingface.co/Rostlab/prot_t5_xl_uniref50): pretrained protein language model.
- [HPC documentation](https://ailb-hpc.ing.unimore.it/coldfront/documentation): instructions for accessing and using the university computing cluster.

## Documentation

Please refer to the **[Wiki](../../wiki)** for detailed information about:

- Project requirements and experimental design.
- Dataset preparation and sequence identity-based splitting.
- PLM embedding extraction.
- Model training and evaluation.
- Statistical analysis and error analysis.
- HPC access and SLURM job submission.

## General recommendation

A rigorous experimental approach is preferred over a large number of poorly motivated experiments.

Every experimental choice should be justified, documented and reproducible. Results should be accompanied by appropriate statistical analyses and critical interpretation.
