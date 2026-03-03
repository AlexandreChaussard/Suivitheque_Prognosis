# Predicting IBD flare within first year

Inflammatory Bowel Disease (IBD) is a chronic condition characterized by flare-remission cycles. Predicting disease flare-ups within the first year of diagnosis can help clinicians manage the disease more effectively and improve patient outcomes.

This repository contains code for predicting IBD flare within a year of microbiome measurement. The Suivitheque cohort comprises 703 microbiome samples collected from distinct patients with inflammatory bowel disease (IBD). At baseline, 279 patients are experiencing an active flare (flare-at-baseline), whereas 424 are in clinical remission (remission-at-baseline). Patients in remission are followed for at least one year: 49 subsequently relapsed within this period, while 375 remained in remission.

# 🗃️ Data availability

The complete dataset is made available [here](https://github.com/AlexandreChaussard/Suivitheque_Prognosis/tree/master/source/data/Suivitheque/All).
The remission-only dataset is made available [here](https://github.com/AlexandreChaussard/Suivitheque_Prognosis/tree/master/source/data/Suivitheque/remission).

# 🛠 Prerequisites

The code is implemented in Python 3.11 and relies on several libraries. 
To install the requirements, you can use the following command:

```bash
pip install -r requirements.txt
```

# 🔎 How to reproduce the experiments

Experiments can be reproduced by running the dedicated scripts in the `exec` folder.
We recommend running the scripts in the following order.

### Evaluating sequencing granularity for prognosis
- `exec/taxonomic.sh` evaluates predictive performance of various classifiers at different taxonomic resolutions (genus, species, SGBs).
### Relapse signal amplification with data augmentation
- `exec/classif_taxapln.sh` evaluates predictive performance of various classifiers using species-level features, and metadata-aware TaxaPLN flare-to-relapse augmentation at different thresholds.
- `exec/classif_phylomix.sh` evaluates predictive performance of various classifiers using species-level features, and PhyloMix augmentation at different thresholds (no metadata).
### Feature selection with SHAP importance
- `exec/top_taxapln.sh` evaluates predictive performance of various classifiers using the top K features selected based on `SHAP.csv` importance scores (computed from LightGBM with TaxaPLN augmentation at $\beta = 2.0$).
- `exec/top_vanilla.sh` evaluates predictive performance of various classifiers using the top K features selected based on `SHAP_vanilla.csv` importance scores (computed from LightGBM without augmentation, `Imbalanced` mode).
### Evaluating classifiers with feature selection and augmentation
- `exec/classif_top_taxapln.sh` evaluates predictive performance of various classifiers using the top K features selected based on `SHAP.csv` importance scores (computed from LightGBM with TaxaPLN augmentation at $\beta = 2.0$), and metadata-aware TaxaPLN flare-to-relapse augmentation at different thresholds.
- `exec/classif_top_phylomix.sh` evaluates predictive performance of various classifiers using the top K features selected based on `SHAP.csv` importance scores, and PhyloMix augmentation at different thresholds (no metadata).
### Visualization of model performance and feature importance
- `vizualisations.ipynb` enables to generate all figures, including performance metrics and feature importance visualizations.

# 📜 Cite our work

If you use this code or the Suivitheque dataset in your research, please cite our work as follows:

```bibtex
Citation to come here!
```