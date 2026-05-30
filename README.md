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
### Relapse detection with covariates or microbiome only
- `exec/classif_covariates_only.sh` evaluates predictive performance with LightGBM using species-level features using only clinical metadata.
- `exec/classif_microbiome_only.sh` evaluates predictive performance with LightGBM using species-level features using only microbiome features.
### Relapse detection with varying data imbalance managers
- `exec/classif_taxapln.sh` evaluates predictive performance of various classifiers using species-level features, and metadata-aware TaxaPLN flare-to-relapse augmentation at different thresholds (includes Imbalanced and Weighted modes).
- `exec/classif_phylomix.sh` evaluates predictive performance of various classifiers using species-level features, and PhyloMix augmentation at different thresholds (no metadata; includes Imbalanced and Weighted modes).
### Visualization of model performance and external validation
- `vizualisations.ipynb` enables to generate all figures, and contains script to perform the external validation of the model.

# 📜 Cite our work

If you use this code or the Suivitheque dataset in your research, please cite our work as follows:

```bibtex
Citation to come here!
```