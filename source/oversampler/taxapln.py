import torch
import numpy as np
import pandas as pd
from imblearn.over_sampling.base import BaseOverSampler

from plntree import PLNTree
from plntree.utils import save_model_weights, load_model_weights, save_losses

from sklearn.base import BaseEstimator, TransformerMixin
import os


class TaxaPLN(BaseOverSampler):
    """
    TaxaPLN oversampling for microbiome count data.
    The model is trained separately on each class, then used to generate new samples for that class via VAMP sampling.

    Parameters
    ----------
    sampling_strategy: str or dict
        Sampling strategy to use for resampling the data. If str, specify the sampling strategy to use for resampling the data. If dict, specify the sampling strategy for each class. The keys correspond to the class labels, and the values correspond to the desired number of samples for each class after resampling. If str, should be one of the following:
            - 'minority': resample only the minority class.
            - 'not majority': resample all classes except the majority class.
            - 'all': resample all classes.
    taxa_names: list of str
        List of taxa names corresponding to the count columns in X.
    covariate_names: list of str
        List of covariate names corresponding to the covariate columns in X.
    n_counts: int
        Number of count columns in X (the first n_counts columns are counts, the rest are covariates).
    random_state: int or RandomState, default=None
        RNG seed.
    n_epochs: int, default=300
        Number of epochs to train the PLNTree model for each class.
    device: str, default=None
        Device to use for training the PLNTree model. If None, will use 'cuda' if available, otherwise 'cpu'.
    multiplier: float, default=1.0
        Multiplier for the number of samples to generate for the minority class. Only used if sampling_strategy is 'minority'. The number of samples generated for the minority class will be (multiplier - 1.0) times the original number of samples in the minority class. For example, if multiplier=2.0, the minority class will be doubled in size; if multiplier=1.5, the minority class will be increased by 50%.
    save_path: str, default=None
        Path to save the trained PLNTree models and losses for each class. The models and losses will be saved with filenames in the format "{save_path}{n_epochs}{n_counts}_specific_{class_sample}.pth" and "{save_path}{n_epochs}{n_counts}_specific_{class_sample}_loss.npy" respectively. If None, models and losses will not be saved.
    """

    def __init__(
        self,
        sampling_strategy="minority",
        taxa_names=None,
        covariate_names=None,
        n_counts=None,
        random_state=None,
        n_epochs=300,
        device=None,
        multiplier=1.0,
        save_path=None,
    ):
        super().__init__(sampling_strategy=sampling_strategy)
        self.random_state = random_state
        self.taxa_names = taxa_names
        self.covariate_names = covariate_names
        self.n_counts = n_counts
        self.n_epochs = n_epochs
        self.multiplier = multiplier
        self.save_path = save_path
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        if self.device == 'cuda' and not torch.cuda.is_available():
            self.device = 'cpu'
            print("CUDA is not available. Using CPU instead.")

    def _fit_resample(self, X, y):
        X_resampled = [X.copy()]
        y_resampled = [y.copy()]
        # Select the first n_counts columns to get the counts, then it's the covariates
        counts = X[:, :self.n_counts]
        covariates = X[:, self.n_counts:]

        counts = pd.DataFrame(counts, columns=self.taxa_names)
        covariates = pd.DataFrame(covariates, columns=self.covariate_names)

        if self.sampling_strategy == 'minority':
            class_min = min(self.sampling_strategy_.keys(), key=lambda cls: np.sum(y == cls))
        for class_sample, n_samples in self.sampling_strategy_.items():
            if self.sampling_strategy == 'all':
                n_samples = int(counts.shape[0] * (1-self.multiplier))
            if self.sampling_strategy == 'minority':
                if class_sample != class_min:
                    n_samples = 0
                else:
                    n_samples = int(np.sum(y == class_min) * (self.multiplier-1.0))
            if n_samples < 2: # TaxaPLN needs at least 2 original samples to generate new ones
                continue
            target_class_indices = np.flatnonzero(y == class_sample)
            indices = np.random.choice(target_class_indices, size=n_samples, replace=True)
            counts_class = counts.iloc[indices].copy()
            covariates_class = covariates.iloc[indices].copy()

            try:
                model_ = PLNTree(counts=counts.iloc[target_class_indices], covariates=covariates.iloc[target_class_indices], seed=self.random_state, device='cpu')
                load_model_weights(model_, self.save_path + str(self.n_epochs) + str(self.n_counts) + "_specific_" + str(class_sample))
            except FileNotFoundError:
                model_ = PLNTree(counts=counts.iloc[target_class_indices], covariates=covariates.iloc[target_class_indices], seed=self.random_state, device=self.device)
                losses = model_.fit(max_epoch=self.n_epochs, verbose=1)
                save_model_weights(model_, self.save_path + str(self.n_epochs) + str(self.n_counts) + "_specific_" + str(class_sample))
                save_losses(losses, self.save_path + str(self.n_epochs) + str(self.n_counts) + "_specific_" + str(class_sample))
                # Reload for CPU device
                model_ = PLNTree(counts=counts.iloc[target_class_indices], covariates=covariates.iloc[target_class_indices], seed=self.random_state, device='cpu')
                load_model_weights(model_, self.save_path + str(self.n_epochs) + str(self.n_counts) + "_specific_" + str(class_sample))
                model_.eval()

            X_aug, Z_aug, covariates_aug = model_.vamp_sample(
                X_vamp=counts_class,
                covariates=torch.tensor(covariates_class.to_numpy()).float(),
                seed=self.random_state
            )
            X_aug = X_aug[:, -1, :].cpu().numpy()  # get the last level outputs
            # Turn to dataframe to align columns on original taxa names
            X_aug = pd.DataFrame(X_aug, columns=model_.counts.columns)[self.taxa_names].to_numpy()
            covariates_aug = covariates_aug.cpu().numpy()
            X_new = np.hstack((X_aug, covariates_aug))
            y_new = np.array([class_sample] * n_samples, dtype=y.dtype)
            X_resampled.append(X_new)
            y_resampled.append(y_new)

        X_resampled = np.vstack(X_resampled)
        y_resampled = np.hstack(y_resampled)
        return X_resampled, y_resampled


    def _more_tags(self):
        return {
            "X_types": ["2darray"],
            "requires_y": True,
        }


class LatentTreeProportion(TransformerMixin, BaseEstimator):
    """
    Latent-Tree Proportion preprocessing for microbiome count data.
    """

    def __init__(self, taxa_names=None, covariate_names=None, aggregator=None, random_state=None, n_epochs=1000, device=None, save_path=None):
        self.random_state = random_state
        self.aggregator = aggregator
        self.taxa_names = taxa_names
        self.covariate_names = covariate_names
        self.n_epochs = n_epochs
        self.save_path = save_path
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        if self.device == 'cuda' and not torch.cuda.is_available():
            self.device = 'cpu'
            print("CUDA is not available. Using CPU instead.")

    def load(self, X):
        self.n_counts = len(self.taxa_names)

        counts = X[:, :self.n_counts]
        covariates = X[:, self.n_counts:]

        counts = pd.DataFrame(counts, columns=self.taxa_names)
        covariates = pd.DataFrame(covariates, columns=self.covariate_names)
        if 'log_month' in self.covariate_names:
            covariates = covariates.drop(columns='log_month')
        try:
            model_ = PLNTree(counts=counts, covariates=covariates, seed=self.random_state, device='cpu')
            load_model_weights(model_, self.save_path + str(self.n_epochs) + str(self.n_counts))
        except FileNotFoundError:
            model_ = PLNTree(counts=counts, covariates=covariates, seed=self.random_state, device=self.device)
            losses = model_.fit(max_epoch=self.n_epochs, verbose=1)
            save_model_weights(model_, self.save_path + str(self.n_epochs) + str(self.n_counts))
            save_losses(losses, self.save_path + str(self.n_epochs) + str(self.n_counts))
            # Reload for CPU device
            model_ = PLNTree(counts=counts, covariates=covariates, seed=self.random_state, device='cpu')
            load_model_weights(model_, self.save_path + str(self.n_epochs) + str(self.n_counts))
            model_.eval()
        return counts, covariates, model_

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        counts, covariates, model_ = self.load(X)
        with torch.no_grad():
            Z = model_.encode(counts, covariates.to_numpy())
            ltp = model_.latent_tree_proportions(Z, clr=False, seed=self.random_state)[:, -1, :]
            ltp = ltp.detach().cpu().numpy()
            ltp = pd.DataFrame(data=ltp, columns=model_.counts.columns)[self.taxa_names].to_numpy()
            if 'log_month' in self.covariate_names:
                covariates['log_month'] = -1
            X = np.hstack((ltp, covariates.to_numpy()))
            if self.aggregator is not None:
                X = self.aggregator.transform(X)
        return X


class FlareTransferSpecificTaxaPLN(BaseOverSampler):
    """
    TaxaPLN flare-to-relapse transfer learning for microbiome count data oversampling.

    Parameters
    ----------
    sampling_strategy: str or dict
        Sampling strategy to use for resampling the data. If str, specify the sampling strategy to use for resampling the data. If dict, specify the sampling strategy for each class. The keys correspond to the class labels, and the values correspond to the desired number of samples for each class after resampling. If str, should be one of the following:
            - 'minority': resample only the minority class.
            - 'not majority': resample all classes except the majority class.
            - 'all': resample all classes.
    taxa_names: list of str
        List of taxa names corresponding to the count columns in X.
    covariate_names: list of str
        List of covariate names corresponding to the covariate columns in X.
    n_counts: int
        Number of count columns in X (the first n_counts columns are counts, the rest are covariates).
    random_state: int or RandomState, default=None
        RNG seed.
    n_epochs: int, default=400
        Number of epochs to fine-tune the PLNTree model for each class on the flare dataset before generating new samples.
    taxonomic_level: str, default='t'
        Taxonomic level to use for the flare dataset training. Should be one of 'p', 'c', 'o', 'f', 'g', 's', or 't' for phylum, class, order, family, genus, species, or SGB level respectively.
    device: str, default=None
        Device to use for training the PLNTree model. If None, will use 'cuda' if available, otherwise 'cpu'.
    multiplier: float, default=1.0
        Multiplier for the number of samples to generate for the minority class. Only used if sampling_strategy is 'minority'. The number of samples generated for the minority class will be (multiplier - 1.0) times the original number of samples in the minority class. For example, if multiplier=2.0, the minority class will be doubled in size; if multiplier=1.5, the minority class will be increased by 50%.
    save_path: str, default=None
        Path to save the trained PLNTree models and losses for each class. The models and losses will be saved with filenames in the format "{save_path}{n_epochs}{n_counts}_specific_{class_sample}.pth" and "{save_path}{n_epochs}{n_counts}_specific_{class_sample}_loss.npy" respectively. If None, models and losses will not be saved.
    """

    def __init__(
        self,
        sampling_strategy="minority",
        taxa_names=None,
        covariate_names=None,
        n_counts=None,
        random_state=None,
        n_epochs=400,
        taxonomic_level='t',
        device=None,
        multiplier=1.0,
        save_path=None,
    ):
        super().__init__(sampling_strategy=sampling_strategy)
        self.random_state = random_state
        self.taxa_names = taxa_names
        self.covariate_names = covariate_names
        self.n_counts = n_counts
        self.n_epochs = n_epochs
        self.multiplier = multiplier
        self.taxonomic_level = taxonomic_level
        self.save_path = save_path
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        if self.device == 'cuda' and not torch.cuda.is_available():
            self.device = 'cpu'
            print("CUDA is not available. Using CPU instead.")

    def _fit_resample(self, X, y):
        X_resampled = [X.copy()]
        y_resampled = [y.copy()]
        # Select the first n_counts columns to get the counts, then it's the covariates
        counts = X[:, :self.n_counts]
        covariates = X[:, self.n_counts:]

        counts = pd.DataFrame(counts, columns=self.taxa_names)
        covariates = pd.DataFrame(covariates, columns=self.covariate_names)

        flare_epochs = 1500
        flare_path = './cache_taxapln_flare/taxapln_' + str(flare_epochs) + '_f' + str(len(self.taxa_names) + len(self.covariate_names))
        if not os.path.exists(flare_path + '.pth'):
            import source.data.loader as dataloader
            from sklearn.preprocessing import StandardScaler
            from sklearn.impute import SimpleImputer
            os.makedirs('./cache_taxapln_flare', exist_ok=True)
            # Loading flare at baseline patients for transfer learning
            metadata_transfer = dataloader.metadata('./source/data', study="Suivitheque/All")
            counts_transfer = dataloader.get_study(
                    directory='./source/data',
                    study='Suivitheque/All',
                    taxonomic_levels=('p', self.taxonomic_level),
                    prevalence=0.0,
                    total_reads=-1,
            )
            # Taking patients in flare at baseline only
            metadata_transfer = metadata_transfer[metadata_transfer['flare_remission'] == 'flare']
            # Uniformization of available patients
            patient_ids = metadata_transfer.index.intersection(counts_transfer.index, sort=False)
            metadata_transfer = metadata_transfer.loc[patient_ids]
            counts_transfer = counts_transfer.loc[patient_ids]
            # Preprocessing covariates as in the remission at baseline pipeline
            if 'smoker' in self.covariate_names:
                metadata_transfer['smoker'] = metadata_transfer['smoker'].apply(lambda x: 1. if x == 'yes' else 0.)
            if 'disease' in self.covariate_names:
                metadata_transfer['disease'] = metadata_transfer['disease'].apply(lambda x: 1. if x == 'CD' else 0.)
            if 'age' in self.covariate_names:
                metadata_transfer['age'] = StandardScaler().fit_transform(metadata_transfer['age'].to_numpy().reshape(-1, 1))
            if 'sex' in self.covariate_names:
                metadata_transfer['sex'] = metadata_transfer['sex'].apply(lambda x: 1. if x == 'male' else 0.)
            # Matching taxa and covariates with remission baseline problem
            metadata_transfer = metadata_transfer[covariates.columns]
            metadata_transfer = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(metadata_transfer.to_numpy()), columns=metadata_transfer.columns, index=metadata_transfer.index)
            counts_transfer = counts_transfer.loc[metadata_transfer.index]
            # Perform resampling after matching covariate names for proper alignement of counts
            counts_transfer = dataloader.multinomial_resampling(counts_transfer[counts.columns].transpose(), 150_000).transpose()

            print('Training TaxaPLN model on Suivitheque dataset for transfer learning on flares:')
            print(f'Number of samples: {counts_transfer.shape[0]}, Number of taxa: {counts_transfer.shape[1]}, Number of covariates: {metadata_transfer.shape[1]}')
            model_ = PLNTree(counts=counts_transfer, covariates=metadata_transfer, seed=self.random_state, device=self.device)
            losses = model_.fit(max_epoch=flare_epochs, verbose=1)
            save_model_weights(model_, flare_path)
            save_losses(losses, flare_path + "_loss")

        if self.sampling_strategy == 'minority':
            class_min = min(self.sampling_strategy_.keys(), key=lambda cls: np.sum(y == cls))
        for class_sample, n_samples in self.sampling_strategy_.items():
            if self.sampling_strategy == 'all':
                n_samples = int(counts.shape[0] * (1-self.multiplier))
            if self.sampling_strategy == 'minority':
                if class_sample != class_min:
                    n_samples = 0
                else:
                    n_samples = int(np.sum(y == class_min) * (self.multiplier-1.0))
            if n_samples < 2: # TaxaPLN needs at least 2 original samples to generate new ones
                continue
            target_class_indices = np.flatnonzero(y == class_sample)
            indices = np.random.choice(target_class_indices, size=n_samples, replace=True)
            counts_class = counts.iloc[indices].copy()
            covariates_class = covariates.iloc[indices].copy()
            path = self.save_path + str(self.n_epochs) + str(self.n_counts) + f"_specific_{class_sample}" + '_f' + str(len(self.taxa_names) + len(self.covariate_names))
            try:
                model_ = PLNTree(counts=counts.iloc[target_class_indices],
                                 covariates=covariates.iloc[target_class_indices], seed=self.random_state,
                                 device='cpu')
                load_model_weights(model_, path)
            except FileNotFoundError:
                print('\nCould not find specific TaxaPLN model for class ' + path)
                if self.n_epochs > 0:
                    print('Fine-tuning TaxaPLN model for class ' + str(class_sample))
                    model_ = PLNTree(counts=counts.iloc[target_class_indices],
                                     covariates=covariates.iloc[target_class_indices], seed=self.random_state,
                                     device=self.device)
                    load_model_weights(model_, flare_path)
                    losses = model_.fit(max_epoch=self.n_epochs, verbose=1, learning_rate=1e-4)
                    save_model_weights(model_, path)
                    save_losses(losses, path)
                    # Reload for CPU device
                    model_ = PLNTree(counts=counts.iloc[target_class_indices],
                                     covariates=covariates.iloc[target_class_indices], seed=self.random_state,
                                     device='cpu')
                    load_model_weights(model_, path)
                else:
                    model_ = PLNTree(counts=counts.iloc[target_class_indices],
                                     covariates=covariates.iloc[target_class_indices],
                                     seed=self.random_state, device='cpu')
                    load_model_weights(model_, flare_path)
            model_.eval()

            X_aug, Z_aug, covariates_aug = model_.vamp_sample(
                X_vamp=counts_class,
                covariates=torch.tensor(covariates_class.to_numpy()).float(),
                seed=self.random_state
            )
            X_aug = X_aug[:, -1, :].cpu().numpy()  # get the last level outputs
            # Turn to dataframe to align columns on original taxa names
            X_aug = pd.DataFrame(X_aug, columns=model_.counts.columns)[self.taxa_names].to_numpy()
            covariates_aug = covariates_aug.cpu().numpy()
            X_new = np.hstack((X_aug, covariates_aug))
            y_new = np.array([class_sample] * n_samples, dtype=y.dtype)
            X_resampled.append(X_new)
            y_resampled.append(y_new)

        X_resampled = np.vstack(X_resampled)
        y_resampled = np.hstack(y_resampled)
        return X_resampled, y_resampled


    def _more_tags(self):
        return {
            "X_types": ["2darray"],
            "requires_y": True,
        }