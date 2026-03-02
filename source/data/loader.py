import numpy as np
import pandas as pd
import warnings
import os
import importlib.resources
import re

warnings.filterwarnings("ignore")

def metadata(directory='./', study='Suivitheque'):
    """
    Get the metadata for a specific study, or all of none specified.
    Parameters
    ----------
    directory: str
        Look for the metadata file in this directory; if not found, use the default package resource.
    study: str
        Name of the study. If None, return all metadata.

    Returns
    -------
    pd.DataFrame
    """
    path = os.path.join(directory + '/' + study, 'metadata.tsv')
    if os.path.exists(path):
        metadata = pd.read_csv(path, sep='\t').set_index('sample_ID')
    else:
        with importlib.resources.path(__package__.split('.')[0] + '.data.' + study, 'metadata.tsv') as metadata_path:
            metadata = pd.read_csv(metadata_path, sep='\t').set_index('sample_ID')
    return metadata

def get_study(directory='./', study='Suivitheque', taxonomic_levels=('c', 's'), prevalence=0., total_reads=100_000):
    """
    Get the taxa abundance  for a specific study.
    Parameters
    ----------
    directory: str
        Look for the study counts in this directory; if not found, use the default package resource.
    study: str
        Name of the study.

    Returns
    -------
    pd.DataFrame
    """
    path = directory + '/' + study
    if os.path.exists(path):
        abundance = pd.read_csv(path + '/taxa_count_Species.tsv', index_col=0, sep='\t').astype(float)
    else:
        with importlib.resources.path(__package__.split('.')[0] + '.data.', 'taxa_count_Species.tsv') as study_path:
            abundance = pd.read_csv(study_path, index_col=0, sep='\t').astype(float)
    abundance = abundance.transpose()
    abundance = _get_bacteria(abundance)
    abundance = _aggregate_abundances(abundance, taxonomic_levels[1])

    levels = ['p', 'c', 'o', 'f', 'g', 's', 't']
    if taxonomic_levels[1] not in levels:
        raise ValueError(f'Precision should be a string in {levels}.')
    for i in range(len(levels)):
        if levels[i] == taxonomic_levels[0]:
            break
    if i > 0:
        level_removed = levels[i - 1]
    else:
        level_removed = 'k'
    abundance = _prune_top_levels(abundance, level_removed)
    abundance = _remove_unclassified(abundance)
    abundance = _apply_gtdb_phylum(abundance)
    if prevalence > 0.:
        abundance = prevalence_filter(abundance.transpose(), prevalence).transpose()
    if total_reads > 0:
        abundance = abundance.div(abundance.sum(axis=1), axis=0)  # Normalized abundances
        abundance = multinomial_resampling(abundance.transpose(), total_reads).transpose()
    return abundance


def _aggregate_abundances(df, level):
    """
    Aggregate the taxa at a specific taxonomic level
    """
    levels = ['p', 'c', 'o', 'f', 'g', 's', 't']
    if level not in levels:
        raise ValueError(f'Precision should be a string in {levels}.')

    def extract_taxa(taxa, level):
        parts = taxa.split('|')
        i = 0
        part = parts[i]
        agg_taxa = part
        while f'{level}__' not in part:
            i += 1
            part = parts[i]
            agg_taxa = agg_taxa + '|' + part
        return agg_taxa

    def aggregate_taxa(df_T, aggregation_map):
        values = {}
        for agg_taxa in aggregation_map:
            values[agg_taxa] = df_T.loc[[i for i in df_T.index if agg_taxa in i]].sum(axis=0)
        return values

    aggregated_taxa = pd.Series(df.columns).apply(lambda x: extract_taxa(x, level)).unique()
    df_agg = pd.DataFrame(aggregate_taxa(df.transpose(), aggregated_taxa))

    return df_agg


def _prune_top_levels(raw_abundances, taxonomic_level):
    """
    Prune the taxonomy up to the selected level.
    Parameters
    ----------
    raw_abundances: pd.DataFrame
    taxonomic_level: str

    Returns
    -------
    pd.DataFrame
    """
    taxonomic_levels = ['k', 'p', 'c', 'o', 'f', 'g', 's', 't']
    if taxonomic_level not in taxonomic_levels or taxonomic_level == 't':
        raise ValueError('Taxonomic level must be one of the following: k, p, c, o, f, g, s')
    for cur, level in enumerate(taxonomic_levels):
        if level == taxonomic_level:
            break
    level = taxonomic_levels[cur+1]
    taxa = []
    abundances = raw_abundances.copy().transpose()
    for i in range(len(abundances)):
        filtered_taxa = abundances.index[i].split(f'{level}__')[1]
        taxa.append(f'{level}__' + filtered_taxa)

    abundances.index = taxa
    return abundances.transpose()

def _get_bacteria(raw_abundance):
    """
    Get the bacteria from the raw abundance data.
    Parameters
    ----------
    raw_abundance: pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    bacteria_columns = [c for c in raw_abundance.columns if 'k__Bacteria' in c]
    return raw_abundance[bacteria_columns].copy()

def _remove_unclassified(raw_abundance):
    """
    Remove unclassified taxa from the raw abundance data.
    Parameters
    ----------
    raw_abundance: pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    unclassified_columns = [c for c in raw_abundance.columns if 'unclassified' in c]
    unclassified_columns += [c for c in raw_abundance.columns if '_other' in c]
    return raw_abundance.drop(columns=unclassified_columns)

def _gtdb_phylum_path(name: str) -> str:
    """
    Convert the phylum token (first level) to GTDB naming in a 'p__...|c__...|...' path.
    Currently resolves the Firmicutes/Bacillota split which causes the tree violation in Suivitheque.
    """
    PHYLUM_MAP = {
        r'^p__Firmicutes\b': 'p__Bacillota',
    }
    head, *rest = name.split('|', 1)
    for pat, repl in PHYLUM_MAP.items():
        head = re.sub(pat, repl, head)
    return head if not rest else head + '|' + rest[0]

def _apply_gtdb_phylum(raw_abundance: pd.DataFrame) -> pd.DataFrame:
    """
    Apply GTDB phylum naming to all taxa in the abundance DataFrame.
    """
    counts_gtdb = raw_abundance.copy()
    counts_gtdb.columns = [_gtdb_phylum_path(col) for col in raw_abundance.columns]
    counts_gtdb = counts_gtdb.groupby(counts_gtdb.columns, axis=1).sum()

    pairs = (pd.Series(counts_gtdb.columns)
             .str.extract(r'^(p__[^|]+)\|(c__[^|]+)')  # Only check coherence of phylum and class due to GTDB renaming
             .dropna())
    pairs.columns = ['p', 'c']
    viol = pairs.groupby('c')['p'].nunique()
    assert (viol <= 1).all(), f"Still ambiguous: {viol[viol > 1].to_dict()}"
    return counts_gtdb


def prevalence_filter(counts, prevalence=0.1):
    """
    Filter the count data based on the prevalence.
    Parameters
    ----------
    counts
    prevalence: float

    Returns
    -------
    pd.DataFrame
    """
    presence = 1*(counts > 0)
    presence = presence.mean(axis=1)
    presence = presence[presence >= prevalence]
    return counts.loc[presence.index]


def multinomial_resampling(raw_abundance, total_reads=10_000, seed=42):
    """
    Resample the raw abundance data.
    Parameters
    ----------
    raw_abundance: pd.DataFrame
    total_reads: int
    seed: int

    Returns
    -------
    pd.DataFrame
    """
    counts = raw_abundance.copy()
    if seed is not None:
        np.random.seed(seed)
    counts = counts / counts.sum(axis=0)
    counts[counts.isna()] = 0.
    counts = counts.apply(lambda x: np.random.multinomial(total_reads, x), axis=0)
    return counts