"""Static protein groups and the separate stripped-sequence index for quantification."""
from collections import defaultdict
import re

import numpy as np
import pandas as pd


def _accessions(value):
    return tuple(sorted({a.strip() for a in value.split(';') if a.strip()}))


def _family_patterns(family, pattern, n_families, codes):
    """Union all accession lists for each I/L family, including different precursor forms."""
    selected = np.empty(n_families, dtype=np.intp)
    selected[family] = pattern
    incomplete = np.zeros(n_families, dtype=bool)
    incomplete[family[pattern == 0]] = True
    # Most families refer to a single list. Only allocate sets for conflicting lists.
    differs = selected[family] != pattern
    if differs.any():
        patterns = list(codes)
        additions = defaultdict(set)
        for f, p in zip(family[differs], pattern[differs]):
            additions[f].update(patterns[p])
        for f, extra in additions.items():
            extra.update(patterns[selected[f]])
            selected[f] = codes.setdefault(tuple(sorted(extra)), len(codes))
    return selected, incomplete


def _equivalence_groups(patterns, counts, contaminants):
    """Two accessions have identical family sets iff they occur in the same list patterns."""
    membership = defaultdict(list)
    for i, members in enumerate(patterns):
        if counts[i]:
            for accession in members:
                if accession not in contaminants:
                    membership[accession].append(i)

    by_signature = defaultdict(list)
    for accession, signature in membership.items():
        by_signature[tuple(signature)].append(accession)
    sizes, assignment = {}, {}
    for signature, members in by_signature.items():
        group = ';'.join(sorted(members))
        sizes[group] = sum(counts[i] for i in signature)
        for accession in members:
            assignment[accession] = group
    return sizes, assignment


def build_groups(parents, contaminant_regex='CON__|contam'):
    """Build a run-independent graph from all original-library parent mappings.

    Return family annotations, group opportunity counts and a Series mapping exact
    stripped sequences to single non-contaminant accessions. The complete graph
    defines equivalence. Mixed contaminant or incomplete families cannot score.
    """
    contaminant = re.compile(contaminant_regex, re.IGNORECASE)
    seq_id, sequences = pd.factorize(parents['parent_sequence'])
    if (seq_id < 0).any() or (len(sequences) and (sequences.str.strip() == '').any()):
        raise ValueError('Missing parent_sequence in the original library')

    # Factorize before splitting. A common accession list may occur millions of times.
    raw_id, raw = pd.factorize(parents['parent_proteins'])
    codes = {(): 0}
    lookup = np.zeros(len(raw) + 1, dtype=np.intp)  # missing values have raw_id -1
    for i, text in enumerate(raw):
        lookup[i] = codes.setdefault(_accessions(text), len(codes))
    pattern = lookup[raw_id]
    del raw_id, lookup, raw

    # Quantification uses the original sequence, without collapsing I and L.
    exact = np.empty(len(sequences), dtype=np.intp)
    exact[seq_id] = pattern
    exact[seq_id[exact[seq_id] != pattern]] = 0
    normalized = sequences.str.replace('I', 'L', regex=False) if len(sequences) else sequences
    family_id, families = pd.factorize(normalized)
    selected, incomplete = _family_patterns(family_id[seq_id], pattern, len(families), codes)
    del normalized, seq_id, family_id, pattern

    patterns = list(codes)
    del codes
    contaminants = {a for members in patterns for a in members if contaminant.search(a)}
    singleton = np.array([p[0] if len(p) == 1 and p[0] not in contaminants else None
                          for p in patterns], dtype=object)
    unique_sequences = pd.Series(singleton[exact], index=sequences.rename('parent_sequence'),
                                 name='Protein.Group').dropna()
    counts = np.bincount(selected, minlength=len(patterns)).tolist()
    sizes, assignment = _equivalence_groups(patterns, counts, contaminants)

    specific = defaultdict(int)
    complete = np.bincount(selected[~incomplete], minlength=len(patterns))
    names = np.full(len(patterns), None, dtype=object)
    status = np.full(len(patterns), 'unmapped', dtype=object)
    for i, members in enumerate(patterns):
        if not counts[i] or not members:
            continue
        if not contaminants.isdisjoint(members):
            status[i] = 'contaminant'
            continue
        groups = sorted({assignment[a] for a in members})
        names[i] = '|'.join(groups)
        if len(groups) == 1:
            status[i] = 'specific'
            specific[groups[0]] += complete[i]
        else:
            status[i] = 'ambiguous_group'

    family_groups = names[selected]
    family_status = status[selected]
    family_groups[incomplete] = None
    family_status[incomplete] = 'unmapped'
    family_table = pd.DataFrame({'parent_family': families, 'Protein.Group': family_groups,
                                 'group_status': family_status})
    group_table = pd.DataFrame([(g, sizes[g], specific[g]) for g in sorted(sizes)],
                               columns=['Protein.Group', 'n_families', 'n_specific_families'])
    return family_table, group_table, unique_sequences
