"""Raw-support batch fields and checkpoint contract digest."""
import hashlib
import json
import torch
from .RawSupportContract import COUNT_NAMES, SUM_NAMES

BOOL_FIELDS = ('valid','time_coverage','raw_has_signal','has_match','independent_count_valid',
               'cadence_valid','context_known')
FLOAT_FIELDS = ('chrom','mz','RT','median_scan_dt') + SUM_NAMES
LONG_FIELDS = COUNT_NAMES + ('n_contexts',)

def contract_tensor(contract):
    return torch.tensor(list(hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).digest()),dtype=torch.uint8)
