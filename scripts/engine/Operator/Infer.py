import logging
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from tqdm import tqdm

class ModelInfer:
    def __init__(self, args, model):
        self.args, self.model = args, model
        self.device = torch.device(args.get_config('General', 'device', 'cuda'))
        from ModelRuntime import load_checkpoint
        load_checkpoint(self.model, args)
        self.amp = args.get_config('General', 'dtype') == 'float16'
        self.model.to(device=self.device, dtype=torch.float32).eval()
        logging.info('Strictly loaded checkpoint; device=%s CUDA autocast=%s', self.device, self.amp)

    def infer(self, data_loader):
        rows = []
        with torch.inference_mode():
            for batch in tqdm(data_loader, desc='Inference', mininterval=10):
                metadata = batch.pop('_metadata')
                data = {key: value.to(self.device) for key, value in batch.items()}
                with torch.autocast('cuda', dtype=torch.float16, enabled=self.amp):
                    output = self.model(data)
                logit=output['logit'].float().reshape(-1)
                score_tensor=output['score'].float().reshape(-1)
                if not torch.equal(output['score'],output['logit'].sigmoid()):raise ValueError('Unexpected native logit/score relationship')
                logits=logit.cpu().tolist();score=score_tensor.cpu().tolist()
                distance = (-torch.norm(output['peptide_feature'].float() - output['spec_feature'].float(), dim=-1)).cpu().tolist()
                cosine = F.cosine_similarity(output['peptide_feature'].float(), output['spec_feature'].float(), dim=-1).cpu().tolist()
                for i, (meta, label, modified_peptide) in enumerate(metadata):
                    rows.append(dict(meta, label=label, score=score[i], native_logit=logits[i],
                                     feature_distance=distance[i], cos_similarity=cosine[i],
                                     modified_peptide=modified_peptide, charge=int(batch['charge'][i])))
        if not rows:
            raise ValueError('No valid inference records')
        results = pd.DataFrame(rows)
        if results.duplicated(['source_file', 'source_record_id']).any():
            raise ValueError('Duplicate source record IDs')
        if not np.isfinite(results[['score', 'native_logit', 'feature_distance', 'cos_similarity']].to_numpy()).all():
            raise ValueError('Nonfinite inference output')
        quantities = results['quant_result'].dropna()
        if not (np.isfinite(quantities) & quantities.gt(0)).all():
            raise ValueError('Quant v2 requires positive or missing quantities')
        return results
