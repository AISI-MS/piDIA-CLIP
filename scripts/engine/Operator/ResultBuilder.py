"""Export all candidate scores and accepted target rows with full-pool corrected q."""
from pathlib import Path
import logging,re
import numpy as np
import pandas as pd
from .FDR import FDRUtils
from State import atomic_json

class ResultBuilder:
    MODIFICATION_TO_UNIMOD={'carbamidomethyl':'UniMod:4','phosphorylation':'UniMod:21',
        'oxidation':'UniMod:35','pyroglu':'UniMod:27','pyrocarbamidomethyl':'UniMod:26',
        'deamidation':'UniMod:7','acetyl':'UniMod:1'}
    def __init__(self,args,*,report_path=None,out_dir=None):
        self.out_dir=Path(out_dir or args.get_config('General','out_dir'))
        self.report_path=report_path or args.get_config('Infer','report_path')
        self.fdr=float(args.get_config('Infer','fdr',.01))
        if not 0<self.fdr<=1:raise ValueError('Infer.fdr must be in (0,1]')
    @classmethod
    def to_unimod_sequence(cls,sequence):
        def replace(match):
            name=match.group(1).strip()
            if name.lower().startswith('unimod:'):return '('+name+')'
            if name.lower() not in cls.MODIFICATION_TO_UNIMOD:raise ValueError('Unsupported modification: '+name)
            return '('+cls.MODIFICATION_TO_UNIMOD[name.lower()]+')'
        return re.sub(r'\(([^()]*)\)',replace,str(sequence))
    @staticmethod
    def stripped_sequence(sequence):
        return re.sub(r'\([^()]*\)','',str(sequence))
    def prepare_scores(self,results):
        result=results.copy()
        if not result.label.isin([0,1]).all() or not np.isfinite(result.score.to_numpy()).all():
            raise ValueError('Invalid labels/scores')
        if result.duplicated(['source_file','source_record_id']).any():raise ValueError('Duplicate source record')
        result['Modified.Sequence']=result.modified_peptide.map(self.to_unimod_sequence)
        result['Stripped.Sequence']=result['Modified.Sequence'].map(self.stripped_sequence)
        result['Precursor.Charge']=result.charge.astype(int)
        result['Precursor.Id']=result.precursor_id
        result['Run']=result.run
        result['Decoy']=1-result.label.astype(int)
        result['RT']=result.candidate_rt
        result['RT.Start']=result.candidate_rt_start
        result['RT.Stop']=result.candidate_rt_stop
        summaries=[]
        for run,g in result.groupby('run',sort=False):
            nt=int(g.label.eq(1).sum());nd=int(g.label.eq(0).sum())
            if not nt or not nd:raise ValueError('Both target and decoy pools are required')
            raw=FDRUtils.calculate_q_values(g.score,g.label)
            result.loc[g.index,'piDIA-CLIP.Q.Value.Raw']=np.minimum(raw,1.)
            result.loc[g.index,'piDIA-CLIP.Q.Value']=np.minimum(raw*(nt/nd),1.)
            summaries.append(dict(run=run,target_candidates=nt,decoy_candidates=nd,correction_T_over_D=nt/nd))
        for dest,src in [('piDIA-CLIP.Score','score'),('piDIA-CLIP.Quantity','quant_result'),
                         ('piDIA-CLIP.Feature.Distance','feature_distance'),('piDIA-CLIP.Cosine.Similarity','cos_similarity')]:
            result[dest]=result[src]
        result['piDIA-CLIP.Passed']=result.label.eq(1)&result['piDIA-CLIP.Q.Value'].le(self.fdr)
        return result,summaries
    def build(self,results,basename):
        self.out_dir.mkdir(parents=True,exist_ok=True)
        scored,counts=self.prepare_scores(results)
        passed=scored.loc[scored['piDIA-CLIP.Passed']].copy()
        # Join target metadata by the exact source window, never prefer a decoy
        # when a target and decoy share a precursor ID.
        keys=['Run','Precursor.Id','Decoy','RT','RT.Start','RT.Stop']
        columns=keys+['Protein.Ids','Protein.Group','Protein.Names','Genes','Proteotypic',
                      'Precursor.Mz','Predicted.RT','iRT','Predicted.iRT','IM','iIM','Predicted.IM','FWHM',
                      'Candidate.Source.Version']
        metadata=pd.read_parquet(self.report_path)
        metadata=metadata.loc[metadata.Decoy.eq(0),[c for c in columns if c in metadata]].drop_duplicates()
        duplicates=metadata.duplicated(keys,keep=False)
        ambiguous=0
        if duplicates.any():
            clean=metadata.loc[~duplicates]
            resolved=[]
            for _,group in metadata.loc[duplicates].groupby(keys,dropna=False,sort=False):
                row=group.iloc[0].copy()
                for col in group.columns:
                    if col not in keys and group[col].nunique(dropna=False)>1:row[col]=None
                resolved.append(row)
            ambiguous=len(resolved)
            metadata=pd.concat([clean,pd.DataFrame(resolved)],ignore_index=True)
        final=passed.merge(metadata,on=keys,how='left',validate='many_to_one',indicator=True)
        if final['_merge'].ne('both').any():raise ValueError('Accepted candidate has no matching source window metadata')
        final=final.drop(columns='_merge')
        paths=[]
        for frame,suffix in [(scored,'diaclip.all.parquet'),(final,'diaclip.fdr.parquet')]:
            path=self.out_dir/f'{basename}.{suffix}';temp=path.with_suffix('.tmp')
            frame.to_parquet(temp,index=False);temp.replace(path);paths.append(path)
        path=self.out_dir/f'{basename}.diaclip.fdr.tsv';temp=path.with_suffix('.tmp')
        final.to_csv(temp,sep='\t',index=False);temp.replace(path);paths.append(path)
        summary=dict(q_threshold=self.fdr,q_method='whole-score ties; reverse minimum D/T; multiply full valid scored pool T/D; cap at 1; no +1',
                     candidate_counts=counts,accepted_target_rows=len(final),
                     unique_target_precursors=int(final['Precursor.Id'].nunique()),
                     ambiguous_metadata_windows=ambiguous,
                     candidate_manifest=str(Path(self.report_path).with_name('manifest.json')),
                     raw_pool_counts=str(self.out_dir/'raw_pool_counts.json'),
                     note='Entrapment is a target subset; empirical FDP requires separate mapping. Nominal q does not establish equal true FDR.')
        path=self.out_dir/'summary.json';atomic_json(path,summary);paths.append(path)
        logging.info('RESULT target rows=%d unique precursors=%d corrected q<=%g',len(final),summary['unique_target_precursors'],self.fdr)
        return paths
