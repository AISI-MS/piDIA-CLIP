"""XIC-v8 raw rows -> frozen rawsupport preprocessor -> inference tensors and report metadata."""
from pathlib import Path
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset,get_worker_info
from Preprocess import raw_support,raw_support_schema,xicv8_info
from Preprocess.preprocessor import Preprocessor
from Quantification import TOP_K, measure
from Operator.ResultBuilder import ResultBuilder

def owned_batches(path, worker_id, workers, batch_size, limit=None):
    """Read only owned row groups, retaining absolute source row offsets."""
    parquet=pq.ParquetFile(path)
    # Keep the quantification mask on the raw fragment axis. The full XIC
    # remains on disk for MBR and provenance checks.
    unused={'pre_observed_mz','frag_observed_mz','frag_library_row_index','source_report_row_index'}
    columns=[name for name in parquet.schema_arrow.names if name not in unused]
    offset=0
    for group in range(parquet.num_row_groups):
        group_start=offset
        offset+=parquet.metadata.row_group(group).num_rows
        if limit is not None and group_start>=limit:break
        if group % workers != worker_id:continue
        start=group_start
        for batch in parquet.iter_batches(batch_size=batch_size,row_groups=[group],columns=columns,use_threads=False):
            if limit is not None and start>=limit:break
            if limit is not None:batch=batch.slice(0,min(len(batch),limit-start))
            if not batch.column('frag_exclude_from_quant').offsets.equals(batch.column('frag_mz').offsets):
                raise ValueError('frag_exclude_from_quant must align with frag_mz')
            yield start,batch
            start+=len(batch)

class RawSupportDataset(IterableDataset):
    def __init__(self,args,file_path):
        self.args=args;self.path=Path(file_path)
        self.pin_memory=args.get_config('Database','pin_memory',False) and args.get_config('General','device')=='cuda'
        self.top_k=args.get_config('Infer','quant_topk',TOP_K)
        self.minimum_positive_areas=args.get_config('Infer','minimum_positive_areas',1)
        xicv8_info.check_input(pq.read_schema(self.path),args)
        self.contract=raw_support.contract_from_args(args)
        expected=args.get_config('Database','expected_raw_support_contract')
        if self.contract!=expected:raise ValueError('Raw support differs from frozen training contract')
        declared=args.get_config('Model','raw_support_contract')
        if declared is not None and self.contract!=declared:
            raise ValueError('Native model raw-support contract mismatch')
        self.schema=raw_support_schema.schema(self.contract, compact=True)
        report=args.get_config('Infer','report_path');self.report=Path(report[0] if isinstance(report,list) else report).resolve()
        lib=args.get_config('Infer','library_path');self.lib=Path(lib[0] if isinstance(lib,list) else lib).resolve()
        runs=pd.read_parquet(self.report,columns=['Run'])['Run'].dropna().unique()
        if len(runs)!=1:raise ValueError('Expected single-run report')
        self.run=str(runs[0])
        from Model.RawSupportBatch import RawBatchEncoder
        self.encoder=RawBatchEncoder(args)
    def __iter__(self):
        worker=get_worker_info()
        worker_id=worker.id if worker else 0
        workers=worker.num_workers if worker else 1
        prep=Preprocessor(self.args)
        out=Path(self.args.get_config('General','out_dir'));out.mkdir(parents=True,exist_ok=True)
        audit_name='rawsupport-preprocessing-audit.jsonl' if worker is None else f'rawsupport-preprocessing-audit-worker{worker_id:02d}.jsonl'
        with (out/audit_name).open('w') as audit:
            for start,batch in owned_batches(self.path,worker_id,workers,
                    self.args.get_config('Database','read_batch_size',256),
                    self.args.get_config('Database','validation_raw_limit',None)):
                frame=batch.to_pandas();frame.index=range(start,start+len(frame))
                frame['_source_file']=self.path.name
                for idx,raw in frame.iterrows():
                    if raw['ms1_pairing']!='previous':raise ValueError('Expected previous MS1 pairing')
                    if Path(raw['report_source_path']).resolve()!=self.report or Path(raw['library_source_path']).resolve()!=self.lib:
                        raise ValueError('Raw/report/library provenance mismatch')
                    if raw['file_id']!=Path(self.args.get_config('Preprocess','mzml_path')).name or int(raw['label'])!=1-int(raw['source_decoy']):
                        raise ValueError('Run/decoy identity mismatch')
                prep.data_chunk=frame
                processed=prep.preprocess()
                identities={}
                for item in prep.audit:
                    audit.write(json.dumps(item)+'\n')
                    if item.get('status')!='rejected' and 'sample_id' in item:
                        identities[item['sample_id']]=int(item['source_record_id'])
                quantities,_=measure(batch,self.top_k,self.minimum_positive_areas)
                for record in processed.to_dict('records'):
                    idx=identities[record['sample_id']];raw=frame.loc[idx]
                    if record['label']!=int(raw['label']):raise ValueError('Candidate labels changed')
                    pid=ResultBuilder.to_unimod_sequence(record['modified_peptide'])+str(record['charge'])
                    yield dict(_record=record,_metadata=dict(source_file=str(self.path),source_record_id=idx,
                        run=self.run,precursor_id=pid,candidate_rt=float(raw['rt_observed_min']),candidate_rt_start=float(raw['rt_start']),candidate_rt_stop=float(raw['rt_end']),quant_result=float(quantities[idx-start])))
    def collect_fn(self,rows):
        records=[r['_record'] for r in rows]
        out=self.encoder(pa.RecordBatch.from_pylist(records,schema=self.schema))
        if self.pin_memory:
            # The signature is expanded with zero stride. Pinned copies need independent rows.
            out['raw_support_signature']=out['raw_support_signature'].contiguous()
        # Report fields stay on the CPU and follow the same row order as the tensors.
        out['_metadata']=[(row['_metadata'],int(rec['label']),rec['modified_peptide'])
                          for row,rec in zip(rows,records)]
        return out
