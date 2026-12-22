"""Training-compatible XIC v8 extraction and provenance cache."""
from pathlib import Path
import copy
import fcntl
import hashlib
import json
import os
import numpy as np
import pyarrow.parquet as pq
from XIC.Config import XICConfig
from XIC.XICManager import XICManager as NativeXICManager, XICTask, RawGroup
from XIC.ParquetWriter import SCHEMA

ROOT = Path(__file__).resolve().parent

def file_identity(path):
    p=Path(path).resolve();st=p.stat()
    return dict(path=str(p),size=st.st_size,mtime_ns=st.st_mtime_ns)

class ExtractionSettings:
    def __init__(self, args, mzml_path, report_path, lib_path, *, out_dir=None):
        """Input paths are explicit; args supplies extraction settings only."""
        self.out_dir = os.fspath(out_dir if out_dir is not None else args.get_config('General', 'out_dir'))
        self.meta_report_path = os.fspath(report_path)
        self.meta_lib_path = os.fspath(lib_path)
        self.mzml_path = os.fspath(mzml_path)
        self.mzml_name = os.path.splitext(os.path.basename(self.mzml_path))[0]
        self.threads = int(args.get_config('General', 'threads', default=1))
        self.filter = args.get_config('XIC Parameter', 'filter', default='all')
        self.ppm_threadhold = float(args.get_config('XIC Parameter', 'ppm_tolerance',
            args.get_config('XIC Parameter', 'ppm_threadhold', default=25)))
        self.rt_bin_size = float(args.get_config('XIC Parameter', 'rt_bin_size', 1.0))
        self.ms1_pairing = args.get_config('XIC Parameter', 'ms1_pairing', 'auto')
        self.ms1_max_gap_sec = float(args.get_config('XIC Parameter', 'ms1_max_gap_sec', 0.0))
        if (self.threads < 1 or not np.isfinite([self.ppm_threadhold, self.rt_bin_size, self.ms1_max_gap_sec]).all()
                or self.ppm_threadhold <= 0 or self.rt_bin_size <= 0 or self.ms1_max_gap_sec < 0):
            raise ValueError('Invalid XIC threads, ppm tolerance, RT bin size or MS1 max gap')

def validate_v8_output(path):
    # Parquet canonicalizes nested list child names (item -> element).
    # Compare logical field types separately from the required v8 metadata.
    parquet=pq.ParquetFile(path)
    schema=parquet.schema_arrow
    if not schema.equals(SCHEMA,check_metadata=False):
        raise ValueError('Invalid v8 logical schema: ' + str(path))
    required=SCHEMA.metadata or {}
    actual=schema.metadata or {}
    if any(actual.get(key)!=value for key,value in required.items()):
        raise ValueError('Invalid v8 schema metadata: ' + str(path))
    if parquet.metadata.num_rows==0:
        raise ValueError('Empty v8 extraction: ' + str(path))
    return parquet.metadata.num_rows

class V8Manager(ExtractionSettings):
    def __init__(self,args,*a,**kw):
        super().__init__(args,*a,**kw);self.args=args
        if self.ms1_pairing!='previous' or args.get_config('Model','ppm_mode')!='signed':
            raise ValueError('V8 model requires previous pairing and signed PPM')
        if args.get_config('Model','ion_num')!=12 or args.get_config('Database','smooth_sigma')!=.5:
            raise ValueError('V8 model requires 12 fragments and sigma0.5')
    def plan(self,out):
        cfg=XICConfig(config_path='inference-v8',dirs=(str(Path(self.mzml_path).parent),),
            work_dir=str(out.parent),meta_filename=self.meta_lib_path+','+self.meta_report_path,
            meta_type='diann-2.0-parquet',out_pkl_type='xic.v8',filter='all',threads=self.threads,
            ppm_threadhold=self.ppm_threadhold,rt_bin_size=self.rt_bin_size,
            ms1_pairing='previous',ms1_max_gap_sec=self.ms1_max_gap_sec,
            rt_jitter_enabled=False,project_id=self.args.get_config('V8','project_id'))
        task=XICTask(cfg,self.mzml_path,(self.meta_lib_path,self.meta_report_path),str(out))
        return NativeXICManager([cfg]),RawGroup(self.mzml_path,'mzml',self.rt_bin_size,(task,))
    def process(self):
        import pandas as pd
        runs=pd.read_parquet(self.meta_report_path,columns=['Run'])['Run'].dropna().unique()
        if len(runs)!=1 or str(runs[0])!=Path(self.mzml_path).stem:raise ValueError('V8 requires matching single-run report')
        sig=dict(inputs=[file_identity(p) for p in [self.mzml_path,self.meta_lib_path,self.meta_report_path]],
                 schema='8.1',ppm='signed',pairing='previous',ppm_tolerance=self.ppm_threadhold,
                 rt_bin_size=self.rt_bin_size,max_gap=self.ms1_max_gap_sec,
                 project_id=self.args.get_config('V8','project_id'),
                 implementation={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((ROOT/'XIC').rglob('*.py'))})
        digest=hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest()
        folder=Path(self.args.get_config('V8','raw_cache_dir'))/digest;folder.mkdir(parents=True,exist_ok=True)
        out=folder/(Path(self.mzml_path).stem+'.xic.v8.parquet')
        with (folder/'extract.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            marker=folder/'complete.json'
            if marker.exists():
                info=json.loads(marker.read_text())
                if info['signature']!=sig or info['raw']!=file_identity(out):raise ValueError('V8 cache provenance changed')
            else:
                manager,group=self.plan(out)
                manager._run_raw_group(group)
                validate_v8_output(out)
                info=dict(signature=sig,raw=file_identity(out),cache_key=digest)
                tmp=folder/'complete.tmp';tmp.write_text(json.dumps(info,indent=2));tmp.replace(marker)
            validate_v8_output(out)
        target=Path(self.out_dir);target.mkdir(parents=True,exist_ok=True)
        (target/'v8_input.json').write_text(json.dumps(info,indent=2))
        return str(out)

class XICManager(V8Manager):
    def __init__(self,args,*pos,**kw):
        extraction_args=copy.deepcopy(args)
        if args.get_config('Model','architecture')=='evidence_diaclip_raw_support_v3_3':
            # Extraction uses signed raw ppm; the native v3.3 Model signature
            # intentionally has no ppm_mode key. Do not alter its Model config.
            extraction_args.set_config('Model','ppm_mode','signed',is_save=False)
        super().__init__(extraction_args,*pos,**kw)
        self.args=args
