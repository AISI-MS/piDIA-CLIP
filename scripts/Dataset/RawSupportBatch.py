"""Validate and encode raw-support evidence from Arrow columns."""
import hashlib
import json
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch.nn import functional as F
from DIAModel.RawSupportContract import COUNT_NAMES, SUM_NAMES


BOOL_FIELDS = ('valid','time_coverage','raw_has_signal','has_match','independent_count_valid',
               'cadence_valid','context_known','shape_context_valid')
FLOAT_FIELDS = ('chrom','mz','RT','median_scan_dt') + SUM_NAMES
LONG_FIELDS = COUNT_NAMES + ('n_contexts',)


def contract_tensor(contract):
    return torch.tensor(list(hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).digest()),dtype=torch.uint8)


def dense(array, dtype=None, fill=None):
    """Flatten respects Arrow slice offsets, unlike direct .values access."""
    shape=[len(array)]
    while pa.types.is_fixed_size_list(array.type):
        if array.null_count:raise ValueError('Null fixed-size raw-support array')
        shape.append(array.type.list_size)
        array=array.flatten()
    if array.null_count:
        if fill is None:raise ValueError('Null required raw-support scalar')
        array=pc.fill_null(array,fill)
    return np.array(array.to_numpy(zero_copy_only=False),dtype=dtype,copy=True).reshape(shape)


class ContextColumns:
    def __init__(self,array):
        if array.null_count:raise ValueError('Null context list')
        self.sizes=dense(pc.list_value_length(array),np.int64)
        self.parent=np.repeat(np.arange(len(array)),self.sizes)
        self.values=array.flatten()
        if self.values.null_count:raise ValueError('Null context struct')
        self.cache={}

    def get(self,key,dtype=None):
        if key not in self.cache:self.cache[key]=dense(self.values.field(key))
        return self.cache[key].astype(dtype,copy=False) if dtype else self.cache[key]


class RawBatchEncoder:
    def __init__(self,args):
        self.padding=args.get_config('Database','padding_token')
        self.max_charge=args.get_config('Model','max_charge')
        self.use_rt=args.get_config('Model','rt_embedding.enabled',False)
        self.use_library=args.get_config('Model','use_library_intensity',False)
        self.threshold=args.get_config('Loss','positive_qvalue_max')
        if self.threshold is not None:
            self.threshold=float(self.threshold)
            if not 0<=self.threshold<=1:raise ValueError('positive_qvalue_max must be in [0,1]')
        vocab=args.get_config('Model','fragment_loss_vocab')
        if not isinstance(vocab,list) or not vocab or vocab[0]!='unknown' or len(set(vocab))!=len(vocab):
            raise ValueError('Invalid fragment loss vocabulary')
        self.loss_ids={name:i for i,name in enumerate(vocab)}
        self.signature=contract_tensor(args.get_config('Model','raw_support_contract'))

    def __call__(self,batch):
        b=batch.num_rows
        cache={}
        def get(key):
            if key not in cache:cache[key]=dense(batch.column(key))
            return cache[key]
        def fail(condition,message):
            if np.any(condition):raise ValueError(message)
        item={}
        ids=batch.column('sample_id').to_pylist()
        label=get('label');entrap=get('is_entrapment')
        fail([x is None or len(x)!=64 for x in ids],'Invalid sample identity')
        fail((label!=0)&(label!=1),'Invalid binary label')
        fail(entrap&(label!=0),'Entrapment conflicts with positive label')
        if not np.array_equal(get('precursor_RT'),get('fragment_RT')):raise ValueError('Shared RT grids differ')
        origin=get('fragment_RT')[:,:1]
        streams={}
        for p,n in (('precursor',4),('fragment',12)):
            val=lambda k:get(p+'_'+k)
            slot=val('valid');mz=val('mz')
            fail(~np.isfinite(mz),'Nonfinite m/z')
            if slot.dtype!=bool or not np.array_equal(slot,mz>0):raise ValueError('Slot validity mismatch')
            counts=[val(k).astype(np.int64) for k in COUNT_NAMES]
            if any(x.shape!=(b,n,12) or (x<0).any() for x in counts):raise ValueError('Invalid count shape/range')
            if any((x<y).any() for x,y in zip(counts,counts[1:])):raise ValueError('PPM <= hit <= known <= acquisition violated')
            st=streams[p]=ContextColumns(batch.column(p+'_streams'))
            scans=np.zeros(b,np.int64);np.add.at(scans,st.parent,st.get('n_scans'))
            if not np.array_equal(counts[0].sum(-1),slot*scans[:,None]):raise ValueError('Acquisition count conservation failed')
            fail(val('n_contexts')!=st.sizes,'Context count mismatch')
            fail(val('acquisition_valid')!=(st.sizes>0),'Acquisition metadata mismatch')
            fail((st.sizes==0)&val('context_known'),'Empty context cannot be known')
            if not np.array_equal(val('has_match'),counts[2].sum(-1)>0):raise ValueError('has_match mismatch')
            for k in (*COUNT_NAMES,*SUM_NAMES,'chrom','time_coverage','raw_has_signal','has_match'):
                fail(val(k)[~slot]!=0,'Padding contributes evidence')
            # Reference validation operates on Python float -> NumPy float64.
            s,a,q=[val(k).astype(np.float64) for k in SUM_NAMES]
            if not all(np.isfinite(x).all() for x in (s,a,q)):raise ValueError('Nonfinite PPM statistics')
            fail((a<0)|(q<0),'Invalid PPM statistics')
            fail((counts[3]==0)&((s!=0)|(a!=0)|(q!=0)),'PPM sum without measurement')
            fail((a+1e-5<np.abs(s))|(s*s>counts[3]*q+1e-4*np.maximum(counts[3]*q,1)),'Invalid PPM moments')
            ac,kn,hit,direction=[st.get(k,np.int64) for k in ('pair_acq_count','pair_known_count','raw_cohit_count','hit_i_with_j_known')]
            fail((hit>direction)|(direction>kn)|(kn>ac),'Pair count conservation failed')
            fail(ac[~st.get('context_known')]!=0,'Unknown context produced comparable pair evidence')
            for names,dtype in ((BOOL_FIELDS,np.bool_),(FLOAT_FIELDS,np.float32),(LONG_FIELDS,np.int64)):
                for k in names:
                    v=val(k)
                    if k=='RT':v=v-origin
                    v=v.astype(dtype,copy=True)
                    if dtype==np.float32:fail(~np.isfinite(v),'Nonfinite raw-support tensor: '+p+'_'+k)
                    item[p+'_'+k]=torch.from_numpy(v)
            fail(val('chrom')<0,'Negative intensity')
            fail(np.diff(item[p+'_RT'].numpy(),axis=-1)<0,'Unordered RT')
        cross=ContextColumns(batch.column('cross_level_streams'))
        fail(get('cross_level_valid')!=(cross.sizes>0),'Cross-level validity mismatch')
        a,k,h=[cross.get(k,np.float64) for k in ('effective_pair_acq','effective_pair_known','effective_cohit')]
        fail((h>k+1e-5)|(k>a+1e-5)|(h<0),'Invalid effective cross-level evidence')
        fail(cross.get('effective_weight_sum',np.float64)>cross.get('unique_ms1_count')+1e-5,'MS1 effective support cap violated')
        item.update(self.relations(get,streams,cross,origin[:,0]))
        peptide=batch.column('peptide_ids').to_pylist();mods=batch.column('modification_ids').to_pylist()
        lengths=get('peptide_length').astype(np.int64);charge=get('charge').astype(np.int64)
        seq_lengths=np.array([len(x) for x in peptide])
        fail((lengths<1)|(lengths!=seq_lengths-2),'Invalid peptide length excluding CLS/SEP')
        fail(np.array([len(x) for x in mods])!=seq_lengths,'Invalid modification length')
        fail((charge<0)|(charge>=self.max_charge),'Invalid precursor charge')
        padded=np.full((b,int(seq_lengths.max())),self.padding,np.int64);modpad=np.zeros_like(padded)
        identity=np.empty(b,np.int64)
        for i,(ps,ms) in enumerate(zip(peptide,mods)):
            padded[i,:len(ps)]=ps;modpad[i,:len(ms)]=ms
            pairs=[(int(t),int(m)) for t,m in zip(ps,ms) if t!=self.padding]
            digest=hashlib.sha256(json.dumps([pairs,int(charge[i])],separators=(',',':')).encode()).digest()
            identity[i]=int.from_bytes(digest[:8],'big')&((1<<63)-1)
        item.update(peptide_ids=torch.from_numpy(padded),modification_ids=torch.from_numpy(modpad),
            peptide_length=torch.from_numpy(lengths),charge=torch.from_numpy(charge),contrastive_id=torch.from_numpy(identity),
            label=torch.from_numpy(label.astype(np.float32)),bce_group=torch.from_numpy(np.where(entrap,2,np.where(label==1,0,1)).astype(np.int64)),
            sample_id=ids,modified_peptide=batch.column('modified_peptide').to_pylist(),
            raw_support_signature=self.signature[None].expand(b,-1))
        for k in ('fragment_type_id','fragment_length','fragment_charge'):
            item[k]=torch.from_numpy(dense(batch.column(k),np.int64,fill=0))
        mask=get('fragment_annotation_valid')
        typ=item['fragment_type_id'].numpy();n=item['fragment_length'].numpy();ch=item['fragment_charge'].numpy()
        annotated=get('fragment_valid')&(typ>=1)&(typ<=6)&(n>0)&(n<lengths[:,None])&(ch>0)
        if not np.array_equal(annotated,mask):raise ValueError('Fragment annotation validity mismatch')
        fail(annotated&(ch>=self.max_charge),'Fragment charge exceeds vocabulary')
        item['fragment_annotation_valid']=torch.from_numpy(mask.copy())
        loss=batch.column('fragment_loss_type').flatten().to_pylist()
        item['fragment_loss_id']=torch.tensor([self.loss_ids.get(str(x).strip().lower(),0) if x is not None else 0 for x in loss],dtype=torch.long).reshape(b,12)
        if self.use_library:
            values=get('fragment_lib_intensity').astype(np.float32);mask=get('fragment_lib_intensity_valid')
            fail((~np.isfinite(values[mask]))|(values[mask]<0),'Invalid library intensity')
            item['fragment_lib_intensity']=torch.from_numpy(np.where(mask,values,0).astype(np.float32))
            item['fragment_lib_intensity_valid']=torch.from_numpy(mask.copy())
        q=dense(batch.column('diann_qvalue'),np.float64,fill=float('nan'))
        eligible=np.ones(b,bool) if self.threshold is None else np.isfinite(q)&(q>=0)&(q<=self.threshold)
        item['contrastive_eligible']=torch.from_numpy(eligible)
        if self.use_rt:
            rt=dense(batch.column('rt_delta_min'),np.float64,fill=float('nan'));valid=~np.isnan(rt)
            fail(valid&((~np.isfinite(rt))|(np.abs(rt)>np.finfo(np.float32).max)),'Invalid RT delta')
            item['rt_diff']=torch.from_numpy(np.where(valid,rt,0).astype(np.float32)[:,None])
            item['rt_diff_valid']=torch.from_numpy(valid[:,None])
        return item

    @staticmethod
    def relations(get,streams,cross,origin):
        b=len(origin)
        fields={k:np.zeros((b,16,16),np.float32) for k in ('pair_known','pair_cohit','pair_shape_count')}
        fields.update({k:np.zeros((b,16,16),np.float64) for k in ('pair_rt_min','pair_rt_max')})
        fields['pair_distinct_rt_count']=np.zeros((b,16,16),np.int64)
        for k in ('pair_cohit_valid','pair_shape_context_valid'):fields[k]=np.zeros((b,16,16),bool)
        for p,sl in (('precursor',slice(0,4)),('fragment',slice(4,16))):
            st=streams[p];keep=st.get('context_known')&st.get('independent_count_valid')
            parent=st.parent[keep]
            for target,source in (('pair_known','pair_known_count'),('pair_cohit','raw_cohit_count')):
                np.add.at(fields[target][:,sl,sl],parent,st.get(source)[keep])
            fields['pair_cohit_valid'][:,sl,sl]=fields['pair_known'][:,sl,sl]>0
            kept_count=np.bincount(parent,minlength=b)
            select=keep&get(p+'_shape_context_valid')[st.parent]&(kept_count[st.parent]==1)
            idx=st.parent[select]
            kn=st.get('pair_known_count')[select];hit=st.get('hit_i_with_j_known')[select]
            fields['pair_shape_count'][idx,sl,sl]=np.minimum(np.minimum(hit,hit.transpose(0,2,1)),kn)
            for target,source in (('pair_rt_min','pair_rt_min'),('pair_rt_max','pair_rt_max'),
                ('pair_distinct_rt_count','pair_distinct_rt_count'),('pair_shape_context_valid','pair_span_valid')):
                fields[target][idx,sl,sl]=st.get(source)[select]
        keep=cross.get('relation_valid');parent=cross.parent[keep]
        for target,source in (('pair_known','effective_pair_known'),('pair_cohit','effective_cohit')):
            np.add.at(fields[target][:,:4,4:],parent,cross.get(source)[keep])
        fields['pair_cohit_valid'][:,:4,4:]=fields['pair_known'][:,:4,4:]>0
        kept_count=np.bincount(parent,minlength=b)
        select=keep&get('precursor_shape_context_valid')[cross.parent]&get('fragment_shape_context_valid')[cross.parent]&(kept_count[cross.parent]==1)
        idx=cross.parent[select]
        fields['pair_shape_count'][idx,:4,4:]=np.minimum.reduce([cross.get(k,np.float64)[select] for k in
            ('effective_pair_known','effective_pre_hit_frag_known','effective_frag_hit_pre_known','pair_unique_ms1_count','pair_unique_ms2_count')])
        fields['pair_rt_min'][idx,:4,4:]=np.maximum(cross.get('pair_pre_rt_min')[select],cross.get('pair_frag_rt_min')[select])
        fields['pair_rt_max'][idx,:4,4:]=np.minimum(cross.get('pair_pre_rt_max')[select],cross.get('pair_frag_rt_max')[select])
        fields['pair_distinct_rt_count'][idx,:4,4:]=np.minimum(cross.get('pair_pre_distinct_rt_count')[select],cross.get('pair_frag_distinct_rt_count')[select])
        fields['pair_shape_context_valid'][idx,:4,4:]=cross.get('pair_span_valid')[select]
        for v in fields.values():v[:,4:,:4]=v[:,:4,4:].transpose(0,2,1)
        for k in ('pair_rt_min','pair_rt_max'):
            fields[k]=np.where(fields['pair_shape_context_valid'],fields[k]-origin[:,None,None],0).astype(np.float32)
        return {k:torch.from_numpy(v) for k,v in fields.items()}


def select_rows(batch,indices):
    index=torch.as_tensor(indices,dtype=torch.long)
    return {k:v.index_select(0,index) if torch.is_tensor(v) else [v[i] for i in indices] for k,v in batch.items()}


def slice_rows(batch,start,end):
    return {k:v[start:end] for k,v in batch.items()}


def join_batches(parts,padding):
    length=max(int(p['peptide_length'].max())+2 for p in parts)
    out={}
    for key in parts[0]:
        values=[p[key] for p in parts]
        if key in ('peptide_ids','modification_ids'):
            values=[F.pad(v[:,:length],(0,max(0,length-v.shape[1])),value=padding if key=='peptide_ids' else 0) for v in values]
        out[key]=torch.cat(values) if torch.is_tensor(values[0]) else [x for v in values for x in v]
    return out
