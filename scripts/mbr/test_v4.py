import unittest
import tempfile
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from candidates import MBR_CONFIG,select,KEY,Q,D
from quant import estimate,calibrate
from xic import integrate,align

class Controls(unittest.TestCase):
    def setUp(self):
        self.cfg=yaml.safe_load(MBR_CONFIG.read_text())

    def test_recall(self):
        rows=[]
        for i in range(5):
            rows.append(('anchor',str(i),0.,2.,10.,10.))
            for name in ['ok','boundary','outside','few','missing','zero','chain']:
                if i<2 or (i==2 and name not in ('few','chain')):
                    rows.append((name,str(i),.01,20.,10.,10.))
                elif i>=3:
                    q=.05 if name=='boundary' else .049
                    rt={'ok':10.3,'outside':10.301,'missing':np.nan}.get(name,10.)
                    rows.append((name,str(i),q,0. if name=='zero' else 1.,rt,10.))
        df=pd.DataFrame(rows,columns=[KEY,'Run',Q,D,'RT','Predicted.RT'])
        def result():
            _,direct,w,_=select(df,list('01234'),self.cfg)
            self.assertEqual(len(direct),24)
            return w[w.Run=='4'].set_index(KEY).decision.to_dict()
        self.assertEqual(result(),dict(ok='accepted',boundary='q_boundary',outside='rt_error',
            few='few_donors',missing='missing_rt',zero='no_signal',chain='few_donors'))
        self.cfg['rescue']['candidate_upper_inclusive']=True
        self.assertEqual(result()['boundary'],'accepted')
        self.cfg['rescue']['enabled']=False
        self.assertEqual(result()['ok'],'disabled')

    def test_excluded_fragment_keeps_identity_but_contributes_no_area(self):
        masses,areas,status=integrate(np.array([0,3]),np.array([0,2]),np.array([0,3,6]),
            np.arange(3,dtype=float),np.array([450.,500.]),np.array([0.,2.,0.,0.,9.,0.]),
            np.zeros(6),np.ones(6,bool),np.array([0,1]),np.array([1./60]),12,1.5,2.5)
        self.assertEqual(status[0],0)
        np.testing.assert_array_equal(masses[0,:2],[450.,500.])
        np.testing.assert_array_equal(areas[0,:2],[[2.,2.],[0.,0.]])

    def test_receiver_weights(self):
        t=np.arange(7,dtype=float)
        hits=np.ones(7,bool);hits[2]=False
        _,a,st=integrate(np.array([0,7]),np.array([0,1]),np.array([0,7]),t,
            np.array([450.]),np.ones(7),np.array([0.,0.,0.,12.,12.1,0.,0.]),hits,np.array([0]),
            np.array([3./60]),12,1.5,2.5)
        self.assertEqual(st[0],0)
        np.testing.assert_allclose(a[0,0],[5.,2.])

    def test_reordered_transitions(self):
        mass=np.array([[400.,500.,600.,0.]])
        ann=np.array([[4,5,6,0]],np.uint64)
        x,conflict=align(mass,ann,mass[:,::-1].copy(),ann[:,::-1].copy(),np.array([[0.,9.,4.,7.]]),
                         np.array([0]),np.array([False]))
        np.testing.assert_array_equal(x,[[7.,4.,9.,0.]])
        self.assertFalse(conflict.any())

    def test_no_feedback(self):
        cfg=self.cfg['quantification']
        x=np.array([[[1.,2.,4.],[2.,4.,8.],[4.,8.,16.],[0.,0.,0.]]],np.float32)
        weak=np.zeros_like(x);weak[:,3]=[8.,16.,32.]
        a=estimate(x,None,cfg);b=estimate(x,weak,cfg)
        for j in (2,3,4):np.testing.assert_array_equal(a[j],b[j])
        np.testing.assert_array_equal(a[0][:,:3],b[0][:,:3])
        self.assertAlmostEqual(b[0][0,3]/b[0][0,0],8.)
        weak[:,3,0]=0.
        self.assertTrue(np.isnan(estimate(x,weak,cfg)[0][0,3]))

    def test_crossfit_and_sparse(self):
        cfg=self.cfg['calibration']
        x=np.arange(1,101,dtype=float)[:,None]*np.array([[1.,2.,3.,4.]])
        direct=np.ones_like(x,bool);direct[0,2]=False
        folds=np.arange(100)%5;rt=np.arange(100,dtype=float)
        self.assertEqual(calibrate(x,direct,folds,rt,cfg)[1]['status'],'insufficient_anchors')
        cfg.update(min_training_anchors=10,min_stable_anchors=10,min_bin_anchors=1)
        v,a=calibrate(x,direct,folds,rt,cfg)
        x[0,2]=1e8
        z,b=calibrate(x,direct,folds,rt,cfg)
        self.assertEqual(a,b);self.assertEqual(a['status'],'calibrated')
        np.testing.assert_array_equal(v[direct],z[direct])
        self.assertGreater(z[0,2],1e6)

    def test_receiver_with_empty_run(self):
        # A valid weak peak, one unsupported weak peak, and a direct singleton.
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for i in range(5):
                run=f'run{i}'
                rows=[];scans=[]
                for j,seq in enumerate(['PEPTIDE','SAMPLE','ANCHOR']+(['SINGLE'] if i==0 else [])):
                    vals=[1.,2.,3.,4.]
                    if j==1 and i==3:vals=[1.,2.,0.,0.]
                    rows.append({KEY:seq+'2','Run':run,'Decoy':0,Q:.04 if i==4 or (i==3 and j<2) else .001,D:float(np.mean([v for v in vals if v>0])),
                        'piDIA-CLIP.Score':3.,'Stripped.Sequence':seq,'Precursor.Charge':2,'RT':1.,
                        'Predicted.RT':1.,'source_file':run+'.xic.parquet','source_record_id':j})
                    scans.append(dict(frag_RT=[59.,60.,61.],frag_mz=[400.,500.,600.,700.],
                        frag_chrom=[[0.,v,0.] for v in vals],frag_ppm=[[0.]*3]*4,
                        frag_match_valid=[[True]*3]*4,frag_exclude_from_quant=[0]*4,
                        rt_observed_min=1.,peptide=seq,charge=2,label=1,extraction_ppm_tolerance=25.,
                        file_id=run+'.mzML',frag_type=['y']*4,frag_charge=[1]*4,
                        frag_lib_rel_intensity=[4.,3.,2.,1.],frag_series_number=[2,3,4,5],frag_loss_type=['noloss']*4))
                pd.DataFrame(rows).to_parquet(p/(run+'.diaclip.all.parquet'),index=False)
                pd.DataFrame(scans).to_parquet(p/(run+'.xic.parquet'),index=False)
            cfg=p/'config.yaml'
            cfg.write_text('reports: .\noutput_dir: result\nworkers: 1\n')
            subprocess.run([sys.executable,str(Path(__file__).with_name('mbr.py')),'--config',str(cfg)],check=True)
            o=pd.read_parquet(p/'result/measured.origin.parquet')
            self.assertEqual(o.loc['PEPTIDE2','run3'],2)
            self.assertEqual(o.loc['SAMPLE2','run3'],0)
            self.assertEqual(o.loc['SINGLE2','run0'],1)
            self.assertEqual(o.loc['SINGLE2','run3'],0)
            self.assertEqual(o['run4'].sum(),0)
            audit=pd.read_parquet(p/'result/quant_audit.parquet')
            self.assertTrue(audit.library_top6_mask.eq(15).all())
            w=pd.read_parquet(p/'result/rescue_audit.parquet')
            self.assertTrue(w.loc[w.Run=='run4','decision'].eq('missing_rt').all())

if __name__=='__main__':unittest.main()
