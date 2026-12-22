import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from raw_support_parallel import OrderedStagePool, split_tasks, settings
from raw_support_schema import _convert


class Scheduling(unittest.TestCase):
    def test_dispatch_continues_without_consumption_and_stays_bounded(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            gate = threading.Event()
            def work(task):
                if task['idx'] == 0:
                    gate.wait(2)
                p = root / str(task['idx'])
                p.write_bytes(b'x'*10)
                return str(p), {'seconds': .01}
            tasks = [dict(idx=i, limit=1) for i in range(10)]
            with OrderedStagePool(tasks, work, 2, 4, 100, 10, pool_factory=lambda:ThreadPoolExecutor(2)) as pool:
                deadline = time.monotonic()+2
                while pool.metrics['completed_tasks'] < 3 and time.monotonic()<deadline:
                    time.sleep(.01)
                self.assertEqual(pool.next_task, 4)
                self.assertEqual(pool.metrics['completed_tasks'], 3)
                self.assertLessEqual(len(pool.reserved), 4)
                gate.set()
                for i in range(10):
                    path, _ = pool.get(i)
                    self.assertEqual(Path(path).name, str(i))
                    Path(path).unlink()
                    pool.release(i)
            self.assertEqual(pool.metrics['completed_tasks'], 10)

    def test_stage_byte_pressure_and_oversize_task(self):
        with tempfile.TemporaryDirectory() as name:
            def work(task):
                p = Path(name)/str(task['idx']); p.write_bytes(b'x'*30)
                return str(p), {}
            tasks = [dict(idx=i, limit=3) for i in range(3)]
            with OrderedStagePool(tasks,work,2,4,20,10,pool_factory=lambda:ThreadPoolExecutor(2)) as pool:
                for i in range(3):
                    path,_ = pool.get(i)
                    self.assertEqual(pool.next_task,i+1)
                    Path(path).unlink();pool.release(i)

    def test_worker_failure_propagates(self):
        def work(task):
            raise RuntimeError('expected worker failure')
        with self.assertRaisesRegex(RuntimeError,'expected worker failure'):
            with OrderedStagePool([dict(idx=0,limit=1)],work,1,1,100,1,pool_factory=lambda:ThreadPoolExecutor(1)) as pool:
                pool.get(0)

    def test_row_groups_offsets_and_smoke_limit(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'source.parquet'
            pq.write_table(pa.table({'x':range(23)}),path,row_group_size=5)
            tasks=split_tasks([(0,str(path),17)],8)
            self.assertEqual([(t['start'],t['limit'],t['row_groups']) for t in tasks],[(0,10,[0,1]),(10,7,[2,3])])
            rows=[]
            for task in tasks:
                batches=list(pq.ParquetFile(path).iter_batches(row_groups=task['row_groups'],batch_size=3))
                rows.extend(pa.Table.from_batches(batches).slice(0,task['limit'])['x'].to_pylist())
            self.assertEqual(rows,list(range(17)))

    def test_tensor_conversion_same_rounding_and_rejections(self):
        dtype=pa.list_(pa.list_(pa.float32(),12),4)
        a=np.linspace(-25,25,48).reshape(4,12)
        actual=_convert(a,dtype,dict(rtol=1e-6,atol=1e-6))
        self.assertEqual(actual,a.astype(np.float32).tolist())
        a[0,0]=np.inf
        with self.assertRaises(ValueError):_convert(a,dtype,dict(rtol=1e-6,atol=1e-6))
        with self.assertRaises(ValueError):_convert(np.zeros((3,12)),dtype,dict(rtol=1e-6,atol=1e-6))
        self.assertEqual(_convert([1,None,2],pa.list_(pa.int32(),3),dict(rtol=1e-6,atol=1e-6)),[1,None,2])
        with self.assertRaises(ValueError):_convert([2**40],pa.list_(pa.int32(),1),dict(rtol=1e-6,atol=1e-6))

    def test_empty_row_group_does_not_truncate_source(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'empty-group.parquet'
            s=pa.schema([('x',pa.int64())])
            with pq.ParquetWriter(path,s) as writer:
                writer.write_table(pa.Table.from_pylist([],schema=s))
                writer.write_table(pa.table({'x':range(9)}),row_group_size=5)
            tasks=split_tasks([(0,str(path),9)],4)
            self.assertEqual(sum(t['limit'] for t in tasks),9)
            self.assertEqual([t['start'] for t in tasks],[0,5])


if __name__=='__main__':unittest.main()
