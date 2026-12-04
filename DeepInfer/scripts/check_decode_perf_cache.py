"""Compare the decode-performance file cache against the sealed implementation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch


FOLDER = 'deepinfer/worker/'
TARGET = FOLDER + 'decode_perf_cache.py'
HOST = FOLDER + '_decode_perf_cache_runtime.py'
DRIVER = FOLDER + '_decode_perf_cache_driver.dao'
PROGRAM = FOLDER + 'decode_perf_cache.dao'
SOURCES = (TARGET, FOLDER + '__init__.py', 'deepinfer/__init__.py', 'deepinfer/environ.py',
           'deepinfer/attrdict.py', 'deepinfer/logger.py')
NOW = 20000
IDENT = 'a' * 32


def require(value, detail):
    if not value:
        raise AssertionError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Facade:
    """Override one host operation without affecting the test or transport's os module."""
    def __init__(self, original, **overrides):
        self.original = original
        vars(self).update(overrides)

    def __getattr__(self, name):
        return getattr(self.original, name)


class Log:
    def __init__(self):
        self.entries = []

    def warning(self, message):
        self.entries.append(['warning', message])

    def info(self, message):
        self.entries.append(['info', message])


class Group:
    def __init__(self):
        self.handle = object()
        self.events = []
        self.rank = 0
        self.receive = None

    def get_rank(self, group):
        require(group is self.handle, 'rank group')
        self.events.append(['rank', self.rank])
        return self.rank

    def get_global_rank(self, group, group_rank):
        require(group is self.handle and group_rank == 0, 'global rank group')
        self.events.append(['global', group_rank])
        return 7

    def broadcast_object_list(self, values, src, group):
        require(group is self.handle and src == 7 and len(values) == 1, 'broadcast root')
        self.events.append(['broadcast', values[0]])
        if self.rank != 0:
            values[0] = self.receive


def raised(classname, message):
    def fail(*args, **kwargs):
        raise classname(message)
    return fail


def observation(call):
    try:
        return ['ok', call()]
    except Exception as exc:
        chain = []
        while exc is not None:
            chain.append([type(exc).__name__, str(exc)])
            exc = exc.__context__
        return ['error', chain]


def filename(key, timestamp, uid=IDENT, temporary=False):
    return f'{key}.{uid}.{timestamp}' + ('.tmp' if temporary else '')


def double_bits(rows):
    if rows is None:
        return None
    return [[i, struct.pack('>d', ms).hex()] for i, ms in rows]


def direct(api):
    rows = {}
    cfg = SimpleNamespace(data_parallel_size=2, context_parallel_size=3, expert_parallel_size=4)
    group = Group()
    directory = Path('curves')
    api.dist = group
    api.time = SimpleNamespace(time=lambda: NOW + 0.875)
    api.uuid = SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=IDENT))
    api.logger = Log()
    def new_cache(batches=None, model='模🥢/A', config=cfg):
        return api.DecodePerfCache(model, config, [1, 4] if batches is None else batches, group.handle)

    with patch.object(api.envs, 'DEEPINFER_DECODE_PERF_CACHE_DIR', str(directory)), \
         patch.object(api.envs, 'DEEPINFER_DECODE_PERF_CACHE_TTL_SEC', 10):
        c = new_cache()
        def create(root):
            directory.mkdir(exist_ok=True)
            target=directory / root
            target.mkdir()
            c.cache_dir = target.as_posix()
            group.events.clear()
            api.logger.entries.clear()
            return target

        def contents(target):
            return {p.name: p.read_text() if p.is_file() else None for p in sorted(target.iterdir())}

        rows['init'] = [c.cache_dir, c.ttl_s, c.batch_sizes, c.group is group.handle]
        expected_inputs = dict(time_unit='ms', model='模🥢/A', batch_sizes=[1,4], parallel_config=vars(cfg))
        canonical = json.dumps(expected_inputs,sort_keys=True,separators=(',',':')).encode('utf-8')
        require(c.hash_key == sha256(canonical).hexdigest(), 'canonical hash')
        hashes = [c.hash_key]
        hashes.append(new_cache(model='模🥢/B').hash_key)
        hashes.append(new_cache(batches=[4, 1]).hash_key)
        for name in vars(cfg):
            hashes.append(new_cache(config=SimpleNamespace(**(vars(cfg)|{name:5}))).hash_key)
        require(len(set(hashes)) == len(hashes), 'every configuration field participates')
        rows['hash inputs'] = hashes
        batches=[1,4]
        live=new_cache(batches=batches)
        batches.append(8)
        rows['batch list identity and fixed creation key']=[live.batch_sizes is batches,live.hash_key==hashes[0],
                                                          live._get_hash_key('模🥢/A',cfg)!=live.hash_key]
        for i, (value,length) in enumerate((('',0),('a',0),('0123456789abcdef',16),('0aF',3),('0g',2),
                                           ('１２',2),('7'*65,64),(None,1),([1],1))):
            rows[f'hex.{i}']=observation(lambda: api._is_hex(value,length))
        key = c.hash_key
        valid = filename(key, NOW)
        for i, value in enumerate((valid, valid+'.tmp', valid+'.TMP', valid+'.tmp.extra', valid+'.', '', key,
                                   filename(key,-7),filename(key,'+2'),filename(key,' 9 '),filename(key,'４２'),
                                   filename(key,'1_00'),filename(key,'1.3'),filename(key,'9'*40),filename(key,''),
                                   filename(key,'abcd'),filename(key.upper(),NOW),filename(key[:-1],NOW),
                                   filename(key,NOW,'0'*31),filename(key,NOW,'A'*32),filename('0'*63+'g',NOW),None)):
            rows[f'parse.{i}']=observation(lambda: c._parse_filename(value))
        target=create('cleanup')
        stale=filename(key,NOW-7211)
        ttl_edge=filename(key,NOW-10)
        keep_edge=filename(key,NOW-7210)
        overdue=filename(key,NOW-11)
        for name in (stale, stale+'.tmp', ttl_edge, keep_edge, keep_edge+'.tmp', overdue,
                     filename('f'*64,NOW+1), 'junk'):
            (target/name).write_text('[[1,2.0],[4,5.0]]')
        rows['public load cleans after ttl plus two hours']=[double_bits(c.load_decode_perf_cache()),
                                                             sorted(p.name for p in target.iterdir())]
        require((target/keep_edge).exists() and (target/(keep_edge+'.tmp')).exists() and not (target/stale).exists()
                and not (target/'junk').exists(), 'strict cleanup boundary')
        require(rows['public load cleans after ttl plus two hours'][0]==double_bits([(1,2.),(4,5.)]),'TTL equality')
        (target/ttl_edge).unlink()
        rows['read expired before cleanup'] = c.load_decode_perf_cache()
        require(rows['read expired before cleanup'] is None and (target/overdue).exists(),'grace window')
        c._cleanup(NOW, 10)
        rows['explicit cleanup ttl']=sorted(p.name for p in target.iterdir())

        target=create('priority')
        def put(ts,uid,data,temp=False,hash_key=key):
            p=target/filename(hash_key,ts,uid*32,temp);p.write_text(data);return p
        put(NOW-1,'d','[[1,1.0],[4,2.0]]')
        put(NOW,'a','[[1,3.0],[4,4.0]]')
        put(NOW,'b','[[1,"-0.0"],[4,"0.30000000000000004"]]')
        put(NOW,'c','[[1,1.0],[3,2.0]]')
        put(NOW,'d','[[1]]')
        put(NOW,'e','{')
        put(NOW,'f','null')
        put(NOW+1,'a','[[1,9.0],[4,9.0]]',temp=True)
        put(NOW+1,'b','[[1,8.0],[4,8.0]]',hash_key='f'*64)
        rows['latest valid with same timestamp']=[double_bits(c._read(NOW)),api.logger.entries.copy()]
        require(rows['latest valid with same timestamp'][0]==[[1,'8000000000000000'],[4,'3fd3333333333334']],'timestamp tie and fallback')
        future=put(NOW+1,'c','[["1","Infinity"],["4","NaN"]]')
        rows['future timestamp and nonfinite bits']=double_bits(c._read(NOW))
        require(rows['future timestamp and nonfinite bits']==[[1,'7ff0000000000000'],[4,'7ff8000000000000']],'nonfinite read')
        future.unlink()
        for name in ['cleanup', 'read']:
            target=create('list-fail-'+name)
            with patch.object(api,'os',Facade(os,listdir=raised(PermissionError,'list denied'))):
                result=c._cleanup(NOW,10) if name=='cleanup' else c._read(NOW)
            rows['list failure '+name]=[result,api.logger.entries.copy()]
        target=create('remove-fail')
        (target/'not-a-cache-file').write_text('dirty')
        (target/stale).write_text('stale')
        with patch.object(api,'os',Facade(os,listdir=lambda path:sorted(os.listdir(path)),
                                          remove=raised(PermissionError,'file busy'))):
            c._cleanup(NOW,10)
        rows['dirty and stale remove failures']=[sorted(contents(target)),api.logger.entries.copy()]
        target=create('read-open-fail')
        first=put(NOW,'d','[[1,8.5],[4,9.5]]')
        put(NOW-1,'a','[[1,2.5],[4,3.5]]')
        def blocked(path,*args,**kwargs):
            if Path(path)==first:
                raise PermissionError('no read')
            return open(path,*args,**kwargs)
        with patch.object(api,'open',blocked,create=True):
            rows['open error falls back']=[double_bits(c._read(NOW)),api.logger.entries.copy()]
        data=[(1,-0.0),(4,0.30000000000000004)]
        for failure in ('ok','makedirs','dump','flush','fsync','replace','info','warning','remove'):
            target=create('write-'+failure)
            events=[]
            final=target/valid
            tmp=target/(valid+'.tmp')
            def makedirs(path,exist_ok):
                events.append('mkdir')
                if failure=='makedirs':
                    raise PermissionError('no mkdir')
                return os.makedirs(path,exist_ok=exist_ok)
            def sync(fd):
                events.append('fsync')
                if failure in ('fsync','warning','remove'):
                    raise OSError('no fsync')
                return os.fsync(fd)
            def replace(old,new):
                require(Path(old)==tmp and Path(new)==final and tmp.is_file() and not final.exists(),'atomic rename targets')
                events.append('replace')
                if failure=='replace':
                    raise OSError('no rename')
                return os.replace(old,new)
            def remove(path):
                events.append('remove')
                if failure=='remove':
                    raise OSError('no unlink')
                return os.remove(path)
            class File:
                def __init__(self,path,mode):
                    events.append('open')
                    self.obj=open(path,mode)
                def __enter__(self):
                    return self
                def __exit__(self,*exc):
                    events.append('close')
                    self.obj.close()
                def __getattr__(self,key):
                    return getattr(self.obj,key)
                def flush(self):
                    events.append('flush')
                    if failure=='flush':
                        raise OSError('no flush')
                    self.obj.flush()
            class Sink(Log):
                def info(self,message):
                    events.append('info')
                    if failure=='info':
                        raise RuntimeError('no log info')
                    super().info(message)
                def warning(self,message):
                    events.append('warn')
                    if failure=='warning':
                        raise RuntimeError('no log warning')
                    super().warning(message)
            sink=Sink()
            def dump(value,stream,**kw):
                events.append('dump')
                if failure=='dump':
                    stream.write('[')
                    raise ValueError('dump aborted')
                return json.dump(value,stream,**kw)
            with patch.object(api,'logger',sink), patch.object(api,'open',File,create=True), \
                 patch.object(api,'json',Facade(json,dump=dump)), \
                 patch.object(api,'os',Facade(os,makedirs=makedirs,fsync=sync,replace=replace,remove=remove)):
                actual=observation(lambda: c.write_decode_perf_cache(data))
            rows['write.'+failure]=dict(result=actual,events=events,files=contents(target),log=sink.entries)
            require(final.is_file()==(failure in ('ok','info')),failure)
            require(tmp.is_file()==(failure in ('remove','warning')),failure)
            if failure=='ok':
                require(events==['mkdir','open','dump','flush','fsync','close','replace','info'],'write protocol')
                require(final.read_bytes()==b'[[1,-0.0],[4,0.30000000000000004]]','compact bytes')
        target=create('empty')
        empty=new_cache(batches=[])
        empty.cache_dir=str(target)
        rows['empty miss']=empty.load_decode_perf_cache()
        empty.write_decode_perf_cache([])
        rows['empty hit']=empty.load_decode_perf_cache()
        require(rows['empty hit']==[] and rows['empty miss'] is None,'empty payload differs from cache miss')
        target=create('rank')
        group.rank=1
        group.receive=[(1,1.25),(4,4.25)]
        require(c.write_decode_perf_cache(data) is None and not list(target.iterdir()),'nonroot only reads broadcast')
        result=c.load_decode_perf_cache()
        rows['rank one']=[result is group.receive,result,group.events.copy()]
        require(group.events==[['rank',1],['rank',1],['global',0],['broadcast',None]],'nonroot collective order')
        group.rank=0
        group.events.clear()
        with patch.object(api,'os',Facade(os,makedirs=raised(OSError,'directory disabled'))):
            rows['root failed mkdir still broadcasts']=[c.load_decode_perf_cache(),group.events.copy(),api.logger.entries.copy()]
        c.cache_dir=None
        group.events.clear()
        rows['disabled']=[c.load_decode_perf_cache(),c.write_decode_perf_cache(data),group.events.copy()]
        require(group.events==[],'disabled must avoid rank access')
        with patch.object(api,'os',Facade(os,listdir=raised(OSError,'missing directory'))):
            for fn in (lambda: c._cleanup(NOW,10),lambda: c._read(NOW)):
                name='cleanup' if 'disabled.cleanup' not in rows else 'read'
                rows['disabled.'+name]=observation(fn)

        # A reader between fsync and rename sees the complete old file. After
        # rename, an independent read sees only the new file, including its bits.
        target=create('concurrent')
        put(NOW-1,'0','[[1,1.5],[4,4.5]]')
        at_rename=threading.Event()
        release=threading.Event()
        def paused(old,new):
            at_rename.set()
            if not release.wait(90):
                raise TimeoutError('writer held at rename')
            os.replace(old,new)
        published=[(1,7.125),(4,-0.)]
        with patch.object(api,'os',Facade(os,replace=paused)), ThreadPoolExecutor(max_workers=1) as pool:
            writer=pool.submit(c.write_decode_perf_cache,published)
            try:
                require(at_rename.wait(90),'writer did not reach rename')
                names=sorted(contents(target))
                before=double_bits(c._read(NOW))
            finally:
                release.set()
            writer.result(timeout=90)
        after=double_bits(c._read(NOW))
        require(before==double_bits([(1,1.5),(4,4.5)]) and after==double_bits(published),'two observations around rename')
        rows['reader during atomic publication']=[names,before,after,sorted(contents(target))]
        target=create('bad-config')
        broken=api.DecodePerfCache.__new__(api.DecodePerfCache)
        rows['initialization failed before hash assignment']=[observation(lambda: api.DecodePerfCache.__init__(
            broken,'x',object(),[2],group.handle)),sorted(vars(broken))]
    return rows


def measure(root, candidate, furnace):
    sys.path.insert(0,str(root))
    os.environ['DEEPINFER_ACCELERATOR']='nvidia'
    if not hasattr(os,'sched_getaffinity') and sys.platform=='darwin':
        os.sched_getaffinity=lambda pid: {0}
    shared=set()
    def imported(event,args):
        if event=='exec' and args[0].co_filename.endswith('_runtime.py'):
            path=Path(args[0].co_filename).resolve()
            if path.is_relative_to(root):
                shared.add(path.relative_to(root).as_posix())
    if candidate:
        sys.addaudithook(imported)
    api=importlib.import_module('deepinfer.worker.decode_perf_cache')
    require(Path(api.__file__).resolve()==root/TARGET,'unexpected api path')
    dispatch=Counter()
    starts=Counter()
    if candidate:
        rt=importlib.import_module('deepinfer.worker._decode_perf_cache_runtime')
        require(Path(rt.__file__).resolve()==root/HOST,'unexpected runtime path')
        invoke=api._dao_invoke
        def counted(scope,name,args):
            dispatch[name]+=1
            return invoke(scope,name,args)
        api._dao_invoke=counted
        def watch(event,args):
            if event=='subprocess.Popen' and Path(args[0]).resolve()==furnace:
                path=Path(args[1][1]).resolve()
                require(path==root/DRIVER,('unexpected driver',path))
                starts[DRIVER]+=1
        sys.addaudithook(watch)
    rows=direct(api)
    if candidate:
        needed={'_is_hex',*('DecodePerfCache.'+n for n in ('__init__','_get_hash_key','_parse_filename','_cleanup',
                                                  '_read','load_decode_perf_cache','write_decode_perf_cache'))}
        require(needed.issubset(dispatch) and starts[DRIVER]>0, ('unreached method or driver',dict(dispatch),dict(starts)))
    return dict(rows=rows,dispatch=dict(dispatch),furnace_starts=dict(starts),runtime_files=sorted(shared))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('original','project','furnace','canon','report','worker'):
        p.add_argument('--'+flag,type=Path)
    p.add_argument('--candidate',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--list-sources',action='store_true')
    args=p.parse_args()
    if args.list_sources:
        print('\n'.join(SOURCES))
        return
    if not args.report or not args.original:
        p.error('--report and --original are required')
    furnace=args.furnace or os.environ.get('DEEPINFER_DAO_FURNACE')
    furnace=Path(furnace).resolve() if furnace else None
    if args.worker:
        args.report.write_text(json.dumps(measure(args.worker.resolve(),args.candidate,furnace)))
        return
    def run(work,root,candidate):
        work.mkdir()
        report=work/'results.json'
        cmd=[sys.executable,'-I','-B',*([] if __debug__ else ['-O']),str(Path(__file__).resolve()),
             '--worker',str(root),'--original',str(args.original.resolve()),'--report',str(report)]
        env=os.environ.copy()
        if candidate:
            require(furnace and furnace.is_file(),'--furnace or DEEPINFER_DAO_FURNACE required')
            cmd.extend(('--candidate','--furnace',str(furnace)))
            env['DEEPINFER_DAO_FURNACE']=str(furnace)
        subprocess.run(cmd,cwd=work,env=env,check=True,timeout=480)
        return json.loads(report.read_bytes())
    source=args.original.resolve()
    with tempfile.TemporaryDirectory(prefix='deepinfer-decode-perf-cache-') as tmp:
        local=Path(tmp).resolve()
        reference=run(local/'reference',source,False)
        result=dict(cases=len(reference['rows']),rows=reference['rows'],optimized=not __debug__,
                    sealed_sha256=digest(source/TARGET),sources_sha256={n:digest(source/n) for n in SOURCES},
                    script_sha256=digest(Path(__file__)))
        if args.project:
            project=args.project.resolve()
            actual=run(local/'candidate',project,True)
            require(reference['rows'].keys()==actual['rows'].keys(),'case names')
            for key,expected in reference['rows'].items():
                require(actual['rows'][key]==expected,(key,expected,actual['rows'][key]))
            files=(TARGET,HOST,PROGRAM,DRIVER,*(n for n in actual['runtime_files'] if n != HOST))
            result.update(verification_ok=True,project_root=str(project),direct_project_import=True,loaded_from=list(files),
                          product_sha256={n:digest(project/n) for n in files},furnace_sha256=digest(furnace),
                          dispatch=actual['dispatch'],furnace_starts=actual['furnace_starts'])
        if args.canon:
            result['canon_sha256']=digest(args.canon)
        args.report.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
        print(json.dumps({k:result[k] for k in ('verification_ok','optimized','cases','dispatch','furnace_starts') if k in result}))


if __name__=='__main__':
    main()
