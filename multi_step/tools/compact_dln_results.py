"""Losslessly compress completed DLN tensor archives; retain all observations.

Normal torch.load remains supported. File hashes change, so referenced source
files and old checkpoints are excluded. This does not support mmap loading.
"""
import argparse,concurrent.futures,copy,fcntl,hashlib,json,os,shutil,tempfile,zipfile
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def protected_sources(roots):
    protected=set();relative_names=set()
    def protect(name):
        if name.startswith('/'):protected.add(Path(name).resolve())
        elif name.endswith('.pt'):relative_names.add(Path(name).name)
    def visit(data,in_sources=False):
        # Source maps can be grouped by intervention, or stored as path lists.
        # Protect the entire sources subtree, not just its immediate keys.
        if isinstance(data,dict):
            for name,value in data.items():
                if in_sources:protect(name)
                # Both names occur in experiment audits; their archive hashes
                # must stay valid when a later run compacts its output folder.
                visit(value,in_sources or name in ('sources','source_hashes'))
        elif isinstance(data,list):
            for value in data:visit(value,in_sources)
        elif in_sources and isinstance(data,str):protect(data)
    for root in roots:
        for path in root.rglob('*.json'):visit(json.loads(path.read_text()))
    # Relative source paths have no recorded working directory: protect all
    # matching basenames conservatively instead of guessing their location.
    for root in roots:
        for name in relative_names:protected.update(p.resolve() for p in root.rglob(name))
    return protected


def candidates(root,protected):
    found=set()
    for done in root.rglob('done.json'):
        status=json.loads(done.read_text())
        if status.get('complete') is not True or status.get('task')!=1:continue
        run=done.parent
        paths=[run/'initial.pt',run/'endpoint.pt']+list((run/'snapshots').glob('step_*.pt'))
        # modes.json is written after all mode tensors and diagnostics complete.
        modes=run/'negative_modes'
        if (modes/'modes.json').exists():paths+=list(modes.glob('mode_*.pt'))
        for path in paths:
            if not path.is_file() or path.is_symlink() or path.resolve() in protected:continue
            if not path.resolve().is_relative_to(root.resolve()):continue
            found.add(path)
    return sorted(found)


def compact(path):
    before=path.stat()
    if before.st_nlink>1:return dict(path=str(path),status='shared_inode_skipped')
    with zipfile.ZipFile(path) as source:
        infos=source.infolist()
        if any(i.compress_type!=zipfile.ZIP_STORED for i in infos):return dict(path=str(path),status='already_compressed')
        assert len({i.filename for i in infos})==len(infos),'Duplicate ZIP members'
        old_hash=digest(path);expected={}
        fd,name=tempfile.mkstemp(prefix='.'+path.name+'.compact-',dir=path.parent);os.close(fd);temporary=Path(name)
        try:
            with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as target:
                target.comment=source.comment
                for info in infos:
                    content=source.read(info.filename)
                    expected[info.filename]=hashlib.sha256(content).hexdigest()
                    target.writestr(copy.copy(info),content,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            with zipfile.ZipFile(temporary) as target:
                actual={i.filename:hashlib.sha256(target.read(i.filename)).hexdigest() for i in target.infolist()}
                assert actual==expected,'ZIP content changed'
            now=path.stat()
            assert (before.st_ino,before.st_size,before.st_mtime_ns)==(now.st_ino,now.st_size,now.st_mtime_ns),'Source changed during compression'
            if temporary.stat().st_size>=before.st_size:return dict(path=str(path),status='no_savings')
            result=dict(path=str(path),status='compressed',bytes_before=before.st_size,bytes_after=temporary.stat().st_size,
                        sha256_before=old_hash,sha256_after=digest(temporary),member_sha256=expected)
            shutil.copystat(path,temporary)
            with temporary.open('rb') as stream:os.fsync(stream.fileno())
            os.replace(temporary,path)
            return result
        finally:
            temporary.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--reference-root',type=Path,nargs='*',default=[])
    p.add_argument('--apply',action='store_true');p.add_argument('--report',type=Path)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--limit',type=int)
    a=p.parse_args();assert a.workers>0
    protected=protected_sources([a.root]+a.reference_root);files=candidates(a.root,protected)
    if a.limit is not None:files=files[:a.limit]
    print(json.dumps(dict(candidates=len(files),bytes=sum(p.stat().st_size for p in files),protected_sources=len(protected),apply=a.apply)),flush=True)
    if not a.apply:return
    if a.report is None:p.error('--apply requires --report')
    a.report.parent.mkdir(parents=True,exist_ok=True)
    # Serialize passes over this output root, even if callers choose new reports.
    with (a.root/'.tensor_compaction.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved=0;errors=0;compressed=0
        with a.report.open('a') as log,concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures={pool.submit(compact,path):path for path in files}
            for i,future in enumerate(concurrent.futures.as_completed(futures),1):
                try:record=future.result()
                except Exception as exc:record=dict(path=str(futures[future]),status='error',error=repr(exc));errors+=1
                log.write(json.dumps(record)+'\n');log.flush()
                if record['status']=='compressed':saved+=record['bytes_before']-record['bytes_after'];compressed+=1
                if i%50==0:print(json.dumps(dict(processed=i,compressed=compressed,bytes_saved=saved,errors=errors)),flush=True)
        print(json.dumps(dict(processed=len(files),compressed=compressed,bytes_saved=saved,errors=errors)),flush=True)
        if errors:raise SystemExit(1)


if __name__=='__main__':main()
