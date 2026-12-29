"""Local, transactional, immutable experiment registry."""
import sqlite3,json,hashlib,platform,datetime
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def register(root,kind,config,summary):
    root=Path(root)
    artifacts={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file() and p.suffix not in (".sqlite",".sqlite-wal",".sqlite-shm") and p.name!="run_manifest.json"}
    meta={"kind":kind,"config":config,"summary":summary,"artifacts":artifacts,"python":platform.python_version()}
    canon=json.dumps(meta,sort_keys=True,allow_nan=False)
    ident=hashlib.sha256(canon.encode()).hexdigest()[:20]
    manifest={"run_id":ident,**meta}
    with sqlite3.connect(root/"runs.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, created_utc TEXT NOT NULL, kind TEXT NOT NULL, manifest TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?)",(ident,datetime.datetime.now(datetime.timezone.utc).isoformat(),kind,canon))
    (root/"run_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    return manifest

def verify(root):
    root=Path(root); manifest=json.loads((root/"run_manifest.json").read_text())
    return all((root/p).is_file() and digest(root/p)==h for p,h in manifest["artifacts"].items())
