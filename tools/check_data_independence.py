"""Check whether benchmark and cascade images share identical file content."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark-root',required=True,help='Benchmark images root, including split subdirectories')
    p.add_argument('--cascade-root',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--output',default='runs/independence.json')
    a=p.parse_args()
    benchmark={}
    for path in Path(a.benchmark_root).rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.png','.jpg','.jpeg','.tif','.tiff'}:
            benchmark.setdefault(digest(path),[]).append(path.relative_to(a.benchmark_root).as_posix())
    with Path(a.manifest).open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    cascade=Path(a.cascade_root).resolve();overlap=[]
    for row in rows:
        path=(cascade/row['filename']).resolve()
        if not path.is_relative_to(cascade):raise ValueError('Candidate outside cascade root')
        same=benchmark.get(digest(path),[])
        if same:overlap.append(dict(sample_id=row['sample_id'],filename=row['filename'],benchmark_files=same))
    result=dict(cascade_images=len(rows),benchmark_unique_hashes=len(benchmark),
                identical_content_overlap=overlap,
                scope='Exact file-content equality only; spatial independence also requires acquisition records.')
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Identical-content overlap: {len(overlap)}')
    if overlap:raise SystemExit(1)

if __name__=='__main__':main()
