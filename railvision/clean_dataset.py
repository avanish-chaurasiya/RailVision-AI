"""Conservatively quarantine potential cross-split leakage in a new dataset copy.

Filename matches, difference-hash matches and supplied source-group IDs are
heuristics/evidence of possible related images, not proof of identical content.
No original data is changed, no images are promoted into holdouts, and no
automatic claim of independent railway test performance is made.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

from .dataset import IMAGE_EXTS, SPLITS, audit_prepare, canonicalize_names, parse_box, sha256_file, write_csv

MAX_IMAGES = 5000  # bounded all-pairs comparison for an initial experiment
SPLIT_PRIORITY = {'train':0, 'val':1, 'test':2}
RF_STEM = re.compile(r'^(.+)\.rf\.[0-9a-f]{16,64}\.[^.]+$', re.IGNORECASE)


@dataclass(frozen=True)
class Item:
    split: str
    image: str
    image_path: Path
    label_path: Path
    boxes_by_class: Counter
    sha256: str
    hashes: tuple[int, int]
    source_stem: str | None
    source_group: str | None

    @property
    def key(self):
        return f'{self.split}/{self.image}'


def source_stem(relative: str) -> str | None:
    """Recognize Roboflow export suffix only; other identical numeric names are ambiguous."""
    match = RF_STEM.fullmatch(PurePosixPath(relative).name)
    return match.group(1).casefold() if match else None


def make_hashes(path: Path) -> tuple[int,int]:
    """128-bit grayscale horizontal+vertical difference hash, normal and mirrored."""
    from PIL import Image, ImageOps
    def hash_image(im):
        horizontal=im.resize((9,8),Image.Resampling.LANCZOS)
        vertical=im.resize((8,9),Image.Resampling.LANCZOS)
        hp=list(horizontal.get_flattened_data() if hasattr(horizontal, "get_flattened_data") else horizontal.getdata())
        vp=list(vertical.get_flattened_data() if hasattr(vertical, "get_flattened_data") else vertical.getdata())
        value=0
        for y in range(8):
            for x in range(8):
                value=(value<<1)|int(hp[y*9+x]>hp[y*9+x+1])
        for y in range(8):
            for x in range(8):
                value=(value<<1)|int(vp[y*8+x]>vp[(y+1)*8+x])
        return value
    with Image.open(path) as source:
        im=ImageOps.exif_transpose(source).convert('L')
        return hash_image(im),hash_image(ImageOps.mirror(im))


def hash_distance(a: tuple[int,int], b: tuple[int,int]) -> int:
    return min((ha^hb).bit_count() for ha in a for hb in b)


class DisjointSet:
    def __init__(self, count):
        self.parents=list(range(count))
    def find(self, i):
        while self.parents[i]!=i:
            self.parents[i]=self.parents[self.parents[i]]
            i=self.parents[i]
        return i
    def union(self, i,j):
        a,b=self.find(i),self.find(j)
        if a!=b: self.parents[max(a,b)]=min(a,b)


def safe_relative(value: str) -> Path:
    p=PurePosixPath(value)
    if not p.parts or p.is_absolute() or '..' in p.parts or '\\' in value or ':' in p.parts[0]:
        raise ValueError(f'Unsafe manifest path: {value}')
    return Path(*p.parts)


def read_groups(path: Path | None):
    if path is None: return None
    result={}
    with path.open(newline='',encoding='utf-8-sig') as handle:
        reader=csv.DictReader(handle)
        if not {'split','image','sequence_id'} <= set(reader.fieldnames or []):
            raise ValueError('groups CSV requires split,image,sequence_id columns')
        for row in reader:
            split,img,seq=row['split'],row['image'],row['sequence_id'].strip()
            if split not in SPLITS or not seq: raise ValueError('Invalid split or blank sequence_id in groups CSV')
            key=f'{split}/{safe_relative(img).as_posix()}'
            if key in result: raise ValueError(f'Duplicate groups CSV row: {key}')
            result[key]=seq
    return result


def load_items(audit_dir: Path, groups_csv: Path | None):
    import yaml
    audit=json.loads((audit_dir/'audit.json').read_text(encoding='utf-8'))
    if audit.get('status')!='prepared' or audit.get('errors')!=0:
        raise ValueError('Input audit must have prepared status and zero blockers')
    dataset=audit_dir/'dataset'
    config=yaml.safe_load((dataset/'data.yaml').read_text(encoding='utf-8'))
    original,names,remap=canonicalize_names(config['names'])
    if original!=names or names!=audit.get('normalized_names'):
        raise ValueError('Prepared class names differ from the audit; rerun milestone 2')
    groups=read_groups(groups_csv)
    seen_keys=set(); items=[]
    with (audit_dir/'images.csv').open(newline='',encoding='utf-8') as handle:
        rows=list(csv.DictReader(handle))
    if not rows or len(rows)>MAX_IMAGES:
        raise ValueError(f'Expected 1 to {MAX_IMAGES} images in prepared manifest')
    for row in sorted(rows,key=lambda r:(SPLIT_PRIORITY[r['split']],r['image'])):
        split=row['split']; rel=safe_relative(row['image']); key=f'{split}/{rel.as_posix()}'
        if key in seen_keys: raise ValueError(f'Duplicate manifest key: {key}')
        seen_keys.add(key)
        image=dataset/'images'/split/rel
        label=dataset/'labels'/split/rel.with_suffix('.txt')
        if not image.is_file() or not label.is_file() or image.is_symlink() or label.is_symlink():
            raise ValueError(f'Missing file or symlink: {key}')
        if sha256_file(image)!=row['sha256']:
            raise ValueError(f'Image has changed since initial audit: {key}')
        boxes=Counter(); lines=[]
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                box=parse_box(line,remap); boxes[box.class_id]+=1; lines.append(box)
        if len(lines)!=int(row['boxes']) or len(set(lines))!=len(lines):
            raise ValueError(f'Label counts/duplicates changed since initial audit: {key}')
        if groups is not None and key not in groups:
            raise ValueError(f'No sequence ID supplied for {key}; complete source-group coverage required')
        items.append(Item(split,rel.as_posix(),image,label,boxes,row['sha256'],make_hashes(image),source_stem(rel.as_posix()),groups.get(key) if groups else None))
    expected=set()
    for split in SPLITS:
        root=dataset/'images'/split
        if root.is_dir():
            expected.update(f'{split}/{p.relative_to(root).as_posix()}' for p in root.rglob('*') if p.is_file() and p.suffix.casefold() in IMAGE_EXTS)
    if expected!=seen_keys or (groups is not None and set(groups)!=seen_keys):
        raise ValueError('Dataset images or provided groups do not match the original manifest')
    return items,names,audit


def find_groups(items: list[Item], threshold: int):
    """Group conservatively by evidence including same-split links and transitive matches."""
    if not 0<=threshold<=32: raise ValueError('hash distance must be between 0 and 32 (of 128 bits)')
    ds=DisjointSet(len(items)); pairs=[]
    for i,a in enumerate(items):
        for j in range(i+1,len(items)):
            b=items[j]; reasons=[]
            if a.sha256==b.sha256: reasons.append('exact_sha256')
            if a.source_stem is not None and a.source_stem==b.source_stem: reasons.append('same_original_filename')
            if a.source_group is not None and a.source_group==b.source_group: reasons.append('same_supplied_sequence')
            distance=hash_distance(a.hashes,b.hashes)
            if distance<=threshold: reasons.append('similar_difference_hash')
            if reasons:
                ds.union(i,j)
                if a.split!=b.split:
                    pairs.append({'left':a.key,'right':b.key,'reasons':';'.join(reasons),'hash_distance':distance})
    groups=defaultdict(list)
    for i,item in enumerate(items): groups[ds.find(i)].append(item)
    return groups,pairs


def make_decisions(groups):
    decisions=[]
    for _,members in sorted(groups.items()):
        splits={m.split for m in members}
        keep_split=max(splits,key=SPLIT_PRIORITY.get)
        group_id=min(m.key for m in members)
        for m in members:
            keep=m.split==keep_split
            decisions.append(dict(split=m.split,image=m.image,group_id=group_id,group_size=len(members),
                group_splits=';'.join(s for s in SPLITS if s in splits),keep=int(keep),
                reason='retained in original split' if keep else f'quarantined: related group retained in {keep_split}'))
    return sorted(decisions,key=lambda x:(SPLIT_PRIORITY[x['split']],x['image']))


def clean(audit_dir: Path, output: Path, *, threshold=6, groups_csv=None):
    """Write non-destructive quarantine decisions and a newly audited dataset."""
    import yaml
    source,output=audit_dir.resolve(),output.resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Output must be separate from input audit directory')
    if output.exists(): raise FileExistsError(f'Output already exists: {output}')
    items,names,prior=load_items(source,groups_csv)
    groups,pairs=find_groups(items,threshold)
    decisions=make_decisions(groups)
    kept_keys={f'{r["split"]}/{r["image"]}' for r in decisions if r['keep']}
    kept=[i for i in items if i.key in kept_keys]
    counts_before=Counter(); counts_after=Counter()
    for item in items:
        for class_id,n in item.boxes_by_class.items(): counts_before[item.split,class_id]+=n
    for item in kept:
        for class_id,n in item.boxes_by_class.items(): counts_after[item.split,class_id]+=n
    coverage=[]
    for c,name in enumerate(names):
        for split in SPLITS:
            n=counts_after[split,c]
            flag='absent' if n==0 else 'sparse' if n<(20 if split=='train' else 10) else 'present'
            coverage.append(dict(split=split,class_id=c,name=name,boxes_before=counts_before[split,c],boxes_after=n,coverage_flag=flag))
    before=Counter(i.split for i in items); after=Counter(i.split for i in kept)
    background=Counter(i.split for i in kept if not i.boxes_by_class)
    groups_cross=sum(len({i.split for i in members})>1 for members in groups.values())
    by_stem=defaultdict(set)
    for i in items:
        if i.source_stem: by_stem[i.source_stem].add(i.split)
    source_stem_cross=sum(len(v)>1 for v in by_stem.values())
    output.mkdir(parents=True,exist_ok=False)
    write_csv(output/'decisions.csv',['split','image','group_id','group_size','group_splits','keep','reason'],decisions)
    write_csv(output/'suspect_pairs.csv',['left','right','reasons','hash_distance'],pairs)
    write_csv(output/'class_coverage.csv',['split','class_id','name','boxes_before','boxes_after','coverage_flag'],coverage)
    report=dict(source_audit=str(source),input_images={s:before[s] for s in SPLITS},retained_images={s:after[s] for s in SPLITS},
                quarantined_images={s:before[s]-after[s] for s in SPLITS},filename_groups_cross_split=source_stem_cross,
                related_groups_cross_split=groups_cross,cross_split_suspect_pairs=len(pairs),hash_distance_threshold=threshold,
                hash_bits=128,explicit_background_images={s:background[s] for s in SPLITS},source_groups_supplied=groups_csv is not None,
                source_group_provenance_unverified=True,priority='test > validation > training; lower-priority members excluded, never reassigned',
                sparse_threshold_note='Heuristic flags: fewer than 20 training boxes or 10 validation/test boxes; not adequacy thresholds.',
                limitations=['Hash/filename matches are approximate and can be false positives or miss related images.',
                             'Groups are conservative transitive components; some unrelated images may be quarantined.',
                             'No group metadata is inferred from file numbering. Source-sequence overlap, labeling, rights and generalization require independent review.',
                             'No missing labels, classes or background images fabricated; no oversampling or training performed.'])
    # Persist the decision report before staging; even an audit failure leaves it available.
    report['status']='staging'
    (output/'cleaning.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    with tempfile.TemporaryDirectory(prefix='railvision_clean_') as temp:
        stage=Path(temp)/'dataset'; stage.mkdir()
        for item in kept:
            image=stage/'images'/item.split/item.image
            label=stage/'labels'/item.split/Path(item.image).with_suffix('.txt')
            image.parent.mkdir(parents=True,exist_ok=True); label.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(item.image_path,image); shutil.copy2(item.label_path,label)
        config=dict(path=str(stage),train='images/train',val='images/val',names=names,nc=len(names))
        if after['test']: config['test']='images/test'
        (stage/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        verified=audit_prepare(stage,output/'verified',provenance=prior['provenance']+'; conservative leakage screening (not independently verified)')
    report['status']=verified['status']; report['audit_errors']=verified['errors']; report['audit_warnings']=verified['warnings']
    if verified['status']=='prepared': report['data_yaml']=verified['data_yaml']
    (output/'cleaning.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir',type=Path,required=True,help='Milestone 2 prepared audit directory, containing dataset/ and images.csv')
    parser.add_argument('--output-dir',type=Path,required=True,help='New non-overlapping output directory')
    parser.add_argument('--hash-distance',type=int,default=6,help='128-bit hash Hamming threshold (default 6; heuristic)')
    parser.add_argument('--groups-csv',type=Path,default=None,help='Optional complete split,image,sequence_id metadata table (authorized known IDs)')
    args=parser.parse_args(argv)
    try:
        report=clean(args.audit_dir,args.output_dir,threshold=args.hash_distance,groups_csv=args.groups_csv)
    except (ValueError,OSError,KeyError) as exc:
        parser.exit(1,f'Cleaning failed: {exc}\n')
    print(json.dumps(report,indent=2)); return 0 if report['status']=='prepared' else 2

if __name__=='__main__':
    raise SystemExit(main())
