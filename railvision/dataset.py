"""Audit and normalize an authorized YOLO detection dataset without modifying its source.

Supported input layouts: train/images + train/labels, valid|val/images + labels,
optional test/images + labels; or images/{train,val,test} + labels/{train,val,test}.
No network access, model inference, automatic pseudo-labeling or random split creation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
MAX_ARCHIVE_BYTES = 8 * 1024**3
MAX_ARCHIVE_ENTRIES = 100_000
SPLITS = ('train', 'val', 'test')


@dataclass(frozen=True)
class Box:
    class_id: int
    x: float
    y: float
    width: float
    height: float

    def yolo_line(self):
        return f'{self.class_id} {self.x:.9g} {self.y:.9g} {self.width:.9g} {self.height:.9g}'


def canonicalize_names(raw):
    """Normalize case/whitespace only, mapping original IDs to contiguous IDs."""
    if isinstance(raw, dict):
        keyed = {int(key): value for key, value in raw.items()}
        if len(keyed) != len(raw) or sorted(keyed) != list(range(len(keyed))):
            raise ValueError('data.yaml names dictionary must have consecutive IDs starting at 0')
        raw = [keyed[i] for i in range(len(keyed))]
    if not isinstance(raw, list) or not raw or any(not isinstance(n, str) or not n.strip() for n in raw):
        raise ValueError('data.yaml must contain non-empty class names (list or ID mapping)')
    names, remap = [], {}
    for i, original in enumerate(raw):
        normalized = '_'.join(original.casefold().split())
        if normalized not in names:
            names.append(normalized)
        remap[i] = names.index(normalized)
    return raw, names, remap


def parse_box(row: str, remap: dict[int, int]) -> Box:
    parts = row.split()
    if len(parts) != 5:
        raise ValueError('detection label must have exactly 5 values (not segmentation polygons)')
    try:
        source_id = int(parts[0])
        x, y, width, height = map(float, parts[1:])
    except ValueError as exc:
        raise ValueError('invalid class ID or coordinates') from exc
    if source_id not in remap:
        raise ValueError(f'unknown class ID {source_id}')
    if not all(isfinite(v) and 0 <= v <= 1 for v in (x, y, width, height)) or width == 0 or height == 0:
        raise ValueError('non-finite/out-of-range coordinate or zero-size box')
    # Small tolerance for floating-point formatting at image edges.
    eps = 1e-6
    if min(x-width/2, y-height/2) < -eps or max(x+width/2, y+height/2) > 1+eps:
        raise ValueError('box extends outside the normalized image bounds')
    return Box(remap[source_id], x, y, width, height)


def safe_extract_zip(source: Path, destination: Path):
    """Extract without traversals, symlinks, overwrite, or huge expansion."""
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_ENTRIES or sum(i.file_size for i in members) > MAX_ARCHIVE_BYTES:
            raise ValueError('ZIP exceeds the starter workflow extraction limits (8 GiB unpacked / 100,000 entries)')
        seen = set()
        for member in members:
            path = PurePosixPath(member.filename)
            if (not path.parts or path.is_absolute() or '..' in path.parts or '\\' in member.filename
                    or ':' in path.parts[0] or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f'unsafe ZIP entry: {member.filename}')
            if not member.is_dir():
                if path in seen:
                    raise ValueError(f'duplicate ZIP entry: {member.filename}')
                seen.add(path)
        for member in members:
            target = destination.joinpath(*PurePosixPath(member.filename).parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst)


@contextmanager
def dataset_root(source: Path):
    if source.is_dir():
        roots = sorted(source.rglob('data.yaml'))
        if source.joinpath('data.yaml').is_file():
            roots = [source/'data.yaml']
        if len(roots) != 1:
            raise ValueError('Expected exactly one data.yaml in dataset directory')
        yield roots[0].parent
    elif source.is_file() and source.suffix.casefold() == '.zip':
        with tempfile.TemporaryDirectory(prefix='railvision_dataset_') as directory:
            root = Path(directory)
            safe_extract_zip(source, root)
            roots = sorted(root.rglob('data.yaml'))
            if len(roots) != 1:
                raise ValueError('Expected exactly one data.yaml in ZIP')
            yield roots[0].parent
    else:
        raise ValueError('Provide an existing YOLO dataset ZIP or extracted directory')


def split_dirs(root: Path, split: str):
    aliases = ('val', 'valid') if split == 'val' else (split,)
    options = []
    for alias in aliases:
        for images, labels in [(root/alias/'images', root/alias/'labels'), (root/'images'/alias, root/'labels'/alias)]:
            if images.is_dir():
                options.append((images, labels))
    if len(options) > 1:
        raise ValueError(f'ambiguous folders for split {split}; use one conventional YOLO layout')
    return options[0] if options else None


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dimensions(path: Path):
    from PIL import Image
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        return image.size


def write_csv(path: Path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def audit_prepare(source: Path, output: Path, *, provenance: str) -> dict:
    """Write an audit to a new directory; only create a dataset if no blockers are found."""
    import yaml
    source, output = source.resolve(), output.resolve()
    if source.is_dir() and (output == source or source in output.parents):
        raise ValueError('Output must be outside the source directory')
    if not provenance.strip():
        raise ValueError('Record the dataset source/version and declared license in --provenance')
    output.mkdir(parents=True, exist_ok=False)
    with dataset_root(source) as root:
        raw_yaml = yaml.safe_load((root/'data.yaml').read_text(encoding='utf-8-sig'))
        if not isinstance(raw_yaml, dict):
            raise ValueError('data.yaml must be a mapping')
        original, names, remap = canonicalize_names(raw_yaml.get('names'))
        if 'nc' in raw_yaml and int(raw_yaml['nc']) != len(original):
            raise ValueError('data.yaml nc disagrees with class names')
        issues, records, manifest = [], [], []
        counts = {s: Counter() for s in SPLITS}
        image_counts = Counter(); backgrounds = Counter(); small = Counter()
        hashes = {}
        def issue(level, split, path, message):
            issues.append(dict(level=level, split=split, path=str(path), message=message))
        if len(original) != len(names):
            issue('warning', 'all', 'data.yaml', 'Case/whitespace aliases merged; review class mapping before training')
        for split in SPLITS:
            folders = split_dirs(root, split)
            if folders is None:
                if split != 'test':
                    issue('error', split, '', 'required split is missing')
                else:
                    issue('warning', split, '', 'no independent test split; do not claim held-out test performance')
                continue
            images_dir, labels_dir = folders
            if not labels_dir.is_dir():
                issue('error', split, '', 'labels directory missing')
            images = sorted(p for p in images_dir.rglob('*') if p.is_file() and p.suffix.casefold() in IMAGE_EXTS)
            expected_labels = set()
            if not images:
                issue('error', split, '', 'split contains no images')
            for image_path in images:
                rel = image_path.relative_to(images_dir)
                relative_label = rel.with_suffix('.txt')
                label_path = labels_dir/relative_label
                if relative_label in expected_labels:
                    issue('error', split, rel, 'multiple images share the same label stem')
                    continue
                expected_labels.add(relative_label)
                if image_path.is_symlink() or label_path.is_symlink():
                    issue('error', split, rel, 'symlink input not supported')
                    continue
                image_counts[split] += 1
                try:
                    width, height = dimensions(image_path)
                    digest = sha256_file(image_path)
                except Exception as exc:
                    issue('error', split, rel, f'unreadable image: {type(exc).__name__}')
                    continue
                prior = hashes.get(digest)
                if prior:
                    other_split, other_path = prior
                    issue('error' if other_split != split else 'warning', split, rel,
                          f'exact duplicate image in {other_split}/{other_path}')
                else:
                    hashes[digest] = (split, rel.as_posix())
                boxes = []
                # Never silently turn missing annotations into negatives.
                if not label_path.is_file():
                    issue('error', split, rel, 'missing matching .txt; confirmed negative images need explicit empty labels')
                    continue
                try:
                    rows = label_path.read_text(encoding='utf-8-sig').splitlines()
                except (UnicodeError, OSError):
                    issue('error', split, rel, 'unreadable label file')
                    continue
                seen_boxes = set()
                for line_number, row in enumerate(rows, 1):
                    if not row.strip():
                        continue
                    try:
                        box = parse_box(row, remap)
                    except ValueError as exc:
                        issue('error', split, rel, f'label line {line_number}: {exc}')
                        continue
                    if box in seen_boxes:
                        issue('warning', split, rel, f'repeated identical box on line {line_number}; deduplicated')
                        continue
                    seen_boxes.add(box); boxes.append(box)
                    counts[split][box.class_id] += 1
                    if box.width * box.height < .01:
                        small[split] += 1
                if not boxes and not any(row.strip() for row in rows):
                    backgrounds[split] += 1
                records.append((split, rel, image_path, boxes))
                manifest.append(dict(split=split, image=rel.as_posix(), width=width, height=height,
                                     boxes=len(boxes), sha256=digest))
            if labels_dir.is_dir():
                for label in sorted(labels_dir.rglob('*.txt')):
                    if label.relative_to(labels_dir) not in expected_labels:
                        issue('error', split, label.relative_to(labels_dir), 'orphan label with no matching image')
        if not counts['train']:
            issue('error', 'train', '', 'training split has no valid object boxes')
        if not counts['val']:
            issue('error', 'val', '', 'validation split has no valid object boxes')
        for class_id, name in enumerate(names):
            if not counts['train'][class_id]:
                issue('error', 'train', '', f'class {name} has no training boxes')
            if not counts['val'][class_id]:
                issue('warning', 'val', '', f'class {name} has no validation boxes')
        errors = sum(i['level']=='error' for i in issues)
        class_rows = [dict(split=s, class_id=i, name=n, boxes=counts[s][i]) for s in SPLITS for i,n in enumerate(names)]
        report = dict(status='blocked' if errors else 'prepared', source_name=source.name,
                      provenance=provenance, original_names=original, normalized_names=names,
                      class_mapping=[dict(original_id=i, original_name=n, new_id=remap[i], new_name=names[remap[i]]) for i,n in enumerate(original)],
                      split_images={s:image_counts[s] for s in SPLITS}, split_boxes={s:sum(counts[s].values()) for s in SPLITS},
                      explicit_background_images={s:backgrounds[s] for s in SPLITS}, small_box_count={s:small[s] for s in SPLITS},
                      small_box_definition='normalized bounding-box area < 1% of image area', errors=errors,
                      warnings=sum(i['level']=='warning' for i in issues),
                      limitations=['Exact byte duplicates only; near-duplicates and source sequence leakage require manual review.',
                                   'No validation of label correctness, provenance, rights, or railway safety performance.'])
        write_csv(output/'images.csv', ['split','image','width','height','boxes','sha256'], manifest)
        write_csv(output/'class_counts.csv', ['split','class_id','name','boxes'], class_rows)
        write_csv(output/'issues.csv', ['level','split','path','message'], issues)
        if not errors:
            destination = output/'dataset'
            for split, rel, image_path, boxes in records:
                image_out = destination/'images'/split/rel
                label_out = destination/'labels'/split/rel.with_suffix('.txt')
                image_out.parent.mkdir(parents=True, exist_ok=True)
                label_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, image_out)
                label_out.write_text(''.join(box.yolo_line()+'\n' for box in boxes), encoding='utf-8')
            prepared_yaml = dict(path=str(destination), train='images/train', val='images/val', names=names, nc=len(names))
            if image_counts['test']:
                prepared_yaml['test']='images/test'
            (destination/'data.yaml').write_text(yaml.safe_dump(prepared_yaml, sort_keys=False), encoding='utf-8')
            report['data_yaml']=str(destination/'data.yaml')
        (output/'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='authorized YOLO ZIP or extracted dataset')
    parser.add_argument('--output-dir', type=Path, required=True, help='new directory; source is never changed')
    parser.add_argument('--provenance', required=True, help='source/version and declared license; no credentials')
    args = parser.parse_args(argv)
    try:
        report = audit_prepare(args.source, args.output_dir, provenance=args.provenance)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'Dataset preparation failed: {exc}\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['status']=='prepared' else 2


if __name__=='__main__':
    raise SystemExit(main())
