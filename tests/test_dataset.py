import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from railvision.dataset import audit_prepare, canonicalize_names, parse_box, safe_extract_zip

try:
    import yaml
    from PIL import Image
except ImportError:
    Image = None


class DatasetUnitTests(unittest.TestCase):
    def test_class_alias_remapping(self):
        original, names, remap = canonicalize_names(['Car', 'car', ' Animal ', 'Person'])
        self.assertEqual(names, ['car', 'animal', 'person'])
        self.assertEqual(remap, {0:0, 1:0, 2:1, 3:2})
        self.assertEqual(parse_box('1 .5 .5 .2 .2', remap).class_id, 0)
        self.assertEqual(canonicalize_names({0:'Person', 1:'person'})[1], ['person'])
        with self.assertRaises(ValueError):
            canonicalize_names({1:'person'})

    def test_invalid_boxes_not_silently_clipped(self):
        good = parse_box('0 0.5 0.5 1 1', {0:0})
        self.assertEqual(good.width, 1)
        for row in ['1 .5 .5 .2 .2', '0 nan .5 .2 .2', '0 .1 .5 .5 .2', '0 .5 .5 0 .3',
                    '0 .5 .5 .2 .2 .2', '0.5 .5 .5 .2 .2']:
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse_box(row, {0:0})

    def test_zip_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'bad.zip'
            with zipfile.ZipFile(archive, 'w') as handle:
                handle.writestr('../escape.txt', 'no')
            output = root/'extract'; output.mkdir()
            with self.assertRaises(ValueError):
                safe_extract_zip(archive, output)
            self.assertFalse((root/'escape.txt').exists())

    def test_zip_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); archive = root/'bad.zip'; output = root/'extract'; output.mkdir()
            member = zipfile.ZipInfo('link')
            member.create_system = 3
            member.external_attr = 0o120777 << 16
            with zipfile.ZipFile(archive, 'w') as handle:
                handle.writestr(member, '../file')
            with self.assertRaises(ValueError):
                safe_extract_zip(archive, output)


@unittest.skipIf(Image is None, 'Install requirements-data.txt for dataset integration tests')
class DatasetIntegrationTests(unittest.TestCase):
    def build(self, root):
        root.mkdir()
        (root/'data.yaml').write_text('train: ../train/images\nval: ../valid/images\nnc: 3\nnames: [Car, car, Person]\n')
        for split, colors in [('train', ((255,0,0),(0,255,0))), ('valid', ((0,0,255),(100,100,100)))]:
            (root/split/'images').mkdir(parents=True)
            (root/split/'labels').mkdir()
            for i,color in enumerate(colors):
                Image.new('RGB', (32,32), color).save(root/split/'images'/f'{i}.png')
                (root/split/'labels'/f'{i}.txt').write_text(f'{1 if i==0 else 2} .5 .5 .5 .5\n')
        Image.new('RGB', (32,32), (130,130,130)).save(root/'train/images/background.png')
        (root/'train/labels/background.txt').write_text('')

    def test_valid_zip_prepares_clean_distinct_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'original'; self.build(source)
            archive=root/'input.zip'
            with zipfile.ZipFile(archive,'w') as handle:
                for p in source.rglob('*'):
                    if p.is_file(): handle.write(p, p.relative_to(source))
            output=root/'prepared'
            result=audit_prepare(archive, output, provenance='synthetic fixture')
            self.assertEqual(result['status'],'prepared')
            self.assertEqual(result['normalized_names'],['car','person'])
            self.assertEqual(result['split_images'],{'train':3,'val':2,'test':0})
            self.assertEqual(result['explicit_background_images']['train'],1)
            self.assertEqual((output/'dataset/labels/train/0.txt').read_text(),'0 0.5 0.5 0.5 0.5\n')
            self.assertEqual((source/'train/labels/0.txt').read_text(),'1 .5 .5 .5 .5\n')
            self.assertEqual(yaml.safe_load((output/'dataset/data.yaml').read_text())['names'],['car','person'])
            self.assertEqual(json.loads((output/'audit.json').read_text())['errors'],0)
            with (output/'class_counts.csv').open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))),6)
            with self.assertRaises(FileExistsError):
                audit_prepare(archive, output, provenance='synthetic fixture')

    def test_cross_split_duplicate_missing_and_bad_labels_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'source'; self.build(source)
            (source/'valid/images/0.png').write_bytes((source/'train/images/0.png').read_bytes())
            (source/'train/labels/background.txt').unlink()
            (source/'valid/labels/1.txt').write_text('2 .1 .1 .9 .9\n')
            (source/'train/labels/orphan.txt').write_text('')
            output=root/'result'
            report=audit_prepare(source,output,provenance='synthetic fixture')
            self.assertEqual(report['status'],'blocked')
            self.assertGreaterEqual(report['errors'],4)
            self.assertFalse((output/'dataset/data.yaml').exists())
            issues=(output/'issues.csv').read_text()
            for message in ('exact duplicate','missing matching','outside the normalized','orphan label'):
                self.assertIn(message,issues)

    def test_output_inside_source_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'source'; self.build(source)
            with self.assertRaises(ValueError):
                audit_prepare(source,source/'result',provenance='synthetic fixture')
