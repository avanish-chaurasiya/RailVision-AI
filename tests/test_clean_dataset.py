import csv
from pathlib import Path
import random
import tempfile
import unittest

from railvision.clean_dataset import (Item, clean, find_groups, hash_distance,
                                      make_decisions, make_hashes, source_stem, read_groups)
from railvision.dataset import audit_prepare

try:
    from PIL import Image, ImageOps
    import yaml
except ImportError:
    Image = None


def item(split,image,h,stem=None,group=None,digest=None):
    return Item(split,image,Path(image),Path(image),{},digest or f'{split}/{image}',h,stem,group)


class LeakageRules(unittest.TestCase):
    def test_roboflow_source_stem_only(self):
        self.assertEqual(source_stem('some/Empty-Track-166-_jpg.rf.81e429fa9b77c870c84fd390c142e88a.jpg'),'empty-track-166-_jpg')
        self.assertIsNone(source_stem('001.jpg'))

    def test_priority_and_transitive_components(self):
        # Filename links train to val, and supplied sequence links val to test.
        items=[item('train','a.jpg',(0,0),'shared'),item('val','b.jpg',(2**80-1,)*2,'shared','sequence'),
               item('test','c.jpg',(2**128-1,)*2,None,'sequence'),item('train','other.jpg',(2**120-2**80,)*2)]
        groups,pairs=find_groups(items,0)
        self.assertEqual(len(pairs),2)
        decisions={(d['split'],d['image']):d['keep'] for d in make_decisions(groups)}
        self.assertEqual(decisions,{('train','a.jpg'):0,('train','other.jpg'):1,('val','b.jpg'):0,('test','c.jpg'):1})

    def test_hash_match_across_flips(self):
        a=item('train','a.jpg',(0xF0,0x0F))
        b=item('val','b.jpg',(0x0F,0xF0))
        self.assertEqual(hash_distance(a.hashes,b.hashes),0)
        groups,pairs=find_groups([a,b],0)
        self.assertEqual(pairs[0]['reasons'],'similar_difference_hash')
        self.assertEqual([d['keep'] for d in make_decisions(groups)],[0,1])
        with self.assertRaises(ValueError): find_groups([a],33)

    def test_sequence_csv_requires_unique_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)/'groups.csv'; f.write_text('split,image,sequence_id\ntrain,a.jpg,video-1\ntrain,a.jpg,video-2\n')
            with self.assertRaises(ValueError): read_groups(f)


@unittest.skipIf(Image is None,'Install requirements-data.txt')
class CleanupIntegration(unittest.TestCase):
    def save_noise(self,path,seed):
        rng=random.Random(seed); im=Image.new('RGB',(48,48)); im.putdata([(rng.randrange(256),rng.randrange(256),rng.randrange(256)) for _ in range(48*48)]); im.save(path)

    def build(self,root):
        root.mkdir(); (root/'data.yaml').write_text('names: [person]\nnc: 1\n')
        for split in ['train','val','test']:
            (root/'images'/split).mkdir(parents=True); (root/'labels'/split).mkdir(parents=True)
        for split,name,seed in [('train','shared.rf.1111111111111111.png',1),('val','shared.rf.2222222222222222.png',2),
                                ('train','independent.png',3),('test','independent_test.png',4)]:
            self.save_noise(root/'images'/split/name,seed)
            (root/'labels'/split/Path(name).with_suffix('.txt')).write_text('0 .5 .5 .2 .2\n')

    def test_mirror_hash_on_actual_image(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); p=root/'left.png'; self.save_noise(p,1)
            with Image.open(p) as im: ImageOps.mirror(im).save(root/'right.png')
            self.assertEqual(hash_distance(make_hashes(p),make_hashes(root/'right.png')),0)

    def test_clean_copy_and_readback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'original'; self.build(source)
            audit=root/'audit'; result=audit_prepare(source,audit,provenance='synthetic fixture')
            self.assertEqual(result['status'],'prepared')
            output=root/'cleanup'; conclusion=clean(audit,output,threshold=0)
            self.assertEqual(conclusion['status'],'prepared')
            self.assertEqual(conclusion['filename_groups_cross_split'],1)
            self.assertEqual(conclusion['quarantined_images'],{'train':1,'val':0,'test':0})
            self.assertEqual(conclusion['retained_images'],{'train':1,'val':1,'test':1})
            self.assertTrue((audit/'dataset/images/train/shared.rf.1111111111111111.png').exists())
            self.assertFalse((output/'verified/dataset/images/train/shared.rf.1111111111111111.png').exists())
            self.assertTrue((output/'verified/dataset/images/test/independent_test.png').exists())
            with (output/'class_coverage.csv').open() as f:
                coverage=list(csv.DictReader(f))
            self.assertEqual(coverage[0]['boxes_after'],'1')
            self.assertEqual(coverage[0]['coverage_flag'],'sparse')
            with self.assertRaises(FileExistsError): clean(audit,output)

    def test_quarantine_can_block_train_class(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'original'; self.build(source)
            (source/'images/train/independent.png').unlink(); (source/'labels/train/independent.txt').unlink()
            audit=root/'audit'; self.assertEqual(audit_prepare(source,audit,provenance='synthetic')['status'],'prepared')
            output=root/'cleanup'; result=clean(audit,output,threshold=0)
            self.assertEqual(result['status'],'blocked')
            self.assertFalse((output/'verified/dataset/data.yaml').exists())
            self.assertTrue((output/'cleaning.json').exists())

    def test_modified_image_blocks_cleaning(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'original'; self.build(source)
            audit=root/'audit'; audit_prepare(source,audit,provenance='synthetic')
            self.save_noise(audit/'dataset/images/train/independent.png',9)
            with self.assertRaisesRegex(ValueError,'changed since initial audit'): clean(audit,root/'cleanup')
