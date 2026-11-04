import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/gpu/lab'))
from author_delivery import normalize_records


class AuthorDeliveryTests(unittest.TestCase):
    def test_relocation_preserves_bytes_and_skill(self):
        with tempfile.TemporaryDirectory() as temp:
            author=Path(temp)/'author';skill=author/'generated/gpu-kernel-opt'
            skill.mkdir(parents=True);(skill/'SKILL.md').write_text('Frozen author output')
            before=hashlib.sha256((skill/'SKILL.md').read_bytes()).hexdigest()
            for name in ('inferred-task.md','executor-task.md','evidence.json','generation.json','changes.json'):
                (author/'generated'/name).write_text('{}' if name.endswith('.json') else '# Record')
            moves=normalize_records(author)
            self.assertEqual(len(moves),5)
            for move in moves:
                self.assertEqual(hashlib.sha256((author/move['destination']).read_bytes()).hexdigest(),move['sha256'])
            self.assertEqual(hashlib.sha256((skill/'SKILL.md').read_bytes()).hexdigest(),before)
            self.assertEqual(normalize_records(author),[])

    def test_conflicting_record_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            author=Path(temp);(author/'generated').mkdir()
            (author/'inferred-task.md').write_text('original')
            (author/'generated/inferred-task.md').write_text('different')
            with self.assertRaises(ValueError):normalize_records(author)
            self.assertEqual((author/'inferred-task.md').read_text(),'original')


if __name__=='__main__':unittest.main()
