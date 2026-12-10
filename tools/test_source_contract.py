"""Fast standard-library checks for the classroom's from-zero contract."""
import ast
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_no_checkpoint_restore(self):
        tree=ast.parse((ROOT/'tools/train.py').read_text())
        calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Attribute) and node.func.attr=='train']
        self.assertEqual(len(calls),1)
        keywords={item.arg:item.value for item in calls[0].keywords}
        self.assertIsNone(keywords['restore_checkpoint_path'].value)
        self.assertIs(keywords['restore_value_fn'].value,False)

    def test_no_hidden_teacher(self):
        code=(ROOT/'tools/train.py').read_text()
        self.assertNotIn('load_policy(',code)
        self.assertNotIn('rehearsal(',code)
        for path in ROOT.rglob('*'):
            if any(p in path.parts for p in ('outputs','student_models')):
                continue
            self.assertNotEqual(path.name,'manifest.ocdbt')
            self.assertNotIn(path.suffix,('.onnx','.pt','.pth','.safetensors'))

    def test_budget(self):
        cfg=json.loads((ROOT/'configs/train_scratch.json').read_text())['ppo']
        batch=cfg['batch_size']*cfg['num_minibatches']*cfg['unroll_length']
        self.assertEqual(cfg['num_timesteps']%batch,0)
        self.assertEqual((cfg['num_timesteps']//(cfg['num_evals']-1))%batch,0)
        self.assertGreater(cfg['num_timesteps']/cfg['num_envs'],100000)

    def test_all_python_parses(self):
        for folder in ('training','tools','deployment'):
            for path in (ROOT/folder).rglob('*.py'):
                ast.parse(path.read_text(),filename=str(path))


if __name__=='__main__':
    unittest.main()
