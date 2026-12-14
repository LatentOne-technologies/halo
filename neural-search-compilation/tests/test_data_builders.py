"""CPU tests for the data builders (no GPU, no network, no tokenizer): python3 -m unittest discover -s tests"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data_builders"
sys.path.insert(0, str(DB))


def load(name):
    spec = importlib.util.spec_from_file_location(name, DB / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GRIDS = {"train": [{"input": [[0, 1], [2, 3]], "output": [[3, 2], [1, 0]]}, {"input": [[5, 5], [0, 7]], "output": [[7, 0], [5, 5]]}],
         "test": [{"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]}]}


class PromptRender(unittest.TestCase):
    def test_round_trip(self):
        pr = load("prompt_render")
        text = pr.render_prompt(GRIDS["train"], GRIDS["test"][0]["input"])
        parsed = pr.parse_prompt(text)
        self.assertEqual(parsed, {"train": GRIDS["train"], "test_input": GRIDS["test"][0]["input"]})

    def test_eval_renderer_matches_training_renderer(self):
        pr, ev = load("prompt_render"), load("build_eval_splits")
        row = next(ev.render_rows("abcd1234", GRIDS))
        self.assertEqual(row["messages"][0]["content"], pr.render_prompt(GRIDS["train"], GRIDS["test"][0]["input"]))
        self.assertEqual(row["messages"][1]["content"], pr.compact_json(GRIDS["test"][0]["output"]))
        self.assertEqual(list(row), ["task_id", "test_index", "messages"])

    def test_arcgen_renderer_matches(self):
        pr, mk = load("prompt_render"), load("arcgen_make_candidates")
        self.assertEqual(mk.render(GRIDS["train"], GRIDS["test"][0]["input"]), pr.render_prompt(GRIDS["train"], GRIDS["test"][0]["input"]))


class Packing(unittest.TestCase):
    def test_bfd_keeps_every_token_and_never_overflows(self):
        bfd = load("bfd")
        lens = [8000, 4000, 4000, 3000, 2000, 100, 8192, 5000, 3192]
        bins = bfd.pack_batched(lens, 8192, 1000)
        self.assertEqual(sum(bins), sum(lens))
        self.assertTrue(all(b <= 8192 for b in bins))
        self.assertEqual(sorted(bfd.pack_batched(lens, 8192, 1000)), sorted(bins))


class Views(unittest.TestCase):
    def test_orientations(self):
        s3 = load("stage3_build_pools")
        g = [[1, 2, 3], [4, 5, 6]]
        self.assertEqual(len({json.dumps(s3.orient(g, o)) for o in s3.ORIENTS}), 8)
        self.assertEqual(s3.orient(s3.orient(g, "rot90"), "rot270"), g)
        self.assertEqual(s3.orient(s3.orient(g, "fliph"), "fliph"), g)
        self.assertEqual(s3.orient(s3.orient(g, "transpose"), "transpose"), g)

    def test_recolour_keeps_zero(self):
        s3 = load("stage3_build_pools")
        perm = [0, 2, 3, 4, 5, 6, 7, 8, 9, 1]
        self.assertEqual(s3.recolour([[0, 1], [9, 0]], perm), [[0, 2], [1, 0]])

    def test_colors_ok(self):
        mk = load("arcgen_make_candidates")
        demos = [{"input": [[0, 1]], "output": [[0, 2]]}]
        self.assertTrue(mk.colors_ok(demos, [[0, 1]], [[0, 2]]))
        self.assertFalse(mk.colors_ok(demos, [[0, 5]], [[0, 2]]))   # test input colour never seen in the demos
        self.assertFalse(mk.colors_ok(demos, [[0, 1]], [[0, 7]]))   # test output colour never produced


class Scripts(unittest.TestCase):
    def test_every_builder_has_help(self):
        import subprocess
        for name in ("arcgen_sample", "arcgen_make_candidates", "stage2_build_armg", "stage3_build_pools", "build_eval_splits", "release_leak_check", "leak_check_pools"):
            done = subprocess.run([sys.executable, str(DB / f"{name}.py"), "--help"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, name + done.stderr[-500:])

    def test_train_script_syntax(self):
        import subprocess
        self.assertEqual(subprocess.run(["bash", "-n", str(ROOT / "train_C_3stage.sh")]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
