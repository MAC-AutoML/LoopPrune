"""CPU checks for release configuration, export and result aggregation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from loopprune.config import BENCHMARKS, MODELS, RESOURCE_ROOT
from loopprune.evaluation import summarize, write_json
from loopprune.recipe import configure, read_case, stage_entry


class ReleaseTests(unittest.TestCase):
    def test_every_model_and_format_routes_to_packaged_recipe(self):
        with TemporaryDirectory() as directory:
            for model in MODELS:
                for kind, rate in (("structured", 0.3), ("unstructured", 0.6), ("2of4", None)):
                    work = Path(directory, model, kind)
                    case = configure(SimpleNamespace(format=kind, rate=rate, model=model, work=work))
                    self.assertEqual(read_case(work), case)
                    for stage in ("prune", "recover"):
                        self.assertTrue((RESOURCE_ROOT / "recipe" / stage_entry(case, stage)).is_file())
                    self.assertEqual(case["loops"], MODELS[model]["loops"])
                    if kind == "2of4":
                        self.assertEqual(case["pattern"], "2of4")

    def test_frozen_b16_budgets(self):
        with TemporaryDirectory() as directory:
            for rate, cap in ((0.1, 0.938), (0.2, 0.868), (0.3, 0.754)):
                case = configure(SimpleNamespace(format="structured", rate=rate, model="b16",
                                                 work=Path(directory, str(rate))))
                self.assertEqual(case["maximum_retained_flops_fraction"], cap)
                self.assertEqual(case["final_steps"], 318 if rate == 0.1 else 160)

    def test_summary_checks_checkpoint_and_prompt_count(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            identity = {"checkpoint_sha256": "example", "model": "b16", "seed": 0,
                        "world_size": 8, "limit": None}
            for name, settings in BENCHMARKS.items():
                current = root / f"{name}_results"
                write_json(current / "provenance.json", {
                    "generation": dict(identity, prompts=settings["prompts"])
                })
                write_json(current / "summary.json", {"overall_score": .5, "overall": 50})
            self.assertEqual(summarize(root)["average"], 50)
            current = root / "geneval_results/provenance.json"
            write_json(current, {"generation": dict(identity, prompts=1)})
            with self.assertRaisesRegex(ValueError, "full"):
                summarize(root)
            write_json(current, {"generation": dict(identity, prompts=BENCHMARKS["geneval"]["prompts"],
                                                     checkpoint_sha256="different")})
            with self.assertRaisesRegex(ValueError, "one exported checkpoint"):
                summarize(root)

    def test_compact_projections_keep_equivalent_selected_channels(self):
        import torch
        from torch import nn

        from loopprune.exports import compact

        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(4, 6), nn.SiLU(), nn.Linear(6, 4))
        features = torch.randn(2, 4)
        retained = model[1](model[0](features))
        retained[:, [1, 4]] = 0
        expected = model[2](retained)
        descriptors = [{"id": "mlp", "kind": "mlp", "groups": 6, "layers": [
            {"layer": "0", "axis": 0, "width": 1, "pieces": 1},
            {"layer": "2", "axis": 1, "width": 1, "pieces": 1},
        ]}]
        compact(model, descriptors, {"mlp": [1, 4]})
        self.assertEqual(model[0].out_features, 4)
        self.assertEqual(model[2].in_features, 4)
        torch.testing.assert_close(model(features), expected)

    def test_csr_matches_dense(self):
        import torch
        from torch import nn

        from loopprune.operators import install_csr

        layer = nn.Linear(4, 4)
        model = nn.Sequential(layer)
        with torch.no_grad():
            layer.weight[::2] = 0
        features = torch.randn(2, 3, 4)
        expected = model(features)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory, "test.pt")
            torch.save({"masks": {"0": layer.weight != 0}}, checkpoint)
            self.assertEqual(install_csr(model, checkpoint), 1)
        torch.testing.assert_close(model(features), expected)


if __name__ == "__main__":
    unittest.main()
