"""CPU checks for the group's Track A experiment: larger PLE versus wider FFN.

These tests verify the parameter inventory declared in the proposal, that the
training defaults still build the unchanged control, that the launcher forwards
the new sizes, and that non-default sizes run forward/backward and survive a
checkpoint round trip. No training data, GPU or download is needed.
"""
import ast
from dataclasses import asdict
import gc
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from check_starter import parser_defaults
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW

# Comparable-size band from docs/PROTOCOL.md (reference 146,496,016 +/- 10%).
SIZE_BAND = (131_846_415, 161_145_617)

# arm -> (config overrides, total, active per token, Muon params, AdamW params)
# Active per token = total - PLE table + one PLE row (n_layers * ple_dim).
ARMS = {
    "control": ({}, 146_496_016, 108_748_432, 87_736_320, 58_759_696),
    "candidate_ple80": ({"ple_dim": 80}, 156_486_448, 109_301_968, 88_289_280, 68_197_168),
    "ablation_ff3504": ({"d_ff": 3504}, 156_449_296, 118_701_712, 97_689_600, 58_759_696),
}


def tiny_config(**overrides):
    config = dict(
        vocab_size=32, max_seq_len=8, n_layers=2, d_model=8, d_ff=16,
        n_heads=2, n_kv_heads=1, head_dim=4, local_window=4,
        attention_pattern="GL", ple_dim=4, attn_backend="sdpa", loss_backend="chunked",
    )
    config.update(overrides)
    return MiniPLEConfig(**config)


class ParameterInventoryTests(unittest.TestCase):
    def test_full_size_arms_match_the_proposal(self):
        for arm, (overrides, total, active, muon, adamw) in ARMS.items():
            with self.subTest(arm=arm):
                torch.manual_seed(1337)
                model = MiniPLE(MiniPLEConfig(**overrides))
                cfg = model.cfg
                self.assertEqual(model.num_parameters(), total)
                table = model.ple_embedding.weight.numel()
                self.assertEqual(table, cfg.vocab_size * cfg.n_layers * cfg.ple_dim)
                self.assertEqual(total - table + cfg.n_layers * cfg.ple_dim, active)
                self.assertTrue(SIZE_BAND[0] <= total <= SIZE_BAND[1])

                optimizer = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1,
                                      betas=(0.9, 0.95))
                groups = {group["kind"]: sum(p.numel() for p in group["params"])
                          for group in optimizer.param_groups}
                self.assertEqual(groups, {"muon": muon, "adamw": adamw})
                del optimizer, model
                gc.collect()


class ControlDefaultsTests(unittest.TestCase):
    def test_training_defaults_build_the_unchanged_control(self):
        defaults = parser_defaults("train.py", ["--data-dir", "unused"])
        self.assertEqual((defaults.ple_dim, defaults.d_ff), (64, 3072))
        reference = MiniPLEConfig()
        self.assertEqual((reference.ple_dim, reference.d_ff), (64, 3072))

    def test_explicit_sizes_are_parsed(self):
        args = parser_defaults("train.py", ["--data-dir", "unused", "--ple-dim", "80",
                                            "--d-ff", "3504"])
        self.assertEqual((args.ple_dim, args.d_ff), (80, 3504))

    def test_trainer_builds_fresh_models_from_the_new_options(self):
        tree = ast.parse((ROOT / "train.py").read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "MiniPLEConfig"]
        passed = [{kw.arg: ast.unparse(kw.value) for kw in call.keywords} for call in calls]
        self.assertIn({"vocab_size": "vocab_size", "max_seq_len": "args.seq_len",
                       "ple_dim": "args.ple_dim", "d_ff": "args.d_ff"}, passed)

    def test_launcher_forwards_sizes_with_control_defaults(self):
        launcher = (ROOT / "scripts/train.sh").read_text(encoding="utf-8")
        self.assertIn('ple_dim="${PLE_DIM:-64}"', launcher)
        self.assertIn('d_ff="${D_FF:-3072}"', launcher)
        self.assertIn('--ple-dim "$ple_dim" --d-ff "$d_ff"', launcher)

    def test_launcher_seed_defaults_to_the_control_seed(self):
        launcher = (ROOT / "scripts/train.sh").read_text(encoding="utf-8")
        self.assertIn('seed="${SEED:-1337}"', launcher)
        self.assertIn('--seed "$seed"', launcher)
        self.assertNotIn("--seed 1337", launcher)


class ChangedSizeModelTests(unittest.TestCase):
    def test_changed_sizes_train_and_round_trip_through_checkpoint_config(self):
        for overrides in ({}, {"ple_dim": 6}, {"d_ff": 24}):
            with self.subTest(**overrides):
                torch.manual_seed(1337)
                model = MiniPLE(tiny_config(**overrides))
                model.train()
                x = torch.randint(0, 32, (3, 8))
                y = torch.randint(0, 32, (3, 8))
                loss = model(x, y)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertGreater(model.ple_embedding.weight.grad.abs().sum().item(), 0.0)
                self.assertTrue(all(p.grad is not None for p in model.parameters()))

                # Evaluation scripts rebuild the model from the saved config.
                restored = MiniPLE(MiniPLEConfig.from_checkpoint(asdict(model.cfg)))
                restored.load_state_dict(model.state_dict())
                self.assertEqual((restored.cfg.ple_dim, restored.cfg.d_ff),
                                 (model.cfg.ple_dim, model.cfg.d_ff))
                model.eval()
                restored.eval()
                with torch.no_grad():
                    self.assertAlmostEqual(model(x, y).item(), restored(x, y).item(), places=6)


if __name__ == "__main__":
    unittest.main()
