import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch
    from safetensors.torch import load
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from model_process import BaseRef, Experience, ModelProcess, ProcessStore, TrainingExample
    from model_process.neural import AdapterConfig, DualLoRALinear, TransformerBackend, base_fingerprint


def tiny_backend():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "task": 3, "repair": 4,
             "safe": 5, "fix": 6, "other": 7}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]",
                                       unk_token="[UNK]", eos_token="[EOS]")
    model = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2,
                                        num_key_value_heads=2, max_position_embeddings=64,
                                        eos_token_id=2, pad_token_id=0))
    base = BaseRef("random-tiny-llama", "seed-42", base_fingerprint(model))
    return TransformerBackend(model, tokenizer, base,
                              AdapterConfig(slow_rank=4, fast_rank=2, learning_rate=.01,
                                            alpha=4., max_length=32))


@unittest.skipUnless(AVAILABLE, "install the neural extra for real Transformer tests")
class NeuralTests(unittest.TestCase):
    def test_additive_forward_and_frozen_base(self):
        torch.manual_seed(7)
        linear = torch.nn.Linear(5, 3)
        layer = DualLoRALinear(linear, AdapterConfig(slow_rank=2, fast_rank=1))
        with torch.no_grad():
            layer.slow.B.fill_(.1)
            layer.fast.B.fill_(.2)
        x = torch.randn(2, 5)
        expected = linear(x) + layer.slow(x) + layer.fast(x)
        torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
        self.assertFalse(linear.weight.requires_grad)
        self.assertFalse(layer.slow.A.requires_grad)
        self.assertTrue(layer.fast.A.requires_grad)

    def test_only_fast_changes_and_roundtrip_exact(self):
        backend = tiny_backend()
        base = {n: p.detach().clone() for n, p in backend.model.named_parameters()
                if ".fast." not in n and ".slow." not in n}
        before = load(backend.snapshot()["adapters.safetensors"])
        backend.update_fast([TrainingExample("task", "repair safe")], 4)
        snapshot = backend.snapshot()
        after = load(snapshot["adapters.safetensors"])
        self.assertTrue(any(not torch.equal(before[k], after[k]) for k in before if ".fast." in k))
        self.assertTrue(all(torch.equal(before[k], after[k]) for k in before if ".slow." in k))
        for name, parameter in backend.model.named_parameters():
            if name in base:
                self.assertTrue(torch.equal(parameter, base[name]), name)
        fresh = tiny_backend()
        fresh.restore(snapshot)
        self.assertEqual(fresh.snapshot(), snapshot)
        ids = torch.tensor([[3, 4, 5]])
        with torch.no_grad():
            torch.testing.assert_close(backend.model(ids).logits, fresh.model(ids).logits, rtol=0, atol=0)

    def test_real_neural_rejection_restores_momentum_rng_and_weights(self):
        backend = tiny_backend()
        backend.update_fast([TrainingExample("task", "repair")], 1)
        with tempfile.TemporaryDirectory() as directory:
            process = ModelProcess.spawn(ProcessStore(directory), backend, "mp-neural")
            process.observe(Experience("e1", process.process_id, process.commit, "task", ("act",),
                                       "checked", 1., "external-test", "exit=0", True, "safe"))
            snapshot, head = backend.snapshot(), process.commit
            calls = []
            def evaluate(_backend):
                calls.append(1)
                return {"general": 1. if len(calls) == 1 else 0.}
            result = process.learn("e1", evaluate, steps=2)
            self.assertFalse(result["accepted"])
            self.assertEqual(backend.snapshot(), snapshot)
            self.assertEqual(process.commit, head)

    def test_consolidation_changes_slow_and_resets_fast(self):
        backend = tiny_backend()
        examples = [TrainingExample("task", "repair safe")]
        backend.update_fast(examples, 4)
        before = load(backend.snapshot()["adapters.safetensors"])
        backend.consolidate(examples, 8)
        after = load(backend.snapshot()["adapters.safetensors"])
        self.assertTrue(any(not torch.equal(before[k], after[k]) for k in before if ".slow." in k))
        self.assertTrue(all(torch.count_nonzero(v) == 0 for k, v in after.items() if ".fast.B" in k))
        self.assertEqual(len(backend.fast_optimizer.state), 0)
        self.assertTrue(all(layer.fast_enabled for layer in backend.layers.values()))

    def test_rejected_consolidation_restores_both_adapters_and_optimizers(self):
        backend = tiny_backend()
        with tempfile.TemporaryDirectory() as directory:
            process = ModelProcess.spawn(ProcessStore(directory), backend, "mp-consolidate")
            process.observe(Experience("e1", process.process_id, process.commit, "task", ("act",),
                                       "checked", 1., "external-test", "exit=0", True, "safe"))
            process.learn("e1", lambda b: {"general": 1.}, steps=2)
            snapshot = backend.snapshot()
            scores = iter([1., 0.])
            result = process.consolidate(lambda b: {"general": next(scores)}, steps=2)
            self.assertFalse(result["accepted"])
            self.assertEqual(backend.snapshot(), snapshot)

    def test_oversized_training_sample_rejected(self):
        backend = tiny_backend()
        with self.assertRaises(ValueError):
            backend.update_fast([TrainingExample("task " * 50, "repair")], 1)

    def test_infer_generic_tokenizer_and_unload(self):
        backend = tiny_backend()
        self.assertIsInstance(backend.infer("task", max_new_tokens=2), str)
        backend.unload()
        with self.assertRaises(RuntimeError):
            backend.infer("task")

    def test_missing_targets_config_and_base_checks(self):
        backend = tiny_backend()
        snapshot = backend.snapshot()
        snapshot["config.json"] = b"{}"
        with self.assertRaises(ValueError):
            backend.restore(snapshot)
        with self.assertRaises(ValueError):
            TransformerBackend(backend.model, backend.tokenizer, backend.base_ref)


if __name__ == "__main__":
    unittest.main()
