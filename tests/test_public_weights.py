"""public_weights.py on small models with random weights. In every format, and with each architecture whose weights are read
that way, it has to give the numbers that the plain transformers code gives for the same weights in float32. And from one end
to the other: answers that such a model wrote are judged by its own weights and by others (check_answer.py), and a day of the
daily check is worked out (daily_check.py).

Needs the packages in scripts/made-again-packages.txt, and is skipped without them."""
import contextlib
import hashlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_answer  # noqa: E402
import check_receipt  # noqa: E402
import daily_check  # noqa: E402
import make_fingerprint  # noqa: E402
from test_check_receipt import KEYS, receipt_for  # noqa: E402

try:
    import tokenizers
    import torch
    import transformers
    from safetensors.torch import save_file

    import public_weights

    torch.set_num_threads(min(4, torch.get_num_threads()))   # more of them only get in each other's way on small weights
except ImportError:
    torch = None

PICTURES = {"depth": 1, "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 32, "num_heads": 2,
            "num_attention_heads": 2}
SMALL = {"vocab_size": 256, "hidden_size": 128, "num_attention_heads": 2, "head_dim": 64, "num_key_value_heads": 1,
         "intermediate_size": 256, "max_position_embeddings": 512}
QWEN = {"num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"], "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 32, "eos_token_id": 1,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25,
                            "mrope_interleaved": True, "mrope_section": [3, 3, 2]}}
EXPERTS = {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128}
MODELS = {
    "gemma4": dict(SMALL, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"], sliding_window=8,
                   enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=128, global_head_dim=64,
                   num_global_key_value_heads=1, attention_k_eq_v=True, hidden_size_per_layer_input=0,
                   tie_word_embeddings=True),
    "muse_glimmer": dict(SMALL, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"], sliding_window=8,
                         layer_rope_theta=[10000.0, 0], pad_token_id=0),
    "qwen3_5": dict(SMALL, **QWEN),
    "qwen3_5_moe": dict(SMALL, **QWEN, **EXPERTS),
    "qwen4_moe": dict(SMALL, **QWEN, **EXPERTS, ple_layer_ids=[2], ple_embed_dim=128, ngram_vocab_size_base=50,
                      heads_per_ngram=4, make_ngram_vocab_size_divisible_by=32, hc_count=2, hc_lowrank=32,
                      indexer_budget=8, indexer_head_dim=32, indexer_n_heads=2, split_ngram_parts=8),
}


def packed_4_bits(rows, columns):
    """A random NVFP4 weight as a file stores it, and the weight."""
    codes = torch.randint(0, 16, (rows, columns))
    exponent, half = codes >> 1 & 3, codes & 1
    size = torch.where(exponent == 0, half * 0.5, (1 + half * 0.5) * 2.0 ** (exponent - 1))
    blocks, whole = (torch.rand(rows, columns // 16) + 0.1).to(torch.float8_e4m3fn), torch.tensor(0.05)
    return ({"weight": (codes[:, 0::2] | codes[:, 1::2] << 4).to(torch.uint8), "weight_scale": blocks, "weight_scale_2": whole},
            size * (1 - 2 * (codes >> 3)) * blocks.float().repeat_interleave(16, 1) * whole)


def packed_8_bits(rows, columns, name="weight_scale"):
    """The same for MXFP8."""
    numbers = (torch.randn(rows, columns) * 4).to(torch.float8_e4m3fn)
    powers = torch.randint(118, 122, (rows, columns // 32))
    return ({"weight": numbers, name: powers.to(torch.uint8)},
            numbers.float() * 2.0 ** (powers.repeat_interleave(32, 1) - 127))


def packed_whole_numbers(rows, columns):
    """The same for INT8."""
    numbers, scales = torch.randint(-128, 128, (rows, columns)), (torch.rand(rows) / 500).to(torch.float16)
    return {"weight_int8": numbers.to(torch.int8), "weight_scale": scales}, numbers * scales.float()[:, None]


def packed_escha(experts, into, out_of, bits):
    """The same for the experts' weights in Escha's format, worked out one weight after the other as its reference says."""
    code = torch.randint(0, 1 << 16, (experts, into // 16, out_of // 16, 16 * bits))
    scales = [(torch.rand(experts, size) + 0.5).to(torch.float16) for size in (into, out_of)]
    more = [torch.rand(experts, size) + 0.5 for size in (into, out_of)]
    weights = torch.zeros(experts, into, out_of)
    known = {}
    for expert, down, across in torch.cartesian_prod(*(torch.arange(size) for size in code.shape[:3])).tolist():
        square = code[expert, down, across].tolist()
        words = [square[at] | square[at + 1] << 16 for at in range(0, len(square), 2)]
        ring = "".join(format(word, "032b") for word in words) * 2
        for number in range(256):
            end = (number + 1) * bits + 256 * bits
            state = int(ring[end - 16:end], 2)
            if state not in known:
                both = ((state * 0xCBAC1FED) & 0x8FFF8FFF) ^ 0x3B603B60
                known[state] = struct.unpack("<e", struct.pack("<e", sum(struct.unpack("<2e", struct.pack("<I", both)))))[0]
            lane, place = number >> 3, number & 7
            row = 2 * (lane & 3) + (place & 1) + 8 * ((place >> 1) & 1)
            column = 2 * ((lane >> 3) + 4 * (place >> 2)) + ((lane >> 2) & 1)
            weights[expert, 16 * down + row, 16 * across + column] = known[state]
    signs = torch.tensor([[(-1.0) ** bin(one & other).count("1") for one in range(128)] for other in range(128)]) / 128 ** 0.5
    before, after = (torch.block_diag(*[signs] * (size // 128)) for size in (into, out_of))
    whole = (scales[0].float() * more[0])[:, :, None] * (before @ weights @ after) * (scales[1].float() * more[1])[:, None]
    stored = {"code": torch.where(code >= 1 << 15, code - (1 << 16), code).to(torch.int16), "rin": scales[0], "rout": scales[1],
              "s_in": more[0], "s_out": more[1]}
    return dict(("escha_" + name, value) for name, value in stored.items()), whole.transpose(1, 2)


class Written:
    """A small random model of an architecture in a folder as its publisher would store it, and as plain transformers code."""

    def __init__(self, folder, kind, packed=(), experts=None, table=False):
        torch.manual_seed(5)
        self.config = transformers.AutoConfig.for_model(kind, text_config=dict(MODELS[kind]), vision_config=(
            None if kind == "gemma4" else PICTURES), tie_word_embeddings=kind == "gemma4")
        self.plain = transformers.AutoModelForImageTextToText.from_config(self.config, dtype=torch.float32).eval()
        self.config.architectures = [type(self.plain).__name__]
        weights = dict((name, torch.randn_like(value) * 0.05 if value.is_floating_point() and not value.ndim < 2 else value)
                       for name, value in self.plain.state_dict().items() if "visual" not in name and "vision" not in name)
        for name, value in self.plain.named_buffers():
            if name in weights and value.is_floating_point():
                weights[name] = value * 0.75   # something else than what a new model starts with
        if kind == "gemma4":
            del weights["lm_head.weight"]
        self.stored, self.rounded = {}, {}
        for name, value in weights.items():
            layer, _, last = name.rpartition(".")
            pack = next((how for part, how in packed if part in layer and last == "weight" and value.ndim == 2), None)
            if last in ("gate_up_proj", "down_proj") and value.ndim == 3:
                parts, weights[name] = experts(name, value.shape)
            elif table and layer.endswith("ngram_embedding"):
                numbers, scale = (torch.randn_like(value) * 4).to(torch.float8_e4m3fn), torch.tensor(0.005126953125)
                parts = dict(("%s.shard_%d.weight" % (layer, at), part) for at, part in enumerate(numbers.chunk(8)))
                parts[layer + ".weight_scale"] = scale.to(torch.bfloat16)
                weights[name] = numbers.float() * scale
            elif pack:
                parts, weights[name] = pack(*value.shape)
                parts = dict(("%s.%s" % (layer, part), value) for part, value in parts.items())
            else:
                parts = {name: value.to(torch.bfloat16).clone() if value.is_floating_point() else value.clone()}
                weights[name] = parts[name].float() if value.is_floating_point() else value
            self.stored.update(parts)
        self.plain.load_state_dict(weights, strict=False)
        self.folder = folder
        with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(dict(self.config.to_dict(), quantization_config={"quant_method": "of its own"}), handle)
        self.write()

    def write(self):
        names = sorted(self.stored)   # in two files, as large models are
        for number, part in enumerate((names[0::2], names[1::2])):
            save_file(dict((name, self.stored[name].contiguous()) for name in part),
                      os.path.join(self.folder, "model-%d.safetensors" % number))

    def answers(self, prompts):
        """What both say comes after every token of some prompts: the plain code, one prompt after the other, and the weights
        in the folder, all of them together."""
        model = public_weights.load(self.folder)
        with torch.inference_mode():
            plain = [self.plain(input_ids=torch.tensor([prompt])).logits[0] for prompt in prompts]
        read = public_weights.log_probabilities(model, [(prompt, list(range(len(prompt)))) for prompt in prompts])
        return torch.log_softmax(torch.cat(plain), dim=-1), torch.cat(list(read))


def in_4_bits_apart(name, shape):
    """Experts stored one by one, their two inner parts apart."""
    parts, whole = {}, []
    layer, _, last = name.rpartition(".")
    for expert in range(shape[0]):
        rows = []
        for part in ("gate_proj", "up_proj") if last == "gate_up_proj" else ("down_proj",):
            stored, weight = packed_4_bits(shape[1] // (2 if last == "gate_up_proj" else 1), shape[2])
            parts.update(("%s.%d.%s.%s" % (layer, expert, part, end), value) for end, value in stored.items())
            rows.append(weight)
        whole.append(torch.cat(rows))
    return parts, torch.stack(whole)


def in_escha(name, shape):
    parts, whole = packed_escha(shape[0], shape[2], shape[1], 2 if name.endswith("gate_up_proj") else 3)
    return dict(("%s.%s" % (name, part), value) for part, value in parts.items()), whole


@unittest.skipUnless(torch, "needs the packages in scripts/made-again-packages.txt")
class SmallModels(unittest.TestCase):
    PROMPTS = [[(7 * place + 31 * length) % 250 + 2 for place in range(length)] for length in (24, 11, 17)]

    def same(self, kind, **how):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            plain, read = Written(folder, kind, **how).answers(self.PROMPTS)
        self.assertEqual((plain.shape, plain.argmax(-1).unique().numel() > 9), ((52, 256), True))
        self.assertLess(float((plain - read).abs().max()), 1e-3)

    def test_gemma_with_experts_in_4_bits(self):
        self.same("gemma4", experts=in_4_bits_apart)

    def test_muse_in_4_bits_and_in_8(self):
        self.same("muse_glimmer", packed=[("proj", packed_4_bits), ("embed_tokens", packed_4_bits), ("lm_head", packed_4_bits)])
        self.same("muse_glimmer", packed=[("down_proj", packed_8_bits), ("proj", packed_4_bits), ("embed_tokens", packed_4_bits),
                                          ("lm_head", lambda *size: packed_8_bits(*size, name="weight_scale_inv"))])

    def test_qwen_in_4_bits_and_as_published(self):
        self.same("qwen3_5", packed=[("mlp", packed_4_bits), ("self_attn", packed_4_bits), ("linear_attn.out_proj", packed_4_bits)])
        self.same("qwen3_5")

    def test_qwen_in_whole_numbers_with_experts_in_eschas_format(self):
        self.same("qwen3_5_moe", experts=in_escha, packed=[(part, packed_whole_numbers) for part in (
            "embed_tokens", "lm_head", "self_attn", "in_proj_qkv", "in_proj_z", "out_proj", "shared_expert.")])

    def test_qwen4_with_a_table_in_parts(self):
        self.same("qwen4_moe", experts=in_4_bits_apart, table=True)

    def test_a_copy_in_fewer_bits_is_rounded_but_for_its_tables_and_its_last_layer(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for packed, bits in ((), 4), ([("mlp", packed_4_bits)], 3):
                made = Written(folder, "qwen3_5", packed=packed)
                whole, copy = public_weights.Stored(folder), public_weights.Stored(folder, fewer_bits=True)
                self.assertEqual((whole.bits, copy.bits), (None, bits))
                layers = [name[:-len(".weight")] for name, value in made.stored.items() if name.endswith(".weight") and value.ndim == 2]
                changed = [layer for layer in layers if not torch.equal(whole.rows(layer, None, None), copy.rows(layer, None, None))]
                kept = ["lm_head", "model.language_model.embed_tokens"]
                self.assertEqual((len(layers) > 9, sorted(set(layers) - set(changed))), (True, kept))
                # The same whether a layer is read whole or a part at a time.
                self.assertTrue(torch.equal(copy.rows(changed[0], 3, 7), copy.rows(changed[0], None, None)[3:7]))
            answers = [torch.cat(list(public_weights.log_probabilities(public_weights.load(folder, fewer_bits), [
                (prompt, [len(prompt) - 1]) for prompt in self.PROMPTS]))) for fewer_bits in (False, True)]
            self.assertGreater(float((answers[0] - answers[1]).abs().max()), 0.01)

    def test_fewer_bits_lose_as_little_as_they_can(self):
        torch.manual_seed(7)
        rows = torch.randn(64, 40)   # two groups of 16 in a row, and 8 numbers more, which stay
        lost = {}
        for bits, sizes in public_weights.SIZES.items():
            near = public_weights.rounded(rows, sizes)
            self.assertEqual((near.shape, torch.equal(near[:, 32:], rows[:, 32:]), torch.equal(near[:, :32], rows[:, :32])), (rows.shape, True, False))
            for group in near[:, :32].reshape(-1, 16)[:20]:   # as many different numbers as the bits can say, at one scale
                values = group.abs().unique()
                self.assertTrue(any(all(any(abs(value - scale * size) < 1e-5 for size in sizes.tolist()) for value in values.tolist())
                                    for scale in (values.max() / sizes[sizes > 0]).tolist()), values)
            by_the_largest = rows[:, :32].reshape(-1, 16)
            scale = by_the_largest.abs().amax(1, keepdim=True) / sizes[-1]
            plain = (((by_the_largest.abs() / scale)[..., None] - sizes).abs().min(-1).values * scale).square().sum()
            lost[bits] = float((near - rows).square().sum())
            self.assertLess(lost[bits], float(plain))
            fits = torch.cat([sizes[-1:], sizes.repeat(4)[:15]])[None] * 0.25   # nothing is lost of what so many bits can say
            self.assertTrue(torch.equal(public_weights.rounded(fits, sizes), fits))
        self.assertLess(2 * lost[4], lost[3])

    def test_what_a_layer_adds_to_its_outputs_is_added(self):
        torch.manual_seed(8)
        weight, more, x = torch.randn(40, 32), torch.randn(40), torch.randn(3, 32)
        for stored in ({"proj.weight": weight}, {"proj.weight": weight, "proj.bias": more}):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                save_file(stored, os.path.join(folder, "model.safetensors"))
                y = public_weights.linear(public_weights.Stored(folder), "proj", weight.shape, x)
                self.assertLess(float((y - torch.nn.functional.linear(x, weight, stored.get("proj.bias"))).abs().max()), 1e-5)

    def test_a_place_among_the_experts_can_stay_empty(self):
        torch.manual_seed(10)
        weights = dict(("mlp.%d.%s.weight" % (expert, name), torch.randn(8, 8)) for expert in range(3) for name in ("gate_proj", "up_proj", "down_proj"))
        x, chosen, shares = torch.randn(4, 8), torch.tensor([[0, 1], [2, 3], [3, 3], [1, 2]]), torch.rand(4, 2)
        through = lambda expert, name, x: x @ weights["mlp.%d.%s.weight" % (expert, name)].T
        expected = torch.zeros(4, 8)
        for token in range(4):
            for expert, share in zip(chosen[token].tolist(), shares[token]):
                if expert < 3:
                    expected[token] += share * through(expert, "down_proj", torch.relu(through(expert, "gate_proj", x[token])) * through(expert, "up_proj", x[token]))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            save_file(weights, os.path.join(folder, "model.safetensors"))
            y = public_weights.experts(public_weights.Stored(folder), "mlp", torch.relu, 3, x, chosen, shares)
            self.assertLess(float((y - expected).abs().max()), 1e-4)

    def test_no_more_tokens_run_together_than_fit(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            Written(folder, "qwen3_5")
            model, sizes, answers = public_weights.load(folder), [], []
            model.model.register_forward_pre_hook(lambda _, args, more: sizes.append(tuple(more["input_ids"].shape)) if more.get(
                "use_cache") is False else None, with_kwargs=True)
            for together, expected in ((10000, [(3, 24)]), (50, [(2, 24), (1, 17)]), (10, [(1, 24), (1, 11), (1, 17)])):
                with mock.patch.object(public_weights, "TOGETHER", together):
                    answers.append(torch.cat(list(public_weights.log_probabilities(model, [(prompt, [3, len(prompt) - 1]) for prompt in self.PROMPTS]))))
                self.assertEqual((sizes, float((answers[-1] - answers[0]).abs().max()) < 1e-3), (expected, True))
                sizes.clear()

    def test_a_format_that_is_not_read_here_is_said_aloud(self):
        whole = torch.randint(0, 100, (32, 64), dtype=torch.uint8)
        for parts in ({"weight": whole}, {"weight": whole.to(torch.float8_e4m3fn), "weight_scale": torch.rand(32, 1)}):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                save_file(dict(("proj." + name, value) for name, value in parts.items()), os.path.join(folder, "model.safetensors"))
                with self.assertRaisesRegex(ValueError, "^proj is in a format that is not read here$"):
                    public_weights.Stored(folder).rows("proj", 0, 32)

    def test_eschas_format_is_read_as_its_reference_reads_it(self):
        """The SHA-256 of what escha_mlx/ref.py makes of these codes, as 16-bit floats."""
        for bits, digest in ((2, "eedb1e48d34166e74f8c51ee6f8670c1b57e5abccc2ee2a28963b6d07376f01e"),
                             (3, "2ba19d53c886a13c0f36cdc0dd0fc34d7891b9351c60fb1a50742c8d725dc464")):
            code = (torch.arange(2 * 3 * 16 * bits) * 40503 + 12345) % (1 << 16)
            code = torch.where(code >= 1 << 15, code - (1 << 16), code).to(torch.int16).view(2, 3, 16 * bits)
            weights = public_weights.escha_weight(code)
            self.assertEqual(weights.shape, (32, 48))
            self.assertEqual(hashlib.sha256(weights.half().numpy().tobytes()).hexdigest(), digest)


@unittest.skipUnless(torch, "needs the packages in scripts/made-again-packages.txt")
class Numbers(unittest.TestCase):
    """What check_answer.py makes of one written token."""

    def judged(self, likely, token, drawn=(0.7, 0.95, 20), number=float("nan")):
        likely = torch.log_softmax(torch.tensor(likely, dtype=torch.float32), dim=-1)
        return check_answer.judged(likely[None], torch.tensor([token]), torch.tensor([drawn], dtype=torch.float32), torch.tensor([number]))[0]

    def test_the_gap_and_the_foreign_tokens_are_0_on_average_over_all_that_the_settings_can_draw(self):
        torch.manual_seed(6)
        likely, count = torch.log_softmax(torch.randn(40, 60) * torch.linspace(0.5, 6, 40)[:, None], dim=1), 0
        for temperature in (0, 0.2, 0.7, 1, 1.8):
            for top_p in (0.4, 0.95, 1):
                for top_k in (1, 7, 60, 500):
                    drawn = torch.tensor([[temperature, top_p, top_k]] * len(likely), dtype=torch.float32)
                    scores = likely / (temperature or 1e-4)   # as transformers itself draws
                    for warper in (transformers.TopKLogitsWarper(min(top_k, 60)), transformers.TopPLogitsWarper(float(top_p))):
                        scores = warper(None, scores)
                    shares = torch.softmax(scores, dim=1)
                    each = torch.stack([torch.tensor(check_answer.judged(
                        likely, torch.full((40,), token), drawn, torch.zeros(40))) for token in range(60)], dim=1)
                    for number, variance in ((0, 2), (1, 3)):   # the gap, and foreign tokens
                        values = torch.where(shares > 0, each[:, :, number], 0)
                        self.assertLess(float((shares * values).sum(dim=1).abs().max()), 1e-4, (temperature, top_p, top_k, number))
                        self.assertLess(float(((shares * values ** 2).sum(dim=1) - each[:, 0, variance]).abs().max()), 1e-3, (temperature, top_p, top_k, number))
                    foreign = each[:, :, 1] + each[:, :, 1].min(dim=1, keepdim=True).values.neg()
                    warm = torch.softmax(likely / max(temperature, 0.5), dim=1)
                    before = torch.stack([torch.where(likely > likely[:, token, None], warm, 0).sum(dim=1) for token in range(60)], dim=1)
                    clear = (before - 0.97).abs() > 1e-5
                    self.assertTrue(torch.equal(((foreign > 0.5) == (before >= 0.97))[clear], torch.ones(int(clear.sum()), dtype=torch.bool)))
                    count += int((before >= 0.97).sum())
        self.assertGreater(count, 1000)

    def test_every_place_is_judged_by_its_own_settings(self):
        torch.manual_seed(9)
        likely, written, numbers = torch.log_softmax(torch.randn(6, 60) * 3, dim=1), torch.arange(6) * 7, torch.zeros(6)
        drawn = torch.tensor([[0.7, 0.95, 20], [1, 1, 2], [0, 1, 1], [1.5, 0.5, 0], [0.3, 1, 60], [1, 0.9, 5]])
        together = check_answer.judged(likely, written, drawn, numbers)
        for n in range(6):
            (alone,) = check_answer.judged(likely[n:n + 1], written[n:n + 1], drawn[n:n + 1], numbers[:1])
            self.assertLess(max(abs(one - other) for one, other in zip(together[n], alone)), 1e-4, n)

    def test_0_and_minus_1_stand_for_every_token_and_one_can_always_be_drawn(self):
        likely = [0.0, -1, -2, -3, -4, -5]
        for token in range(6):
            whole = self.judged(likely, token, (1, 1, 6))
            for top_k in (0, -1, 600):
                self.assertEqual(self.judged(likely, token, (1, 1, top_k))[:5], whole[:5])
            for drawn in ((1, 0, 6), (0, 1, 1)):
                self.assertAlmostEqual(self.judged(likely, token, drawn)[0], token, places=5)

    def test_a_place_has_a_choice_unless_one_token_is_near_certain_or_several_are_about_equal(self):
        for likely, choice in (([6.0, 0, 0], 0), ([5.0, 0, 0], 1), ([0.0, 0, 0, -20], 0), ([0.0, -0.1, -0.2, -20], 0), ([0.0, -0.4, -20], 1), ([0.0, -1, -2], 1)):
            self.assertEqual([self.judged(likely, token)[4] for token in range(len(likely))], [choice] * len(likely), likely)

    def test_equally_likely_tokens_are_foreign_together(self):
        likely = [9.0, 5, 5] + [2.0] * 20   # the first three hold 98% of the chances
        foreign = [round(self.judged(likely, token, (1, 1, 0))[1] - self.judged(likely, 0, (1, 1, 0))[1], 5) for token in range(23)]
        self.assertEqual(foreign, [0] * 3 + [1] * 20)
        for number in (1, 3):   # what chance allows of them is taken off, and they are counted alike in that
            shares = torch.softmax(torch.tensor(likely), dim=0)
            values = torch.tensor([self.judged(likely, token, (1, 1, 0))[number] for token in range(23)])
            self.assertAlmostEqual(float((shares * values).sum()), 0 if number == 1 else float(values[0]), places=5)

    def test_the_apis_own_number_is_held_against_that_of_the_weights(self):
        likely = [0.0, -1, -2]
        own = torch.softmax(torch.tensor(likely), dim=0).tolist()
        for token in range(3):
            for named, off in ((own[token], 0), (own[token] - 0.05, 0.05), (own[token] + 0.3, 0.3), (1e-9, own[token])):
                self.assertAlmostEqual(self.judged(likely, token, number=math.log(named))[5], off, places=5)
            self.assertNotEqual(self.judged(likely, token)[5], self.judged(likely, token)[5], "nan where it names none")


CHAT = {"reasoning": ["", "</think>"], "text": ["", "<|im_end|>"]}
TEMPLATE = ("{% for one in messages %}{{ one.role[0] }}{{ one.content }}|{% endfor %}"
            "{{ '>' if enable_thinking else '=' }}")
LETTERS = [chr(number) for number in range(33, 127)] + ["\u0120", "<|im_end|>"]   # the space is written as \u0120
END = len(LETTERS) - 1


class Speaker:
    """A small random model that answers the way the API does, with single letters for words."""

    def __init__(self, folder, seed):
        torch.manual_seed(seed)
        config = transformers.AutoConfig.for_model("qwen3_5", text_config=dict(MODELS["qwen3_5"], vocab_size=len(LETTERS), num_hidden_layers=2, layer_types=[
            "linear_attention", "full_attention"], eos_token_id=END, pad_token_id=END), vision_config=PICTURES)
        self.model = transformers.AutoModelForImageTextToText.from_config(config, dtype=torch.float32).eval()
        self.model.lm_head.weight.data *= 10   # so that it has preferences
        config.architectures = [type(self.model).__name__]
        config.save_pretrained(folder)
        save_file(dict((name, value.contiguous()) for name, value in self.model.state_dict().items() if "visual" not in name),
                  os.path.join(folder, "model.safetensors"))
        self.words = transformers.Qwen2Tokenizer(vocab=dict((letter, number) for number, letter in enumerate(LETTERS)), merges=[],
                                                 unk_token=None, eos_token="<|im_end|>", pad_token="<|im_end|>")
        self.words.backend_tokenizer.post_processor = tokenizers.processors.TemplateProcessing(   # some add a token of their own
            single="<|im_end|> $A", special_tokens=[("<|im_end|>", END)])
        self.words.chat_template = TEMPLATE
        self.words.save_pretrained(folder)

    def says(self, questions, miscounted=0, **drawn):
        """The two bodies of an exchange about each question, signed. The questions are equally long. The API counts so many
        tokens more than the last answer has."""
        messages = [[{"role": "system", "content": "Hi"}, {"role": "user", "content": question}] for question in questions]
        read = self.words.apply_chat_template(messages, enable_thinking=False, return_dict=True, return_tensors="pt")
        how, before = dict(do_sample=True, **drawn) if drawn["temperature"] else dict(do_sample=False), read["input_ids"].shape[1]
        said, whole = [], self.model.generate(**read, max_new_tokens=150, **how)
        with torch.inference_mode():
            likely = torch.log_softmax(self.model(whole).logits, dim=-1)[:, before - 1:-1].gather(2, whole[:, before:, None])[:, :, 0].tolist()
        for asked, wrote, numbers in zip(messages, whole[:, before:].tolist(), likely):
            ended = END in wrote
            wrote = wrote[:wrote.index(END)] if ended else wrote
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": self.words.decode(wrote)}, "logprobs": {
                "content": [{"token": self.words.decode([token]), "logprob": number} for token, number in zip(wrote + [END] * ended, numbers)]},
                                            "finish_reason": "stop" if ended else "length"}],
                               "usage": {"prompt_tokens": before, "completion_tokens": len(wrote) + ended + miscounted * (asked is messages[-1])}}).encode()
            request = json.dumps(dict(drawn, model="small", messages=asked, logprobs=True)).encode()
            said.append((request, body[:-1] + b',"receipt":' + json.dumps(receipt_for(request, body, model="small")).encode() + b"}"))
        return said

    def first(self, question):
        """The most likely first tokens of an answer to a question, as check_model.py reads them from the API."""
        read = self.words.apply_chat_template([{"role": "system", "content": "Hi"}, {"role": "user", "content": question}],
                                              enable_thinking=False, return_tensors="pt", return_dict=True)
        with torch.inference_mode():
            best = torch.log_softmax(self.model(**read).logits[0, -1], dim=-1).topk(20)
        return [[self.words.decode([int(token)]), float(value)] for token, value in zip(best.indices, best.values)], read["input_ids"].shape[1]


@unittest.skipUnless(torch, "needs the packages in scripts/made-again-packages.txt")
class FromEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folders = [tempfile.TemporaryDirectory(ignore_cleanup_errors=True) for _ in range(2)]
        for folder in cls.folders:
            cls.addClassCleanup(folder.cleanup)
        cls.speaker = Speaker(cls.folders[0].name, 1)
        Speaker(cls.folders[1].name, 2)

    def weights(self, number):
        """Every command finds the weights of one of the two small models."""
        ours = {"model": "small", "kind": "chat-first-token", "system": "Hi", "chat": CHAT, "made_at": "2027-01-01T00:00:00Z",
                "limits": {"average_gap": 0.3, "first_token": 0.6, "probability_gap": 0.02}}
        for patch in (mock.patch.object(make_fingerprint, "published", lambda model: ours),
                      mock.patch.object(make_fingerprint, "downloaded", lambda ours, weights=True: self.folders[number].name),
                      mock.patch.object(make_fingerprint, "weights_of", lambda ours: self.folders[number].name),
                      mock.patch.object(check_receipt, "load_keys", lambda: KEYS)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_requests_and_answers_become_the_tokens_the_model_had(self):
        folder = self.folders[0].name
        said = lambda tokens: "".join(LETTERS[token] for token in tokens).replace("\u0120", " ")
        messages = [{"role": "system", "content": "Hi"}, {"role": "user", "content": "a b"}]
        chat = public_weights.Chat(folder, CHAT)
        self.assertEqual([said(chat.prompt(messages, "2026-12-31", reasons=reasons)) for reasons in (False, True)], ["sHi|ua b|=", "sHi|ua b|>"])
        self.assertEqual(chat.before_the_first_token(), [])
        for reasoning, text, ended, whole, end in (
                ("", "yes", True, "yes<|im_end|>", ""), ("", "yes", False, "yes", ""), ("", "", True, "<|im_end|>", ""),
                ("hm", "yes", True, "hm</think>yes<|im_end|>", "</think>"), ("hm", "yes", False, "hm</think>yes", "</think>"),
                ("hm", "", False, "hm", ""), ("hm", "", True, "hm</think><|im_end|>", "</think>")):
            tokens, ends = chat.answer(reasoning, text, ended)
            self.assertEqual((said(tokens), said(tokens[place] for place in ends)), (whole, end))
        # A model that is told how much to reason, gets its messages as lists, and has a start that its template leaves out.
        told = public_weights.Chat(folder, {"reasoning": ["(", ")"], "text": ["[", "]"], "parts": True, "starts": "#", "effort": {
            "option": "strength", "default": "high", "none": "low", "room": 320}})
        told.tokenizer.chat_template = "{{ strength }}{{ current_date }}{% for one in messages %}{{ one.content[0].text }}|{% endfor %}"
        for effort, limit, word in ((None, None, "high"), ("none", None, "low"), ("medium", None, "medium"), (None, 319, "low"), (None, 320, "high")):
            self.assertEqual(said(told.prompt(messages, "2026-12-31", effort, limit=limit)), "#%s2026-12-31Hi|a b|" % word)
        self.assertEqual([told.text([token]) for token in told.tokens("a b")], ["a", " ", "b"])
        self.assertEqual([said(tokens) for tokens in (told.before_the_first_token(), told.answer("hm", "yes", True)[0])], ["(", "(hm)[yes]"])
        # Parts of a message reach the template as they were sent.
        parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        told.tokenizer.chat_template = "{% for one in messages %}{% for part in one.content %}{{ part.text }}+{% endfor %}|{% endfor %}"
        self.assertEqual(said(told.prompt([messages[0], {"role": "user", "content": parts}], "2026-12-31")), "#Hi+|a+b+|")
        # One reads something of its own before each earlier answer when it is asked for no reasoning, and only once where its
        # template writes it already.
        more = messages + [{"role": "assistant", "content": "yes"}, {"role": "user", "content": "b"}]
        short = public_weights.Chat(folder, dict(CHAT, earlier=["|a", "()"]))
        short.tokenizer.chat_template = "{% for one in messages %}|{{ one.role[0] }}{{ one.content }}{% endfor %}|a{% if not enable_thinking %}(){% endif %}"
        self.assertEqual([said(short.prompt(more, "2026-12-31", reasons=reasons)) for reasons in (False, True)],
                         ["|sHi|ua b|a()yes|ub|a()", "|sHi|ua b|ayes|ub|a"])

    def test_words_that_come_without_code_are_taken_first(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for place, letters in ((folder, LETTERS), (os.path.join(folder, "tokenizer-compat"), LETTERS[::-1])):
                self.assertEqual(public_weights.Chat(folder, CHAT).tokens("a") if place != folder else [LETTERS.index("a")], [LETTERS.index("a")])
                transformers.Qwen2Tokenizer(vocab=dict((letter, n) for n, letter in enumerate(letters)), merges=[]).save_pretrained(place)
            self.assertEqual(public_weights.Chat(folder, CHAT).tokens("a"), [LETTERS[::-1].index("a")])

    def test_a_fingerprint_begins_where_the_api_names_its_first_token(self):
        """For a model that always reasons that is after what it writes before its first word."""
        ours = {"system": "Hi", "chat": dict(CHAT, reasoning=["(", ")"], effort={"option": "strength", "default": "high", "none": "low"})}
        with contextlib.redirect_stdout(io.StringIO()):
            ((row,), (copy,)) = (make_fingerprint.first_tokens(self.folders[0].name, ours, ["a"], "2026-12-31", fewer_bits) for fewer_bits in (False, True))
        tokens = [LETTERS.index(letter) for letter in "sHi|ua|=("]
        with torch.inference_mode():
            best = torch.log_softmax(self.speaker.model(torch.tensor([tokens])).logits[0, -1], dim=-1).topk(20)
        self.assertEqual((row["prompt_tokens"], [token for token, _ in row["top"]]), (len(tokens) - 1, [self.speaker.words.decode([int(one)]) for one in best.indices]))
        self.assertLess(max(abs(value - float(other)) for (_, value), other in zip(row["top"], best.values)), 1e-3)
        self.assertGreater(max(abs(value - other) for (_, value), (_, other) in zip(row["top"], copy["top"])), 1e-3, "the copy in fewer bits")

    def test_a_text_can_be_cut_before_it_becomes_tokens(self):
        words = transformers.Qwen2Tokenizer(vocab=dict((word, n) for n, word in enumerate(LETTERS + ["ua"])), merges=[("u", "a")])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            words.chat_template = "{% for one in messages %}{{ one.role[0] }}{{ one.content }}{% endfor %}"
            words.save_pretrained(folder)
            messages = [{"role": "system", "content": "ua"}, {"role": "user", "content": "a"}]
            whole, apart = public_weights.Chat(folder, CHAT), public_weights.Chat(folder, dict(CHAT, apart="(?<=au)"))
            self.assertEqual([chat.tokenizer.convert_ids_to_tokens(chat.prompt(messages, "2026-12-31")) for chat in (whole, apart)],
                             [["s", "ua", "ua"], ["s", "ua", "u", "a"]])

    def test_an_answer_is_known_by_the_weights_that_wrote_it(self):
        for drawn in ({"temperature": 0}, {"temperature": 0.7, "top_p": 0.95, "top_k": 20}, {"temperature": 1.0, "top_p": 0.9, "top_k": 64}):
            torch.manual_seed(3)
            exchanges = self.speaker.says(["question %d" % number for number in range(6)], **drawn)
            with tempfile.TemporaryDirectory() as folder:
                paths = [[os.path.join(folder, "%d.%s" % (number, kind)) for number in range(len(exchanges))] for kind in ("request", "response")]
                for part in range(2):
                    for path, bodies in zip(paths[part], exchanges):
                        with open(path, "wb") as handle:
                            handle.write(bodies[part])
                for number, status, said in ((0, 0, "matches"), (1, 1, "DOES NOT MATCH")):
                    self.weights(number)
                    printed = io.StringIO()
                    with contextlib.redirect_stdout(printed), mock.patch.object(check_answer, "usual", lambda model: [None, 0.95, 20]):
                        got = check_answer.main(["--request", *paths[0], "--response", *paths[1]])
                    self.assertEqual((got, "small against its public weights: %s\n" % said in printed.getvalue()), (status, True),
                                     (drawn, printed.getvalue()))
                    self.assertEqual("  the API's own probabilities 0.0 points away at " in printed.getvalue(), not number, printed.getvalue())
                self.weights(0)   # the copy in fewer bits of the very weights that wrote it
                with contextlib.redirect_stdout(printed), mock.patch.object(check_answer, "usual", lambda model: [None, 0.95, 20]):
                    got = check_answer.main(["--request", *paths[0], "--response", *paths[1], "--fewer-bits"])
                self.assertEqual((got, "small against its public weights rounded to 4 bits: DOES NOT MATCH\n" in printed.getvalue()), (1, True),
                                 (drawn, printed.getvalue()))

    def test_a_day_is_worked_out_from_the_weights(self):
        torch.manual_seed(4)
        questions = make_fingerprint.new_questions()
        texts = [[body.decode() for body in bodies] for bodies in self.speaker.says(
            ["text %d" % number for number in range(6)], miscounted=9, temperature=0.7, top_p=0.95, top_k=20)]
        days, first_tokens = [], make_fingerprint.first_tokens
        asked = {"day": "2027-01-01", "questions": questions, "models": {"small": {
            "signed": True, "rows": [daily_check.short(*self.speaker.first(question)) for question in questions], "texts": texts}}}
        for number, said in ((0, ["matches"] * 2), (1, ["DOES NOT MATCH"] * 2)):
            self.weights(number)
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(make_fingerprint, "first_tokens", lambda folder, ours, some, day: (
                    days.append(day) or first_tokens(folder, ours, some, day))):
                worked_out = daily_check.checked(daily_check.work_out(daily_check.for_one(asked, "small"), KEYS), asked)
            new = daily_check.compared(asked, worked_out, {"average_gap": 0.3, "first_token": 0.6})
            self.assertEqual((daily_check.verdicts(new), new["signed"], days.pop()), (said, True, asked["day"]), new)
            (why,) = new["texts"]["left_out"]   # the text that the API counted otherwise
            self.assertRegex(why, r"^the API counted \d+ tokens in and \d+ out, and here they are \d+ and \d+$")
            self.assertEqual((new["texts"]["numbers"] >= check_answer.ENOUGH, new["texts"]["off"] < 0.001), (True, not number))
            if not number:
                self.assertLess(new["average_gap"], 0.001)
                self.assertEqual((new["same_first"], new["offsets"]), (50, [0]))
        # An answer that says nothing at all is no reason to stop.
        self.assertEqual(check_answer.places_of(public_weights.load(self.folders[0].name), [([1, 2], 2, [], [0, 1, 1], [])]), [])


if __name__ == "__main__":
    unittest.main()
