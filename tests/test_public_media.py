"""public_media.py on small models with random weights: with its weights in their files a transformer gives the numbers that the
ordinary code of diffusers gives for them in float32, with an adapter and without, also one whose code comes with the weights.
And what the weights make of a published fingerprint is measured and held to its limits; what they make is given by each test.

Needs the packages in scripts/made-again-packages.txt and scripts/made-again-packages-media.txt, and is skipped without them."""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_audio  # noqa: E402
import check_image  # noqa: E402
import check_ocr  # noqa: E402

try:
    import diffusers
    import PIL  # noqa: F401
    import torch
    import transformers
    from safetensors.torch import save_file

    import public_media

    torch.set_num_threads(min(4, torch.get_num_threads()))
    diffusers.logging.set_verbosity_error()
    diffusers.logging.disable_progress_bar()
except ImportError:
    torch = None

OWN = '''
import torch
from diffusers import ConfigMixin, DiffusionPipeline, ModelMixin
from diffusers.configuration_utils import register_to_config


class OwnTransformer(ModelMixin, ConfigMixin):
    config_name = "config.json"

    @register_to_config
    def __init__(self, size=2):
        super().__init__()
        self.first, self.mark = torch.nn.Linear(size, size), torch.nn.Parameter(torch.empty(size))
        self.register_buffer("steps", torch.arange(size).float(), persistent=False)

    def forward(self, x):
        return self.first(x * self.mark + self.steps)


class OwnPipeline(DiffusionPipeline):
    _optional_components = ["text_encoder"]

    def __init__(self, transformer, scheduler, text_encoder=None):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler, text_encoder=text_encoder)
'''


def write(files, folder):
    for name, text in files.items():
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text if isinstance(text, str) else json.dumps(text))


def published(model):
    with open(os.path.join(ROOT, "fingerprints", model + ".json"), encoding="utf-8") as handle:
        return json.load(handle)


@unittest.skipUnless(torch, "needs the packages in scripts/made-again-packages.txt and -media.txt")
class Transformers(unittest.TestCase):
    def setUp(self):
        kept = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)   # Windows keeps an open file
        self.addCleanup(kept.cleanup)
        self.folder, self.at = kept.name, os.path.join(kept.name, "transformer")
        torch.manual_seed(7)

    def small(self):
        """Two of the transformers that are read this way, and what each of them is asked."""
        draw = torch.randn
        yield diffusers.Flux2Transformer2DModel(
            in_channels=8, num_layers=1, num_single_layers=2, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
            timestep_guidance_channels=16, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False), dict(
            hidden_states=draw(1, 6, 8), encoder_hidden_states=draw(1, 3, 24), timestep=torch.tensor([0.5]),
            img_ids=torch.arange(24).view(6, 4), txt_ids=torch.arange(12).view(3, 4))
        yield diffusers.AceStepTransformer1DModel(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            in_channels=12, audio_acoustic_hidden_dim=4, encoder_hidden_size=24, sliding_window=2), dict(
            hidden_states=draw(1, 8, 4), encoder_hidden_states=draw(1, 3, 24), timestep=torch.tensor([0.5]), timestep_r=torch.tensor([0.5]),
            context_latents=draw(1, 8, 8))

    def plain(self, model):
        """Its weights saved as they are published, in bfloat16, and what the ordinary code makes of them."""
        model.to(torch.bfloat16).save_pretrained(self.at, max_shard_size="20KB")
        return type(model).from_pretrained(self.at, torch_dtype=torch.float32).eval()

    def out(self, model, asked):
        with torch.inference_mode():
            return model(**asked).sample

    def test_one_that_reads_its_weights_from_the_files_gives_what_the_ordinary_code_gives(self):
        for model, asked in self.small():
            with self.subTest(type(model).__name__):
                wanted = self.out(self.plain(model), asked)
                self.assertGreater(len([name for name in os.listdir(self.at) if name.endswith(".safetensors")]), 1, "in several files")
                read = public_media.transformer(self.folder)
                self.assertIs(type(read), type(model))
                self.assertLess(float((self.out(read, asked) - wanted).abs().max()), 1e-5)
                self.assertGreater(float(wanted.abs().max()), 0.01)
                layers = [layer for layer in read.modules() if isinstance(layer, torch.nn.Linear)]
                self.assertEqual({layer.weight.untyped_storage().nbytes() for layer in layers}, {4}, "no weight of a layer is in memory")
                self.assertEqual((read.device.type, read.dtype), ("cpu", torch.float32))
                for name in os.listdir(self.at):
                    os.remove(os.path.join(self.at, name))

    def test_adapters_are_merged_as_for_a_card(self):
        model, asked = next(self.small())
        plain, adapters = self.plain(model), []
        without = self.out(plain, asked)
        for number, (layer, alpha, scale) in enumerate((("transformer_blocks.0.attn.to_q", 2.0, 1.0), ("single_transformer_blocks.1.attn.to_out", None, 0.5),
                                                        ("transformer_blocks.0.attn.to_q", 1.0, 0.7))):
            out, into = plain.get_submodule(layer).weight.shape
            parts = {"lora_down.weight": torch.randn(4, into), "lora_up.weight": torch.randn(out, 4), **({} if alpha is None else {"alpha": torch.tensor(alpha)})}
            adapters.append((os.path.join(self.folder, "%d.safetensors" % number), scale))
            save_file(dict(("diffusion_model.%s.%s" % (layer, name), value) for name, value in parts.items()), adapters[-1][0])
            self.assertEqual(check_image._merge_adapter(plain, *adapters[-1]), 1)
        wanted = self.out(plain, asked)
        self.assertGreater(float((wanted - without).abs().max()), 0.01)
        self.assertLess(float((self.out(public_media.transformer(self.folder, adapters), asked) - wanted).abs().max()), 1e-5)
        save_file({"diffusion_model.other.lora_down.weight": torch.zeros(1, 1), "diffusion_model.other.lora_up.weight": torch.zeros(1, 1)}, adapters[0][0])
        with self.assertRaisesRegex(SystemExit, "the adapter's layer other is not in the model"):
            public_media.transformer(self.folder, adapters)

    def test_the_code_that_comes_with_the_weights_is_run(self):
        os.makedirs(self.at)
        weights = {"first.weight": torch.randn(3, 3), "first.bias": torch.randn(3), "mark": torch.randn(3)}
        save_file(weights, os.path.join(self.at, "model.safetensors"))
        write({"pipeline_own.py": OWN, "config.json": {"_class_name": "OwnTransformer", "size": 3}}, self.at)
        with mock.patch.dict(sys.modules):
            read, x = public_media.transformer(self.folder), torch.randn(2, 3)
            self.assertIn("pipeline_own", sys.modules, "diffusers looks for the class by this name")
        with torch.inference_mode():
            self.assertTrue(torch.allclose(read(x), (x * weights["mark"] + torch.arange(3.0)) @ weights["first.weight"].T + weights["first.bias"], atol=1e-6))


@unittest.skipUnless(torch, "needs the packages in scripts/made-again-packages.txt and -media.txt")
class MadeAgain(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_pictures_are_drawn_from_the_streamed_parts_and_held_to_the_limits(self):
        ours, drawn, asked = published("moss-image-turbo"), [], []

        def draw(pipe, request, settings, probe):
            self.assertEqual((request, settings), (ours["request"], ours["settings"]))
            self.assertIs(getattr(sys.modules[type(pipe).__module__], type(pipe).__name__), type(pipe), "check_image.py looks for its code there")
            drawn.append(pipe)
            return probe
        with torch.device("meta"):
            text = transformers.Qwen3Model(transformers.Qwen3Config(vocab_size=8, hidden_size=8, intermediate_size=8, num_hidden_layers=1,
                                                                    num_attention_heads=1, num_key_value_heads=1, head_dim=8))
        kept = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(kept.cleanup)
        # The text encoder has no weights here, and the pipeline can do without it: it is there only when it is handed over.
        write({"model_index.json": {"_class_name": "OwnPipeline", "_diffusers_version": "0.38.0", "transformer": ["pipeline_own", "OwnTransformer"],
                                    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"], "text_encoder": ["transformers", "Qwen3Model"]},
               "pipeline_own.py": OWN, "transformer/pipeline_own.py": OWN, "transformer/config.json": {"_class_name": "OwnTransformer", "size": 3},
               "scheduler/scheduler_config.json": {"_class_name": "FlowMatchEulerDiscreteScheduler"}, "text_encoder/config.json": {}}, kept.name)
        save_file({"first.weight": torch.randn(3, 3), "first.bias": torch.randn(3), "mark": torch.randn(3)},
                  os.path.join(kept.name, "transformer", "model.safetensors"))
        merged = public_media.transformer
        with mock.patch.object(check_image, "draw", draw), mock.patch.dict(sys.modules), \
                mock.patch.object(public_media, "transformer", lambda folder, adapters: asked.append(adapters) or merged(folder)), \
                mock.patch.object(public_media.public_weights, "load", lambda where: asked.append(where) or text):
            for shown, result, said in (
                    (lambda color: color, "matches", "8 of 8 pictures within 0.25 of the published ones (needs 75%), typical distance 0.0000 (limit 0.15)"),
                    (lambda color: 255 - color, "DOES NOT MATCH", "0 of 8 pictures within 0.25 ")):
                with mock.patch.object(check_image, "thumbnail", lambda probe: [shown(color) for color in check_image.decode_thumbnail(probe["thumbnail"])]):
                    verdict, words = public_media.again(kept.name, ours, ["an adapter"])
                self.assertEqual((verdict["result"], words[:len(said)]), (result, said))
        self.assertEqual(asked[:2], [["an adapter"], os.path.join(kept.name, "text_encoder")])
        self.assertIs(drawn[0].text_encoder, text)
        self.assertEqual((type(drawn[0].transformer).__name__, drawn[0].device.type, text.device.type), ("OwnTransformer", "cpu", "cpu"),
                         "a pipeline asks its parts where they are")

    def test_clips_are_made_from_what_was_asked_and_held_to_the_limits(self):
        ours = published("ace-step-1-5-xl")
        signatures = dict((probe["seed"], check_audio.decode_signature(probe["signature"])) for probe in ours["probes"])

        class Maker:
            def __init__(self, folder, dtype, device, transformer):
                self.made = (folder, dtype, device, transformer)

            def clip(self, request, asked):
                assert self.made == ("folder", "float32", "cpu", ("folder",)) and request == ours["request"]
                assert set(asked) <= set(check_audio.MUSIC_FIELDS) and {"prompt", "seed", "audio_duration"} <= set(asked), asked
                return asked["seed"], None
        with mock.patch.object(check_audio, "AceStep", Maker), mock.patch.object(public_media, "transformer", lambda *said: said), \
                mock.patch.object(check_audio, "encode_wav", lambda rate, channels: rate):
            for off, result, said in ((0, "matches", "8 of 8 clips within 2.0 of the published ones (needs 75%), typical distance 0.0000 (limit 1.2)"),
                                      (3, "DOES NOT MATCH", "0 of 8 clips within 2.0 ")):
                with mock.patch.object(check_audio, "clip_signature", lambda seed: [[value + off for value in row] for row in signatures[seed]]):
                    verdict, words = public_media.again("folder", ours)
                self.assertEqual((verdict["result"], words[:len(said)]), (result, said))

    def test_pages_are_read_with_the_published_text_before_each_token(self):
        ours, asked = published("lightonocr-3-4b"), []
        end = 0x10FFFF   # each letter is a token here, and this one ends a text

        class Processor:
            tokenizer = types.SimpleNamespace(encode=lambda text, add_special_tokens: [ord(letter) for letter in text])

            def apply_chat_template(self, conversation, **options):
                assert options["enable_thinking"] is False and conversation[0]["content"][0]["image"].mode == "RGB"
                return {"input_ids": torch.tensor([[5, 6, 7]]), "attention_mask": torch.ones(1, 3, dtype=torch.long),
                        "mm_token_type_ids": torch.tensor([[0, 1, 0]]), "pixel_values": torch.ones(4, 2, dtype=torch.float64)}

            def decode(self, tokens, skip_special_tokens):
                return "".join(chr(token) for token in tokens if token != end)

        def model(use_cache, logits_to_keep, **given):
            asked.append(given)
            wrote = given["input_ids"][0, 3:].tolist()
            assert (use_cache, logits_to_keep) == (False, len(wrote) + 1)
            likely = change(wrote) + [end]
            # What stands for the numbers of every token: the most likely one is all that is asked of them.
            return types.SimpleNamespace(logits=[types.SimpleNamespace(argmax=lambda _: torch.tensor(likely))])
        with mock.patch.object(public_media.public_weights, "load", lambda folder, unused: self.assertEqual((folder, unused), ("folder", ())) or model), \
                mock.patch.object(public_media, "on_this_computer", lambda model: model), \
                mock.patch.object(transformers.AutoProcessor, "from_pretrained", lambda folder: Processor()):
            for change, result, said in (
                    (lambda wrote: wrote, "matches", "the same text and boxes on 9 of 9 pages (needs 75%), typical character error rate 0.0000 (limit 0.005), "
                                                     "typical box gap 0.000 (limit 0.6)"),
                    (lambda wrote: [ord("x") if number % 20 == 0 and chr(token).isalpha() else token for number, token in enumerate(wrote)],
                     "DOES NOT MATCH", "the same text and boxes on 0 of 9 pages ")):
                verdict, words = public_media.again("folder", ours)
                self.assertEqual((verdict["result"], words[:len(said)]), (result, said))
        first, length = asked[0], len(ours["pages"][0]["output"])
        self.assertEqual(first["input_ids"].tolist(), [[5, 6, 7] + [ord(letter) for letter in ours["pages"][0]["output"]]])
        self.assertEqual(first["attention_mask"].tolist(), [[1] * (3 + length)])
        self.assertEqual(first["mm_token_type_ids"].tolist(), [[0, 1, 0] + [0] * length], "what it wrote is no picture")
        self.assertEqual((first["pixel_values"].dtype, first["pixel_values"].shape), (torch.float32, (4, 2)))
        ours["pages"][2] = dict(ours["pages"][2], sha256="0" * 64)
        with mock.patch.object(public_media.public_weights, "load", lambda folder, unused: model), \
                mock.patch.object(public_media, "on_this_computer", lambda model: model), \
                mock.patch.object(transformers.AutoProcessor, "from_pretrained", lambda folder: Processor()), \
                self.assertRaisesRegex(SystemExit, "is not the page the fingerprint names"):
            public_media.again("folder", ours)


if __name__ == "__main__":
    unittest.main()
