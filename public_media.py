"""Run the public weights of a model that draws pictures, makes music or reads pages on an ordinary computer.

make_fingerprint.py uses this to make such a fingerprint again where there is no graphics card. The model is the code that is
published for it: a pipeline of `diffusers`, the one that comes with the weights, or plain `transformers`. As in
public_weights.py, the weights of its layers stay in the downloaded files and each is read when its turn comes, so 16 GB of
memory are enough. What it makes is measured as an answer of the API is (check_image.py, check_audio.py, check_ocr.py) and held
to the same limits.

    image   every picture of the fingerprint is drawn again
    audio   every clip is made again, for a model in the format of diffusers
    ocr     every page is read again: the model is given what the fingerprint says it wrote, and the text is made of the token
            it finds most likely at each place

Needs torch, transformers, diffusers, safetensors, torchvision and Pillow (Python 3.11 or later).
"""
import contextlib
import functools
import importlib.util
import json
import os
import sys
import time

import torch
from safetensors import safe_open

import check_audio
import check_image
import check_ocr
import public_weights


class Stored(public_weights.Stored):
    """The weights in a folder with adapters merged into them, each [(file, scale), ...]: W + scale * alpha / rank * up @ down, as
    check_image.py merges them for a card."""

    def __init__(self, folder, adapters=()):
        super().__init__(folder)
        self.added = {}
        for path, scale in adapters:
            opened = safe_open(path, framework="pt")
            for name in opened.keys():
                if name.endswith(".lora_down.weight"):
                    layer = name[:-len(".lora_down.weight")]
                    down, up = opened.get_tensor(name), opened.get_tensor(layer + ".lora_up.weight")
                    alpha = float(opened.get_tensor(layer + ".alpha")) if layer + ".alpha" in opened.keys() else down.shape[0]
                    self.added.setdefault(layer.removeprefix("diffusion_model."), []).append((down, up, scale * alpha / down.shape[0]))

    def rows(self, layer, first, last):
        rows = super().rows(layer, first, last)
        for down, up, scale in self.added.get(layer, ()):
            rows = rows + scale * (up[first:last].float() @ down.float())
        return rows


@contextlib.contextmanager
def only_shapes():
    """Models built in here have no memory for their weights, only for what they work out themselves."""
    register = torch.nn.Module.register_parameter

    def shape(self, name, value):
        register(self, name, value if value is None else torch.nn.Parameter(value.detach().to("meta"), requires_grad=False))
    torch.nn.Module.register_parameter = shape
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def on_this_computer(model):
    """A pipeline asks a model's weights where it is. Those that stay in the files say so without taking memory."""
    for layer in model.modules():
        for name, value in layer.named_parameters(recurse=False):
            if value.is_meta:
                layer._parameters[name] = torch.nn.Parameter(torch.zeros(()).expand(value.shape), requires_grad=False)
    return model


def class_of(folder, name):
    """A class: one of diffusers, or in the code that comes with the weights, which make_fingerprint.py has compared."""
    import diffusers

    if hasattr(diffusers, name):
        return getattr(diffusers, name)
    code = next(file for file in sorted(os.listdir(folder)) if file.endswith(".py"))
    spec = importlib.util.spec_from_file_location(code[:-len(".py")], os.path.join(folder, code))
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)   # diffusers looks for it by this name
    spec.loader.exec_module(module)
    return getattr(module, name)


def transformer(folder, adapters=()):
    """The transformer of a pipeline, whose layers read their weights when they are used. The few others are in memory."""
    folder = os.path.join(folder, "transformer")
    config = read_json(folder, "config.json")
    with only_shapes():
        model = class_of(folder, config["_class_name"]).from_config(config)
    stored, layers = Stored(folder, adapters), set()
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Linear):
            layer.forward = functools.partial(public_weights.linear, stored, name, layer.weight.shape)
            layers.add(name)
        else:
            for key, _ in layer.named_parameters(recurse=False):
                value = stored.read(".".join(part for part in (name, key) if part))
                layer._parameters[key] = torch.nn.Parameter(value.float(), requires_grad=False)
    if set(stored.added) - layers:
        raise SystemExit("the adapter's layer %s is not in the model" % min(set(stored.added) - layers))
    return on_this_computer(model.eval())


def read_json(*path):
    with open(os.path.join(*path), encoding="utf-8") as handle:
        return json.load(handle)


def told(done, of, started):
    print("  %d of %d, %.0f s" % (done, of, time.time() - started), flush=True)


def pictures(folder, ours, adapters=()):
    """The thumbnail of each of a fingerprint's pictures, drawn again."""
    parts = {"transformer": transformer(folder, adapters),
             "text_encoder": on_this_computer(public_weights.load(os.path.join(folder, "text_encoder")))}
    # Asked of its own class: diffusers.DiffusionPipeline would load a part itself that the pipeline can do without.
    pipe = class_of(folder, read_json(folder, "model_index.json")["_class_name"]).from_pretrained(
        folder, torch_dtype=torch.float32, trust_remote_code=True, **parts)
    pipe.set_progress_bar_config(disable=True)
    made, started = [], time.time()
    for probe in ours["probes"]:
        made.append(check_image.thumbnail(check_image.draw(pipe, ours["request"], ours.get("settings") or {}, probe)))
        told(len(made), len(ours["probes"]), started)
    return made


def clips(folder, ours):
    """The signature of each of a fingerprint's clips, made again."""
    maker = check_audio.AceStep(folder, "float32", "cpu", transformer=transformer(folder))
    made, started = [], time.time()
    for probe in ours["probes"]:
        asked = dict((name, value) for name, value in probe.items() if name in check_audio.MUSIC_FIELDS)
        made.append(check_audio.clip_signature(check_audio.encode_wav(*maker.clip(ours["request"], asked))))
        told(len(made), len(ours["probes"]), started)
    return made


def pages(folder, ours):
    """The blocks of each of a fingerprint's pages, read again."""
    from transformers import AutoProcessor

    model, processor = on_this_computer(public_weights.load(folder, unused=())), AutoProcessor.from_pretrained(folder)
    made, started = [], time.time()
    for page in ours["pages"]:
        path = os.path.join(check_ocr.FINGERPRINTS, page["file"])
        if check_ocr.sha256_of(path) != page["sha256"]:
            raise SystemExit("%s here is not the page the fingerprint names" % page["file"])
        made.append(check_ocr.parse_blocks(read_again(model, processor, check_ocr.page_image(path), page["output"])))
        told(len(made), len(ours["pages"]), started)
    return made


def read_again(model, processor, image, text):
    """What a model writes for a page, if at each place it had written `text` so far: one run through the weights."""
    asked = dict(check_ocr.inputs_of(processor, image))
    length = asked["input_ids"].shape[1]
    wrote = torch.tensor([processor.tokenizer.encode(text, add_special_tokens=False)])
    for name, value in asked.items():
        if value.shape[:2] == (1, length):   # what is said of each token: here, that it is one, and none of a picture
            more = wrote if name == "input_ids" else torch.full_like(wrote, name == "attention_mask")
            asked[name] = torch.cat([value, more.to(value.dtype)], dim=1)
        elif value.is_floating_point():
            asked[name] = value.float()
    with torch.inference_mode():
        likely = model(**asked, use_cache=False, logits_to_keep=wrote.shape[1] + 1).logits[0].argmax(-1)
    return processor.decode(likely, skip_special_tokens=True)


def again(folder, ours, adapters=()):
    """What the weights in a folder make for a fingerprint: the verdict on it, as for a live model, and the same in words."""
    limits = ours["limits"]
    if ours["kind"] == check_image.KIND:
        verdict, what, limit = check_image.verdict(ours, pictures(folder, ours, adapters)), "pictures", limits["image_distance"]
    elif ours["kind"] == check_audio.KIND:
        verdict, what, limit = check_audio.verdict(ours, clips(folder, ours)), "clips", limits["clip_distance"]
    else:
        verdict = check_ocr.verdict(ours, pages(folder, ours))
        return verdict, "the same text and boxes on %d of %d pages (needs %.0f%%), typical character error rate %.4f (limit %s), typical box gap " \
                        "%.3f (limit %s)" % (verdict["close"], verdict["pages"], 100 * limits["close"], verdict["typical_cer"], limits["typical_cer"],
                                             verdict["typical_box_gap"], check_ocr.typical_gap_limit(limits))
    return verdict, "%d of %d %s within %s of the published ones (needs %.0f%%), typical distance %.4f (limit %s)" % (
        verdict["close"], verdict[{"pictures": "images"}.get(what, what)], what, limit, 100 * limits["close"], verdict["typical_distance"],
        limits["typical_distance"])
