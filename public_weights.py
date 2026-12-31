"""Run a chat model's public weights on an ordinary computer, in whatever format they are published.

make_fingerprint.py uses this for every chat model: to make its fingerprint again, to work out what it answers to new
questions, and to judge answers you kept. The model is the plain `transformers` code for it. This file only brings the
weights to it: they stay in the downloaded files, and each one is read when its turn comes, a part at a time, turned into
ordinary numbers (float32), used and let go. So 16 GB of memory are enough for 46 GB of weights, and no graphics card is
needed.

The formats, as their makers publish them:

    bfloat16, float16   as they are
    NVFP4               4-bit floats, two in a byte. 16 of them share an 8-bit scale, and a whole weight shares one more.
    MXFP8               8-bit floats. 32 of them share a power of two.
    FP8                 8-bit floats that share one scale: the table of word groups of Qwen4.
    INT8                8-bit whole numbers, one scale for each row.
    Escha               2 or 3 bits for each weight of an expert. A weight is looked up by the 16 bits that end with its own,
                        between two Hadamard transforms (https://github.com/EschaLabs/escha-mlx, escha_mlx/ref.py).

Only the weights are read in their format. Everything else is worked out in float32, where graphics cards round what goes into
a layer and what comes out of it, so the numbers of a card scatter around these.

It can also stand in for somebody who runs a cheaper copy and does not say so: `load(folder, fewer_bits=True)` rounds the
weights of its layers to 4 bits, or to 3 where 4 are published. No fingerprint's limits may let that copy pass.

Needs torch, transformers and safetensors (Python 3.11 or later).
"""
import dataclasses
import functools
import os
import re

import torch
import transformers
from safetensors import safe_open
from torch.nn import functional

PART = 1 << 26        # how many numbers of one weight are in memory at a time
TOGETHER = 10000      # how many tokens run through the weights together
AT_ONCE = 512         # for how many places the log-probabilities of all tokens are in memory at a time
NOT_TEXT = ("visual", "vision", "audio")   # the parts of a chat model that read pictures and sound, which are never used here

# The 16 numbers of a 4-bit float, and the two that each byte holds, the lower half first.
FOUR_BITS = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
PAIRS = torch.stack([FOUR_BITS.repeat(16), FOUR_BITS.repeat_interleave(16)], dim=1)
SIZES = {3: torch.tensor([0.0, 1, 2, 3]), 4: FOUR_BITS[:8]}   # what a number of so many bits can be, but for sign and scale


class Stored:
    """The tensors in a folder's safetensors files by name, each read from the disk when it is asked for. With `fewer_bits`
    their weights are those of a copy that is cheaper to run, in `bits` bits. The tables, the last layer and what has 2 or 3
    bits already stay as they are."""

    def __init__(self, folder, fewer_bits=False):
        self.files = {}
        for name in sorted(os.listdir(folder)):
            if name.endswith(".safetensors"):
                opened = safe_open(os.path.join(folder, name), framework="pt")
                self.files.update(dict.fromkeys(opened.keys(), opened))
        self.bits = None if not fewer_bits else 3 if any(name.endswith(".weight_scale_2") for name in self.files) else 4

    def __contains__(self, name):
        return name in self.files

    def holds(self, layer):
        """Whether a layer has a weight of its own here, in one piece."""
        return layer + ".weight" in self or layer + ".weight_int8" in self

    def read(self, name, first=None, last=None):
        """A tensor, or its rows from `first` up to `last`."""
        if first is None:
            return self.files[name].get_tensor(name)
        return self.files[name].get_slice(name)[first:last]

    def rows(self, layer, first, last):
        """The same rows of a layer's weight, in float32."""
        rows = self.published(layer, first, last)
        return rows if self.bits is None or "embed" in layer or "lm_head" in layer else rounded(rows, SIZES[self.bits])

    def published(self, layer, first, last):
        if layer + ".weight_int8" in self:
            return self.read(layer + ".weight_int8", first, last) * self.read(layer + ".weight_scale", first, last).float()[:, None]
        rows = self.read(layer + ".weight", first, last)
        if layer + ".weight_scale_2" in self:
            scales = self.read(layer + ".weight_scale", first, last).float() * self.read(layer + ".weight_scale_2")
            return (functional.embedding(rows.int(), PAIRS).view(*scales.shape, 16) * scales[..., None]).flatten(1)
        powers = next((name for name in (layer + ".weight_scale", layer + ".weight_scale_inv") if name in self), None)
        if powers:
            powers = self.read(powers, first, last)
            if powers.dtype == torch.uint8:
                return (rows.float().view(*powers.shape, 32) * torch.exp2(powers.float() - 127)[..., None]).flatten(1)
        elif rows.is_floating_point():
            return rows.float()
        raise ValueError("%s is in a format that is not read here" % layer)


def rounded(rows, sizes):
    """Weights in fewer bits. 16 share a scale, the one of five that loses least."""
    wide, between = rows.shape[1] - rows.shape[1] % 16, (sizes[1:] + sizes[:-1]) / 2
    parts, best, least = rows[:, :wide].unflatten(1, (-1, 16)), None, None
    most = parts.abs().amax(-1, keepdim=True).clamp(min=1e-20)
    for share in (1.0, 0.9, 0.8, 0.7, 0.6):
        scale = most * share / sizes[-1]
        near = sizes[torch.bucketize(parts.abs() / scale, between)] * scale * parts.sign()
        lost = (near - parts).square().sum(-1, keepdim=True)
        best, least = (near, lost) if best is None else (torch.where(lost < least, near, best), torch.minimum(lost, least))
    return torch.cat([best.flatten(1), rows[:, wide:]], dim=1)


# ---------------------------------------------------------------------------------------------------------------
# Escha's format
# ---------------------------------------------------------------------------------------------------------------
@functools.cache
def escha_tables():
    """The number that each 16 bits stand for, where in a square of 16 by 16 weights each of its 256 goes, and the Hadamard
    transform of 128 numbers."""
    bits = ((torch.arange(1 << 16) * 0xCBAC1FED) & 0x8FFF8FFF) ^ 0x3B603B60
    halves = torch.stack([bits & 0xFFFF, bits >> 16]).to(torch.int32)
    halves = torch.where(halves >= 1 << 15, halves - (1 << 16), halves).to(torch.int16).view(torch.float16)
    at = torch.arange(256)
    group, place = at >> 3, at & 7
    row = 2 * (group & 3) + (place & 1) + 8 * ((place >> 1) & 1)
    column = 2 * ((group >> 3) + 4 * (place >> 2)) + ((group >> 2) & 1)
    hadamard = torch.ones(1, 1)
    for _ in range(7):
        hadamard = torch.kron(torch.tensor([[1.0, 1.0], [1.0, -1.0]]), hadamard)
    return (halves[0] + halves[1]).float(), (16 * row + column).argsort(), hadamard / 128 ** 0.5


def escha_weight(code):
    """The weights that a code [inputs / 16, outputs / 16, 16 * bits] stands for, [inputs, outputs]."""
    numbers, places, _ = escha_tables()
    down, across, length = code.shape
    words = code.reshape(down * across, length).contiguous().view(torch.int32).long() & 0xFFFFFFFF
    count = words.shape[1]
    # A square's bits form a ring. Weight number n is looked up by the 16 bits that end where its own do.
    ends = (torch.arange(256) + 257) * (length // 16)
    last = (ends - 1) // 32
    both = (words[:, (last - 1) % count] << 32) | words[:, last % count]
    squares = numbers[(both >> (32 * (last + 1) - ends)) & 0xFFFF][:, places]
    return squares.view(down, across, 16, 16).transpose(1, 2).reshape(16 * down, 16 * across)


def through_escha(stored, layer, expert, x):
    """What one expert's layer in this format makes of x."""
    code, into, out_of, more_into, more_out_of = (
        stored.read("%s.escha_%s" % (layer, part), expert, expert + 1)[0] for part in ("code", "rin", "rout", "s_in", "s_out"))
    hadamard = escha_tables()[2]
    x = ((x * into.float() * more_into).unflatten(-1, (-1, 128)) @ hadamard).flatten(-2) @ escha_weight(code)
    return (x.unflatten(-1, (-1, 128)) @ hadamard).flatten(-2) * out_of.float() * more_out_of


# ---------------------------------------------------------------------------------------------------------------
# A model whose layers read their weights when they are used
# ---------------------------------------------------------------------------------------------------------------
def linear(stored, layer, size, x):
    """What a linear layer of [outputs, inputs] makes of x, a part of its outputs at a time."""
    step = max(1, PART // size[1])
    y = torch.cat([functional.linear(x, stored.rows(layer, first, min(first + step, size[0])))
                   for first in range(0, size[0], step)], dim=-1)
    return y + stored.read(layer + ".bias").float() if layer + ".bias" in stored else y


def only_the_rows_asked_for(stored, layer, table, args):
    """Give a table the rows it is about to be asked for, and ask for them by their place among these."""
    wanted, places = args[0].unique(return_inverse=True)
    if stored.holds(layer):
        rows = [stored.rows(layer, row, row + 1) for row in wanted.tolist()]
    else:   # in equal parts, which share one scale
        part = layer + ".shard_%d.weight"
        size = stored.files[part % 0].get_slice(part % 0).get_shape()[0]
        scale = stored.read(layer + ".weight_scale").float()
        rows = [stored.read(part % (row // size), row % size, row % size + 1).float() * scale for row in wanted.tolist()]
    table.weight = torch.nn.Parameter(torch.cat(rows), requires_grad=False)
    return (places,)


def experts(stored, layer, act, count, x, chosen, shares):
    """What the experts chosen for each token make of it, added up by their shares."""
    total = torch.zeros_like(x)
    for expert in chosen.unique().tolist():
        if expert == count:   # stands for no expert
            continue
        token, place = torch.where(chosen == expert)
        if layer + ".gate_up_proj.escha_code" in stored:
            gate, up = through_escha(stored, layer + ".gate_up_proj", expert, x[token]).chunk(2, dim=-1)
            y = through_escha(stored, layer + ".down_proj", expert, act(gate) * up)
        else:
            def through(name, x, of="%s.%d." % (layer, expert)):
                return functional.linear(x, stored.rows(of + name, None, None))
            y = through("down_proj", act(through("gate_proj", x[token])) * through("up_proj", x[token]))
        total.index_add_(0, token, y * shares[token, place, None])
    return total


def load(folder, fewer_bits=False, unused=NOT_TEXT):
    """The model in a folder, which reads its weights as it needs them, or the copy of it that `Stored` describes."""
    config = transformers.AutoConfig.from_pretrained(folder)
    with torch.device("meta"):
        model = getattr(transformers, config.architectures[0])(config).eval()
    stored, same = Stored(folder, fewer_bits), model._tied_weights_keys
    for name, layer in model.named_modules():
        if any(part in name for part in unused):
            continue
        for key, value in layer.named_buffers(recurse=False):
            layer._buffers[key] = torch.empty_like(value, device="cpu")
        if layer._buffers:
            model._init_weights(layer)   # what a buffer holds is worked out from the configuration, or stored
        for key in layer._buffers:
            if "%s.%s" % (name, key) in stored:
                layer._buffers[key] = in_memory(stored.read("%s.%s" % (name, key)))
        if isinstance(layer, torch.nn.Linear):
            if not stored.holds(name):   # it shares that of the table of words
                name = same[name + ".weight"][:-len(".weight")]
            layer.forward = functools.partial(linear, stored, name, layer.weight.shape)
        elif isinstance(layer, torch.nn.Embedding):
            layer.padding_idx = None
            layer.register_forward_pre_hook(functools.partial(only_the_rows_asked_for, stored, name))
        elif type(layer).__name__.endswith("Experts"):
            layer.forward = functools.partial(experts, stored, name, layer.act_fn, layer.num_experts)
        else:
            for key, _ in layer.named_parameters(recurse=False):
                layer._parameters[key] = torch.nn.Parameter(in_memory(stored.read("%s.%s" % (name, key))), requires_grad=False)
    return model


def in_memory(value):
    return value.float() if value.is_floating_point() else value


# ---------------------------------------------------------------------------------------------------------------
# What it reads and writes
# ---------------------------------------------------------------------------------------------------------------
class Chat:
    """How a model's requests and answers become tokens: by its own tokenizer and template, and by what its fingerprint says
    in `chat`.

        reasoning   what the model writes before its reasoning and after it
        text        what it writes before its answer and after it
        effort      for a template that is told how much to reason: the name of that option, what it says when a request
                    names no effort (`default`), and what it says instead of an effort that the API takes and it does not.
                    A request that names none and allows fewer tokens than `room` gets the least, as if it said "none"
        parts       true where each message reaches the template as a list with its text, which some write otherwise
        starts      what stands before the template's text
        earlier     where an earlier answer begins, and what the model reads there first when it is asked for no reasoning
        apart       where the text is cut (a regular expression) before each part becomes tokens by itself
    """

    def __init__(self, folder, chat):
        words = os.path.join(folder, "tokenizer-compat")   # the same words, beside a tokenizer that brings code of its own
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(words if os.path.isdir(words) else folder)
        self.chat = chat
        self.always_reasons = "none" in chat.get("effort", {})   # it is told to reason little then, not to stop

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def text(self, tokens):
        return self.tokenizer.decode(tokens)

    def prompt(self, messages, day, effort="none", reasons=False, limit=None):
        """What the model reads for some messages. A template may write the day (2026-12-31) into it. `limit` is how many tokens
        a request allows that says nothing of reasoning."""
        options = {"enable_thinking": reasons}
        if self.chat.get("parts"):
            messages = [dict(one, content=[{"type": "text", "text": one["content"]}] if isinstance(one["content"], str)
                             else one["content"]) for one in messages]
        if "effort" in self.chat:
            said = self.chat["effort"]
            if effort is None:
                effort = "none" if limit is not None and limit < said.get("room", 0) else said["default"]
            options[said["option"]] = said.get(effort, effort)
        text = self.chat.get("starts", "") + self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, current_date=day, **options)
        if "earlier" in self.chat and not reasons:
            begins, reads = self.chat["earlier"]
            text = text.replace(begins + reads, begins).replace(begins, begins + reads)   # one template may have it already
        parts = re.split(self.chat["apart"], text) if "apart" in self.chat else [text]
        return [token for part in parts for token in self.tokens(part)]

    def before_the_first_token(self):
        """What the model has written when it comes to the first token that the API returns, asked for no reasoning."""
        return self.tokens(self.chat["reasoning"][0] if self.always_reasons else "")

    def answer(self, reasoning, text, ended):
        """What the model wrote, and the places in it that end the reasoning: a limit on its length may have set these."""
        (opens, closes), (before, after) = self.chat["reasoning"], self.chat["text"]
        thought = self.tokens(opens + reasoning) if reasoning else []
        end = self.tokens(closes) if reasoning and (text or ended) else []
        rest = self.tokens(before + text + after * ended) if text or ended else []
        return thought + end + rest, range(len(thought), len(thought) + len(end))


# ---------------------------------------------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------------------------------------------
def log_probabilities(model, texts):
    """For each text, a list of tokens, and the places wanted in it, [(tokens, [place, ...]), ...]: the log-probability of
    every token of the vocabulary to come after each of these places, a tensor for some places at a time, in order.

    Texts run through the weights together, as many as fit, because weights larger than the memory are read from the disk
    for each run. The shorter ones are filled up at their end, which no place before it can see."""
    texts = list(texts)
    while texts:
        longest, now = len(texts[0][0]), []
        while texts and (not now or max(longest, len(texts[0][0])) * (len(now) + 1) <= TOGETHER):
            now.append(texts.pop(0))
            longest = max(longest, len(now[-1][0]))
        with torch.inference_mode():
            ids = torch.tensor([tokens + [0] * (longest - len(tokens)) for tokens, _ in now])
            out = model.model(input_ids=ids, use_cache=False)
            wanted = torch.cat([read[places] for read, (_, places) in zip(out.last_hidden_state, now)])
            for some in wanted.split(AT_ONCE):
                yield torch.log_softmax(after_the_body(model, out, some), dim=-1)


def after_the_body(model, out, some):
    """What the rest of the model's own code makes of some places that its body has read."""
    body = model.model
    body.forward = lambda **_: dataclasses.replace(out, last_hidden_state=some[None])
    try:
        return model(input_ids=torch.zeros(1, len(some), dtype=torch.long)).logits[0]
    finally:
        del body.forward
