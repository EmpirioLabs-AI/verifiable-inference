"""Make a model fingerprint from public weights, or compare two fingerprints.

EmpirioLabs makes each fingerprint once, from the public checkpoint the model's catalog entry names, and nobody who
checks a model needs to run this. It is here so that anyone can make a fingerprint again and compare it with ours.
This script makes a chat model's fingerprint; `check_transcription.py make` and `check_decision.py make` make the
transcription and decision kinds.

    pip install torch transformers huggingface_hub safetensors
    python make_fingerprint.py again --model qwen3-5-9b
    python make_fingerprint.py make --weights Qwen/Qwen3.5-9B --revision <commit> --model qwen3-5-9b \
        --out mine.json
    python make_fingerprint.py compare fingerprints/qwen3-5-9b.json mine.json

`again` makes a published fingerprint again from the weights it names and says whether the two match: the chat ones
that plain transformers code can run, and the transcription ones (which also need numpy and soundfile). It downloads the
weights, checks their SHA-256, leaves them on disk as they are and computes one layer at a time in float32 on the CPU, so
a computer with little memory can do it. .github/workflows/made-again.yml runs it on GitHub's servers for the models an
ordinary server there can run, and signs what matched (README.md, "Fingerprints").

`--mirror empiriolabsai/<name>@<commit>` makes it from a public copy of the same weight files under empiriolabsai
and records both: the weights and revision it credits, and the mirror it was made from.

`make` runs the public weights once per question with the model's own chat template and records the 20 most likely
first answer tokens. A checkpoint that the plain transformers code cannot run is made the same way with any stock
open-source inference server at its defaults; the fingerprint says which way it was made. Two honest ways of running
one checkpoint differ by a few hundredths in the typical gap, which `compare` reports.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

TOP = 20
SYSTEM = "You are a helpful assistant."
MIRROR_OWNER = "empiriolabsai"
REPOSITORY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def mirror_of(text, weights):
    """--mirror empiriolabsai/<name>@<commit>: a public copy of the weights under empiriolabsai, at an exact commit."""
    repo, _, revision = text.partition("@")
    if not (REPOSITORY.match(repo) and repo.split("/", 1)[0] == MIRROR_OWNER and repo != weights
            and HEX40.match(revision)):
        raise SystemExit("--mirror is a repository under %s/ other than the weights, and its 40-character commit: "
                         "%s/<name>@<commit>" % (MIRROR_OWNER, MIRROR_OWNER))
    return {"repo": repo, "revision": revision}


def one_layer_at_a_time(model):
    """Compute each layer in float32 and keep only that layer's weights so: the same numbers as from a model loaded in
    float32, while the others stay as they were read."""
    def widen(layer, _):
        layer.as_read = [(weight, weight.data) for weight in layer.parameters(recurse=False)]
        for weight, data in layer.as_read:
            weight.data = data.float()

    def restore(layer, *_):
        for weight, data in layer.as_read:
            weight.data = data

    for layer in model.modules():
        if any(True for _ in layer.parameters(recurse=False)):
            layer.register_forward_pre_hook(widen)
            layer.register_forward_hook(restore)


def top_tokens(model, tokenizer, question, device="cpu"):
    """A fingerprint's row for one question: its length in tokens and the most likely first tokens of the answer."""
    import torch

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([ids], device=device)).logits[0, -1].float().cpu()
    best = torch.topk(torch.log_softmax(logits, dim=-1), TOP)
    return {"question": question, "prompt_tokens": len(ids),
            "top": [[tokenizer.decode([int(i)]), round(float(v), 4)] for v, i in zip(best.values, best.indices)]}


def sha256_of_weights(folder):
    """{file: SHA-256} of every weight file in a folder."""
    files = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".safetensors"):
            digest = hashlib.sha256()
            with open(os.path.join(folder, name), "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 24), b""):
                    digest.update(chunk)
            files[name] = digest.hexdigest()
    return files


def make(args):
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    questions = json.load(open(args.questions, encoding="utf-8")) if args.questions else default_questions()
    mirror = mirror_of(args.mirror, args.name or args.weights) if args.mirror else None
    if mirror and not args.revision:
        raise SystemExit("--mirror needs --revision, the commit of the weights the mirror copies")
    # With a mirror, the weights come from it: the same files the credited revision holds.
    weights, revision = ((mirror["repo"], mirror["revision"]) if mirror and not os.path.isdir(args.weights)
                         else (args.weights, args.revision))
    source = {"revision": revision} if revision and not os.path.isdir(weights) else {}
    tokenizer = AutoTokenizer.from_pretrained(weights, **source)
    config = AutoConfig.from_pretrained(weights, **source)
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    model = getattr(transformers, config.architectures[0]).from_pretrained(
        weights, dtype=torch.bfloat16 if (args.half or device == "cuda") else torch.float32, **source)
    model.to(device)
    model.eval()
    started = time.time()
    rows = [top_tokens(model, tokenizer, question, device) for question in questions]
    folder = weights
    if not os.path.isdir(folder):
        from huggingface_hub import snapshot_download
        folder = snapshot_download(weights, revision=revision or None, allow_patterns=["*.safetensors"])
    files = sha256_of_weights(folder)
    fingerprint = {"kind": "chat-first-token", "model": args.model, "weights": args.name or args.weights,
                   "revision": args.revision, **({"mirror": mirror} if mirror else {}),
                   "weight_files_sha256": files, "system": SYSTEM,
                   "made_with": "plain transformers code on %s" % device,
                   "limits": dict({"typical_gap": args.limit_gap, "first_token": 0.8},
                                  **({"tail_gap": args.tail_gap} if args.tail_gap is not None else {})),
                   "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": rows}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(fingerprint, handle, ensure_ascii=False, indent=0)
    print("fingerprint of %d questions written in %.0f s" % (len(rows), time.time() - started))


def default_questions():
    """The questions of an existing chat fingerprint, so a fingerprint made again asks exactly what ours asked."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fingerprints")
    for name in sorted(os.listdir(here)):
        if name.endswith(".json"):
            with open(os.path.join(here, name), encoding="utf-8") as handle:
                data = json.load(handle)
            if data.get("kind", "chat-first-token") == "chat-first-token":
                return [row["question"] for row in data["rows"]]
    raise SystemExit("no fingerprint to take the questions from; pass --questions <file.json>")


def again(args):
    """Make the published fingerprint of --model again from the public weights it names. 0 when the two match."""
    import check_model
    import check_transcription

    path = os.path.join(check_model.FINGERPRINTS, args.model + ".json")
    with open(path, encoding="utf-8") as handle:
        ours = json.load(handle)
    kind = ours.get("kind", "chat-first-token")
    if kind not in ("chat-first-token", check_transcription.KIND):
        raise SystemExit("%s is a fingerprint of kind %s: README.md says how to make one again" % (args.model, kind))

    import torch
    import transformers
    from huggingface_hub import snapshot_download

    folder = snapshot_download(ours["weights"], revision=ours["revision"],
                               allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    if sha256_of_weights(folder) != ours["weight_files_sha256"]:
        raise SystemExit("%s at %s does not hold the weight files the fingerprint names" % (ours["weights"], ours["revision"]))
    print("weights: %s at %s, the files the fingerprint names" % (ours["weights"], ours["revision"]), flush=True)
    started = time.time()
    if kind == "chat-first-token":
        config = transformers.AutoConfig.from_pretrained(folder)
        tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
        model = getattr(transformers, config.architectures[0]).from_pretrained(folder, dtype="auto").eval()
        one_layer_at_a_time(model)
        answers = []
        for row in ours["rows"]:
            answers.append(top_tokens(model, tokenizer, row["question"]))
            print("  %d of %d questions, %.0f s" % (len(answers), len(ours["rows"]), time.time() - started), flush=True)
        verdict = check_model.score(ours["rows"], [(row["top"], row["prompt_tokens"]) for row in answers], ours["limits"])
        said = "the same most likely first token on %d of %d questions (needs %d), typical gap %.3f (limit %.2f)" % (
            verdict["same_first"], verdict["questions"], verdict["needs"], verdict["typical_gap"], verdict["limit"])
    else:
        clips = [os.path.join(check_model.FINGERPRINTS, clip["file"]) for clip in ours["clips"]]
        if [check_transcription.sha256_of(clip) for clip in clips] != [clip["sha256"] for clip in ours["clips"]]:
            raise SystemExit("a clip here is not the one the fingerprint names")
        answers = check_transcription.reference(folder, clips)
        verdict = check_transcription.verdict(ours, [dict(row, languages=dict(row["languages"])) for row in answers])
        said = "the same transcript on %d of %d clips, typical gaps %.4f and %.4f" % (
            verdict["same_transcript"], verdict["clips"], verdict["language_gap"], verdict["logprob_gap"])
    print("%s, made again in %.0f s: %s, %s" % (args.model, time.time() - started, verdict["result"], said))
    matches = verdict["result"] == "matches"
    if args.result:
        with open(args.result, "w", encoding="utf-8", newline="\n") as handle:
            json.dump({"version": 1, "model": args.model, "matches": matches, "compared": said, "weights": ours["weights"],
                       "revision": ours["revision"], "weight_files_sha256": ours["weight_files_sha256"],
                       "made_with": "transformers %s, torch %s, float32 on the CPU" % (transformers.__version__,
                                                                                      torch.__version__)}, handle)
    return 0 if matches else 1


def compare(args):
    """How close two fingerprints of the same questions are, scored exactly as check_model.py scores a live model:
    the second file's numbers are read as if the API had returned them."""
    import check_model

    first = json.load(open(args.first, encoding="utf-8"))
    second = json.load(open(args.second, encoding="utf-8"))
    rows = dict((row["question"], row) for row in second["rows"])
    if [row["question"] for row in first["rows"]] != [row["question"] for row in second["rows"]]:
        raise SystemExit("the two fingerprints do not ask the same questions in the same order")
    answers = [(rows[row["question"]]["top"], rows[row["question"]]["prompt_tokens"]) for row in first["rows"]]
    verdict = check_model.score(first["rows"], answers, first.get("limits") or {})
    print("%s against %s: %s" % (args.second, args.first, verdict["result"]))
    print("same most likely first token: %d of %d questions" % (verdict["same_first"], verdict["questions"]))
    print("typical gap between the log-probabilities: %.3f" % verdict["typical_gap"])
    if verdict["tail_gap"] is not None:
        print("typical gap among the other alternatives: %.3f" % verdict["tail_gap"])
    print("prompt lengths differ by: %s" % verdict["offsets"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="make a fingerprint from public weights")
    m.add_argument("--weights", required=True, help="a local folder or a Hugging Face repository")
    m.add_argument("--revision", default="", help="the repository commit the fingerprint is made from")
    m.add_argument("--model", required=True, help="the model ID on EmpirioLabs AI")
    m.add_argument("--name", default="", help="the public repository name to record, when --weights is a folder")
    m.add_argument("--mirror", default="", help="make it from this public copy of the same files and record it: "
                                                "empiriolabsai/<name>@<commit>")
    m.add_argument("--out", required=True)
    m.add_argument("--questions", default="", help="a JSON list of questions (default: the questions of our fingerprints)")
    m.add_argument("--half", action="store_true", help="run in bfloat16 (always on a GPU)")
    m.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    m.add_argument("--limit-gap", type=float, default=0.15, help="twice the gap between two honest runs, at least 0.15")
    m.add_argument("--tail-gap", type=float, default=None,
                   help="a limit on the other alternatives, for a model whose answers are near-certain")
    a = sub.add_parser("again", help="make a published fingerprint again from the weights it names, and compare the two")
    a.add_argument("--model", required=True, help="the model ID on EmpirioLabs AI")
    a.add_argument("--result", default="", help="also write what came out to this file, as JSON")
    c = sub.add_parser("compare", help="compare two fingerprints of the same questions")
    c.add_argument("first")
    c.add_argument("second")
    args = parser.parse_args(argv)
    return {"make": make, "again": again, "compare": compare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
