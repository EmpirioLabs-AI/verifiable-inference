"""Offline tests of making a published fingerprint again (make_fingerprint.py again) and of the workflow that has GitHub do
it and sign that it matches. Nothing is downloaded and no model runs: the packages it needs are stand-ins here.
Run with: python -m unittest discover -s tests"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_model  # noqa: E402
import check_transcription  # noqa: E402
import make_fingerprint  # noqa: E402

CHAT, SPEECH = "qwen3-5-4b", "whisper-large-v3-turbo"
# The version of each file that GitHub made again. A file that changes fails here: run .github/workflows/made-again.yml
# for it once it is on main, then change its line.
MADE_AGAIN = {
    "qwen3-5-4b": "b8949e1c5c14ab57f984c6c8a4ea9dafe76479c93df5281c4ae71f2654dbe2c6",
    "qwen3-5-9b": "06ed77d62e251e8a18d3ec27b3615634e1d6a54553547a3f43abd66a7ed0271b",
    "whisper-large-v3-turbo": "36240e092ec5cd605ced815c5fa423659f2c480eb16e202484604b76c8cf9940",
}


def text_of(*name):
    """A file as git stores it, whatever line endings a checkout gave it."""
    with open(os.path.join(ROOT, *name), encoding="utf-8") as handle:
        return handle.read()


def published(model):
    return json.loads(text_of("fingerprints", model + ".json"))


class Model:
    def eval(self):
        return self


class Again(unittest.TestCase):
    """`again` with stand-ins for the packages: what the weights answer is given by each test."""

    def again(self, ours, answers, files=None):
        """(the exit status or what it stopped with, what it printed, the result it wrote or None, what it downloaded)"""
        asked, printed = [], io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            fingerprints, weights = os.path.join(folder, "fingerprints"), os.path.join(folder, "weights")
            os.makedirs(fingerprints)
            os.makedirs(weights)
            for name, content in (files or {"model.safetensors": b"weights"}).items():
                with open(os.path.join(weights, name), "wb") as handle:
                    handle.write(content)
            with open(os.path.join(fingerprints, ours["model"] + ".json"), "w", encoding="utf-8") as handle:
                json.dump(ours, handle)
            for clip in ours.get("clips", []):
                os.makedirs(os.path.dirname(os.path.join(fingerprints, clip["file"])), exist_ok=True)
                with open(os.path.join(ROOT, "fingerprints", clip["file"]), "rb") as source, \
                        open(os.path.join(fingerprints, clip["file"]), "wb") as copy:
                    copy.write(source.read())
            loads = types.SimpleNamespace(from_pretrained=lambda *_, **__: Model())
            config = types.SimpleNamespace(from_pretrained=lambda *_, **__: types.SimpleNamespace(architectures=["Net"]))
            packages = {
                "torch": types.SimpleNamespace(__version__="2"),
                "transformers": types.SimpleNamespace(__version__="5", AutoConfig=config, AutoTokenizer=loads, Net=loads),
                "huggingface_hub": types.SimpleNamespace(
                    snapshot_download=lambda *args, **kwargs: asked.append((args, kwargs)) or weights)}
            result = os.path.join(folder, "result.json")
            rows = iter(answers)
            with mock.patch.dict(sys.modules, packages), contextlib.redirect_stdout(printed), \
                    mock.patch.object(check_model, "FINGERPRINTS", fingerprints), \
                    mock.patch.object(make_fingerprint, "one_layer_at_a_time", lambda _: None), \
                    mock.patch.object(make_fingerprint, "top_tokens", lambda *_: next(rows)), \
                    mock.patch.object(check_transcription, "reference", lambda *_: answers):
                try:
                    status = make_fingerprint.again(argparse.Namespace(model=ours["model"], result=result))
                except SystemExit as stopped:
                    status = str(stopped)
            wrote = None
            if os.path.exists(result):
                with open(result, encoding="utf-8") as handle:
                    wrote = json.load(handle)
        return status, printed.getvalue(), wrote, asked

    def ours(self, model):
        return dict(published(model), weight_files_sha256={"model.safetensors": hashlib.sha256(b"weights").hexdigest()})

    def test_the_same_numbers_match_and_the_result_says_from_which_weights(self):
        for model, rows, said in ((CHAT, "rows", "the same most likely first token on 50 of 50 questions (needs 40), "
                                                 "typical gap 0.000 (limit 0.15)"),
                                  (SPEECH, "clips", "the same transcript on 12 of 12 clips, typical gaps 0.0000 and 0.0000")):
            ours = self.ours(model)
            status, printed, result, asked = self.again(ours, ours[rows])
            self.assertEqual(status, 0)
            self.assertRegex(printed, r"%s, made again in \d+ s: matches, " % re.escape(model))
            self.assertEqual(result, {
                "version": 1, "model": model, "matches": True, "compared": said, "weights": ours["weights"],
                "revision": ours["revision"], "weight_files_sha256": ours["weight_files_sha256"],
                "made_with": "transformers 5, torch 2, float32 on the CPU"})
            self.assertEqual([(args, kwargs["revision"]) for args, kwargs in asked], [((ours["weights"],), ours["revision"])])
            # Never code or a pickle from a repository.
            self.assertEqual(asked[0][1]["allow_patterns"], ["*.json", "*.jinja", "*.txt", "*.safetensors"])

    def test_other_numbers_do_not_match_and_fail(self):
        chat, speech = self.ours(CHAT), self.ours(SPEECH)
        other = [dict(row, top=[[token, value - 0.4] for token, value in row["top"]]) for row in chat["rows"]]
        status, printed, result, _ = self.again(chat, other)
        self.assertEqual((status, result["matches"]), (1, False))
        self.assertIn("DOES NOT MATCH", printed)
        status, _, result, _ = self.again(speech, [dict(clip, tokens=clip["tokens"][:-1]) for clip in speech["clips"]])
        self.assertEqual((status, result["matches"]), (1, False))
        self.assertIn("the same transcript on 0 of 12 clips", result["compared"])

    def test_other_weights_are_refused_before_anything_runs(self):
        ours = self.ours(CHAT)
        for files in ({"model.safetensors": b"other"}, {"model.safetensors": b"weights", "more.safetensors": b""}):
            status, _, result, _ = self.again(ours, [], files)
            self.assertIn("does not hold the weight files the fingerprint names", status)
            self.assertIsNone(result)

    def test_a_clip_that_is_not_the_published_one_is_refused(self):
        ours = self.ours(SPEECH)
        ours["clips"][3] = dict(ours["clips"][3], sha256="0" * 64)
        status, _, result, _ = self.again(ours, ours["clips"])
        self.assertIn("a clip here is not the one the fingerprint names", status)
        self.assertIsNone(result)

    def test_a_kind_it_cannot_make_is_refused_before_a_download(self):
        status, _, result, asked = self.again(dict(self.ours(CHAT), kind="image"), [])
        self.assertIn("is a fingerprint of kind image", status)
        self.assertEqual((result, asked), (None, []))


class Weight:
    """A stand-in for a layer's weight: its numbers as they were read, or widened."""
    def __init__(self, data):
        self.data = data


class Numbers(str):
    def float(self):
        return Numbers(self + " in float32")


class Layer:
    def __init__(self, *weights):
        self.weights, self.before, self.after = [Weight(Numbers(one)) for one in weights], None, None

    def parameters(self, recurse=True):
        assert recurse is False
        return iter(self.weights)

    def register_forward_pre_hook(self, hook):
        self.before = hook

    def register_forward_hook(self, hook):
        self.after = hook


class OneLayer(unittest.TestCase):
    def test_a_layer_is_widened_while_it_runs_and_only_then(self):
        layers = [Layer(), Layer("a", "b"), Layer("c")]
        make_fingerprint.one_layer_at_a_time(types.SimpleNamespace(modules=lambda: iter(layers)))
        self.assertEqual((layers[0].before, layers[0].after), (None, None))
        layer = layers[1]
        for _ in range(2):   # the second question too
            layer.before(layer, ("input",))
            self.assertEqual([one.data for one in layer.weights], ["a in float32", "b in float32"])
            self.assertEqual([one.data for one in layers[2].weights], ["c"])
            self.assertIsNone(layer.after(layer, ("input",), "output"))
            self.assertEqual([one.data for one in layer.weights], ["a", "b"])


class MadeAgain(unittest.TestCase):
    def test_each_file_github_made_again_is_still_that_file(self):
        for model, digest in MADE_AGAIN.items():
            here = hashlib.sha256(text_of("fingerprints", model + ".json").encode("utf-8")).hexdigest()
            self.assertEqual(here, digest, "%s changed: run made-again.yml for it, then change its line here" % model)
            self.assertIn(published(model)["kind"], ("chat-first-token", check_transcription.KIND))

    def test_the_readme_names_them_and_the_command_that_checks_the_signature(self):
        readme = text_of("README.md")
        part = readme[readme.index("**Made again by GitHub.**"):]
        part = part[:part.index("\n**")]
        self.assertEqual(sorted(re.findall(r"`([a-z0-9-]+)`", part.split("\n\n")[0])), sorted(MADE_AGAIN))
        self.assertIn("""gh attestation verify fingerprints/qwen3-5-9b.json --repo EmpirioLabs-AI/verifiable-inference \\
  --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/.github/workflows/made-again.yml@refs/heads/main" \\
  --predicate-type "https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1" \\
  --deny-self-hosted-runners
""", part)

    def test_every_package_is_one_version_held_to_its_hash(self):
        lines = text_of("scripts", "made-again-packages.txt").splitlines()
        packages = [line for line in lines if not line.startswith("#")]
        self.assertTrue(packages)
        for line in packages:
            self.assertRegex(line, r"^[a-z0-9-]+==[0-9][0-9a-z.+]* --hash=sha256:[0-9a-f]{64}$")

    @unittest.skipUnless(os.path.isdir(os.path.join(ROOT, ".github")), "a copy without the workflows")
    def test_the_workflow_signs_only_what_matched_and_keeps_the_packages_from_the_signature(self):
        workflow = text_of(".github", "workflows", "made-again.yml")
        names = re.split(r"(?m)^  (\w+):\n", workflow[workflow.index("\njobs:\n"):])
        jobs = dict(zip(names[1::2], names[2::2]))
        self.assertEqual(list(jobs), ["make", "sign"])
        self.assertEqual(re.findall(r"(?m)^          - (\S+)$", workflow[:workflow.index("\njobs:\n")]), sorted(MADE_AGAIN))
        self.assertNotIn("secrets.", workflow)
        self.assertIn("\npermissions: {}\n", workflow)
        self.assertNotIn("schedule:", workflow)
        self.assertNotIn("permissions:", jobs["make"])
        self.assertNotIn("uses:", jobs["make"])
        self.assertIn("github.ref == 'refs/heads/main'", jobs["make"])
        self.assertIn("--no-deps --only-binary :all: --require-hashes", jobs["make"])
        self.assertIn('make_fingerprint.py again --model "$MODEL" --result result.json\n', jobs["make"])
        self.assertNotIn("continue-on-error", workflow)
        self.assertNotIn("run:", jobs["sign"])
        self.assertIn("\n    needs: make\n", jobs["sign"])
        self.assertNotIn(" if:", jobs["sign"])   # it runs only when `make` ended well, which is when the two match
        for line in ("subject-name: fingerprints/${{ inputs.model }}.json", "subject-digest: sha256:${{ needs.make.outputs.sha256 }}",
                     "predicate-type: https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1",
                     "predicate: ${{ needs.make.outputs.result }}"):
            self.assertIn("\n          %s\n" % line, jobs["sign"] + "\n")
        daily = text_of(".github", "workflows", "daily-check.yml")
        self.assertEqual(re.findall(r"uses: (\S+)", workflow), sorted(set(re.findall(r"uses: (\S+)", daily))))


if __name__ == "__main__":
    unittest.main()
