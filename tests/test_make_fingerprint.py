"""Offline tests of making a published fingerprint again (make_fingerprint.py again), with other questions (new) or for the
first time (make), and of the workflows that have GitHub do it. Nothing is downloaded and no model runs: what the weights
answer is given by each test. tests/test_public_weights.py runs real ones. Run with: python -m unittest discover -s tests"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_answer  # noqa: E402
import check_model  # noqa: E402
import check_transcription  # noqa: E402
import make_fingerprint  # noqa: E402

CHAT, SPEECH = "qwen3-5-4b", "whisper-large-v3-turbo"


def text_of(*name):
    """A file as git stores it, whatever line endings a checkout gave it."""
    with open(os.path.join(ROOT, *name), encoding="utf-8") as handle:
        return handle.read()


def published(model):
    return json.loads(text_of("fingerprints", model + ".json"))


CHATS = [name[:-len(".json")] for name in sorted(os.listdir(os.path.join(ROOT, "fingerprints")))
         if name.endswith(".json") and published(name[:-len(".json")])["kind"] == "chat-first-token"]


class Refused(Exception):
    """A stand-in for what huggingface_hub raises: for good, or only for now (it does not give that status itself)."""

    def __init__(self, said, status=None):
        super().__init__(said)
        self.response = status and types.SimpleNamespace(status_code=status)


class Made(unittest.TestCase):
    """The commands with stand-ins for the packages: what the weights answer is given by each test."""
    PLAIN, WHOLE = ["*.json", "*.jinja", "*.txt"], ["*.json", "*.jinja", "*.txt", "model.safetensors"]

    def run_it(self, ours, answers=(), files=None, command="again", questions=None, gone=types.MappingProxyType({}), copy=(), added=None, **options):
        """(the exit status or what it stopped with, what it printed, the file it wrote or None, what it downloaded). `added` is what
        the repository of an adapter holds."""
        asked, printed = [], io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            fingerprints, weights = os.path.join(folder, "fingerprints"), os.path.join(folder, "weights")
            os.makedirs(fingerprints)
            os.makedirs(weights)
            for where, held in ((weights, files or {"model.safetensors": b"weights"}), (os.path.join(folder, "added"), added or {})):
                for name, content in held.items():
                    os.makedirs(os.path.dirname(os.path.join(where, name)), exist_ok=True)
                    with open(os.path.join(where, name), "wb") as handle:
                        handle.write(content)
            with open(os.path.join(fingerprints, ours["model"] + ".json"), "w", encoding="utf-8") as handle:
                json.dump(ours, handle)
            for clip in ours.get("clips", []):
                os.makedirs(os.path.dirname(os.path.join(fingerprints, clip["file"])), exist_ok=True)
                with open(os.path.join(ROOT, "fingerprints", clip["file"]), "rb") as source, \
                        open(os.path.join(fingerprints, clip["file"]), "wb") as target:
                    target.write(source.read())

            def download(repository, revision, allow_patterns):
                asked.append((repository, revision, allow_patterns))
                status, times = gone.get(repository, (None, 0))
                if sum(one[0] == repository for one in asked) <= times:
                    raise Refused("sk-secret", status)
                return weights if repository in (ours["weights"], ours.get("mirror", {}).get("repo")) else os.path.join(folder, "added")

            def media(where, asked_for, adapters):
                self.assertEqual((where, asked_for), (weights, ours))
                self.media.append([(os.path.relpath(path, folder).replace(os.sep, "/"), scale) for path, scale in adapters])
                return answers

            packages = {"torch": types.SimpleNamespace(__version__="2"), "transformers": types.SimpleNamespace(__version__="5"),
                        "huggingface_hub": types.SimpleNamespace(snapshot_download=download),
                        "public_weights": types.SimpleNamespace(Stored=lambda where, fewer_bits: types.SimpleNamespace(bits=4)),
                        "public_media": types.SimpleNamespace(again=media)}
            result, own = os.path.join(folder, "result.json"), ""
            if questions is not None:
                own = os.path.join(folder, "questions.json")
                with open(own, "w", encoding="utf-8") as handle:
                    json.dump(questions, handle)
            self.days, self.waited, self.media = [], [], []

            def first_tokens(where, ours, questions, day, fewer_bits=False):
                self.assertEqual((where, set(ours["chat"]) >= {"reasoning", "text"}), (weights, True))
                self.days.append(day)
                given = dict((row["question"], row) for row in (copy if fewer_bits else answers) if "question" in row)
                return [given.get(one, {"question": one, "prompt_tokens": 9, "top": [["a", -0.5]]}) for one in questions]

            args = dict(dict(model=ours["model"], result=result, out=result, questions=own, fewer_bits=False), **options)
            with mock.patch.dict(sys.modules, packages), contextlib.redirect_stdout(printed), \
                    mock.patch.object(check_model, "FINGERPRINTS", fingerprints), \
                    mock.patch.object(make_fingerprint, "first_tokens", first_tokens), \
                    mock.patch.object(make_fingerprint.time, "sleep", self.waited.append), \
                    mock.patch.object(check_transcription, "reference", lambda *_: answers):
                try:
                    status = getattr(make_fingerprint, command)(argparse.Namespace(**args))
                except SystemExit as stopped:
                    status = str(stopped)
            wrote = None
            if os.path.exists(result):
                with open(result, encoding="utf-8") as handle:
                    wrote = json.load(handle)
        return status, printed.getvalue(), wrote, asked

    def ours(self, model):
        return dict(published(model), weight_files_sha256={"model.safetensors": hashlib.sha256(b"weights").hexdigest()},
                    made_at="2026-11-24T08:00:00Z")   # never the day these tests run on

    def test_the_same_numbers_match_and_the_result_says_from_which_weights(self):
        for model, rows, said in ((CHAT, "rows", "the same most likely first token on 50 of 50 questions (needs 48), "
                                                 "average gap 0.0000 (limit 0.01)"),
                                  (SPEECH, "clips", "the same transcript on 12 of 12 clips, typical gaps 0.0000 and 0.0000")):
            ours = self.ours(model)
            status, printed, result, asked = self.run_it(ours, ours[rows])
            self.assertEqual(status, 0)
            self.assertRegex(printed, r"%s, made again in \d+ s: matches, " % re.escape(model))
            self.assertEqual(result, {
                "version": 1, "model": model, "matches": True, "compared": said, "weights": ours["weights"],
                "revision": ours["revision"], "weight_files_sha256": ours["weight_files_sha256"],
                "made_with": "transformers 5, torch 2, float32 on the CPU"})
            self.assertEqual(asked, [(ours["weights"], ours["revision"], self.WHOLE)], "never code or a pickle from a repository")
            self.assertEqual(self.days, [ours["made_at"][:10]] if model == CHAT else [])

    def test_other_numbers_do_not_match_and_fail(self):
        chat, speech = self.ours(CHAT), self.ours(SPEECH)
        # The second is what a live model may be off by, and too much for the same weights run again by the same code.
        for off, status in ((0.4, 1), (0.02, 1), (0.001, 0)):
            other = [dict(row, top=[[token, value - off] for token, value in row["top"]]) for row in chat["rows"]]
            said = self.run_it(chat, other)
            self.assertEqual((said[0], said[2]["matches"], "DOES NOT MATCH" in said[1]), (status, not status, bool(status)))
        status, _, result, _ = self.run_it(speech, [dict(clip, tokens=clip["tokens"][:-1]) for clip in speech["clips"]])
        self.assertEqual((status, result["matches"]), (1, False))
        self.assertIn("the same transcript on 0 of 12 clips", result["compared"])

    def test_the_limits_must_not_let_a_copy_in_fewer_bits_pass(self):
        ours = self.ours("qwen3-5-9b")
        off = lambda by: [dict(row, top=[[token, value - by] for token, value in row["top"]]) for row in ours["rows"]]
        # The second is what a live model may be off by, so such a copy would pass for it.
        for by, status, said in ((0.6, 0, "DOES NOT MATCH"), (0.2, 1, "matches"), (0.0, 1, "matches")):
            got, printed, result, _ = self.run_it(ours, ours["rows"], copy=off(by), fewer_bits=True)
            self.assertEqual((got, result["matches"], self.days), (status, not status, [ours["made_at"][:10]] * 2))
            self.assertIn("; a copy of the weights rounded to 4 bits, held to the limits of the fingerprint: %s, " % said, result["compared"])
            self.assertIn("average gap %.3f" % by, result["compared"])
            self.assertEqual("THESE LIMITS LET IT PASS" in printed, bool(status))
        # It is not tried where the numbers are others anyway, nor for a transcription model.
        self.assertEqual((self.run_it(ours, off(0.4), copy=off(0.6), fewer_bits=True)[0], len(self.days)), (1, 1))
        speech = self.ours(SPEECH)
        self.assertEqual((self.run_it(speech, speech["clips"], fewer_bits=True)[0], self.days), (0, []))

    def test_other_weights_are_refused_before_anything_runs(self):
        ours = self.ours(CHAT)
        for files in ({"model.safetensors": b"other"}, {"model.safetensors": b"weights", "more.safetensors": b""}):
            status, _, result, _ = self.run_it(ours, [], files)
            self.assertIn("does not hold the weight files the fingerprint names", status)
            self.assertIsNone(result)

    def test_a_picture_model_is_made_again_with_its_own_code_and_adapter_and_nothing_else(self):
        files = {"transformer/a.safetensors": b"weights", "vae/b.safetensors": b"more", "pipeline_own.py": b"code"}
        sums = dict((name, hashlib.sha256(content).hexdigest()) for name, content in files.items())
        ours = dict(published("moss-image-turbo"), weight_files_sha256=dict(list(sums.items())[:2]), code_sha256={"pipeline_own.py": sums["pipeline_own.py"]})
        adapter = ours["adapters"][0] = dict(ours["adapters"][0], sha256=hashlib.sha256(b"adapter").hexdigest(), scale=0.5)
        added = {adapter["file"]: b"adapter"}
        for result, status in (("matches", 0), ("DOES NOT MATCH", 1)):
            got, printed, wrote, asked = self.run_it(ours, ({"result": result}, "8 of 8 pictures"), files, added=added, fewer_bits=True)
            self.assertEqual((got, wrote["matches"], wrote["compared"], self.media), (status, not status, "8 of 8 pictures", [[("added/" + adapter["file"], 0.5)]]))
            self.assertIn("moss-image-turbo, made again in 0 s: %s, 8 of 8 pictures\n" % result, printed)
            self.assertEqual(asked, [(ours["weights"], ours["revision"], self.PLAIN + list(sums)), (adapter["weights"], adapter["revision"], [adapter["file"]])])
        for other, brought, said in ((dict(files, **{"pipeline_own.py": b"other"}), added, "the weight files"), (dict(files, **{"more.py": b""}), added, "the weight files"),
                                     (dict(files, **{"vae/b.safetensors": b"other"}), added, "the weight files"), (files, {adapter["file"]: b"other"}, "the adapter")):
            got, _, wrote, _ = self.run_it(ours, ({"result": "matches"}, ""), other, added=brought)
            self.assertEqual(("does not hold %s the fingerprint names" % said in got, wrote, self.media), (True, None, []))

    def test_a_clip_that_is_not_the_published_one_is_refused(self):
        ours = self.ours(SPEECH)
        ours["clips"][3] = dict(ours["clips"][3], sha256="0" * 64)
        status, _, result, _ = self.run_it(ours, ours["clips"])
        self.assertIn("a clip here is not the one the fingerprint names", status)
        self.assertIsNone(result)

    def test_the_mirror_stands_in_for_a_repository_that_no_longer_gives_its_files(self):
        ours = self.ours(CHAT)
        first, second = (ours["weights"], ours["revision"], self.WHOLE), (ours["mirror"]["repo"], ours["mirror"]["revision"], self.WHOLE)
        for status in (404, 403, 401, 429, None):
            gone = {ours["weights"]: (status, 99)}
            done, printed, result, asked = self.run_it(ours, ours["rows"], gone=gone)
            self.assertEqual((done, asked, result["weights"], "sk-secret" in printed), (0, [first, second], ours["weights"], False))
            self.assertIn("%s at %s: Refused\n" % first[:2], printed)
            done, _, result, _ = self.run_it(ours, ours["rows"], {"model.safetensors": b"other"}, gone=gone)
            self.assertEqual(("does not hold the weight files" in done, result), (True, None), "the mirror has to hold the same files")

    def test_a_download_that_is_turned_away_is_tried_again_for_a_while(self):
        ours = self.ours(CHAT)
        first, second = ours["weights"], ours["mirror"]["repo"]
        for gone, tried, waited in (
                ({first: (429, 2), second: (429, 1)}, [first, second] * 2, [60]),
                ({first: (429, 3), second: (None, 99)}, [first, second] * 3 + [first], [60, 120, 240]),
                ({first: (404, 99), second: (429, 2)}, [first, second, second, second], [60, 120])):
            done, _, _, asked = self.run_it(ours, ours["rows"], gone=gone)
            self.assertEqual((done, [one[0] for one in asked], self.waited), (0, tried, waited))
        for statuses, waited in (((404, 403), []), ((404, 429), [60, 120, 240, 480]), ((429, None), [60, 120, 240, 480])):
            with self.assertRaises(Refused):
                self.run_it(ours, ours["rows"], gone={first: (statuses[0], 99), second: (statuses[1], 99)})
            self.assertEqual(self.waited, waited)
        del ours["mirror"]
        with self.assertRaises(Refused):
            self.run_it(ours, ours["rows"], gone={first: (404, 99)})
        self.assertEqual(self.waited, [])

    def test_what_is_beside_the_weights_comes_without_them(self):
        ours, asked = self.ours(CHAT), []
        packages = {"huggingface_hub": types.SimpleNamespace(snapshot_download=lambda *args, **kwargs: asked.append((args, kwargs)))}
        with mock.patch.dict(sys.modules, packages):
            make_fingerprint.downloaded(ours, weights=False)
        self.assertEqual(asked, [((ours["weights"],), {"revision": ours["revision"], "allow_patterns": self.PLAIN})])

    def test_a_kind_it_cannot_make_is_refused_before_a_download(self):
        for ours, command, said in ((published("svi-2-0-pro"), "again", "is a fingerprint of kind video"),
                                    (published("glm-tts"), "again", "is a fingerprint of kind audio"),
                                    (self.ours(SPEECH), "new", "only a chat model is asked other questions")):
            status, _, result, asked = self.run_it(ours, [], command=command)
            self.assertIn(said, status)
            self.assertEqual((result, asked), (None, []))

    def test_one_made_for_the_first_time_can_be_made_again(self):
        ours = self.ours(CHAT)
        questions = [row["question"] for row in ours["rows"]]
        limits = dict((name, ours["limits"][name]) for name in ("average_gap", "first_token", "tail_gap"))   # the others are set by hand
        first = dict(weights=ours["weights"], revision=ours["revision"], name="", mirror="%(repo)s@%(revision)s" % ours["mirror"], chat=CHAT,
                     limit_gap=limits["average_gap"], limit_first=limits["first_token"], tail_gap=limits["tail_gap"])
        _, _, made, asked = self.run_it(ours, ours["rows"], command="make", **first)
        self.assertEqual(asked, [(ours["mirror"]["repo"], ours["mirror"]["revision"], self.PLAIN + ["*.safetensors"])], "from the copy it is told to take")
        self.assertEqual({k: v for k, v in made.items() if k not in ("made_at", "made_with")},
                         {k: v for k, v in dict(ours, limits=limits).items() if k not in ("made_at", "made_with")})
        self.assertEqual((made["made_with"], self.days), (make_fingerprint.MADE_WITH, [made["made_at"][:10]]))
        self.assertEqual(self.run_it(made, made["rows"])[0], 0)
        self.assertEqual([row["question"] for row in made["rows"]], questions, "the same questions as every other chat model's")
        _, _, made, _ = self.run_it(ours, command="make", questions=["Mine?"], **dict(
            first, mirror="", limit_gap=0.3, limit_first=0.9, tail_gap=0.7))
        self.assertEqual((made["limits"], [row["question"] for row in made["rows"]], "mirror" in made),
                         ({"average_gap": 0.3, "first_token": 0.9, "tail_gap": 0.7}, ["Mine?"], False))
        self.assertEqual(self.run_it(ours, command="make", **dict(first, mirror=""))[3], [(ours["weights"], ours["revision"], self.PLAIN + ["*.safetensors"])])
        for mirror, name in (("someone/else@" + "a" * 40, ""), ("empiriolabsai/x", ""), (ours["weights"] + "@" + "a" * 40, ""),
                             ("empiriolabsai/x@" + "a" * 40, "empiriolabsai/x")):   # the weights themselves are no copy of them
            status, _, made, asked = self.run_it(ours, command="make", **dict(first, mirror=mirror, name=name))
            self.assertEqual((status[:8], made, asked), ("--mirror", None, []))

    def test_a_fingerprint_with_new_questions_is_the_published_one_with_other_rows(self):
        ours, others = self.ours(CHAT), ("rows", "made_at")
        for questions in (None, ["Mine?", "And \u00fc?"]):
            status, printed, made, asked = self.run_it(ours, [], command="new", questions=questions)
            self.assertIsNone(status)
            self.assertEqual({k: v for k, v in made.items() if k not in others}, {k: v for k, v in ours.items() if k not in others})
            self.assertGreater(made["made_at"], ours["made_at"])
            self.assertEqual(asked, [(ours["weights"], ours["revision"], self.WHOLE)])
            self.assertEqual(self.days, [made["made_at"][:10]])
            said = [row["question"] for row in made["rows"]]
            self.assertEqual(said if questions else len(set(said)), questions or make_fingerprint.NEW_QUESTIONS)
            self.assertEqual([one for one in said if one in printed], [])
        for questions in ([], "Mine?", {"a": 1}, [1], ["Mine?", None]):
            status, _, made, asked = self.run_it(ours, [], command="new", questions=questions)
            self.assertEqual((status, made, asked), ("--questions is a JSON list of questions", None, []))
        status, _, made, _ = self.run_it(ours, [], {"model.safetensors": b"other"}, command="new")
        self.assertIn("does not hold the weight files the fingerprint names", status)
        self.assertIsNone(made)

    def test_new_questions_are_drawn_anew_each_time(self):
        first, second = make_fingerprint.new_questions(), make_fingerprint.new_questions()
        self.assertEqual((len(set(first)), set(first) & set(second)), (make_fingerprint.NEW_QUESTIONS, set()))
        for question in first + second:
            self.assertRegex(question, r"^It is \d+:\d\d on a \w+day in \w+\. Who [^{}:]+: an? \w+, an? \w+, an? \w+ or an? \w+\? "
                                       r"Answer with the single word only\.$")
            self.assertNotRegex(question, r"\b[Aa] [aeiou]|\b[Aa]n [^aeiou]")
            people = re.findall(r"\w+", re.sub(r"\b(an?|or)\b", "", question[question.index(":", 12):question.index("?")]))
            self.assertEqual((len(people), len(set(people))), (4, 4), question)
        like = [re.compile(re.sub(r"\{\w+\}", "[^:]+", form.replace(" a ", " an? ")) + ":") for form in make_fingerprint.FORMS]
        self.assertEqual([sum(bool(one.search(question)) for question in first) for one in like], [10] * 5)
        for form in make_fingerprint.FORMS:   # how many questions a form can give, whatever moment it starts with
            many, slots = 1, re.findall(r"\{(\w+)\}", form + make_fingerprint.CHOICE)
            for n, kind in enumerate(slots):
                many *= len(make_fingerprint.WORDS[kind]) - slots[:n].count(kind)
            self.assertGreater(many, 10 ** 9, form)
        self.assertEqual([kind for kind, words in make_fingerprint.WORDS.items() if len(set(words)) != len(words)], [])


class MadeAgain(unittest.TestCase):
    def part(self, title):
        readme = text_of("README.md")
        part = readme[readme.index("**%s.**" % title):]
        return part[:part.index("\n**")]

    def test_the_readme_has_the_commands_that_check_the_signature_and_do_it_yourself(self):
        part = self.part("Made again by GitHub")
        self.assertIn("""gh attestation verify fingerprints/qwen3-5-9b.json --repo EmpirioLabs-AI/verifiable-inference \\
  --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/.github/workflows/made-again.yml@refs/heads/main" \\
  --predicate-type "https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1" \\
  --deny-self-hosted-runners
""", part)
        self.assertIn("`python make_fingerprint.py again --model qwen3-5-9b`", part)

    def test_the_readme_says_what_the_check_of_any_answer_needs(self):
        part = self.part("Any answer you have")
        (command,) = [line.split()[1:] for line in part.splitlines() if line.startswith("python ")]
        self.assertEqual(command, ["check_answer.py", "--request", "request.json", "--response", "response.json"])
        for said in ("needs %d of them" % check_answer.ENOUGH, "hold %.0f%% of the chances" % (100 * check_answer.FOREIGN)):
            self.assertIn(said, part)
        # Its table, by the limits in the files: what is said of a model itself is inside, and what is said of others is not.
        rows = [[cell.strip(" `") for cell in line.strip("|").split("|")] for line in part.splitlines() if line.startswith("| `")]
        self.assertEqual([row[0] for row in rows], CHATS)
        for model, own, others, numbers, copy in rows:
            with self.subTest(model):
                limits = published(model)["limits"]
                gap, foreign = limits.get("answer_gap", check_answer.LIMIT), 100 * limits.get("foreign_tokens", check_answer.FEW)
                its, theirs = ([float(one.rstrip("%")) for one in said.split(", ")] for said in (own, others))
                self.assertTrue(its[0] < gap and its[1] < foreign, own)
                self.assertTrue(theirs[0] > gap or theirs[1] > foreign, others)
                if "probability_gap" in limits:
                    self.assertTrue(float(numbers) < 100 * limits["probability_gap"] < float(copy), (numbers, copy))
                else:
                    self.assertEqual((numbers, copy), ("not given", "not given"))

    def test_the_list_names_the_files_that_a_commit_has_otherwise(self):
        def git(*said):
            return subprocess.run(["git", "-C", folder, "-c", "user.name=x", "-c", "user.email=x@example.org", "-c", "core.autocrlf=false", *said],
                                  capture_output=True, text=True, check=True).stdout.strip()

        def listed(*said):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed), mock.patch.object(check_model, "FINGERPRINTS", folder):
                make_fingerprint.main(["list", *said])
            return json.loads(printed.getvalue())

        def write(name, kind, revision):
            with open(os.path.join(folder, name + ".json"), "w", encoding="utf-8") as handle:
                json.dump({"kind": kind, "revision": revision}, handle)
        outside = dict((name, value) for name, value in os.environ.items() if not name.startswith("GIT_"))   # a git hook sets these
        with mock.patch.dict(os.environ, outside, clear=True), tempfile.TemporaryDirectory() as folder:
            git("init", "-q")
            for name, kind in (("a", "chat-first-token"), ("b", "chat-first-token"), ("c", "transcription"), ("d", "video")):
                write(name, kind, 1)
            git("add", ".")
            git("commit", "-q", "-m", "one")
            first = git("rev-parse", "HEAD")
            self.assertEqual((listed(), listed("--changed-since", first)), (["a", "b", "c"], []))
            write("b", "chat-first-token", 2)
            write("d", "video", 2)
            write("e", "chat-first-token", 1)
            git("add", ".")
            git("commit", "-q", "-m", "two")
            self.assertEqual((listed("--changed-since", first), listed("--changed-since", "HEAD")), (["b", "e"], []))
            self.assertEqual(listed("--changed-since", "0" * 40), ["a", "b", "c", "e"], "every one where nothing is known of that commit")

    def test_github_makes_every_fingerprint_again_but_these(self):
        """A new one is made again by itself. One that cannot be is added here with the reason, and to the README."""
        terms, served, hours = "terms to accept before a download", "made from the model as served", "hours for a clip without a graphics card"
        left_out = {"aplomb-1": terms, "stable-audio-3-medium": terms, "glm-tts": served, "minimax-music-3": served, "soulx-podcast": served,
                    "hunyuan-video-1-5": hours, "moss-video-and-audio": hours, "svi-2-0-pro": hours, "trellis-2-4b": "nothing without a graphics card"}
        every = {name[:-len(".json")] for name in os.listdir(os.path.join(ROOT, "fingerprints")) if name.endswith(".json")}
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            make_fingerprint.main(["list"])
        again = json.loads(printed.getvalue())
        self.assertEqual((again, every - set(again)), (sorted(again), set(left_out)))
        done, rest = self.part("Made again by GitHub").split("GitHub doesn't make the other files again.")
        for model in every - set(CHATS):
            self.assertEqual(("`%s`" % model in done, "`%s`" % model in rest), (model in again, model in left_out), model)
        self.assertEqual({model for model in every if published(model).get("made_with") == "the model as served"},
                         {model for model, why in left_out.items() if why == served})

    def test_every_package_is_one_version_held_to_its_hash(self):
        found = []
        for name in ("made-again-packages.txt", "made-again-packages-media.txt"):
            packages = [line for line in text_of("scripts", name).splitlines() if not line.startswith("#")]
            self.assertTrue(packages)
            for line in packages:
                self.assertRegex(line, r"^[a-z0-9-]+==[0-9][0-9a-z.+]* --hash=sha256:[0-9a-f]{64}$")
            found += [line.split("==")[0] for line in packages]
        self.assertEqual(len(found), len(set(found)), "a package is in one of the two lists")


@unittest.skipUnless(os.path.isdir(os.path.join(ROOT, ".github")), "a copy without the workflows")
class Workflows(unittest.TestCase):
    def setUp(self):
        self.text = dict((name, text_of(".github", "workflows", name + ".yml")) for name in ("made-again", "new-fingerprints", "daily-check"))
        self.jobs = {}
        for name, workflow in self.text.items():
            parts = re.split(r"(?m)^  (\w+):\n", workflow[workflow.index("\njobs:\n"):])
            self.jobs[name] = dict(zip(parts[1::2], parts[2::2]))

    def test_github_signs_only_what_matched_and_keeps_the_packages_from_the_signature(self):
        workflow, jobs = self.text["made-again"], self.jobs["made-again"]
        self.assertEqual(list(jobs), ["make", "sign"])
        self.assertNotIn("secrets", workflow)
        self.assertIn("\npermissions: {}\n", workflow)
        self.assertNotIn("schedule:", workflow)
        self.assertNotIn("permissions:", jobs["make"])
        self.assertNotIn("uses:", jobs["make"])
        self.assertEqual(re.findall(r" if: (.+)", jobs["make"]), ["github.ref == 'refs/heads/main'"])
        self.assertEqual(jobs["make"].count("pip\" install"), jobs["make"].count("--no-deps --only-binary :all: --require-hashes"))
        self.assertIn("""
        run: |
          case "$(jq -r .kind "fingerprints/$MODEL.json")" in
            image | audio | ocr)
              "$RUNNER_TEMP/packages/bin/pip" install --quiet --no-deps --only-binary :all: --require-hashes \\
                --extra-index-url https://download.pytorch.org/whl/cpu -r scripts/made-again-packages-media.txt ;;
          esac
""", jobs["make"])
        self.assertIn('make_fingerprint.py again --model "$MODEL" --fewer-bits --result result.json\n', jobs["make"])
        self.assertNotIn("continue-on-error", workflow)
        self.assertNotIn("run:", jobs["sign"])
        self.assertIn("\n    needs: make\n", jobs["sign"])
        # It runs only when `make` ended well, which is when the two match and the copy in fewer bits does not. A fork makes
        # one too, and signs nothing.
        self.assertEqual(re.findall(r" if: (.+)", jobs["sign"]), ["github.repository == 'EmpirioLabs-AI/verifiable-inference'"])
        for line in ("subject-name: fingerprints/${{ inputs.model }}.json", "subject-digest: sha256:${{ needs.make.outputs.sha256 }}",
                     "predicate-type: https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1",
                     "predicate: ${{ needs.make.outputs.result }}"):
            self.assertIn("\n          %s\n" % line, jobs["sign"] + "\n")
        self.assertEqual(re.findall(r"uses: (\S+)", workflow), sorted(set(re.findall(r"uses: (\S+)", self.text["daily-check"]))))

    def test_every_fingerprint_that_is_added_or_changed_is_made_again_without_anybody_asking(self):
        workflow, jobs = self.text["new-fingerprints"], self.jobs["new-fingerprints"]
        self.assertIn("\non:\n  push:\n    branches: [main]\n    paths: ['fingerprints/*.json']\n", workflow)
        self.assertIn("\npermissions: {}\n", workflow)
        self.assertEqual((list(jobs), "secrets" in workflow, "continue-on-error" in workflow), (["which", "again"], False, False))
        self.assertIn('models=$(python3 make_fingerprint.py list --changed-since "$BEFORE")\n', jobs["which"])
        self.assertNotIn("permissions:", jobs["which"])
        self.assertEqual(re.findall(r"uses: (\S+)", workflow), ["./.github/workflows/made-again.yml"])
        self.assertIn("        model: ${{ fromJSON(needs.which.outputs.models) }}\n", jobs["again"])
        self.assertIn("    with:\n      model: ${{ matrix.model }}\n", jobs["again"] + "\n")
        for text in ("workflow_call:", "workflow_dispatch:"):
            self.assertIn("\n  %s\n    inputs:\n      model:\n" % text, self.text["made-again"])

    def test_the_daily_check_keeps_the_names_of_those_that_were(self):
        step = self.jobs["daily-check"]["together"]
        self.assertIn("""
          : > made-again.txt
          models=$(python3 make_fingerprint.py list)
          for model in $(jq -r '.[]' <<< "$models"); do
            for wait in 10 30 0; do
              if gh attestation verify "fingerprints/$model.json" --repo EmpirioLabs-AI/verifiable-inference --deny-self-hosted-runners \\
                --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/.github/workflows/made-again.yml@refs/heads/main" \\
                --predicate-type "https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1"; then
                echo "$model" >> made-again.txt
                break
              fi
              sleep "$wait"
            done
          done
""", step)
        self.assertLess(step.index("made-again.txt"), step.index("daily_check.py add"))

    def test_the_daily_jobs_that_run_public_weights_hold_nothing_and_are_not_told_the_live_answers(self):
        again, jobs = self.text["made-again"], self.jobs["daily-check"]
        for word in ("secrets.", "permissions:", "uses:", "environment:", "continue-on-error"):
            self.assertNotIn(word, jobs["new"])
        self.assertEqual(set(re.findall(r"needs\.([\w.]+)", jobs["new"])), {"parts.outputs.parts"})
        install = again[again.index("      - name: Install the packages\n"):again.index("      - name: Install what pictures")]
        self.assertIn(install, jobs["new"])
        self.assertIn("""
        env:
          PART: ${{ toJSON(fromJSON(needs.parts.outputs.parts).parts[matrix.model]) }}
          NUMBER: ${{ strategy.job-index }}
        run: |
          printf %s "$PART" > part.json
          for wait in 60 0; do
            "$RUNNER_TEMP/packages/bin/python" daily_check.py work-out --part part.json --to worked-out.json && break
            sleep "$wait"
          done
          made=$(cat worked-out.json)
          echo "new$NUMBER=$made" >> "$GITHUB_OUTPUT"
""", jobs["new"])
        self.assertIn("""
          python3 daily_check.py parts --result result.json --to parts.json
          echo "parts=$(cat parts.json)" >> "$GITHUB_OUTPUT"
""", jobs["parts"] + "\n")
        self.assertIn("\n          python3 daily_check.py run --result result.json\n", jobs["check"])

    def test_every_chat_model_has_a_server_of_its_own_every_day(self):
        jobs = self.jobs["daily-check"]
        self.assertIn("""
    strategy:
      fail-fast: false
      matrix:
        model: ${{ fromJSON(needs.parts.outputs.parts).models }}
""", jobs["new"])
        outputs = re.findall(r"(?m)^      new(\d+): \$\{\{ steps\.make\.outputs\.new(\d+) \}\}$", jobs["new"])
        self.assertEqual(outputs, [(str(number), str(number)) for number in range(len(outputs))])
        self.assertLessEqual(max(8, len(CHATS)), len(outputs), "add outputs to the job, one for each chat model")
        self.assertIn("          NEW: ${{ toJSON(needs.new.outputs) }}\n", jobs["together"])
        self.assertIn("""
          printf %s "$NEW" > worked-out.json
          python3 daily_check.py add --result result.json --worked-out worked-out.json --made-again made-again.txt --to whole.json
""", jobs["together"])


if __name__ == "__main__":
    unittest.main()
