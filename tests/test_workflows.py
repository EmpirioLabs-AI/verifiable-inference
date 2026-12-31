"""Offline tests of the two workflows that run a program of this repository every day and have GitHub sign the result:
what they sign is what the README checks, no action ever gets a secret, and a program uses no file whose changes
`report` would not name. Run with: python -m unittest discover -s tests"""
import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_receipt as rc  # noqa: E402
import daily_check  # noqa: E402
import privacy_test  # noqa: E402
import signed_runs  # noqa: E402

PROGRAMS = {
    privacy_test: {"jobs": ["due", "test", "sign", "result"], "secrets": {
        "EMPIRIOLABS_API_KEY", "PRIVACY_TEST_SETTINGS", "PRIVACY_TEST_SETTINGS_2"}, "steps": [
        ("No newly opened test link was found", "none-newly-opened"),
        ("The record of opened links works", "record-works"),
        ("Every model was tested", "all-tested")]},
    daily_check: {"jobs": ["due", "check", "new", "together", "sign", "result"], "secrets": {"EMPIRIOLABS_API_KEY"}, "steps": [
        ("Every chat and decision model matches its fingerprint", "models-match"),
        ("New questions were asked and their answers worked out", "new-worked-out"),
        ("No mismatch on the new questions", "new-no-mismatch"),
        ("Every fingerprint's weights are public", "weights-public"),
        ("The receipt keys are the ones published here", "keys-same"),
        ("EmpirioLabs' own results are signed and current", "statement-signed")]},
}
# The one action both workflows sign with. An update of it (Dependabot's too) fails here and so waits for a person: sign
# a throwaway file with the new version first, and see that `gh attestation verify` and `report` find that signature.
SIGNS = "actions/attest@1e69f48acb82d1966a394da916b4c1698aa569d6"
# How a job gets this repository's code. One lost connection must not end a run: it has signed that it starts, and a start
# without a result shows in every report from then on.
GET = """      - name: Get this commit
        run: |
          git init -q -b main .
          for wait in 10 30 60 0; do
            timeout 60 git fetch -q --depth 1 "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY" "$GITHUB_SHA" && break
            sleep "$wait"
          done
          git checkout -q FETCH_HEAD
"""
READS = """
import json, os, sys
used = set()
sys.addaudithook(lambda event, args: used.add(str(args[0])) if event == "open" else None)
sys.path.insert(0, %r)
import %s as program
program.check_receipt.load_keys()
program.fingerprint%s()
getattr(program, "published", list)()
print(json.dumps(sorted(used)))
"""


def text_of(*name):
    with open(os.path.join(rc.HERE, *name), encoding="utf-8") as handle:
        return handle.read()


class Files(unittest.TestCase):
    def test_a_run_uses_no_file_whose_changes_the_report_would_not_name(self):
        for program, called in ((privacy_test, "ed"), (daily_check, "s")):
            done = subprocess.run([sys.executable, "-B", "-c", READS % (rc.HERE, program.__name__, called)],
                                  check=True, capture_output=True, text=True)
            here = os.path.normcase(os.path.realpath(rc.HERE)) + os.sep
            paths = [os.path.normcase(os.path.realpath(path)) for path in json.loads(done.stdout)]
            used = set(path[len(here):].replace(os.sep, "/") for path in paths if path.startswith(here))
            self.assertLessEqual({program.__name__ + ".py", "check_receipt.py", "signed_runs.py", "keys/receipt-keys.json",
                                  "fingerprints/aplomb-1.json"}, set(re.sub("__pycache__/(.+?)[.].*", r"\1.py", one) for one in used))
            self.assertEqual([one for one in used if one.startswith(program.DAILY.no_part)], [])


    def test_a_file_added_later_changes_nothing_about_the_runs_before_it(self):
        def changed(program, *lines):
            done = subprocess.CompletedProcess([], 0, stdout="".join(line + "\n" for line in lines))
            with mock.patch.object(signed_runs.subprocess, "run", lambda *_, **__: done):
                return program.DAILY.changed_since("a" * 40)
        fingerprint, settings = "fingerprints/new.json", "privacy-test-settings/runs-1-to-4.json"
        for program, theirs in ((privacy_test, [fingerprint, settings]), (daily_check, [fingerprint])):
            self.assertEqual(changed(program, "A\t" + fingerprint, "A\t" + settings, "M\tREADME.md"), [])
            for how in "MD":
                self.assertEqual(changed(program, how + "\t" + fingerprint, how + "\t" + settings), theirs)


@unittest.skipUnless(os.path.isdir(os.path.join(rc.HERE, ".github")), "a copy without the workflows")
class Workflows(unittest.TestCase):
    def setUp(self):
        self.readme, self.jobs, self.texts = text_of("README.md"), {}, {}
        for program in PROGRAMS:
            workflow = self.texts[program] = text_of(*program.DAILY.workflow.split("/"))
            names = re.split(r"(?m)^  (\w+):\n", workflow[workflow.index("\njobs:\n"):])
            self.jobs[program] = dict(zip(names[1::2], names[2::2]))

    def test_every_result_is_signed_for_the_one_file_that_never_changes(self):
        types = set()
        for program, jobs in self.jobs.items():
            name = re.search(r"subject-name: (\S+)", jobs["sign"]).group(1)
            digest = hashlib.sha256(text_of(name).encode("utf-8")).hexdigest()
            self.assertEqual("sha256:" + digest, program.DAILY.signed_file)
            self.assertIn("subject-digest: sha256:%s\n" % digest, jobs["sign"])
            kind = re.search(r"predicate-type: (\S+)", jobs["sign"]).group(1)
            self.assertRegex(kind, r"^https://[A-Za-z0-9./-]+$")   # GitHub gives no result of a type with # or _
            self.assertIn("""gh attestation verify %s --repo EmpirioLabs-AI/verifiable-inference \\
  --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/%s@refs/heads/main" \\
  --predicate-type "%s" \\
  --deny-self-hosted-runners --limit 1000 --format json > """ % (name, program.DAILY.workflow, kind), self.readme)
            types.add(kind)
        self.assertEqual(len(types), len(PROGRAMS))

    def test_each_workflow_runs_and_waits_for_nothing_but_its_own_program(self):
        for program, workflow in self.texts.items():
            name = os.path.basename(program.DAILY.workflow)
            self.assertIn("actions/workflows/%s/runs" % name, self.jobs[program]["due"])
            self.assertIn("\n  group: %s\n" % name[:-len(".yml")], workflow)
            self.assertIn("    environment: %s # open to main only\n" % name[:-len(".yml")], workflow)
            for other in set(PROGRAMS) - {program}:
                for theirs in (other.__name__, os.path.basename(other.DAILY.workflow)[:-len(".yml")]):
                    self.assertNotIn(theirs, workflow)

    def test_a_run_is_signed_when_it_starts_before_anything_is_known_of_its_result(self):
        for program, jobs in self.jobs.items():
            start = jobs["due"][jobs["due"].index("      - name: Sign that the "):]
            self.assertIn("\n        if: steps.today.outputs.due == 'true'\n", start)
            self.assertIn("\n          subject-digest: %s\n" % program.DAILY.signed_file, start)
            self.assertIn("\n          predicate-type: https://github.com/EmpirioLabs-AI/verifiable-inference/start/v1\n", start)
            self.assertIn("""\n          predicate: '{"run": ${{ github.run_number }}, "attempt": ${{ github.run_attempt }}}'\n""", start)
            self.assertEqual(jobs["due"].count("      - name: "), 2)
            self.assertIn("\n    needs: due\n    if: needs.due.outputs.due == 'true'\n", jobs[PROGRAMS[program]["jobs"][1]])
            self.assertEqual(re.findall(r"uses: (\S+)", self.texts[program]), [SIGNS, SIGNS])

    def test_the_job_that_holds_the_secrets_runs_no_action_and_no_other_job_holds_them(self):
        for program, jobs in self.jobs.items():
            expected = PROGRAMS[program]
            self.assertEqual(list(jobs), expected["jobs"])
            self.assertEqual([name for name, job in jobs.items() if "secrets" in job.replace("holds the secrets", "")],
                             [expected["jobs"][1]])
            self.assertEqual(set(re.findall(r"secrets\.(\w+)", jobs[expected["jobs"][1]])), expected["secrets"])
            self.assertEqual([name for name, job in jobs.items() if "uses:" in job], ["due", "sign"])
            self.assertEqual([name for name, job in jobs.items() if "id-token:" in job], ["due", "sign"])
            self.assertNotIn("run:", jobs["sign"])
            self.assertNotIn("git ", jobs["due"])   # a job that can sign holds none of this repository's code

    def test_every_job_that_needs_the_code_tries_more_than_once_to_get_it(self):
        for program, jobs in self.jobs.items():
            for name, job in jobs.items():
                self.assertEqual((job.count(GET), job.count("git fetch")), (1, 1) if name not in ("due", "sign") else (0, 0))

    def test_the_report_names_a_change_of_everything_that_makes_a_result(self):
        for program, workflow in self.texts.items():
            named = set(re.findall(r"(?<![\w/-])((?:scripts/)?[\w-]+\.(?:py|txt))\b", workflow)) - {"report.txt"}
            self.assertIn(program.__name__ + ".py", named)
            self.assertEqual([name for name in named if name.startswith(program.DAILY.no_part)], [], program.__name__)

    def test_without_the_answers_to_the_new_questions_everything_else_is_signed(self):
        jobs = self.jobs[daily_check]
        needs = dict((name, re.findall(r"\n    (?:needs|if): .+", job)) for name, job in jobs.items())
        self.assertEqual([needs[name] for name in ("new", "together", "sign", "result")], [
            ["\n    needs: check"],
            ["\n    needs: [check, new]", "\n    if: ${{ !cancelled() && needs.check.result == 'success' }}"],
            ["\n    needs: together", "\n    if: ${{ !cancelled() && needs.together.result == 'success' }}"],
            ["\n    needs: [together, sign]", "\n    if: ${{ !cancelled() && needs.sign.result == 'success' }}"]])
        for name in ("sign", "result"):
            self.assertEqual(re.findall(r"needs\.(\w+)\.outputs\.(\w+)", jobs[name]), [("together", "result")])

    def test_each_thing_a_result_must_say_has_a_step_of_its_own(self):
        for program, jobs in self.jobs.items():
            steps = re.findall(r"- name: (.+)\n(?: {8}if: .+\n)? {8}run: python3 %s.py report result.json --require (\S+)\n"
                               % program.__name__, jobs["result"] + "\n")
            self.assertEqual(steps, PROGRAMS[program]["steps"])
            self.assertEqual(sorted(requirement for _, requirement in steps), sorted(program.REQUIREMENTS))
            self.assertEqual(jobs["result"].count("if: ${{ !cancelled() }}"), len(steps) - 1)


if __name__ == "__main__":
    unittest.main()
