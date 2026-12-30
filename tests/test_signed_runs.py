"""Offline tests of signed_runs.py, against a local server that stands in for Sigstore's public log. Run with:
python -m unittest discover -s tests"""
import base64
import datetime
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_receipt as rc  # noqa: E402
import signed_runs as sr  # noqa: E402

FILE = "sha256:" + "ab" * 32


# The certificate of run 3 of the privacy test, the first that signed a result.
RUN_3 = base64.b64decode("""
MIIHijCCBxGgAwIBAgIUfgB+DZqxLk9rsPbtU61gJXQDynwwCgYIKoZIzj0EAwMwNzEVMBMGA1UEChMMc2lnc3RvcmUuZGV2MR4wHAYDVQQDExVzaWdz
dG9yZS1pbnRlcm1lZGlhdGUwHhcNMjYxMjMwMDkzMjM3WhcNMjYxMjMwMDk0MjM3WjAAMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE75TnLItoUcbb
cBU5N6NlmiFF/HmjOfoZGo5z7JayJ6opF/rESmHKQVf0G8LkA79iFuij6uI5Gv9v2qewSQ3/VaOCBjAwggYsMA4GA1UdDwEB/wQEAwIHgDATBgNVHSUE
DDAKBggrBgEFBQcDAzAfBgNVHSMEGDAWgBTf0+nPViQRlvmo2OkoVaLGLhhkPzB3BgNVHREBAf8EbTBrhmlodHRwczovL2dpdGh1Yi5jb20vRW1waXJp
b0xhYnMtQUkvdmVyaWZpYWJsZS1pbmZlcmVuY2UvLmdpdGh1Yi93b3JrZmxvd3MvcHJpdmFjeS10ZXN0LnltbEByZWZzL2hlYWRzL21haW4wOQYKKwYB
BAGDvzABAQQraHR0cHM6Ly90b2tlbi5hY3Rpb25zLmdpdGh1YnVzZXJjb250ZW50LmNvbTAfBgorBgEEAYO/MAECBBF3b3JrZmxvd19kaXNwYXRjaDA2
BgorBgEEAYO/MAEDBCgwYWM0ZjlmZjNjZjRlYzg1MGRhN2RjMDJlNTJiZDBkNDdlMzQ1NzhhMBoGCisGAQQBg78wAQQEDFByaXZhY3kgdGVzdDAxBgor
BgEEAYO/MAEFBCNFbXBpcmlvTGFicy1BSS92ZXJpZmlhYmxlLWluZmVyZW5jZTAdBgorBgEEAYO/MAEGBA9yZWZzL2hlYWRzL21haW4wOwYKKwYBBAGD
vzABCAQtDCtodHRwczovL3Rva2VuLmFjdGlvbnMuZ2l0aHVidXNlcmNvbnRlbnQuY29tMHkGCisGAQQBg78wAQkEawxpaHR0cHM6Ly9naXRodWIuY29t
L0VtcGlyaW9MYWJzLUFJL3ZlcmlmaWFibGUtaW5mZXJlbmNlLy5naXRodWIvd29ya2Zsb3dzL3ByaXZhY3ktdGVzdC55bWxAcmVmcy9oZWFkcy9tYWlu
MDgGCisGAQQBg78wAQoEKgwoMGFjNGY5ZmYzY2Y0ZWM4NTBkYTdkYzAyZTUyYmQwZDQ3ZTM0NTc4YTAdBgorBgEEAYO/MAELBA8MDWdpdGh1Yi1ob3N0
ZWQwRgYKKwYBBAGDvzABDAQ4DDZodHRwczovL2dpdGh1Yi5jb20vRW1waXJpb0xhYnMtQUkvdmVyaWZpYWJsZS1pbmZlcmVuY2UwOAYKKwYBBAGDvzAB
DQQqDCgwYWM0ZjlmZjNjZjRlYzg1MGRhN2RjMDJlNTJiZDBkNDdlMzQ1NzhhMB8GCisGAQQBg78wAQ4EEQwPcmVmcy9oZWFkcy9tYWluMBoGCisGAQQB
g78wAQ8EDAwKMTQ2OTYxMjkxODAxBgorBgEEAYO/MAEQBCMMIWh0dHBzOi8vZ2l0aHViLmNvbS9FbXBpcmlvTGFicy1BSTAZBgorBgEEAYO/MAERBAsM
CTI2MTUxNDI1OTB5BgorBgEEAYO/MAESBGsMaWh0dHBzOi8vZ2l0aHViLmNvbS9FbXBpcmlvTGFicy1BSS92ZXJpZmlhYmxlLWluZmVyZW5jZS8uZ2l0
aHViL3dvcmtmbG93cy9wcml2YWN5LXRlc3QueW1sQHJlZnMvaGVhZHMvbWFpbjA4BgorBgEEAYO/MAETBCoMKDBhYzRmOWZmM2NmNGVjODUwZGE3ZGMw
MmU1MmJkMGQ0N2UzNDU3OGEwIQYKKwYBBAGDvzABFAQTDBF3b3JrZmxvd19kaXNwYXRjaDBqBgorBgEEAYO/MAEVBFwMWmh0dHBzOi8vZ2l0aHViLmNv
bS9FbXBpcmlvTGFicy1BSS92ZXJpZmlhYmxlLWluZmVyZW5jZS9hY3Rpb25zL3J1bnMvNTI3MTU4NTAzODMvYXR0ZW1wdHMvMTAWBgorBgEEAYO/MAEW
BAgMBnB1YmxpYzBhBgorBgEEAYO/MAEYBFMMUXJlcG86RW1waXJpb0xhYnMtQUlAMjYxNTE0MjU5L3ZlcmlmaWFibGUtaW5mZXJlbmNlQDE0Njk2MTI5
MTg6cmVmOnJlZnMvaGVhZHMvbWFpbjCBiwYKKwYBBAHWeQIEAgR9BHsAeQB3AN09MGrGxxEyYxkeHJlnNwKiSl643jyt/4eKcoAvKe6OAAABosZLXmIA
AAQDAEgwRgIhAKbTvDs9sko5n/c2hUh4ObZ3NRYS4ZpnYv16Ue8AovzHAiEA4jnlDb7JWvBlZWnTFNHAoFqqfDn2DVcG8xprscrMdgkwCgYIKoZIzj0E
AwMDZwAwZAIwFN5loBKJ4NS+esh+2uuEm8E/OmRL5lbGyRhILw4m4c6mE9IPK7bW+fao+aGmkONJAjAUebMmOJLeysje1gDtBDEPcf9LFTt6PH96/SMR
958IYYEAvY8RKz7yx4Z5oamuPdQ=""")
AUTHORITY, NONCE = 7, 5   # the private keys of a certificate authority of the tests' own, and of its signatures


def der(tag, *held):
    """One value in DER."""
    held = b"".join(held)
    size = len(held)
    return bytes([tag] + ([size] if size < 128 else [130, size >> 8, size & 255])) + held


def number(value):
    return der(2, value.to_bytes(49, "big"))


def certificate(run, authority=AUTHORITY, key=b"key", numbers=None):
    """A certificate for `run`, signed as Sigstore's authority signs one, or with the signature `numbers`."""
    def extension(last, text, *critical):
        return der(0x30, sr.RUN_FIELD[:-1] + bytes([last]), *critical, der(4, der(12, text.encode())))
    extensions = der(0x30, extension(0x14, "https://run/0", b"\x01\x01\xff"), extension(0x15, "https://run/%s" % run),
                     extension(0x16, "0"))
    signed = der(0x30, der(2, b"1"), der(0x30, der(3, b"\0" + key)), der(0xa3, extensions))
    r = sr._times(NONCE, sr.BASE)[0] % sr.N
    digest = int.from_bytes(hashlib.sha384(signed).digest(), "big")
    r, s = numbers or (r, (digest + r * authority) * pow(NONCE, -1, sr.N) % sr.N)
    return der(0x30, signed, der(0x30), der(3, b"\0", der(0x30, number(r), number(s))))


def in_the_log(run, authority=AUTHORITY, key=b"key", text=None):
    """An entry of Sigstore's public log for a result that `run` signed."""
    pem = b"-----BEGIN CERTIFICATE-----\n%s-----END CERTIFICATE-----\n" % base64.encodebytes(
        certificate(run, authority, key))
    spec = {"payloadHash": {}, "signatures": [{"signature": "x", "verifier": base64.b64encode(text or pem).decode()}]}
    return {"body": base64.b64encode(json.dumps({"kind": "dsse", "spec": spec}).encode()).decode(), "logIndex": 1}


def verified(result, logged, run, commit, signer=None):
    """One of the entries `gh attestation verify --format json` prints. The day comes from the signature."""
    return {"attestation": {}, "verificationResult": {
        "signature": {"certificate": {"sourceRepositoryDigest": commit, "buildSignerDigest": signer or commit,
                                      "runInvocationURI": "https://run/%d" % run}},
        "verifiedTimestamps": [{"type": "Tlog", "timestamp": logged}],
        "statement": {"predicate": dict({"attempt": 1}, **dict(result, run=run, date="2020-01-01"))}}}


def saved(said, encoding="utf-8"):
    path = os.path.join(tempfile.mkdtemp(), "results.json")
    with open(path, "w", encoding=encoding) as handle:
        handle.write(json.dumps(said))
    return path


class Log(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        world = self.server.world
        asked, status, said = json.loads(self.rfile.read(int(self.headers["Content-Length"]))), 400, b"{}"
        if world["broken"]:
            status, said = world["broken"]
        elif self.path == "/log/index/retrieve" and asked == {"hash": FILE}:
            status, said = 200, json.dumps(list(world["log"]) * 2).encode()
        elif self.path == "/log/log/entries/retrieve" and 1 <= len(asked["entryUUIDs"]) <= 10:
            status, said = 200, json.dumps([{name: world["log"][name]} for name in asked["entryUUIDs"]]).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(said)))
        self.end_headers()
        self.wfile.write(said)


class Case(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Log)
        self.world = self.server.world = {"log": {}, "broken": None}
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        for patch in (mock.patch.object(sr, "LOG", "http://127.0.0.1:%d/log" % self.server.server_address[1]),
                      mock.patch.object(sr, "RUNS", "https://run/"),
                      mock.patch.object(sr, "AUTHORITY", sr._times(AUTHORITY, sr.BASE)),
                      mock.patch.object(sr, "utc_today", lambda: datetime.date(2027, 1, 5))):
            patch.start()
            self.addCleanup(patch.stop)
        self.daily = sr.Daily(".github/workflows/a.yml", FILE, datetime.date(2026, 12, 30),
                              no_part=(".git", "README.md", "tests/", "other.py"), grows=("grows/",))


class Results(Case):
    def test_what_github_printed_is_read_oldest_first_each_on_the_day_it_was_logged(self):
        said = [verified({}, "2027-01-02T09:00:00.12Z", 7, "c"), verified({"attempt": 2}, "2026-12-30T23:30:00-07:00", 3, "b"),
                verified({}, "2026-12-30T12:00:00Z", 3, "a"), verified({}, "2027-01-03T01:00:00+02:00", 8, "a")]
        for encoding in ("utf-8", "utf-16"):  # what a shell's > may write
            results = sr.read(saved(said, encoding))
            self.assertEqual([(result["run"], result["attempt"], result["date"], certificate["sourceRepositoryDigest"])
                              for result, certificate in results],
                             [(3, 1, "2026-12-30", "a"), (3, 2, "2026-12-31", "b"), (7, 1, "2027-01-02", "c"),
                              (8, 1, "2027-01-02", "a")])
        self.assertEqual(sr.read(saved({"run": 1})), [({"run": 1}, None)])
        self.assertEqual(sr.read(saved([])), [])

    def test_a_result_says_whether_the_code_that_gave_it_is_the_code_here(self):
        def ran(commit, signer=None):
            return self.daily.ran(verified({}, "2027-01-02T09:00:00Z", 7, commit, signer)["verificationResult"][
                "signature"]["certificate"])
        with mock.patch.object(self.daily, "changed_since", {"a": [], "b": ["check_receipt.py", "x.py"], "c": None}.get):
            self.assertEqual(ran("a"), ["  commit a, the same code as here", "  https://run/7"])
            self.assertEqual(ran("b")[0], "  commit b, NOT the same code as here: check_receipt.py, x.py")
            self.assertEqual(ran("c")[0], "  commit c, to compare its code with this code, run `report` in a git clone that holds it")
            self.assertEqual(ran("a", "d")[0], "  commit a, NOT the same code as here: its workflow is from commit d")

    def missing(self, *days):
        return self.daily.missing(sr.read(saved([
            verified({}, "%sT12:00:00Z" % day, run, "a") for run, day in enumerate(days, 1)])))

    def test_the_days_without_a_result_are_named_up_to_yesterday(self):
        self.assertEqual(self.missing("2026-12-30", "2027-01-02", "2027-01-02", "2026-12-28")[0],
                         "days without a result: 2026-12-31, 2027-01-01, 2027-01-03, 2027-01-04")
        self.assertEqual(self.missing(*["2026-12-%d" % day for day in (30, 31)], *["2027-01-0%d" % day for day in range(1, 5)])[0],
                         "days without a result: none")
        with mock.patch.object(sr, "utc_today", lambda: self.daily.first_day):
            self.assertEqual(self.missing()[0], "days without a result: none")

    def test_a_signed_result_that_github_did_not_give_is_named(self):
        self.world["log"] = dict(("entry-%d" % run, in_the_log(run)) for run in range(1, 13))
        self.world["log"]["no certificate"] = in_the_log(1, text=b"-----BEGIN PUBLIC KEY-----")
        self.world["log"]["another kind"] = {"body": base64.b64encode(b'{"kind": "hashedrekord", "spec": {"signature": {}}}').decode()}
        last, days = "runs without a result here: %s (Sigstore's public log has %d of the %d above)", ["2026-12-30"] * 12
        self.assertEqual(self.missing(*days)[1], last % ("none", 12, 12))
        self.assertEqual(self.missing(*days[:10])[1], last % ("https://run/11, https://run/12", 10, 10))
        del self.world["log"]["entry-3"]   # a log that cannot be searched for every result says so
        self.assertEqual(self.missing(*days)[1], last % ("none", 11, 12))
        with mock.patch.object(sr, "RUNS", "https://ours/"):   # anyone can sign the same file
            self.assertEqual(self.missing(*days)[1], last % ("none", 0, 12))
        unread = "runs without a result here: not known, Sigstore's public log could not be read"
        with mock.patch.object(sr, "MOST_ENTRIES", 12):   # anyone can add more than can be read
            self.assertEqual(self.missing(*days)[1], unread)
        for self.world["broken"] in ((500, b"{}"), (200, b"no JSON"), (200, b'["x"]'), (200, b"[[]]"), (200, b"{}{}")):
            self.assertEqual(self.missing(*days)[1], unread)

    def test_a_run_that_was_signed_when_it_started_and_gave_no_result_is_named(self):
        self.world["log"] = {"1 starts": in_the_log(1), "1 ends": in_the_log(1), "2 starts": in_the_log(2)}
        self.assertEqual(self.missing("2026-12-30")[1],
                         "runs without a result here: https://run/2 (Sigstore's public log has 1 of the 1 above)")

    def test_nobody_can_make_a_result_look_missing(self):
        """The log takes an entry for the same file from anyone, with any certificate."""
        hidden = der(0x30, sr.RUN_FIELD, der(4, der(12, b"https://run/9")))
        self.world["log"] = {
            "ours": in_the_log(1),
            "a certificate of their own": in_the_log(7, authority=8),
            "our run inside a key of theirs": in_the_log("theirs", key=hidden),
            "no certificate at all": in_the_log(1, text=b"-----BEGIN CERTIFICATE-----\nMAMC\n-----END CERTIFICATE-----")}
        with mock.patch.object(sr, "RUNS", "https://run/"):
            self.assertEqual(self.missing("2026-12-30")[1], "runs without a result here: https://run/theirs "
                             "(Sigstore's public log has 1 of the 1 above)")
        self.world["log"]["both"] = in_the_log(7)
        self.assertIn("https://run/7,", self.missing("2026-12-30")[1])


class Certificates(unittest.TestCase):
    def test_the_certificate_of_a_real_run_was_signed_by_sigstore_and_names_the_run(self):
        self.assertTrue(sr._from_sigstore(RUN_3))
        self.assertEqual(sr._run_of(RUN_3), sr.RUNS + "52715850383/attempts/1")
        for at in range(8, len(RUN_3), len(RUN_3) // 12):
            changed = bytearray(RUN_3)
            changed[at] ^= 1
            self.assertFalse(sr._from_sigstore(bytes(changed)), at)
        for text in (b"", b"0", RUN_3[:900], RUN_3[4:], certificate(1)):
            self.assertFalse(sr._from_sigstore(text))
        for numbers in ((0, 0), (0, 1), (1, 0), (sr.N, 1), (1, sr.N)):   # no signature holds these
            self.assertFalse(sr._from_sigstore(certificate(1, numbers=numbers)))

    def test_the_curve_is_p_384(self):
        """A sum that the standard gives: the base point times the curve's order is the point at infinity."""
        x, y = sr.BASE
        self.assertIsNone(sr._times(sr.N, sr.BASE))
        self.assertEqual(sr._times(sr.N - 1, sr.BASE), (x, sr.P - y))
        three = sr._times(3, sr.BASE)
        self.assertEqual(sr._sum(sr._sum(sr.BASE, sr.BASE), sr.BASE), three)
        self.assertEqual(sr._times(sr.N + 3, sr.BASE), three)


class Code(Case):
    def test_only_files_a_run_uses_count_as_changed(self):
        clone = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, clone, True)
        # In a git hook these variables name the repository the hook runs for, and git would work on that one.
        outside = dict((name, value) for name, value in os.environ.items() if not name.startswith("GIT_"))
        environment = mock.patch.dict(os.environ, outside, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

        def git(*args):
            return subprocess.run(["git", "-C", clone, "-c", "user.name=x", "-c", "user.email=x@example.com", *args],
                                  check=True, capture_output=True, text=True).stdout.strip()

        def write(name, text):
            path = os.path.join(clone, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)

        git("init", "-q")
        no_part = ["README.md", "other.py", "tests/t.py", ".github/workflows/test.yml", ".gitattributes"]
        part = [self.daily.workflow, "check_receipt.py", "grows/one.json", "grows/two.json", "keys/receipt-keys.json", "used.py"]
        for name in no_part + part:
            write(name, "1\n")
        git("add", "-A")
        git("commit", "-q", "-m", "one")
        ran = git("rev-parse", "HEAD")
        with mock.patch.object(rc, "HERE", clone):
            self.assertEqual(self.daily.changed_since(ran), [])
            for name in no_part:
                write(name, "2\n")
            write("grows/three.json", "added after the run\n")
            git("add", "-A")
            git("commit", "-q", "-m", "two")
            self.assertEqual(self.daily.changed_since(ran), [])
            for name in part[:-1]:
                write(name, "2\n")
            write("random.py", "a file that would run in place of Python's own\n")
            os.remove(os.path.join(clone, "used.py"))
            os.remove(os.path.join(clone, "grows", "two.json"))
            git("add", "-A")
            self.assertEqual(sorted(self.daily.changed_since(ran)), sorted(part + ["random.py"]))
            self.assertIsNone(self.daily.changed_since("0" * 40))
        with mock.patch.object(rc, "HERE", tempfile.mkdtemp()):
            self.assertIsNone(self.daily.changed_since(ran))
        with mock.patch.object(sr.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(self.daily.changed_since(ran))


if __name__ == "__main__":
    unittest.main()
