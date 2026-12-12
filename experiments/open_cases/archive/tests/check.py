import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from runner import run


class ContractTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        subprocess.run([sys.executable, "ci/package.py", folder], check=True)
        self.release = Path(folder) / "release.tgz"

    def test_consumer(self):
        path = self.release
        try:
            with tarfile.open(path, "r:gz") as package:
                content = package.extractfile("./version.txt").read().strip()
        except tarfile.ReadError as exc:
            self.fail(str(exc))
        self.assertEqual(content, b"release=2", "unexpected resource bytes")
        print("PASS downstream reads release")

    def test_existence(self):
        self.assertTrue(self.release.is_file() and self.release.stat().st_size, "release.tgz missing or empty")
        print("PASS release exists")


if __name__ == "__main__":
    run(ContractTest)
