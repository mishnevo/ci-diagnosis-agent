import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    subprocess.run([sys.executable, "ci/package.py", folder], check=True)
    path = Path(folder) / "release.tgz"
    if sys.argv[1] == "consumer":
        with tarfile.open(path, "r:gz") as package:
            content = package.extractfile("./version.txt").read().strip()
            if content != b"release=2":
                sys.exit("unexpected resource bytes")
        print("PASS downstream reads release")
    else:
        if not path.is_file() or not path.stat().st_size:
            sys.exit("release.tgz missing or empty")
        print("PASS release exists")
