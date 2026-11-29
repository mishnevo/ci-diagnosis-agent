import shutil
import sys
import tomllib
from pathlib import Path

config = tomllib.loads(Path("ci/package.toml").read_text())
dest = Path(sys.argv[1])
archive = shutil.make_archive(str(dest / "bundle"), config["format"], "resources")
Path(archive).rename(dest / "release.tgz")
