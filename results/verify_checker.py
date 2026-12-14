"""Verify the distributed IFEvalG copy. Optionally compare pinned local Git objects."""
import argparse
import ast
import difflib
import os
from hashlib import sha256
from pathlib import Path, PurePosixPath
import subprocess

HERE = Path(__file__).resolve().parents[1] / "code/cascade/ifevalg"
REVISION = "2fb477bcb24267395764bebcaa453521ed1fa437"
PACKAGE = "open_instruct/IFEvalG"
# Exact project bytes at 490542f763c50d9cb496436acf1336572374265b.
FROZEN = {
    "instructions.py": "0637593cd99110a31ef4b158624ddcf64fb3107c38487d5caee6d94525b03f56",
    "instructions_registry.py": "c93f23e4c5302b6364b66b4e3e3d3a06efd298336e432ab3429925a8f53e83b6",
    "instructions_util.py": "b0b21dd189474071c027cc377e7132dcbf7a6c921def4440b3d1df8eccffdcd9",
    "LICENSE": "b998a796c55d006a974a48c73aa32674e6901e8d49aa98d74722e0c1063b40b6",
}
IMPORTS = {"instructions.py": "instructions_util", "instructions_registry.py": "instructions"}


def check_release():
    frozen = {}
    for name, digest in FROZEN.items():
        release = (HERE / name).read_bytes()
        data = release
        if name in IMPORTS:
            module = IMPORTS[name]
            header = (
                "# MODIFIED BY THE PROJECT AUTHORS\n"
                f"# Adapted the Open Instruct IFEvalG import of {module} for this local package.\n"
                "# This distribution adds this notice to the frozen project copy.\n#\n"
            ).encode()
            if not release.startswith(header):
                raise SystemExit(f"Missing or changed modification notice in {name}")
            data = release[len(header):]
            if ast.dump(ast.parse(release)) != ast.dump(ast.parse(data)):
                raise SystemExit(f"Syntax tree changed in {name}")
        if sha256(data).hexdigest() != digest:
            raise SystemExit(f"Frozen content mismatch in {name}")
        frozen[name] = data
        print(f"{name}  release {sha256(release).hexdigest()}  project {digest}")
    return frozen


def compare_upstream(repo, frozen):
    """Compare Git objects only. Never read the upstream checkout or fetch missing blobs."""
    def git(*args):
        env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="",
                   GIT_TERMINAL_PROMPT="0", GIT_NO_REPLACE_OBJECTS="1")
        result = subprocess.run(["git", "-C", str(repo), *args], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode:
            raise SystemExit(f"Local Open Instruct objects unavailable at {REVISION}")
        return result.stdout

    if git("rev-parse", "--verify", REVISION + "^{commit}").decode().strip() != REVISION:
        raise SystemExit("Wrong Open Instruct commit")
    review = []
    for path in git("ls-tree", "-r", "--name-only", "-z", REVISION).decode().split("\0"):
        p = PurePosixPath(path)
        if str(p.parent) in {".", "open_instruct", PACKAGE}:
            if p.name.upper().startswith(("NOTICE", "LICENSE")):
                data = git("cat-file", "blob", f"{REVISION}:{path}")
                print(f"{path}  upstream {sha256(data).hexdigest()}")
                if data != frozen["LICENSE"]:
                    review.append(path)
    for name, project in frozen.items():
        if name == "LICENSE":
            continue
        upstream = git("cat-file", "blob", f"{REVISION}:{PACKAGE}/{name}")
        print(f"{name}  upstream {sha256(upstream).hexdigest()}")
        if project == upstream:
            if name in IMPORTS:
                review.append(name)
            continue
        print("".join(difflib.unified_diff(
            upstream.decode().splitlines(True), project.decode().splitlines(True),
            fromfile=f"Open Instruct/{name}", tofile=f"project/{name}")))
        module = IMPORTS.get(name)
        if module is None:
            review.append(name)
            continue
        local = f"from . import {module}\n".encode()
        alternatives = [f"from open_instruct.IFEvalG import {module}\n",
                        f"from IFEvalG import {module}\n", f"import {module}\n"]
        if project.count(local) != 1 or all(
                project.replace(local, line.encode()) != upstream for line in alternatives):
            review.append(name)
    if review:
        raise SystemExit("Inspect additional differences or notices in " + ", ".join(review))
    print("Pinned local comparison completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-repo", type=Path, help="Local Open Instruct Git repository")
    args = parser.parse_args()
    copies = check_release()
    if args.upstream_repo is None:
        print("Verified release against frozen project bytes only. Upstream comparison not run.")
    else:
        compare_upstream(args.upstream_repo, copies)
