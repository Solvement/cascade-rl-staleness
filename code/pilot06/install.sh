#!/usr/bin/env bash
# Run from the app directory. Never import a provider's preinstalled training stack.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ $(uname -sm) == 'Linux x86_64' ]]
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
exact() {
    "$1" -I -c 'import sys; assert sys.implementation.name == "cpython" and sys.version_info[:3] == (3,11,18)'
}
venv="$PWD/.venv-pilot06"
if [[ ! -x "$venv/bin/python" ]]; then
    interpreter=python3.11
    if ! exact "$interpreter" 2>/dev/null; then
        # Prefer a managed build without changing the provider Python or shell profile.
        prefix="$PWD/.cpython-pilot06"
        interpreter="$prefix/bin/python3.11"
        if [[ ! -x "$interpreter" ]] && command -v python3 >/dev/null; then
            tools="$prefix/tools"
            if echo 'uv==0.13.15 --hash=sha256:58264a947daa2a6da71cd7d63542c0cb3369e70aec905fa13d936d7c67c93b28' |
                python3 -m pip install --disable-pip-version-check --no-deps --only-binary=:all: \
                    --target "$tools" --require-hashes -r /dev/stdin &&
                "$tools/bin/uv" python install --no-bin --install-dir "$prefix/managed" 3.11.18; then
                interpreter="$prefix/managed/cpython-3.11.18-linux-x86_64-gnu/bin/python3.11"
            fi
        fi
        if [[ ! -x "$interpreter" ]]; then
            # Verified Python.org source fallback on a development image.
            interpreter="$prefix/bin/python3.11"
            build=$(mktemp -d)
            (
                cd "$build"
                curl --fail --silent --show-error --location --proto '=https' \
                    https://www.python.org/ftp/python/3.11.18/Python-3.11.18.tar.xz -o python.tar.xz
                echo '9120e0a653868f6e3698d36cdd99e5a58903ec9469e448f21d98f7b16d8fa290  python.tar.xz' | sha256sum -c -
                tar -xJf python.tar.xz
                cd Python-3.11.18
                ./configure --prefix="$prefix" --with-ensurepip=install
                make -j"$(nproc | awk '{print ($1>8 ? 8 : $1)}')"
                make altinstall
            )
        fi
    fi
    exact "$interpreter"
    "$interpreter" -m venv "$venv"
fi
py="$venv/bin/python"
exact "$py"
"$py" -I -c 'import ssl, zlib, sqlite3, bz2, lzma, ctypes, hashlib, venv'
"$py" -m pip install 'pip==25.3' 'wheel==0.45.1' 'setuptools==80.9.0'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.6.0+cu124 torchaudio==2.6.0+cu124 torchvision==0.21.0+cu124
"$py" -m pip install -r requirements-core.txt -r requirements-eval.txt \
    xformers==0.0.29.post2 opencv-python-headless==4.11.0.86 tokenizers==0.21.4 \
    fsspec==2025.3.0 protobuf==4.25.9 openai==1.82.1 pydantic==2.11.5 httpx==0.28.1 \
    fastapi==0.115.12 ray==2.46.0 sentencepiece==0.2.0
"$py" -m pip check
"$py" -B -c 'from pilot06.inputs import runtime; print(runtime()); import torch; assert torch.version.cuda=="12.4"; from cascade.train import CascadeTrainer; import vllm'
"$py" -m pip freeze > "$venv/installed.txt"
