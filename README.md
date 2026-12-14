# QDML-MicroRTS

## Installation

1. Install Java 8 or newer and set `JAVA_HOME` to its folder.
2. From the repository root, create a Python 3.8 environment and install the dependencies:

```sh
python -m pip install uv
python -m uv venv --seed --python 3.8 .venv
.venv/Scripts/python -m pip install "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
.venv/Scripts/python -m pip install -r requirements.txt
```

On Linux/macOS, use `.venv/bin/python` instead of `.venv/Scripts/python`.
