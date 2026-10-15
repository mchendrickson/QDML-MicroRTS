# QDML-MicroRTS

Broad PCGML experiments with [MicroRTS](https://github.com/Farama-Foundation/MicroRTS) through its Python
binding, [gym-microrts](https://github.com/Farama-Foundation/MicroRTS-Py).

## Requirements

- **Python 3.9** (gym-microrts supports `>=3.7.1,<3.10`)
- **Java 8+** on `PATH` (the game engine runs in a JVM via JPype)

## Setup

```sh
# Create a Python 3.9 virtual environment (e.g. with uv)
uv python install 3.9
uv venv --seed --python 3.9 .venv

# gym 0.21's setup.py is rejected by newer build tools, so pin these first
.venv/Scripts/python -m pip install "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
.venv/Scripts/python -m pip install -r requirements.txt
```

On Linux/macOS use `.venv/bin/python` instead of `.venv/Scripts/python`.

## Running

```sh
.venv/Scripts/python main.py
```

This opens a MicroRTS window showing a random agent (sampling only valid actions from the action
mask) playing against the CoacAI bot on a 16x16 map.

## Notes

- Call `envs.get_action_mask()` before every `envs.step()`; `step()` depends on state it sets.
- `envs.render(mode="rgb_array")` returns a 640x640 RGB frame instead of opening a window.

## Disclaimer

AI tools were used to assist with some boilerplate functionality, syntax, and testing in this project.
