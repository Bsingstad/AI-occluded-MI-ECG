"""Experiment configuration.

An experiment is one YAML file. `extends: other.yaml` inherits every value from another file, so an
experiment only lists what is different. `configs/base.yaml` documents all available keys.
"""

from pathlib import Path

import yaml

# Keys in these sections are checked by the function or class that receives them, not against base.yaml.
OPEN_SECTIONS = {"model", "head", "optimizer", "tuning"}


def load_config(path, overrides=()):
    """Read a YAML file, resolve `extends`, and apply `key=value` overrides such as "optimizer.lr=0.01"."""
    path = Path(path)
    config = _read_with_parents(path)
    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator:
            raise ValueError(f"Override '{override}' must look like section.key=value")
        set_value(config, key, _parse_value(value))
    config["name"] = config.get("name") or path.stem
    return config


def set_value(config, dotted_key, value):
    """Set config["a"]["b"] from the key "a.b", or an item in a list, such as "training.stages.0.epochs".

    Unknown keys raise an error, so typos are not ignored.
    """
    *parents, last = dotted_key.split(".")
    target = config
    for part in parents:
        target = target[int(part)] if isinstance(target, list) else target[part]
    if last not in target and not (parents and parents[0] in OPEN_SECTIONS):
        raise KeyError(f"Unknown config key: {dotted_key}")
    target[last] = value


def _read_with_parents(path):
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    parent = config.pop("extends", None)
    if parent is None:
        return config
    merged = _read_with_parents(path.parent / parent)
    merged["name"] = None  # a name is never inherited
    _merge(merged, config)
    return merged


def _merge(base, update, section=None):
    for key, value in update.items():
        if key not in base and section not in OPEN_SECTIONS:
            raise KeyError(f"Unknown config key: {f'{section}.{key}' if section else key}")
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value, section or key)
        else:
            base[key] = value


def _parse_value(text):
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML reads 1e-3 as text
        try:
            return float(value)
        except ValueError:
            pass
    return value
