"""Federated datasets. See base.py for the protocol every dataset implements.

``make_dataset(cfg, n_silos)`` builds one from a config mapping ``{name: ..., **kwargs}``:
    simple    -> synthetic.Simple
    fesimple  -> synthetic.FeSimple
    femnist   -> femnist.FemnistDataset (imported lazily; needs the cache from scripts/get_femnist.py)
``n_silos`` is the number of data-holding nodes in the topology; it overrides any value in cfg.
"""
from __future__ import annotations

from typing import Any, Mapping

from parley.data.base import FederatedDataset, Silo, batches

__all__ = ["FederatedDataset", "Silo", "batches", "make_dataset"]


def make_dataset(cfg: Mapping[str, Any], n_silos: int) -> FederatedDataset:
    kwargs = dict(cfg)
    name = kwargs.pop("name")
    kwargs["n_silos"] = n_silos
    if name == "simple":
        from parley.data.synthetic import Simple

        return Simple(**kwargs)
    if name == "fesimple":
        from parley.data.synthetic import FeSimple

        if "std_range" in kwargs:
            kwargs["std_range"] = tuple(kwargs["std_range"])
        return FeSimple(**kwargs)
    if name == "femnist":
        from parley.data.femnist import FemnistDataset

        return FemnistDataset(**kwargs)
    raise ValueError(f"unknown dataset {name!r}; expected simple, fesimple or femnist")
