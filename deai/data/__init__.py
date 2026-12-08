"""Federated datasets. See base.py for the protocol every dataset implements."""
from deai.data.base import FederatedDataset, Silo, batches

__all__ = ["FederatedDataset", "Silo", "batches"]
