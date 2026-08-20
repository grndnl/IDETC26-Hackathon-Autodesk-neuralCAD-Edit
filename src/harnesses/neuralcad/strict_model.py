"""Shared immutable Pydantic base for neuralCAD trace models."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base model that rejects fields the harness does not understand."""

    model_config = ConfigDict(extra="forbid", frozen=True)
