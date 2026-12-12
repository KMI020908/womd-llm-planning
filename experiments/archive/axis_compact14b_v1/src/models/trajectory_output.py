"""Pydantic output contract; optional runtime imports keep offline tests lightweight."""


def trajectory_output_model() -> type:
    """Define exactly 100 finite coordinates, alternating x and y for 50 points."""
    from typing import Annotated
    from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

    class TrajectoryOutput(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        waypoints: Annotated[list[FiniteFloat], Field(min_length=100, max_length=100)]

    return TrajectoryOutput
