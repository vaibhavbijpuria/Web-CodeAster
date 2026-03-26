"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------


class HealthCheck(BaseModel):
    """Health probe response."""

    status: Literal["ok", "degraded", "error"] = "ok"
    database: bool = True
    redis: bool = True
    gpu_available: bool = False
    version: str = "0.1.0"
    detail: str | None = None


TItem = TypeVar("TItem")


class PaginatedResponse(BaseModel, Generic[TItem]):
    """Generic paginated list wrapper."""

    items: list[TItem]
    total: int
    page: int
    page_size: int


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------


class UserProfile(BaseModel):
    """Public user profile."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    name: str | None = None
    azure_id: str | None = None
    preferences: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    status: str | None = Field(default="draft", max_length=32)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    status: str | None = Field(default=None, max_length=32)


class ProjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    status: str
    created_at: datetime
    updated_at: datetime
    user_id: uuid.UUID | None


class ProjectListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    status: str
    created_at: datetime
    updated_at: datetime


class ProjectExport(BaseModel):
    """Serialized project bundle metadata."""

    project: ProjectResponse
    meshes: list[dict[str, Any]] = Field(default_factory=list)
    materials: list[dict[str, Any]] = Field(default_factory=list)
    analyses: list[dict[str, Any]] = Field(default_factory=list)


class ProjectImportRequest(BaseModel):
    """Import payload: project JSON plus optional file path hints."""

    data: dict[str, Any]
    overwrite: bool = False


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------


class MeshUploadResponse(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    format: str
    file_path: str
    node_count: int | None
    element_count: int | None
    mesh_metadata: dict[str, Any] = Field(default_factory=dict)


class MeshInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    format: str
    file_path: str
    node_count: int | None
    element_count: int | None
    mesh_metadata: dict[str, Any] = Field(default_factory=dict)


class MeshDataResponse(BaseModel):
    """Binary mesh payload references; large arrays served as raw bytes separately."""

    mesh_id: uuid.UUID
    format: str
    nodes_shape: tuple[int, ...]
    elements_shape: tuple[int, ...]
    node_coordinates_bytes: bytes | None = None
    connectivity_bytes: bytes | None = None
    encoding: Literal["float64", "int32"] = "float64"


# ---------------------------------------------------------------------------
# Materials — property blocks
# ---------------------------------------------------------------------------


class ElasticProperties(BaseModel):
    """Linear elastic isotropic or orthotropic parameters."""

    model_config = ConfigDict(extra="allow")

    E: float | None = Field(default=None, description="Young's modulus (Pa)")
    nu: float | None = Field(default=None, description="Poisson's ratio")
    rho: float | None = Field(default=None, description="Density (kg/m³)")
    EX: float | None = None
    EY: float | None = None
    EZ: float | None = None
    NUXY: float | None = None
    NUYZ: float | None = None
    NUXZ: float | None = None
    GXY: float | None = None
    GYZ: float | None = None
    GXZ: float | None = None


class PlasticProperties(BaseModel):
    """J2 / isotropic hardening plasticity parameters (illustrative)."""

    model_config = ConfigDict(extra="allow")

    yield_stress: float | None = None
    hardening_modulus: float | None = None


class ThermalProperties(BaseModel):
    """Thermal conductivity and capacity."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    lambda_: float | None = Field(default=None, alias="lambda", description="Conductivity (W/m/K)")
    rho_cp: float | None = None


class HyperelasticProperties(BaseModel):
    """Neo-Hookean / Mooney-Rivlin style parameters (illustrative)."""

    model_config = ConfigDict(extra="allow")

    C10: float | None = None
    C01: float | None = None
    D1: float | None = None


class MaterialCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    type: str = Field(..., max_length=64)
    project_id: uuid.UUID | None = None
    properties: dict[str, Any] | ElasticProperties | ThermalProperties | None = Field(
        default_factory=dict
    )
    is_library: bool = False


class MaterialUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    type: str | None = Field(default=None, max_length=64)
    properties: dict[str, Any] | None = None
    is_library: bool | None = None


class MaterialResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID | None
    name: str
    type: str
    properties: dict[str, Any]
    is_library: bool


class StandardMaterialItem(BaseModel):
    name: str
    type: str
    properties: dict[str, Any]


# ---------------------------------------------------------------------------
# Analysis — configs per type
# ---------------------------------------------------------------------------


class AnalysisType(str, Enum):
    MECA_STATIQUE = "MECA_STATIQUE"
    THER_LINEAIRE = "THER_LINEAIRE"
    CALC_MODES = "CALC_MODES"
    STAT_NON_LINE = "STAT_NON_LINE"
    DYNA_NON_LINE = "DYNA_NON_LINE"


class LoadCase(BaseModel):
    name: str = "default"
    type: Literal["force", "pressure", "gravity", "temperature"] = "force"
    values: dict[str, Any] = Field(default_factory=dict)


class BoundaryCondition(BaseModel):
    name: str = "bc"
    dof: list[str] = Field(default_factory=list)
    groups: list[str] = Field(default_factory=list)
    values: dict[str, Any] = Field(default_factory=dict)


class SolverOptions(BaseModel):
    method: str = "MUMPS"
    pc_type: str | None = None
    rtol: float | None = 1e-8


class MecaStatiqueConfig(BaseModel):
    mesh_id: uuid.UUID
    model: dict[str, Any] = Field(default_factory=dict)
    materials: list[dict[str, Any]] = Field(default_factory=list)
    boundary_conditions: list[BoundaryCondition] = Field(default_factory=list)
    loads: list[LoadCase] = Field(default_factory=list)
    solver: SolverOptions = Field(default_factory=SolverOptions)


class TherLineaireConfig(BaseModel):
    mesh_id: uuid.UUID
    thermal_model: dict[str, Any] = Field(default_factory=dict)
    materials: list[dict[str, Any]] = Field(default_factory=list)
    boundary_temperatures: list[BoundaryCondition] = Field(default_factory=list)
    heat_sources: list[LoadCase] = Field(default_factory=list)
    solver: SolverOptions = Field(default_factory=SolverOptions)


class CalcModesConfig(BaseModel):
    mesh_id: uuid.UUID
    model: dict[str, Any] = Field(default_factory=dict)
    materials: list[dict[str, Any]] = Field(default_factory=list)
    boundary_conditions: list[BoundaryCondition] = Field(default_factory=list)
    num_modes: int = 10
    solver: SolverOptions = Field(default_factory=SolverOptions)


class StatNonLineConfig(BaseModel):
    mesh_id: uuid.UUID
    model: dict[str, Any] = Field(default_factory=dict)
    materials: list[dict[str, Any]] = Field(default_factory=list)
    boundary_conditions: list[BoundaryCondition] = Field(default_factory=list)
    loads: list[LoadCase] = Field(default_factory=list)
    time_steps: list[float] = Field(default_factory=lambda: [0.0, 1.0])
    solver: SolverOptions = Field(default_factory=SolverOptions)


class DynaNonLineConfig(BaseModel):
    mesh_id: uuid.UUID
    model: dict[str, Any] = Field(default_factory=dict)
    materials: list[dict[str, Any]] = Field(default_factory=list)
    boundary_conditions: list[BoundaryCondition] = Field(default_factory=list)
    loads: list[LoadCase] = Field(default_factory=list)
    time_range: tuple[float, float] = (0.0, 1.0)
    dt: float = 0.01
    solver: SolverOptions = Field(default_factory=SolverOptions)


class AnalysisCreate(BaseModel):
    project_id: uuid.UUID
    name: str = Field(..., min_length=1, max_length=255)
    type: str = Field(..., max_length=64)
    config: dict[str, Any] = Field(default_factory=dict)


class AnalysisUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    type: str | None = Field(default=None, max_length=64)
    config: dict[str, Any] | None = None
    status: str | None = Field(default=None, max_length=32)


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    type: str
    config: dict[str, Any]
    status: str
    created_at: datetime
    updated_at: datetime


class AnalysisTypeInfo(BaseModel):
    """Catalog entry including JSON Schema for the analysis config model."""

    model_config = ConfigDict(populate_by_name=True)

    type: str
    description: str
    json_schema: dict[str, Any] = Field(default_factory=dict, serialization_alias="schema")


class AnalysisValidateRequest(BaseModel):
    type: str
    config: dict[str, Any]


class AnalysisValidateResponse(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


class JobSubmit(BaseModel):
    analysis_id: uuid.UUID
    priority: int = 0
    options: dict[str, Any] = Field(default_factory=dict)


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    analysis_id: uuid.UUID
    status: str
    progress: float
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None
    log_path: str | None
    celery_task_id: str | None = None


class LogResponse(BaseModel):
    job_id: uuid.UUID
    content: str
    truncated: bool = False


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class ResultFieldRequest(BaseModel):
    job_id: uuid.UUID
    field: str
    component: str | None = None
    time_index: int | None = None


class ResultFieldResponse(BaseModel):
    job_id: uuid.UUID
    field: str
    shape: tuple[int, ...]
    dtype: str
    data: bytes | list[float] | None = None


class TableDataResponse(BaseModel):
    columns: list[str]
    rows: list[list[Any]]


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------


class WebSocketMessage(BaseModel):
    """Typed envelope for WebSocket payloads."""

    event: Literal["job_update", "log_line", "ping", "pong", "error", "subscribe"] = "job_update"
    job_id: uuid.UUID | None = None
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("job_id", mode="before")
    @classmethod
    def empty_str_to_none(cls, v: Any) -> Any:
        if v == "":
            return None
        return v
