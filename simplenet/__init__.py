"""SimpleNet 工业异常检测包（独立分支实现，遵循课程数据隔离与统一评测契约）。"""

from .config import Config, ConfigError, dump_resolved, load_config, validate_config
from .memory import (
    CalibrationStats,
    MemoryBank,
    build_memory_bank_and_calibration,
    calibrate_dual_branch_maps,
    calibrate_score_map,
    compute_dual_branch_maps,
    compute_memory_distance,
    compute_peak_region_scores,
    fuse_calibrated_maps,
    resolve_region_topk,
)
from .model import (
    BACKBONE_SPECS,
    RANDOM_BACKBONE_SOURCE,
    BackboneExtractor,
    Discriminator,
    FeatureAdapter,
    PatchAggregator,
    SimpleNet,
    build_simplenet,
    count_trainable_parameters,
)

__all__ = [
    "BACKBONE_SPECS",
    "BackboneExtractor",
    "CalibrationStats",
    "Config",
    "ConfigError",
    "Discriminator",
    "FeatureAdapter",
    "MemoryBank",
    "PatchAggregator",
    "RANDOM_BACKBONE_SOURCE",
    "SimpleNet",
    "build_memory_bank_and_calibration",
    "build_simplenet",
    "calibrate_dual_branch_maps",
    "calibrate_score_map",
    "compute_dual_branch_maps",
    "compute_memory_distance",
    "compute_peak_region_scores",
    "count_trainable_parameters",
    "dump_resolved",
    "fuse_calibrated_maps",
    "load_config",
    "resolve_region_topk",
    "validate_config",
]
