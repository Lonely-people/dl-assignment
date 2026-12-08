"""SimpleNet 工业异常检测包（独立分支实现，遵循课程数据隔离与统一评测契约）。"""

from .config import Config, ConfigError, dump_resolved, load_config, validate_config
from .las import build_local_anomaly_batch, otsu_foreground_mask
from .model import (
    BACKBONE_SPECS,
    RANDOM_BACKBONE_SOURCE,
    SYNTHESIS_MODES,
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
    "Config",
    "ConfigError",
    "Discriminator",
    "FeatureAdapter",
    "PatchAggregator",
    "RANDOM_BACKBONE_SOURCE",
    "SYNTHESIS_MODES",
    "SimpleNet",
    "build_local_anomaly_batch",
    "build_simplenet",
    "count_trainable_parameters",
    "dump_resolved",
    "load_config",
    "otsu_foreground_mask",
    "validate_config",
]
