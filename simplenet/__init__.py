"""SimpleNet 工业异常检测包（独立分支实现，遵循课程数据隔离与统一评测契约）。"""

from .config import Config, ConfigError, dump_resolved, load_config, validate_config
from .model import (
    BACKBONE_SPECS,
    RANDOM_BACKBONE_SOURCE,
    BackboneExtractor,
    Discriminator,
    FeatureAdapter,
    PatchAggregator,
    SimpleNet,
    build_simplenet,
    compute_adaptive_noise_std,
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
    "SimpleNet",
    "build_simplenet",
    "compute_adaptive_noise_std",
    "count_trainable_parameters",
    "dump_resolved",
    "load_config",
    "validate_config",
]
