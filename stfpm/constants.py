"""项目级常量：类别顺序、特征层、预处理参数。"""

# 15 个类别的固定顺序；宏平均与结果表都按此顺序，不得依赖目录枚举顺序。
CATEGORIES = (
    "carpet",
    "grid",
    "leather",
    "tile",
    "wood",
    "bottle",
    "cable",
    "capsule",
    "hazelnut",
    "metal_nut",
    "pill",
    "screw",
    "toothbrush",
    "transistor",
    "zipper",
)

TEXTURE_CATEGORIES = CATEGORIES[:5]
OBJECT_CATEGORIES = CATEGORIES[5:]

# torchvision ResNet18 中参与特征蒸馏的层，按浅到深排列。
LAYERS = ("layer1", "layer2", "layer3")

# 320x320 输入时三层特征的空间尺寸（AGENTS.md §3.1）。
LAYER_INPUT_SHAPES = {
    "layer1": (64, 80, 80),
    "layer2": (128, 40, 40),
    "layer3": (256, 20, 20),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_IMAGE_SIZE = (320, 320)  # (H, W)
