"""Architectures used in the FL experiments."""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def simple_cnn(input_shape, num_classes, dropout_rate=0.2):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation="softmax"),
    ], name="simple_cnn")


def cnn_bn(input_shape, num_classes, dropout_rate=0.2):
    """Deeper CNN with BatchNorm. Note: BN statistics are local, so FedAvg
    averages moving_mean/moving_var across clients, which is acceptable under
    IID data and introduces a bias under strong non-IID data."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2), layers.Dropout(dropout_rate),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2), layers.Dropout(dropout_rate),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation="softmax"),
    ], name="cnn_bn")


def mlp(input_shape, num_classes, dropout_rate=0.2):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="mlp")


def mobilenet_v2(input_shape, num_classes, dropout_rate=0.2):
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights=None)
    inputs = tf.keras.Input(shape=input_shape)
    x = base(inputs)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="mobilenet_v2")


def mobilenet_v2_imnet(input_shape, num_classes, dropout_rate=0.2):
    """MobileNetV2 initialised from ImageNet (28/11/2026, pretrained DeepWeeds branch on Kaggle).

    Input images are in [0, 1] (normalization scale01); MobileNetV2 expects [-1, 1], so the model rescales them.
    The whole network is trained (nothing is frozen), so clients send all parameters, as with the other models."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet")
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Rescaling(2.0, offset=-1.0)(inputs)
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="mobilenet_v2_imnet")


REGISTRY = {
    "mobilenet_v2_imnet": mobilenet_v2_imnet,
    "simple_cnn": simple_cnn,
    "cnn_bn": cnn_bn,
    "mlp": mlp,
    "mobilenet": mobilenet_v2,
}


def make_optimizer(train_cfg: dict):
    """Adam or SGD + momentum. SGD often reaches a higher final accuracy on CNN + CIFAR,
    but is more sensitive to the learning rate."""
    kind = str(train_cfg.get("optimizer", "adam")).lower()
    lr = train_cfg.get("learning_rate", 1e-3)
    wd = train_cfg.get("weight_decay", 0.0) or None

    if kind == "adam":
        cls, kw = optimizers.Adam, {"learning_rate": lr}
    elif kind == "sgd":
        cls, kw = optimizers.SGD, {"learning_rate": lr,
                                   "momentum": train_cfg.get("momentum", 0.9),
                                   "nesterov": bool(train_cfg.get("nesterov", True))}
    else:
        raise ValueError(f"optimizer không hợp lệ: {kind!r} (chọn adam | sgd)")

    if wd:
        # weight_decay exists only in Keras 3 (TF >= 2.16). In Keras 2, shipped with TF 2.10
        # (the last version with GPU support on Windows), this argument does not exist.
        try:
            return cls(**kw, weight_decay=wd)
        except TypeError:
            import warnings
            warnings.warn(f"{cls.__name__} của phiên bản Keras này không hỗ trợ "
                          f"weight_decay; bỏ qua (giá trị yêu cầu: {wd}).")
    return cls(**kw)


def build_model(model_cfg: dict, train_cfg: dict | float):
    name = model_cfg.get("name", "simple_cnn").lower()
    if name not in REGISTRY:
        raise ValueError(f"Không hỗ trợ mô hình {name!r}. Chọn: {sorted(REGISTRY)}")

    if not isinstance(train_cfg, dict):      # compatibility with older calls
        train_cfg = {"learning_rate": float(train_cfg)}

    model = REGISTRY[name](
        tuple(model_cfg.get("input_shape", [32, 32, 3])),
        model_cfg.get("num_classes", 10),
        model_cfg.get("dropout_rate", 0.0),
    )
    model.compile(
        optimizer=make_optimizer(train_cfg),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def cnn_bn3(input_shape, num_classes, dropout_rate=0.2):
    """Three conv + BatchNorm blocks with 32/64/128 channels. Large enough to benefit from
    augmentation, light enough to simulate FL on a CPU."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2D(32, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.MaxPooling2D(2), layers.Dropout(dropout_rate),

        layers.Conv2D(64, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2D(64, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.MaxPooling2D(2), layers.Dropout(dropout_rate),

        layers.Conv2D(128, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2D(128, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation="softmax"),
    ], name="cnn_bn3")


REGISTRY["cnn_bn3"] = cnn_bn3


def _residual_block(x, filters, stride, name):
    """One residual block: two 3x3 conv layers, with the input added to the output.

    The skip connection is the key difference from a plain stacked CNN: the gradient
    flows back through the shortcut, so deep networks remain trainable.
    """
    shortcut = x
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_c1")(x)
    y = layers.BatchNormalization(name=f"{name}_b1")(y)
    y = layers.ReLU(name=f"{name}_r1")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_c2")(y)
    y = layers.BatchNormalization(name=f"{name}_b2")(y)

    if stride != 1 or shortcut.shape[-1] != filters:
        # resize the shortcut so that the addition is possible
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False,
                                 kernel_initializer="he_normal", name=f"{name}_proj")(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_projbn")(shortcut)

    y = layers.Add(name=f"{name}_add")([y, shortcut])
    return layers.ReLU(name=f"{name}_out")(y)


def resnet_cifar(input_shape, num_classes, dropout_rate=0.0, n=3, width=1):
    """ResNet for CIFAR following He et al. 2016. Depth = 6n + 2.

    n=3 -> ResNet-20, n=5 -> ResNet-32. width multiplies the number of channels per stage.
    """
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(16 * width, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name="stem_conv")(inp)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    for stage, f in enumerate([16 * width, 32 * width, 64 * width]):
        for b in range(n):
            x = _residual_block(x, f, stride=(2 if stage > 0 and b == 0 else 1),
                                name=f"s{stage}b{b}")

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    if dropout_rate:
        x = layers.Dropout(dropout_rate, name="drop")(x)
    out = layers.Dense(num_classes, activation="softmax", name="head")(x)
    tag = f"resnet{6*n+2}" + (f"_w{width}" if width > 1 else "")
    return models.Model(inp, out, name=tag)


REGISTRY["resnet20"] = lambda s, c, d: resnet_cifar(s, c, d, n=3, width=1)
REGISTRY["resnet32"] = lambda s, c, d: resnet_cifar(s, c, d, n=5, width=1)
REGISTRY["resnet20_w2"] = lambda s, c, d: resnet_cifar(s, c, d, n=3, width=2)
