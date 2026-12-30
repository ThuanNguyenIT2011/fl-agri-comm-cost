"""Fix every source of randomness. This decides whether results can be repeated."""
import os
import random


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np
    np.random.seed(seed)

    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)


def enable_determinism() -> None:
    """Force TensorFlow to run single-threaded to remove floating-point differences due to reduction order.

    Results repeat bit for bit across runs with the same seed, at the cost of running
    about 3-5 times slower. Enable only when reproducibility must be checked.
    """
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    if hasattr(tf.config.experimental, "enable_op_determinism"):
        tf.config.experimental.enable_op_determinism()
