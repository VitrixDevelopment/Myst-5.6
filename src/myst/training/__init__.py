"""Training APIs are imported lazily so the local UI can run without PyTorch."""

__all__ = ["TrainConfig", "train"]


def __getattr__(name):
    if name == "TrainConfig":
        from .config import TrainConfig
        return TrainConfig
    if name == "train":
        from .trainer import train
        return train
    raise AttributeError(name)
