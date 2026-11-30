"""Static tensor storage: codecs, quantization and how a sprite stores its tensors."""


def __getattr__(name: str):
    # cattorch.storage was a module in 1.0.0; its names are in cattorch.storage.codecs.
    from cattorch._compat import moved_attribute

    return moved_attribute(__name__, "cattorch.storage.codecs", name)
