"""Static tensor storage: codecs, quantization and how a sprite stores its tensors."""

# cattorch.storage was a module in 1.0.0; its names are in these modules.
_MODULES_OF_1_0_0_NAMES = (
    "cattorch.config.storage", "cattorch.storage.codecs", "cattorch.storage.decoders",
)


def __getattr__(name: str):
    from cattorch._compat import moved_attribute

    return moved_attribute(__name__, _MODULES_OF_1_0_0_NAMES, name)
