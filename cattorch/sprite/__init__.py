"""A sprite's block machinery: assembly, custom blocks, guards and shared layers."""


def __getattr__(name: str):
    # cattorch.sprite was a module in 1.0.0; its names are in cattorch.sprite.assemble.
    from cattorch._compat import moved_attribute

    return moved_attribute(__name__, "cattorch.sprite.assemble", name)
