"""The files a sprite or project is built from: the costume every sprite shares."""

from pathlib import Path

TEMPLATE_DIR = Path(__file__).parent
_SPRITE_ASSET_DIR = TEMPLATE_DIR / "sprite"


def costume_file() -> Path:
    """The SVG costume a sprite cattorch makes wears."""
    costume = next(_SPRITE_ASSET_DIR.glob("*.svg"), None)
    if costume is None:
        raise FileNotFoundError(
            f"no SVG costume found in {_SPRITE_ASSET_DIR}; the cattorch "
            "installation may be incomplete, so try reinstalling it"
        )
    return costume
