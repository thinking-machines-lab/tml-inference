from importlib.metadata import PackageNotFoundError, version

__title__ = "tml-inference"


def _installed_version() -> str:
    try:
        return version(__title__)
    except PackageNotFoundError:
        # The package is imported from a source tree, not from an installation.
        return "0.0.0+source"


__version__ = _installed_version()
