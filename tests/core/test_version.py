"""The package version."""


def test_version_comes_from_the_package_metadata():
    from importlib.metadata import version

    import seis

    assert seis.__version__ == version("seis") != "0.0.0"
