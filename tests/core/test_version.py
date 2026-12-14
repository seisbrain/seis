"""The package version."""


def test_version_comes_from_the_package_metadata():
    from importlib.metadata import version

    import aseis

    assert aseis.__version__ == version("aseis") != "0.0.0"
