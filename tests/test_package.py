from importlib import import_module


def test_installed_coffee_curator_package_can_be_imported() -> None:
    import_module("coffee_curator")
