from types import SimpleNamespace

import pytest

from src.models.stage_aliases import sync_aliases


class FakeRegistry:
    """Registry with one model, several versions and a dict of aliases."""

    def __init__(self, versions=("1", "2", "3"), aliases=None):
        self.versions = set(versions)
        self.aliases = dict(aliases or {})
        self.writes = []

    def search_registered_models(self, page_token=None):
        return [SimpleNamespace(name="ParkVision-Detector", aliases=dict(self.aliases))]

    def get_model_version_by_alias(self, name, alias):
        return SimpleNamespace(version=self.aliases[alias])

    def get_model_version(self, name, version):
        if str(version) not in self.versions:
            raise KeyError(version)
        return SimpleNamespace(version=str(version))

    def set_registered_model_alias(self, name, alias, version):
        self.writes.append((alias, str(version)))
        self.aliases[alias] = str(version)


def test_production_mirrors_the_champion():
    registry = FakeRegistry(aliases={"champion": "2"})
    result = sync_aliases(registry)
    assert result == {"champion": "2", "production": "2"}
    assert registry.aliases["champion"] == "2"
    assert registry.writes == [("production", "2")]


def test_staging_marks_another_version_without_moving_the_champion():
    registry = FakeRegistry(aliases={"champion": "2"})
    result = sync_aliases(registry, staging="3")
    assert result == {"champion": "2", "production": "2", "staging": "3"}
    assert registry.aliases == {"champion": "2", "production": "2", "staging": "3"}


def test_no_champion_writes_nothing():
    registry = FakeRegistry(aliases={})
    with pytest.raises(ValueError, match="no champion"):
        sync_aliases(registry)
    assert registry.writes == []


def test_staging_cannot_be_the_champion():
    registry = FakeRegistry(aliases={"champion": "2"})
    with pytest.raises(ValueError, match="must differ"):
        sync_aliases(registry, staging="2")
    assert registry.writes == []


def test_unknown_staging_version_writes_nothing():
    registry = FakeRegistry(aliases={"champion": "2"})
    with pytest.raises(KeyError):
        sync_aliases(registry, staging="9")
    assert registry.writes == []


def test_readback_mismatch_is_reported():
    registry = FakeRegistry(aliases={"champion": "2"})
    original = registry.set_registered_model_alias

    def lossy_write(name, alias, version):
        original(name, alias, "1")

    registry.set_registered_model_alias = lossy_write
    with pytest.raises(RuntimeError, match="readback mismatch"):
        sync_aliases(registry)
