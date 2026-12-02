import pytest


@pytest.fixture(autouse=True)
def logs_in_pytest_folders(tmp_path, monkeypatch):
    """Each run's logs and files go to pytest's temporary folders, which pytest removes after a few runs."""
    monkeypatch.setenv("SANDBOX_LOGS", str(tmp_path))
