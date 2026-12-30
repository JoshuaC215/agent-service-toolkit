import os
from unittest.mock import patch

import pytest

# Runs before test modules import core.settings, so shell-exported provider keys can't
# enable real models. OPENAI_API_KEY is the fake one from [tool.pytest_env].
for key in [k for k in os.environ if k.endswith("_API_KEY") and k != "OPENAI_API_KEY"]:
    del os.environ[key]


def pytest_addoption(parser):
    parser.addoption(
        "--run-docker", action="store_true", default=False, help="run docker integration tests"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "docker: mark test as requiring docker containers")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-docker"):
        skip_docker = pytest.mark.skip(reason="need --run-docker option to run")
        for item in items:
            if "docker" in item.keywords:
                item.add_marker(skip_docker)


@pytest.fixture
def mock_env():
    """Fixture to ensure environment is clean for each test."""
    with patch.dict(
        os.environ, {k: v for k, v in os.environ.items() if k == "USERPROFILE"}, clear=True
    ):
        yield
