import os

from app.configs.settings import DeploymentEnv, Settings


def pytest_configure(config):
    """Allow plugins and conftest files to perform initial configuration.

    This hook is called for every plugin and initial conftest file
    after command line options have been parsed.

    After that, the hook is called for other conftest files as they are imported.

    This method executes at the start before the collection phase when executing tests.

    Args:
        config (pytest.Config): pytest config object
    """
    # Set environment variables using in-place reloading for pydantic Settings
    test_settings = Settings()
    os.environ["DEPLOYMENT_ENV"] = DeploymentEnv.TESTING
    test_settings.__init__()
