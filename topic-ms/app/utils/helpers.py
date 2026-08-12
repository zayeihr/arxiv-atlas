# contain reusable function
from app.configs.constants import DEPLOYMENT_ENV
from app.configs.settings import DeploymentEnv


def override_decorator_on_test_env_wrapper(decorator, **kwargs):
    """Wrap decorator with this method to override the decorator to perform nothing when
    running pytest. This prevents external methods/dependencies from executing.

    Upon running pytest, DEPLOYMENT_ENV will be set to TESTING at conftest.py file.

    Args:
        decorator: decorator method
    """

    def no_op_decorator(func):
        return func

    return (
        no_op_decorator
        if DEPLOYMENT_ENV == DeploymentEnv.TESTING
        else decorator(**kwargs)
    )
