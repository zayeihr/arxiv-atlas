import json
import logging
import threading
import time
import urllib.request

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.params import Security
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
    OAuth2PasswordBearer,
)
from jwt.algorithms import RSAAlgorithm
from jwt.exceptions import ExpiredSignatureError, InvalidSignatureError

from app.configs.constants import (
    COGNITO_USER_POOL_AUTHORITY,
    COOKIE_KEY_ACCESS_TOKEN,
    DEPLOYMENT_ENV,
    JWKS_KEYS_CACHE_EXPIRY,
)
from app.configs.contextvars import access_token as ctx_access_token
from app.configs.contextvars import access_token_claims as ctx_access_token_claims
from app.configs.settings import DeploymentEnv

logger = logging.getLogger(__name__)


keys_url = f"{COGNITO_USER_POOL_AUTHORITY}/.well-known/jwks.json"
keys = None
keys_last_fetched = 0  # Timestamp of last fetch


# Function to download JWKS
def download_jwks():
    try:
        with urllib.request.urlopen(keys_url) as f:
            response = f.read()
        return json.loads(response.decode("utf-8"))["keys"]
    except Exception as e:
        logger.error(f"Failed to download JWKS: {e}")
        return None


# Background key refresh function
def refresh_keys_periodically():
    global keys, keys_last_fetched
    while True:
        # Check if cache is expired
        if time.time() - keys_last_fetched > JWKS_KEYS_CACHE_EXPIRY:
            logger.info("Refreshing JWKS keys from AWS Cognito")
            keys = download_jwks()
            keys_last_fetched = time.time()
        time.sleep(JWKS_KEYS_CACHE_EXPIRY)  # Wait for the next refresh


# Start the background thread to refresh keys
if COGNITO_USER_POOL_AUTHORITY != "":
    threading.Thread(target=refresh_keys_periodically, daemon=True).start()


def validate_decode_token(token):
    global keys, keys_last_fetched  # Use the global cached keys
    try:
        # If keys have never been fetched (e.g., on cold start), fetch them
        if keys is None:
            logger.info("Downloading JWKS keys from AWS Cognito on cold start")
            keys = download_jwks()
            keys_last_fetched = time.time()

        # Get the 'kid' from token headers
        headers = jwt.get_unverified_header(token)
        kid = headers.get("kid")

        # Search for the 'kid' in the cached keys
        key_index = next((i for i, k in enumerate(keys) if k["kid"] == kid), -1)
        if key_index == -1:
            logger.error("Public key not found in the cached JWKS keys")
            return False

        # Construct the public key
        public_key = RSAAlgorithm.from_jwk(keys[key_index])

        # Options to skip "iat" (issued at) check
        options = {"verify_iat": False}

        # Decode and verify the token
        claims = jwt.decode(token, public_key, algorithms=["RS256"], options=options)
        return claims

    except InvalidSignatureError:
        logger.error("Signature verification failed")
        return False
    except ExpiredSignatureError:
        logger.error("Token is expired")
        return False
    except jwt.PyJWTError as e:
        logger.error(f"Token verification failed: {e}")
        return False


class OAuth2PasswordBearerCookie(OAuth2PasswordBearer):
    def __init__(self, tokenUrl: str = "token", name: str = COOKIE_KEY_ACCESS_TOKEN):
        super().__init__(tokenUrl=tokenUrl)
        self.name = name

    def __call__(self, request: Request):
        cookie = request.cookies.get(self.name)
        return cookie


oauth2_cookie_scheme = OAuth2PasswordBearerCookie()
auth_bearer_scheme = HTTPBearer(auto_error=False)


async def add_context_validated_token(token: str) -> str | None:
    # validate and decode access token
    ctx_access_token.set(token)
    validate_token_result = validate_decode_token(token)
    if validate_token_result:
        ctx_access_token_claims.set(validate_token_result)
        return token
    else:
        return None


# Define custom dependency in order to override status code from 403 to 401
async def retrieve_cookie_or_auth_header_token(
    cookie_token: str = Depends(oauth2_cookie_scheme),
    auth_header: HTTPAuthorizationCredentials = Security(auth_bearer_scheme),  # noqa: B008
) -> str:
    # Check if we have a valid token in the cookie
    if cookie_token:
        validated_cookie_token = await add_context_validated_token(cookie_token)
        if validated_cookie_token:
            return validated_cookie_token

    # Check the Authorization header for the token
    if auth_header:
        header_token = auth_header.credentials
        validated_header_token = await add_context_validated_token(header_token)
        if validated_header_token:
            return validated_header_token

    # Failure to find a valid token raises HTTPException
    raise HTTPException(status_code=401, detail="Token missing or invalid")


# Define custom dependency in order to override status code from 403 to 401
async def retrieve_cookie_token(
    cookie_token: str = Depends(oauth2_cookie_scheme),
) -> str:
    if cookie_token:
        validated_cookie_token = await add_context_validated_token(cookie_token)
        if validated_cookie_token:
            return validated_cookie_token

    raise HTTPException(status_code=401, detail="Token missing or invalid in cookie")


# Define custom dependency in order to override status code from 403 to 401
async def retrieve_auth_header_token(
    auth_header: HTTPAuthorizationCredentials = Security(auth_bearer_scheme),  # noqa: B008
) -> str:
    if auth_header:
        header_token = auth_header.credentials
        validated_header_token = await add_context_validated_token(header_token)
        if validated_header_token:
            return validated_header_token

    raise HTTPException(
        status_code=401, detail="Token missing or invalid in authorization header"
    )


def get_protected_dependency():
    def _empty_dependency():
        return None

    if DEPLOYMENT_ENV == DeploymentEnv.DEVT or DEPLOYMENT_ENV == DeploymentEnv.TESTING:
        return Depends(_empty_dependency)
    else:
        return Depends(retrieve_cookie_or_auth_header_token)


#  access_token claims
#   'sub': str,
#   'cognito:groups': list[str],
#   'iss': str,
#   'version': int,
#   'client_id': str,
#   'origin_jti': str,
#   'event_id': str,
#   'token_use': str,
#   'scope': str,
#   'auth_time': int,
#   'exp': int,
#   'iat': int,
#   'jti': str,
#   'username': str


def get_access_token_claims_unique_id() -> str | None:
    from app.configs.contextvars import access_token_claims as ctx_access_token_claims

    try:
        access_token_claims = ctx_access_token_claims.value

        # user access token contain email
        if "email" in access_token_claims:
            return access_token_claims["email"]

        # fallback: user and service access token both contain client_id
        if "sub" in access_token_claims:
            return access_token_claims["sub"]

    except Exception as e:
        logger.error(f"Error retrieve unique id from access_token claims: {e}")

    return None
