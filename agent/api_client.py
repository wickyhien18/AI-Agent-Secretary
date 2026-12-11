"""HTTP client for the Pharmacy Wicky backend (REST + JWT).

Rules:
- The agent never holds the JWT signing key (HS256 is symmetric: whoever holds it can sign an admin
  token). The token is verified by the backend: GET /api/auth/profile answers 401 for a bad,
  expired or revoked token, and tells us the user's id and role.
- A role read from an unverified token is never trusted. The token's `exp` is read only to reject
  early (this can only make the check stricter).
- Only GET requests are made, so retrying them is safe (Render cold start, 502/503/504, timeouts).
- Errors are turned into short messages for the model: no URL, token or stack trace in them.
"""
import base64
import hashlib
import json
import os
import time

import httpx

from agent import env  # noqa: F401  (loads .env before the variables below are read)

BASE_URL = os.getenv("PHARMACY_API_URL", "").rstrip("/")
TIMEOUT = float(os.getenv("PHARMACY_API_TIMEOUT", "40"))   # a sleeping Render service needs ~30 s
ATTEMPTS = 3
RETRY_STATUSES = {502, 503, 504}
PROFILE_TTL = 30                                            # seconds a verified token is remembered
MAX_RETRY_AFTER = 20

ROLE_MAP = {"ROLE_CUSTOMER": "customer", "ROLE_ADMIN": "admin"}

_profile_cache: dict = {}   # sha256(token) -> (expires_at, identity)


class ApiError(Exception):
    """kind: 'auth' (401), 'forbidden' (403), 'not_found', 'rate_limited', 'unavailable', 'bad_response'."""
    def __init__(self, kind: str, message: str = ""):
        super().__init__(message or kind)
        self.kind = kind


class AuthError(Exception):
    """The token is missing, expired, rejected by the backend, or has no usable role."""


def sleep(seconds: float) -> None:   # separate function so tests can skip the waiting
    time.sleep(seconds)


def _client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, follow_redirects=False)


def get(path: str, params: dict | None = None, token: str = ""):
    """GET and return the `data` part of the backend's {success, message, data} envelope."""
    if not BASE_URL:
        raise ApiError("unavailable", "PHARMACY_API_URL is not set")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
    last = "unavailable"
    with _client() as client:
        for attempt in range(ATTEMPTS):
            try:
                response = client.get(BASE_URL + path, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError):
                last = "unavailable"
            else:
                status = response.status_code
                if status == 200:
                    try:
                        body = response.json()
                    except ValueError:
                        raise ApiError("bad_response", "not JSON")
                    if not isinstance(body, dict) or body.get("success") is False:
                        raise ApiError("bad_response", "unexpected body")
                    return body.get("data")
                if status == 401:
                    raise ApiError("auth")
                if status == 403:
                    raise ApiError("forbidden")
                if status == 404:
                    raise ApiError("not_found")
                if status == 429:
                    wait = _retry_after(response)
                    if wait is None or attempt == ATTEMPTS - 1:
                        raise ApiError("rate_limited")
                    sleep(wait)
                    continue
                if status not in RETRY_STATUSES:
                    raise ApiError("bad_response", f"status {status}")
                last = "unavailable"
            if attempt < ATTEMPTS - 1:
                sleep(2 * (attempt + 1))
    raise ApiError(last)


def _retry_after(response) -> float | None:
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return wait if 0 <= wait <= MAX_RETRY_AFTER else None


def _claims(token: str) -> dict:
    """Payload of a JWT WITHOUT verifying it. Only used to reject an expired token early."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        data = json.loads(base64.urlsafe_b64decode(payload))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def authenticate(token: str) -> dict:
    """Verify a token with the backend. Returns {"user_id": str, "role": "customer"|"admin", "name": str}.
    Raises AuthError; never returns a role the backend did not state."""
    token = (token or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if token.count(".") != 2:
        raise AuthError("The sign-in token is missing or malformed.")
    exp = _claims(token).get("exp")
    if isinstance(exp, (int, float)) and exp <= time.time():
        raise AuthError("The sign-in token has expired. Sign in again.")
    key = hashlib.sha256(token.encode()).hexdigest()
    cached = _profile_cache.get(key)
    if cached and cached[0] > time.monotonic():
        return dict(cached[1])
    try:
        data = get("/api/auth/profile", token=token)
    except ApiError as error:
        if error.kind == "auth":
            raise AuthError("The sign-in token was rejected or has expired. Sign in again.")
        raise AuthError(f"Could not verify the sign-in ({error.kind}); try again later.")
    identity = parse_profile(data)
    _profile_cache[key] = (time.monotonic() + PROFILE_TTL, identity)
    return dict(identity)


def parse_profile(data) -> dict:
    """Read user id and role from the profile response. Anything missing or unknown fails closed."""
    if isinstance(data, dict) and isinstance(data.get("user"), dict):
        data = data["user"]
    if not isinstance(data, dict):
        raise AuthError("The profile response was not understood.")
    user_id = data.get("userId", data.get("id"))
    role = data.get("role", data.get("roleName"))
    if isinstance(role, dict):
        role = role.get("name", role.get("roleName"))
    role = ROLE_MAP.get(str(role or "").strip().upper())
    if user_id in (None, "") or role is None:
        raise AuthError("The profile has no recognised user id or role.")
    return {"user_id": str(user_id), "role": role,
            "name": str(data.get("userName", data.get("fullName", "")) or "")}


def clear_cache() -> None:
    _profile_cache.clear()
