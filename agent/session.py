"""Start a conversation: turn a JWT into the role and user id the graph uses.

The role comes from the backend (agent.api_client.authenticate), never from what the user types.
Phase 1 serves customers only; an admin token is refused until the staff tools have endpoints.
"""
from agent import api_client


class NotSupported(Exception):
    pass


def start_state(token: str | None) -> dict:
    """Fields to merge into the first graph input: {"role", "user_id"}.
    No token = guest customer (public product data only, no user id)."""
    if not (token or "").strip():
        return {"role": "customer", "user_id": ""}
    identity = api_client.authenticate(token)          # raises api_client.AuthError
    if identity["role"] != "customer":
        raise NotSupported("Staff and admin features are not available through the API yet; "
                           "sign in with a customer account.")
    return {"role": "customer", "user_id": identity["user_id"]}
