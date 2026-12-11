"""Terminal client for the customer role (REST backend).

  .env (project root):  PHARMACY_API_URL=https://<backend>
                        PHARMACY_TOKEN=<access token>   (optional; no token = guest, public product data only)
  (a variable exported in the shell wins over .env)
  python customer_cli.py

The token is read from .env or the environment, or typed without echo; it is never taken from argv (it would
show in the process list and shell history). The role comes from the backend, not from this program.
"""
import getpass
import os
import sys
import uuid

from agent import env  # noqa: F401  (loads .env first)
from langchain_core.messages import HumanMessage

from agent import api_client, graph as g, session


def main() -> int:
    if not api_client.BASE_URL:
        print("Set PHARMACY_API_URL first.")
        return 2
    token = os.getenv("PHARMACY_TOKEN") or getpass.getpass("Access token (Enter = guest): ")
    try:
        start = session.start_state(token)
    except api_client.AuthError as error:
        print(f"Sign-in failed: {error}")
        return 1
    except session.NotSupported as error:
        print(error)
        return 1
    print("Signed in as a customer." if start["user_id"] else "Guest mode (product information only).")
    g.use_model(fallback=True)
    graph = g.build_graph()
    config = {"configurable": {"thread_id": f"cust-{uuid.uuid4()}"}}
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text.lower() in {"exit", "quit"}:
            return 0
        if not text:
            continue
        try:
            result = graph.invoke({"messages": [HumanMessage(content=text)], **start, "step_count": 0,
                                   "plan": [], "current_step": 0, "tool_rounds": 0}, config=config)
        except (g.RateLimitStop, g.NetworkStop) as error:
            print(f"The assistant is busy, please try again in a moment. ({type(error).__name__})")
            continue
        print("Assistant:", g.text_of(result["messages"][-1].content))
        print(g.usage_summary())


if __name__ == "__main__":
    sys.exit(main())
