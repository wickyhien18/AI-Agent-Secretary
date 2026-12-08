import argparse

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent.graph import (CHAIN, DEBUG, NetworkStop, RateLimitStop, build_graph, completed_actions, list_models,
                         text_of, usage_summary, use_model)


def ask_role() -> str:
    while True:
        role = input("Role (staff/admin): ").strip().lower()
        if role in ("staff", "admin"):
            return role
        print("Please type staff or admin.")


def handle_interrupts(graph, result: dict, config: dict) -> dict:
    while "__interrupt__" in result:
        data = result["__interrupt__"][0].value
        print(f"\n[Approval needed] {data['action']}({data['args']})")
        answer = input("Approve? (yes/no): ").strip().lower()
        decision = "approve" if answer in ("yes", "y") else "reject"
        result = graph.invoke(Command(resume=decision), config=config)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Agent Secretary")
    parser.add_argument("--model", help="model name from models.toml")
    parser.add_argument("--user", default="demo-user", help="user id written to the audit log")
    parser.add_argument("--list-models", action="store_true", help="show the models and exit")
    parser.add_argument("--no-fallback", action="store_true",
                        help="stay on the chosen model even when it is rate limited")
    args = parser.parse_args()

    if args.list_models:
        names, default = list_models()
        print("\n".join(f"{'*' if name == default else ' '} {name}" for name in names))
        return

    try:
        alias = use_model(args.model, fallback=not args.no_fallback)
        graph = build_graph()
    except Exception as error:
        print(f"Could not set up the model: {error}")
        return
    print(f"Model: {alias}" + (f" (fallback: {', '.join(CHAIN[1:])})" if len(CHAIN) > 1 else ""))

    config = {"configurable": {"thread_id": "session-1"}}
    role = ask_role()
    print(f"Signed in as {args.user} ({role})")

    try:
        while True:
            question = input("\nYou: ").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit"):
                break
            try:
                result = graph.invoke(
                    {
                        "messages": [HumanMessage(content=question)],
                        "role": role,
                        "user_id": args.user,
                        "step_count": 0,
                        "plan": [],
                        "current_step": 0,
                        "tool_rounds": 0,
                    },
                    config=config,
                )
                result = handle_interrupts(graph, result, config)
            except (RateLimitStop, NetworkStop) as error:
                print(f"\nStopped: {error}")
                done = completed_actions(graph.get_state(config).values.get("messages", []))
                if done:
                    print("Before it stopped, this action DID go through:")
                    print("\n".join(f"  {line}" for line in "\n".join(done).splitlines()))
                continue
            print(f"\nAgent: {text_of(result['messages'][-1].content)}")
            if DEBUG:
                print(f"[{usage_summary()}]")
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")


if __name__ == "__main__":
    main()
