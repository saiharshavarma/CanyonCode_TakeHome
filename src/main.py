import argparse
import sys

from src.agent import run_agent 

def run_repl() -> None:
    print("Camera Feed Query Agent")
    print("Ask about feeds, encoder, or decoder. Type 'exit' to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        print(run_agent(q))


def run_file(path: str) -> int:
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.readlines()]
    except Exception as e:
        print(f"Failed to read {path}: {e}", file=sys.stderr)
        return 1
    for q in lines:
        if not q:
            continue
        print(f"\nQ: {q}")
        print(run_agent(q))
    return 0


def run_demo() -> None:
    examples = [
        "Which camera IDs cover the PAC theater with the best clarity?",
        "List feeds using H.265 with frame rate at least 30 fps.",
        "Top 5 feeds by clarity in PAC.",
        "Which decoders are likely to drop frames for 4K feeds at 60 fps?",
    ]
    for q in examples:
        print(f"\nQ: {q}")
        print(run_agent(q))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Camera Feed Query Agent")
    parser.add_argument("--query", "-q", type=str, help="Run a single query and exit")
    parser.add_argument("--file", "-f", type=str, help="Run queries from a text file (one per line)")
    parser.add_argument("--demo", action="store_true", help="Run a few sample queries")
    args = parser.parse_args(argv)

    if args.query:
        print(run_agent(args.query))
        return 0
    if args.file:
        return run_file(args.file)
    if args.demo:
        run_demo()
        return 0

    run_repl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())