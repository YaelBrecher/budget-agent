"""Entry point for the desktop sidecar executable (and `python run_server.py`)."""

from agent.server import main

if __name__ == "__main__":
    raise SystemExit(main())
