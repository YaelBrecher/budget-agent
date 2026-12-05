"""Entry point for the PyInstaller executable (and `python run_cli.py`)."""

from agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
