# src/cli/main.py
"""
German Credit Risk Suite - CLI Main Entry Point
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.cli.commands import cli  # noqa: E402


def main():
    """Main CLI entry point"""
    return cli()


if __name__ == "__main__":
    main()