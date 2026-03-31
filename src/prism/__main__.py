"""Entry point for python -m prism."""

from dotenv import load_dotenv

load_dotenv()

from prism.cli.app import main

main()
