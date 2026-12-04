"""Command entry point for forecasting, training, and tuning."""

import argparse
import os
from pathlib import Path
import runpy
import sys


COMMANDS = {
    "forecast": "forecast_day_ahead.py",
    "train": "train_hybrid_model.py",
    "tune": "tune_lgbm_hyperparameters.py",
}
COMMAND_HELP = {
    "forecast": "Generate a day-ahead forecast and plot",
    "train": "Train and evaluate the hybrid model",
    "tune": "Search for better model hyperparameters",
}


def main():
    parser = argparse.ArgumentParser(
        description="OMIE electricity price forecasting tools"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        commands.add_parser(
            command,
            add_help=command == "tune",
            help=COMMAND_HELP[command],
            description=COMMAND_HELP[command],
        )
    args, script_args = parser.parse_known_args()

    project_dir = Path(__file__).resolve().parent
    script_path = project_dir / COMMANDS[args.command]
    os.chdir(project_dir)
    sys.path.insert(0, str(project_dir))
    sys.argv = [str(script_path), *script_args]
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
