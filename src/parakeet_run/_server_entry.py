import typer

from parakeet_run.cli_server import main as run_server

app = typer.Typer(
    add_completion=False,
    help=(
        "Run the local transcription HTTP server. Prefer --preset for normal usage; "
        "use --runtime/--provider for advanced diagnostics."
    ),
    no_args_is_help=True,
)
app.command()(run_server)


if __name__ == "__main__":
    app()
