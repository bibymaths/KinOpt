"""``kinopt-app`` / ``python -m kinopt.app``: start the GUI server and open it in the browser."""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path


def main(argv=None) -> int:
    """Start the GUI for a working folder; stop with Ctrl+C.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit status.
    """
    from kinopt.app.backend import DEFAULT_MAX_UPLOAD_BYTES, Session
    from kinopt.app.server import make_server, url

    p = argparse.ArgumentParser(prog="kinopt-app", description="KinOpt's guided GUI in the browser (local only).")
    p.add_argument("--workdir", type=Path, default=Path("kinopt-app"),
                   help="working folder: uploads and runs are written only here (default ./kinopt-app)")
    p.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free port)")
    p.add_argument("--max-upload-mb", type=float, default=DEFAULT_MAX_UPLOAD_BYTES / 2**20,
                   help="largest accepted upload in MB (default 50)")
    p.add_argument("--config", type=Path, default=None,
                   help="config.toml whose settings pre-fill the configuration (default: the one above the working "
                        "directory, or in a clone the repository's; without one, enter the time points)")
    p.add_argument("--no-browser", action="store_true", help="only print the URL")
    args = p.parse_args(argv)

    config = args.config
    if config is None:
        import config_loader
        try:
            config = config_loader._project_root() / "config.toml"
        except FileNotFoundError:
            config = None
    session = Session(args.workdir, max_upload_bytes=int(args.max_upload_mb * 2**20), config=config)
    httpd = make_server(session, port=args.port)
    link = url(httpd, session)
    print(f"KinOpt app, working folder {session.workdir}")
    print(f"Settings from {session.config}" if session.config else
          "No config.toml found: enter the time points under Advanced options (or pass --config)")
    print(f"Open (the link contains this session's token; do not share it): {link}")
    print("Stop with Ctrl+C.", flush=True)
    if not args.no_browser:
        webbrowser.open(link)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for run in session.runs():
            if run["state"] == "running":
                session.cancel(run["run"])
        httpd.server_close()
    return 0


def console_main() -> None:
    """Console script ``kinopt-app``: `main` with a clean exit (``kinopt._exit.run_and_exit``)."""
    from kinopt._exit import run_and_exit
    run_and_exit(main)


if __name__ == "__main__":
    console_main()
