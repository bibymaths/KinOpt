"""``kinopt-app``: a guided GUI for KinOpt in the browser.

Steps: inputs → validation → configuration → run → results (tables and the run bundle). The server is the Python
standard library, the page is plain HTML/JS/CSS shipped in the package; it calls the same library functions as the
command line (``kinopt.api``, ``kinopt.bundle``). See ``kinopt.app.server`` for the security measures.
"""
from kinopt.app.backend import Session
from kinopt.app.server import make_server, url

__all__ = ["Session", "main", "make_server", "url"]


def main(argv=None) -> int:
    """Entry point of ``kinopt-app``: start the server, print the URL with the token, open the browser."""
    from kinopt.app.__main__ import main as _main
    return _main(argv)
