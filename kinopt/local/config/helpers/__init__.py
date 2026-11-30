"""Console helpers for kinopt.local."""


def location(path: str, label: str = None) -> str:
    """Return a terminal hyperlink (OSC 8 escape sequence) to a file path or URL.

    Args:
        path: File path or URL. A path without an ``http://``, ``https://`` or ``file://`` scheme gets
            ``file://`` prepended.
        label: Text to display. Defaults to ``path``.

    Returns:
        A string that shows ``label`` as a clickable link in terminals that support OSC 8 hyperlinks.
    """
    if label is None:
        label = path
    # Ensure the path is a URL (for file paths, prepend file://)
    if not (path.startswith("http://") or path.startswith("https://") or path.startswith("file://")):
        path = f"file://{path}"
    # ANSI escape sequence format: ESC ] 8 ; ; <URL> ESC \ <label> ESC ] 8 ; ; ESC \
    return f"\033]8;;{path}\033\\{label}\033]8;;\033\\"
