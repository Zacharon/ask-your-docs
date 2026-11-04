"""The one error type the CLI turns into a readable message and a non-zero exit."""


class AskYourDocsError(Exception):
    """A failure the user can act on. The message must say what went wrong."""
