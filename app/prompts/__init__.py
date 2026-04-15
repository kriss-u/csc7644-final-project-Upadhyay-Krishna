import os


_TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")


def load_template(name: str) -> str:
    """Load a prompt template by agent name (without .txt extension)."""
    path = os.path.join(_TEMPLATES_DIR, f"{name}.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
