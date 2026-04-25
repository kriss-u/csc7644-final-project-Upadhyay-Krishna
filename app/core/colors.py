"""
ANSI color palette for the Debate Coach CLI.

Uses only standard (non-bright) ANSI colors that have sufficient contrast on
both dark and light terminal backgrounds.  No theme detection needed.

  Avoided: bright white (97), light gray (37), bright cyan (96),
           bright green (92) — all too faint on white backgrounds.
  Used:    standard blue/red/green/magenta/cyan (34/31/32/35/36) and
           dark gray (90) for muted text.  Prominent neutral headers use
           BOLD with no color escape, yielding bold-white on dark terminals
           and bold-black on light terminals.

Color roles:
  USER            — blue           (your turns)
  USER_OPPONENT   — cyan           (your turns in opponent mode)
  OPPONENT        — red            (AI opponent)
  COACH           — green          (AI coach)
  RESEARCH_SIDE_A — cyan           (first research side)
  RESEARCH_SIDE_B — magenta        (second research side)
  RESEARCH_CLAIM  — blue           (argument headline)
  RESEARCH_NUM    — cyan           (argument index numbers)
  RESEARCH_REASON — dark gray      (supporting reasoning, muted)
  EVAL_HEADER     — magenta        (evaluation section title)
  EVAL_SCORE      — cyan           (score row labels)
  score_color()   — green/cyan/red (traffic-light)
  EVAL_SUMMARY    — bold default   (evaluation narrative)
  SPINNER         — cyan           (waiting animation)
  INFO            — dark gray      (system / instruction messages)
  MENU_PROMPT     — bold default   (menu question text)
  MENU_NUMBER     — cyan           (numbered list items)
  POSITION        — blue           (chosen debate stance)
  EVAL_STREAM     — dark gray      (transient JSON stream, gets cleared)
"""

# ── Primitives ────────────────────────────────────────────────────────────────
RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"

# ── Universal color palette ───────────────────────────────────────────────────
# Standard (non-bright) codes only — readable on both dark and light backgrounds.
_BLUE      = "\033[34m"
_RED       = "\033[31m"
_GREEN     = "\033[32m"
_MAGENTA   = "\033[35m"
_CYAN      = "\033[36m"
_DARK_GRAY = "\033[90m"

# ── Semantic roles ────────────────────────────────────────────────────────────

# Conversational agents
USER          = _BLUE
USER_OPPONENT = _CYAN
OPPONENT      = _RED
COACH         = _GREEN

# Research output
# RESEARCH_HEADER uses "" so that BOLD applied at call sites passes through,
# yielding bold-white on dark terminals and bold-black on light terminals.
RESEARCH_HEADER = ""
RESEARCH_SIDE_A = _CYAN
RESEARCH_SIDE_B = _MAGENTA
RESEARCH_NUM    = _CYAN
RESEARCH_CLAIM  = _BLUE
RESEARCH_REASON = _DARK_GRAY

# Session evaluation
EVAL_HEADER  = _MAGENTA
EVAL_SCORE   = _CYAN
EVAL_SUMMARY = ""          # BOLD at call site; see RESEARCH_HEADER note above

# UI chrome
POSITION    = _BLUE
INFO        = _DARK_GRAY
SPINNER     = _CYAN
MENU_PROMPT = ""           # BOLD at call site; see RESEARCH_HEADER note above
MENU_NUMBER = _CYAN

EVAL_STREAM = _DARK_GRAY   # transient JSON — muted but readable on both backgrounds

# ── Dynamic colour helpers ────────────────────────────────────────────────────

_SIDE_COLORS = (RESEARCH_SIDE_A, RESEARCH_SIDE_B)


def side_color(index: int) -> str:
    """Alternate between the two research-side colours by index."""
    return _SIDE_COLORS[index % 2]


def score_color(value: int) -> str:
    """Traffic-light colour based on a 1–5 score."""
    if value >= 4:
        return _GREEN
    if value == 3:
        return _CYAN
    return _RED


# ── Formatting helpers ────────────────────────────────────────────────────────

def c(color: str, text: str, bold: bool = False) -> str:
    """Wrap *text* in *color*, optionally bold, always reset at end."""
    prefix = BOLD if bold else ""
    return f"{prefix}{color}{text}{RESET}"


def header(text: str, color: str = "") -> str:
    """Bold section header. Defaults to EVAL_HEADER when color is omitted."""
    return c(color or EVAL_HEADER, text, bold=True)


def info(text: str) -> str:
    """System / instruction message in the INFO (dark gray) color."""
    return c(INFO, text)
