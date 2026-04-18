"""
ANSI color palette for the Debate Coach CLI.

Color roles:
  USER            — bright blue      (your turns)
  OPPONENT        — bright red       (AI opponent turns)
  COACH           — bright green     (AI coach turns)
  RESEARCH_SIDE_A — cyan             (first research side)
  RESEARCH_SIDE_B — magenta          (second research side)
  RESEARCH_CLAIM  — bright white     (argument headline)
  RESEARCH_REASON — light gray       (supporting reasoning, no dim)
  EVAL_HEADER     — bright magenta   (evaluation section title)
  EVAL_SCORE      — bright cyan      (score label column)
  score_color()   — green/cyan/red   (traffic-light based on value)
  EVAL_SUMMARY    — bright white     (evaluation narrative)
  SPINNER         — bright cyan      (waiting animation)
  INFO            — light gray       (system messages)
  MENU_NUMBER     — cyan             (numbered choices)
  POSITION        — bright blue      (chosen debate stance)
  EVAL_STREAM     — dark gray        (transient JSON stream, gets cleared)
"""

# ── Primitives ────────────────────────────────────────────────────────────────
RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"   # reserved for spinner/animation chrome only

# ── Raw colour codes — no yellow/amber (avoids the orange-on-dark-bg problem) ─
_BLUE_BR   = "\033[94m"   # bright blue
_RED_BR    = "\033[91m"   # bright red
_GREEN_BR  = "\033[92m"   # bright green
_MAGENTA_BR= "\033[95m"   # bright magenta
_CYAN_BR   = "\033[96m"   # bright cyan
_WHITE_BR  = "\033[97m"   # bright white
_DARK_GRAY = "\033[90m"   # dark gray  (bright black)

_BLUE      = "\033[34m"   # blue
_MAGENTA   = "\033[35m"   # magenta
_CYAN      = "\033[36m"   # cyan
_GRAY      = "\033[37m"   # light gray / normal white

# ── Semantic roles ────────────────────────────────────────────────────────────

# Conversational agents
USER          = _BLUE_BR
USER_OPPONENT = _CYAN_BR   # user text when in opponent mode
OPPONENT      = _RED_BR
COACH         = _GREEN_BR

# Research output
RESEARCH_HEADER = _WHITE_BR   # used bold — clean, academic
RESEARCH_SIDE_A = _CYAN       # first debate side
RESEARCH_SIDE_B = _MAGENTA    # second debate side
RESEARCH_NUM    = _CYAN_BR    # argument index numbers
RESEARCH_CLAIM  = _BLUE_BR    # the claim headline (distinct from side-title cyan/magenta)
RESEARCH_REASON = _GRAY       # supporting reasoning (lighter, never dimmed)

# Session evaluation
EVAL_HEADER  = _MAGENTA_BR
EVAL_SCORE   = _CYAN_BR       # score row labels
EVAL_SUMMARY = _WHITE_BR      # narrative paragraph

# UI chrome
POSITION    = _BLUE_BR    # user's chosen debate stance
INFO        = _GRAY       # system / instruction messages
SPINNER     = _CYAN_BR    # spinner frame glyph
MENU_PROMPT = _WHITE_BR   # menu question text
MENU_NUMBER = _CYAN       # numbered list items

EVAL_STREAM = DIM         # transient JSON while evaluating — dim matches spinner style

# ── Dynamic colour helpers ────────────────────────────────────────────────────

_SIDE_COLORS = (RESEARCH_SIDE_A, RESEARCH_SIDE_B)


def side_color(index: int) -> str:
    """Alternate between the two research-side colours by index."""
    return _SIDE_COLORS[index % 2]


def score_color(value: int) -> str:
    """Traffic-light colour based on a 1–5 score."""
    if value >= 4:
        return _GREEN_BR
    if value == 3:
        return _CYAN_BR
    return _RED_BR


# ── Formatting helpers ────────────────────────────────────────────────────────

def c(color: str, text: str, bold: bool = False) -> str:
    """Wrap *text* in *color*, optionally bold, always reset at end."""
    prefix = BOLD if bold else ""
    return f"{prefix}{color}{text}{RESET}"


def header(text: str, color: str = EVAL_HEADER) -> str:
    """Bold section header in *color*."""
    return c(color, text, bold=True)


def info(text: str) -> str:
    """System / instruction message in the INFO (light gray) color."""
    return c(INFO, text)
