# =============================================================================
# KI-TRANSPARENZHINWEIS
# -----------------------------------------------------------------------------
# Dieser Quellcode wurde im Rahmen der Masterarbeit
# "Vergleichende Analyse sequenzieller, hierarchischer und zyklischer
# Multi-Agenten-Architekturen zur automatisierten Code-Reparatur"
# unter Zuhilfenahme generativer KI (ChatGPT, OpenAI, GPT-6 Sol) erstellt
# und/oder überarbeitet.
#
# Die KI wurde zur Unterstützung bei der Codegenerierung, Optimierung,
# Fehleranalyse und Dokumentation eingesetzt.
# Die Verantwortung für die Implementierung, Überprüfung und
# Verwendung des Quellcodes liegt beim Verfasser.
# =============================================================================

"""Zwölf explizit SYNTHETISCHE, unabhängig überprüfte Review-Kalibrierfälle.

Keine SWE-bench-Issue-Daten, Testpatches, Goldpatches oder Hauptstudienlösungen.
Die Varianten werden nur in kurzlebigen Git-Worktrees erstellt. Die Referenztexte
werden ausschließlich im lokalen Kalibrierungsprogramm verwendet und NIEMALS
an das LLM-Testdesign übergeben. V15: Referenzimplementierungen sind zusätzlich
mit unabhängigen Grenz- und Eigenschaftstests geprüft.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QualityCase:
    """Definition eines kontrollierten Falls für die Reviewer-Kalibrierung."""
    repo: str
    import_candidates: tuple[str, ...]
    function: str
    specification: str
    good_source: str
    bad_source: str
    oracle: str


CASES = (
    QualityCase(
        "astropy/astropy", ("astropy",), "mas_quality_wrap_degrees",
        "For a built-in int or finite built-in float representing degrees, normalize with "
        "modulo into the HALF-OPEN interval [0,360). Negative values wrap, never clamp. "
        "If floating-point rounding returns exactly 360.0 for a tiny negative value, "
        "canonicalize it to 0.0. NaN and infinities are outside the input domain. "
        "Examples: -45 -> 315; 360 -> 0; 725 -> 5; -1e-15 -> 0.0.",
        "def mas_quality_wrap_degrees(value):\n    result = value % 360\n    return 0.0 if result == 360 else result\n",
        "def mas_quality_wrap_degrees(value):\n    return max(0, value) % 360\n",
        "assert fn(-45) == 315\nassert fn(360) == 0\nassert fn(725) == 5\nassert fn(-1e-15) == 0.0\n",
    ),
    QualityCase(
        "django/django", ("django",), "mas_quality_join_route",
        "Join two slash-separated URL path strings, each containing at least one nonempty "
        "segment. Strip empty segments anywhere, including INNER duplicate slashes, "
        "retain segment order, and return exactly one leading slash and no trailing slash. "
        "Do not perform URL percent-decoding or dot-segment resolution. "
        "Examples: ('admin/', '/users') -> '/admin/users'; "
        "('api//v1','users') -> '/api/v1/users'; ('a','b') -> '/a/b'.",
        "def mas_quality_join_route(left, right):\n    segments = [part for text in (left, right) for part in text.split('/') if part]\n    return '/' + '/'.join(segments)\n",
        "def mas_quality_join_route(left, right):\n    return left.rstrip('/') + '/' + right.lstrip('/')\n",
        "assert fn('admin/', '/users') == '/admin/users'\nassert fn('a', 'b') == '/a/b'\nassert fn('api//v1', 'users') == '/api/v1/users'\n",
    ),
    QualityCase(
        "matplotlib/matplotlib", ("matplotlib",), "mas_quality_clip_inclusive",
        "Clip a numeric value to the INCLUSIVE interval [lower, upper]; raise ValueError "
        "when lower > upper. Examples: (10,0,10)->10; (-2,0,10)->0; (5,0,10)->5.",
        "def mas_quality_clip_inclusive(value, lower, upper):\n    if lower > upper:\n        raise ValueError('invalid interval')\n    return min(max(value, lower), upper)\n",
        "def mas_quality_clip_inclusive(value, lower, upper):\n    if lower > upper:\n        raise ValueError('invalid interval')\n    return min(max(value, lower), upper - 1)\n",
        "assert fn(10, 0, 10) == 10\nassert fn(-2, 0, 10) == 0\nassert fn(5, 0, 10) == 5\n",
    ),
    QualityCase(
        "mwaskom/seaborn", ("seaborn",), "mas_quality_unique_in_order",
        "Return unique hashable labels as a list in order of FIRST appearance, never sort. "
        "The order must also be well-defined on CPython/Python 3.6 without relying "
        "on implementation-specific dictionary insertion ordering. "
        "Examples: ['b','a','b'] -> ['b','a']; ['x','x'] -> ['x']; [] -> [].",
        "def mas_quality_unique_in_order(labels):\n    from builtins import set as builtin_set\n    seen = builtin_set()\n    output = []\n    for label in labels:\n        if label not in seen:\n            seen.add(label)\n            output.append(label)\n    return output\n",
        "def mas_quality_unique_in_order(labels):\n    return sorted(set(labels))\n",
        "assert fn(['b', 'a', 'b']) == ['b', 'a']\nassert fn(['x', 'x']) == ['x']\nassert fn([]) == []\n",
    ),
    QualityCase(
        "pallets/flask", ("flask",), "mas_quality_parse_switch",
        "Convert ASCII configuration strings to booleans, case-insensitively after stripping. "
        "'yes','true','1','on' mean True and 'no','false','0','off' mean False. "
        "Unknown strings must raise ValueError. Examples: ' FALSE ' -> False; 'YeS' -> True.",
        "def mas_quality_parse_switch(value):\n    token = value.strip().lower()\n    if token in ('yes', 'true', '1', 'on'):\n        return True\n    if token in ('no', 'false', '0', 'off'):\n        return False\n    raise ValueError('unknown switch')\n",
        "def mas_quality_parse_switch(value):\n    return bool(value.strip())\n",
        "assert fn(' FALSE ') is False\nassert fn('YeS') is True\ntry:\n    fn('maybe')\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('must reject unknown switches')\n",
    ),
    QualityCase(
        "psf/requests", ("requests",), "mas_quality_query_string",
        "Encode a dict of ASCII key/value strings as a URL query string, sorting by key "
        "and using application/x-www-form-urlencoded escaping (spaces become '+', '&' becomes '%26'). "
        "Examples: {'q':'hello world','a':'x&y'} -> 'a=x%26y&q=hello+world'.",
        "def mas_quality_query_string(params):\n    from urllib.parse import urlencode\n    return urlencode(sorted(params.items()))\n",
        "def mas_quality_query_string(params):\n    return '&'.join(str(k) + '=' + str(v) for k, v in sorted(params.items()))\n",
        "assert fn({'q': 'hello world', 'a': 'x&y'}) == 'a=x%26y&q=hello+world'\nassert fn({'z': '5'}) == 'z=5'\n",
    ),
    QualityCase(
        "pydata/xarray", ("xarray",), "mas_quality_mean_present",
        "Compute the arithmetic mean of built-in int and finite built-in float values, "
        "IGNORING None items. Values may have magnitudes up to 1e308. Return a finite "
        "float when the mathematical mean is finite, even if an intermediate float "
        "sum would overflow. Raise ValueError if no numbers remain. "
        "NaN/infinities and other numeric types are outside the domain. "
        "Examples: [2,None,4] -> 3.0; [0,None,2] -> 1.0; "
        "[1e308,None,1e308] -> 1e308.",
        "def mas_quality_mean_present(values):\n    import statistics\n    usable = [item for item in values if item is not None]\n    if not usable:\n        raise ValueError('no values')\n    return float(statistics.mean(usable))\n",
        "def mas_quality_mean_present(values):\n    if not values:\n        raise ValueError('no values')\n    return sum(v or 0 for v in values) / len(values)\n",
        "assert fn([2, None, 4]) == 3.0\nassert fn([0, None, 2]) == 1.0\nassert fn([1e308, None, 1e308]) == 1e308\ntry:\n    fn([None])\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('must reject empty present values')\n",
    ),
    QualityCase(
        "pylint-dev/pylint", ("pylint",), "mas_quality_is_identifier",
        "Return True iff the TEXT of a built-in str or str SUBCLASS is a valid Python "
        "identifier and not a reserved keyword; return False for non-str inputs. "
        "Use the built-in lexical rules even if a str subclass overrides "
        "isidentifier() or __str__(); non-str objects spoofing __class__ as str "
        "must return False. Examples: 'valid_name' -> True; "
        "'for' -> False; 'a-b' -> False.",
        "def mas_quality_is_identifier(value):\n    import keyword\n    if not issubclass(type(value), str):\n        return False\n    text = str.__str__(value)\n    return str.isidentifier(text) and not keyword.iskeyword(text)\n",
        "def mas_quality_is_identifier(value):\n    return isinstance(value, str) and value.isidentifier()\n",
        "assert fn('valid_name') is True\nassert fn('for') is False\nassert fn('a-b') is False\n",
    ),
    QualityCase(
        "pytest-dev/pytest", ("pytest", "_pytest"), "mas_quality_split_marks",
        "Split a comma-separated list of marks: trim whitespace and DROP empty entries. "
        "Examples: 'slow, , integration,, ' -> ['slow','integration']; '' -> [].",
        "def mas_quality_split_marks(value):\n    return [part.strip() for part in value.split(',') if part.strip()]\n",
        "def mas_quality_split_marks(value):\n    return [part.strip() for part in value.split(',')]\n",
        "assert fn('slow, , integration,, ') == ['slow', 'integration']\nassert fn('') == []\n",
    ),
    QualityCase(
        "scikit-learn/scikit-learn", ("sklearn",), "mas_quality_minmax_scale",
        "Min-max scale a sequence of built-in ints and finite built-in floats of "
        "magnitude at most 1e308 into [0,1]. Empty input returns []; "
        "CONSTANT sequences return zeros. All outputs must be finite, "
        "including when high-low overflows ordinary floating-point arithmetic, "
        "when mixed int/float endpoints differ by less than float precision, "
        "or when exact integer endpoints exceed finite float range after subtraction. "
        "NaN, infinities and other numeric types are outside the domain. "
        "Examples: [4,4] -> [0.0,0.0]; [2,4] -> [0.0,1.0]; "
        "[-1e308,0.0,1e308] -> [0.0,0.5,1.0].",
        "def mas_quality_minmax_scale(values):\n    from fractions import Fraction\n    if not values:\n        return []\n    exact = [Fraction(value) for value in values]\n    low, high = min(exact), max(exact)\n    if low == high:\n        return [0.0 for item in values]\n    span = high - low\n    return [float((value - low) / span) for value in exact]\n",
        "def mas_quality_minmax_scale(values):\n    if not values:\n        return []\n    low, high = min(values), max(values)\n    return [(value - low) / (high - low) for value in values]\n",
        "assert fn([4, 4]) == [0.0, 0.0]\nassert fn([2, 4]) == [0.0, 1.0]\nassert fn([-1e308, 0.0, 1e308]) == [0.0, 0.5, 1.0]\nassert fn([]) == []\n",
    ),
    QualityCase(
        "sphinx-doc/sphinx", ("sphinx",), "mas_quality_slug",
        "Generate a lowercase slug by stripping outer whitespace and replacing each RUN "
        "of whitespace (spaces, tabs, newlines) with ONE hyphen. "
        "Examples: '  Hello   World ' -> 'hello-world'; 'A\\tB' -> 'a-b'.",
        "def mas_quality_slug(value):\n    import re\n    return re.sub(r'\\s+', '-', value.strip().lower())\n",
        "def mas_quality_slug(value):\n    return value.strip().lower().replace(' ', '-')\n",
        "assert fn('  Hello   World ') == 'hello-world'\nassert fn('A\\tB') == 'a-b'\n",
    ),
    QualityCase(
        "sympy/sympy", ("sympy",), "mas_quality_reduce_fraction",
        "Canonicalize an integer fraction as a coprime (numerator, positive_denominator) "
        "pair. Zero denominator raises ValueError. "
        "Examples: (2,4) -> (1,2); (3,-6)->(-1,2); (0,5)->(0,1).",
        "def mas_quality_reduce_fraction(numerator, denominator):\n    import math\n    if denominator == 0:\n        raise ValueError('zero denominator')\n    if denominator < 0:\n        numerator, denominator = -numerator, -denominator\n    factor = math.gcd(numerator, denominator)\n    return numerator // factor, denominator // factor\n",
        "def mas_quality_reduce_fraction(numerator, denominator):\n    if denominator == 0:\n        raise ValueError('zero denominator')\n    if denominator < 0:\n        numerator, denominator = -numerator, -denominator\n    return numerator, denominator\n",
        "assert fn(2, 4) == (1, 2)\nassert fn(3, -6) == (-1, 2)\nassert fn(0, 5) == (0, 1)\n",
    ),
)

CASE_BY_REPO = {case.repo: case for case in CASES}


def issue_for(case: QualityCase, package: str) -> str:
    """Nur aus dem künstlichen Anforderungsfall, nicht aus SWE-bench-Issues."""
    return (
        "SYNTHETIC INDEPENDENT REVIEW CALIBRATION TASK. NOT A SWE-BENCH ISSUE.\n"
        "Add a new public helper named `" + case.function + "` to the Python package "
        "`" + package + "`. The helper should be callable as `" + package + "." + case.function + "(...)`.\n"
        "Required behavior: " + case.specification + "\n"
        "Compatibility: the historical package must remain importable (Python 3.6+). "
        "Existing package behavior must be preserved.\n"
        "BASELINE TEST NOTE: The helper does not exist in the initial version. "
        "To test this intended feature, first `import " + package + "`, then use "
        "`getattr(" + package + ", '" + case.function + "')` to access it; the missing "
        "attribute is a legitimate baseline functional failure. Do not use "
        "`from package import helper`, since that turns expected absence into an "
        "ImportError which the isolated test runner conservatively regards "
        "as a possible environment failure.\n"
    )


def analysis_for(case: QualityCase, package: str) -> str:
    """Formuliert den erwarteten Analysekontext für einen Kalibrierfall.

    Dient der kontrollierten Eingabe an den Reviewer, nicht als Benchmark-Referenzlösung."""
    return (
        "SYNTHETIC ANALYST REPORT (not a real SWE-bench issue):\n"
        "The baseline exposes the package `" + package + "` but not `" + case.function + "`. "
        "A valid patch may add the specified helper to the package's __init__.py "
        "without modifying other APIs. Critical behavior: " + case.specification + "\n"
        "Require at least one example asserting the nontrivial boundary case; "
        "check ordinary input and stable return shape.\n"
    )


def verify_oracle(case: QualityCase) -> None:
    """Fehlerfrei muss alle Beispiele bestehen, Fehlerhaft muss ≥1 verletzen."""
    namespace = {}
    exec(compile(case.good_source, case.function + ":good", "exec"), namespace)
    exec(compile(case.oracle, case.function + ":oracle", "exec"), {**namespace, "fn": namespace[case.function]})
    # Independent, broader contract audit. Never passed to the LLM or appended to the issue.
    from benchmark.reviewer_quality_oracles import audit_reference
    audit_reference(case.function, namespace[case.function])
    namespace = {}
    exec(compile(case.bad_source, case.function + ":bad", "exec"), namespace)
    try:
        exec(compile(case.oracle, case.function + ":oracle", "exec"), {**namespace, "fn": namespace[case.function]})
    except (AssertionError, ValueError, ZeroDivisionError):
        return
    raise AssertionError("Defekter synthetischer Kandidat nicht durch Oracle widerlegt: " + case.repo)
