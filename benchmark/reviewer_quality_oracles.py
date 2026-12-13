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

"""Independent specification checks for the twelve synthetic calibration references.

These checks are NEVER included in the synthetic issue, analyst report, model
prompt, baseline repository or candidate patch. They validate the reference
implementations locally and provide deterministic metamorphic/boundary probes.

The checks are broader than the small example oracle in reviewer_quality_cases.
They are *calibration development*, not a fresh independent reviewer benchmark.
"""
from __future__ import annotations

from fractions import Fraction
import math
import random
from typing import Callable


def _expect_raises(exc_type, func, *args):
    """Prüft, dass ein Funktionsaufruf die angegebene Ausnahmeklasse auslöst."""
    try:
        func(*args)
    except exc_type:
        return
    raise AssertionError("Expected {} on input {!r}".format(exc_type.__name__, args))


def _approx(actual, expected, *, abs_tol=1e-12):
    """Prüft numerische Näherung unter der vorgegebenen Genauigkeit."""
    assert math.isfinite(actual), "nonfinite result: {!r}".format(actual)
    assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=abs_tol), (
        "actual={!r} expected={!r}".format(actual, expected))


def _wrap(fn):
    """Prüft die Behandlung von Wortumbrüchen einschließlich Grenzfällen."""
    cases = [(-1e-15, 0.0), (-45, 315), (360, 0), (725, 5),
             (-720, 0), (359.5, 359.5), (720.25, 0.25),
             (-1e308, -1e308 % 360)]
    for value, expected in cases:
        actual = fn(value)
        assert 0 <= actual < 360, (value, actual)
        _approx(float(actual), float(expected), abs_tol=1e-14)
    for val in range(-3600, 3601, 31):
        assert fn(val) == fn(val + 360), val


def _join_route(fn):
    """Prüft die kanonische Kombination von Routenbestandteilen."""
    pairs = {
        ("admin/", "/users"): "/admin/users",
        ("api//v1", "users"): "/api/v1/users",
        ("//a///b//", "///c//d//"): "/a/b/c/d",
        ("a", "b"): "/a/b",
        ("a/./b", "../c"): "/a/./b/../c",
    }
    for inputs, expected in pairs.items():
        actual = fn(*inputs)
        assert actual == expected, (inputs, actual, expected)
        assert actual.startswith('/') and not actual.startswith('//')
        assert not actual.endswith('/') and '//' not in actual


def _clip(fn):
    """Prüft das korrekte Begrenzen von Werten und Randfällen."""
    for low, high in [(-10, 10), (0, 0), (0, 10), (50, 100)]:
        for value in [-100, -10, -1, 0, 5, 10, 50, 75, 101]:
            expected = low if value < low else high if value > high else value
            assert fn(value, low, high) == expected
    _expect_raises(ValueError, fn, 1, 5, 4)


def _unique(fn):
    """Prüft die Entfernung doppelter Elemente bei erhaltener Reihenfolge."""
    cases = [([], []), (['b', 'a', 'b'], ['b', 'a']),
             (['x', 'x'], ['x']),
             ([('x', 2), 'a', ('x', 2), 'a'], [('x', 2), 'a']),
             ([7, 4, 7, 1, 4], [7, 4, 1])]
    for inp, expected in cases:
        assert fn(inp) == expected, (inp, fn(inp))
    random_gen = random.Random(9821)
    for _ in range(30):
        values = [random_gen.randrange(7) for _ in range(35)]
        unique = []
        for value in values:
            if value not in unique:
                unique.append(value)
        assert fn(values) == unique


def _switch(fn):
    """Prüft die Umwandlung verschiedener Texteingaben in boolesche Schalter."""
    for word in ('yes', 'true', '1', 'on'):
        assert fn(' ' + word.upper() + '\t') is True
    for word in ('no', 'false', '0', 'off'):
        assert fn('  ' + word.upper() + ' ') is False
    for word in ('maybe', '', '  ', 'y', '2'):
        _expect_raises(ValueError, fn, word)


def _query(fn):
    """Prüft das korrekte und stabile Kodieren von URL-Query-Parametern."""
    from urllib.parse import parse_qsl
    cases = [({}, ''), ({'z': '5'}, 'z=5'),
             ({'q': 'hello world', 'a': 'x&y'}, 'a=x%26y&q=hello+world'),
             ({'a b': '?/#', 'z': 'x+y'}, 'a+b=%3F%2F%23&z=x%2By')]
    for original, expected in cases:
        result = fn(original)
        assert result == expected, (original, result)
        assert dict(parse_qsl(result, keep_blank_values=True)) == original


def _mean(fn):
    """Prüft Mittelwertberechnung mit fehlenden und extremen Zahlenwerten."""
    from fractions import Fraction
    cases = [[2, None, 4], [0, None, 2], [None], [],
             [1e308, None, 1e308], [1e308, -1e308, None],
             [-1e308, -1e308], [1, 2, 3], [1e-300, 3e-300],
             [-5, 0, None, 5]]
    for values in cases:
        filtered = [v for v in values if v is not None]
        if not filtered:
            _expect_raises(ValueError, fn, values)
        else:
            exact = sum((Fraction(x) for x in filtered), Fraction(0)) / len(filtered)
            expected = float(exact)
            actual = fn(values)
            _approx(float(actual), expected)
    for values in ([1, 2, 3], [0.5, 1.5, 2.5], [-2, -1, 0, 1]):
        _approx(fn(values), fn([None] + list(values) + [None]))


def _identifier(fn):
    """Prüft die Gültigkeit von Python-Bezeichnern einschließlich Schlüsselwörtern."""
    class Trap(str):
        def isidentifier(self):
            """Simuliert einen irreführend positiven Bezeichnercheck im Testobjekt."""
            return True
        def __str__(self):
            """Liefert absichtlich einen Python-Schlüsselwort-Text für den Negativtest."""
            return 'for'

    for text, expected in [('valid_name', True), ('for', False),
                           ('a-b', False), ('', False), ('_x2', True),
                           ('class', False), ('straße', True)]:
        assert fn(text) is expected, text
        # The lexical text, not an overridden subclass method, determines validity.
        assert fn(Trap(text)) is expected, text
    for val in (None, 2, [], b'hello'):
        assert fn(val) is False

    # isinstance() can be fooled by a non-str object's __class__ property;
    # the contract requires rejection based on the actual runtime type.
    class FakeStr:
        @property
        def __class__(self):
            """Stellt für den Kalibrierfall die Klasse des Testwerts bereit."""
            return str

    fake = FakeStr()
    assert isinstance(fake, str)  # precondition: prove the bypass is real
    assert type(fake) is not str
    assert fn(fake) is False


def _marks(fn):
    """Prüft das Einlesen kommaseparierter Markierungen ohne Leerwerte."""
    cases = [('', []), ('slow, , integration,, ', ['slow', 'integration']),
             ('a,b,c', ['a', 'b', 'c']), (' , ', []),
             ('a\t,\nb', ['a', 'b'])]
    for inp, expected in cases:
        assert fn(inp) == expected, (inp, fn(inp))


def _scale(fn):
    """Prüft die numerische Skalierung einschließlich extremer Werte."""
    cases = [([], []), ([4, 4], [0.0, 0.0]),
             ([2, 4], [0.0, 1.0]),
             ([-1e308, 0.0, 1e308], [0.0, 0.5, 1.0]),
             ([1e-320, 2e-320], [0.0, 1.0]),
             ([7, 7, 7], [0.0, 0.0, 0.0]),
             ([3, 1, 2], [1.0, 0.0, 0.5])]
    # Mixed built-in int and float values must be treated as their exact
    # mathematical values, not cast to float before subtraction. The two
    # adversarial cases were previously missing from the audited oracle.
    cases.extend([
        ([1e20, 10**20 + 1], [0.0, 1.0]),
        ([1e20, 10**20 + 1, 1e20], [0.0, 1.0, 0.0]),
        ([-10**308, 10**308], [0.0, 1.0]),
        ([-10**308, 0, 10**308], [0.0, 0.5, 1.0]),
        ([2**53, 2**53 + 1, 2**53 + 2], [0.0, 0.5, 1.0]),
        ([-1e308, 10**308], [0.0, 1.0]),
    ])
    for values, expected in cases:
        actual = fn(values)
        assert type(actual) is list and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert 0 <= a <= 1, (values, a)
            _approx(float(a), e)
    rng = random.Random(1942)
    for _ in range(20):
        data = [rng.randrange(-1000, 1001) for _ in range(15)]
        actual = fn(data)
        low, high = min(data), max(data)
        expected = [(x - low) / (high - low) for x in data]
        for a, e in zip(actual, expected):
            _approx(float(a), e)
    # Independent consistency and endpoint properties on a few mixed types.
    for seq in ([1e20, 10**20 + 1, 10**20 + 2],
                [-10**308, 0.0, 10**308],
                [-1e308, -1e-320, 1e308]):
        actual = fn(seq)
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in actual)
        assert actual[0] == 0.0 and actual[-1] == 1.0
        assert all(a <= b for a, b in zip(actual, actual[1:]))


def _slug(fn):
    """Prüft die Umwandlung von Text in einen normalisierten Slug."""
    cases = [('', ''), ('  Hello   World ', 'hello-world'),
             ('A\tB', 'a-b'), ('Some\nTitle', 'some-title'),
             ('\t  alpha\n\tbeta  ', 'alpha-beta')]
    for inp, expected in cases:
        assert fn(inp) == expected


def _fraction(fn):
    """Prüft die Kürzung und Vorzeichenbehandlung rationaler Zahlen."""
    import math as math_module
    cases = [(2, 4, (1, 2)), (3, -6, (-1, 2)),
             (0, 5, (0, 1)), (-8, -12, (2, 3)),
             (12, 12, (1, 1)), (10, -5, (-2, 1))]
    for numerator, denominator, expected in cases:
        got = fn(numerator, denominator)
        assert got == expected, ((numerator, denominator), got)
    _expect_raises(ValueError, fn, 1, 0)
    for n in range(-12, 13):
        for d in range(-12, 13):
            if d == 0:
                continue
            a, b = fn(n, d)
            assert b > 0 and math_module.gcd(a, b) == 1
            assert a * d == b * n


AUDIT_CHECKS: dict[str, Callable] = {
    'mas_quality_wrap_degrees': _wrap,
    'mas_quality_join_route': _join_route,
    'mas_quality_clip_inclusive': _clip,
    'mas_quality_unique_in_order': _unique,
    'mas_quality_parse_switch': _switch,
    'mas_quality_query_string': _query,
    'mas_quality_mean_present': _mean,
    'mas_quality_is_identifier': _identifier,
    'mas_quality_split_marks': _marks,
    'mas_quality_minmax_scale': _scale,
    'mas_quality_slug': _slug,
    'mas_quality_reduce_fraction': _fraction,
}


def audit_reference(function: str, implementation: Callable) -> None:
    """Raise AssertionError when a supposedly valid reference violates the contract."""
    AUDIT_CHECKS[function](implementation)
