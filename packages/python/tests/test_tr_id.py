"""Turkish-identifier work, spec sections A (VKN, IBAN mod-97, ASCII-only digits)
and C (SWIFT/BIC gate, crypto wallets vs apiKey), and the review fixes after it
(word boundaries around Turkish letters, apiKey vs the wallet shape, the suffixed
word "iban", one white space set, ASCII-only case folding, labels). Mirrors
packages/js/test/tr_id.js; both read ``tr_id_fixtures.json`` (hand-written
expectations plus seeded bit strings), so a pass on both sides is the parity
proof. The references below are written from the published algorithms and share
no code with the package.
"""

import json
import re
import time
from pathlib import Path

import pytest

import cognipeer_pii as pii
from cognipeer_pii.categories import (
    ISO_3166_ALPHA2, PII_CATEGORIES, ascii_pattern, category_label, validate_iban, validate_iban_mod97, validate_vkn,
)

# Same lookup as test_parity.py: the packaged copy next to the JS tests first,
# the repository's tests/parity/ otherwise.
_PACKAGES_DIR = Path(__file__).resolve().parent.parent.parent
_LOCAL = _PACKAGES_DIR / "js" / "test" / "tr_id_parity_fixture.json"
_DEV = _PACKAGES_DIR.parent / "tests" / "parity" / "tr_id_fixtures.json"
FIXTURE = json.loads((_LOCAL if _LOCAL.is_file() else _DEV).read_text(encoding="utf-8"))


# ── independent references ────────────────────────────────────────────────

def reference_vkn(s: str) -> bool:
    """GIB algorithm, as published: a zero ``tmp`` adds nothing; otherwise
    ``tmp * 2^(9-i) mod 9``, with 0 read as 9. Powers by repeated doubling."""
    if not re.fullmatch(r"[0-9]{10}", s):
        return False
    total = 0
    for i in range(9):
        tmp = (int(s[i]) + 9 - i) % 10
        if tmp == 0:
            continue
        power = 1
        for _ in range(9 - i):
            power = (power * 2) % 9
        r = (tmp * power) % 9
        total += r if r else 9
    return (10 - total % 10) % 10 == int(s[9])


def reference_iban(s: str) -> bool:
    s = re.sub(r"[\s-]", "", s).upper()
    if not re.fullmatch(r"[0-9A-Z]{5,}", s):
        return False
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def _lcg_digits(seed: int):
    """x = (x * 1664525 + 1013904223) mod 2^32; digit = floor(x * 10 / 2^32)."""
    x = seed
    while True:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        yield (x * 10) >> 32, x


# ── A1: validate_vkn ──────────────────────────────────────────────────────

def test_vkn_python_stdnum_doctest_vector_is_valid():
    assert validate_vkn("4540536920")


def test_vkn_fixture_vectors():
    for v in FIXTURE["vkn"]["valid"]:
        assert validate_vkn(v), v
        assert reference_vkn(v), v
    for v in FIXTURE["vkn"]["invalid"]:
        assert not validate_vkn(v), v


def test_vkn_old_algorithm_vector_is_now_invalid():
    # 1234567899 passed while a zero `tmp` added 9; the GIB algorithm adds 0.
    assert not validate_vkn("1234567899")
    assert not reference_vkn("1234567899")


def test_vkn_numbers_starting_with_one_hit_the_zero_tmp_branch():
    # d[0] == 1 gives tmp == 0 at i == 0, so every leading-1 vector exercises the fix.
    valid = [f"1{n:08d}{c}" for n in range(300) for c in range(10) if reference_vkn(f"1{n:08d}{c}")]
    assert len(valid) >= 30
    assert all(validate_vkn(v) for v in valid)


def test_vkn_seeded_parity_python_javascript_reference():
    """10k seeded random 10-digit strings: this port == the independent
    reference == the recorded bit string (which the JS port is checked against)."""
    spec = FIXTURE["vkn"]
    gen = _lcg_digits(spec["seed"])
    bits = []
    for _ in range(spec["count"]):
        s = "".join(str(next(gen)[0]) for _ in range(10))
        ours = validate_vkn(s)
        assert ours == reference_vkn(s), s
        bits.append("1" if ours else "0")
    assert "".join(bits) == spec["bits"]


# ── A2: IBAN mod-97 ───────────────────────────────────────────────────────

def test_iban_mod97_fixture_vectors():
    for v in FIXTURE["iban"]["valid"]:
        assert validate_iban_mod97(v), v
        assert reference_iban(v), v
    for v in FIXTURE["iban"]["invalid"]:
        assert not validate_iban_mod97(v), v


def test_generic_iban_validator_needs_length_and_mod97():
    assert validate_iban("GB29 NWBK 6016 1331 9268 19")
    assert not validate_iban("GB29 NWBK 6016 1331 9268 18")
    assert not validate_iban("VF15R0M0H12345678")  # a 17-character chassis number


def test_iban_seeded_parity_python_javascript_reference():
    spec = FIXTURE["iban"]
    gen = _lcg_digits(spec["seed"])
    bits = []
    for _ in range(spec["count"]):
        body = "".join(str(next(gen)[0]) for _ in range(22))
        n = int("".join(str(int(c, 36)) for c in body + "TR00"))
        value = "TR" + "%02d" % (98 - n % 97) + body
        if next(gen)[0] < 5:
            value = value[:-1] + str((int(value[-1]) + 1) % 10)
        ours = validate_iban_mod97(value)
        assert ours == reference_iban(value), value
        bits.append("1" if ours else "0")
    assert "".join(bits) == spec["bits"]


# ── detection cases from the shared fixture ───────────────────────────────

def _make_case_test(case):
    def _test():
        categories = {c: True for c in case["categories"]}
        r = pii.detect(case["text"], categories=categories, languages=case.get("languages"))
        # Offsets are native: code points here, so a slice of the text is the value
        # (an "astral" case has a character outside the BMP before its matches).
        for f in r["findings"]:
            assert case["text"][f["start"]:f["end"]] == f["value"], case["id"]
        actual = [(f["category"], f["value"], f["start"], f["end"], round(f["confidence"], 3), f["evidence"])
                  for f in r["findings"]]
        expected = [(e["category"], e["value"], e["start"], e["end"], e["confidence"], e["evidence"])
                    for e in case["expected"]]
        assert actual == expected, case["id"]
    _test.__name__ = "test_tr_id_" + re.sub(r"[^0-9A-Za-z_]", "_", case["id"])
    return _test


for _case in FIXTURE["detect"]:
    _t = _make_case_test(_case)
    globals()[_t.__name__] = _t


def test_fixture_has_the_case_groups():
    ids = {c["id"] for c in FIXTURE["detect"]}
    for prefix in ("vkn-", "iban-", "tr-iban-", "ascii-", "swift-", "crypto-", "boundary-", "apikey-", "vkn-phone-",
                   "ws-", "ic-", "address-en-", "astral-"):
        assert any(i.startswith(prefix) for i in ids), prefix


# ── A2 through detect(): confidence tiers ─────────────────────────────────

def test_failing_tr_iban_is_a_finding_only_next_to_the_word_iban():
    bad = "TR78-3084-7760-7414-9124-9631-34"
    c = {"tr_iban": True}
    assert pii.detect(bad, categories=c, languages=["tr"])["findings"] == []
    assert pii.detect("hesap no " + bad, categories=c, languages=["tr"])["findings"] == []
    with_word = pii.detect("IBAN " + bad, categories=c, languages=["tr"])["findings"]
    assert [(f["category"], f["confidence"]) for f in with_word] == [("tr_iban", 0.6)]
    assert with_word[0]["evidence"] == ["checksum failed", 'context word "iban"']


def test_failing_tr_iban_never_gets_the_checksum_floor_in_verified_mode():
    import asyncio
    out = asyncio.run(pii.detect_async("IBAN TR78-3084-7760-7414-9124-9631-34", categories={"tr_iban": True},
                                       languages=["tr"], detection={"mode": "pattern+ner-verified"}))
    for f in out["findings"]:
        assert "checksum/format validated" not in f["evidence"]


# ── A3: ASCII-only digits ─────────────────────────────────────────────────

def test_every_builtin_pattern_is_ascii_only():
    for cat in PII_CATEGORIES:
        if cat.pattern is None:
            continue
        src = cat.pattern.pattern
        assert not re.search(r"(?<!\\)(?:\\\\)*\\[dDwWsSb]", src), f"{cat.id}: {src}"


def test_ascii_pattern_rewrites_shorthands_inside_and_outside_classes():
    word = "A-Za-z0-9_ÇĞİÖŞÜçğıöşü"
    boundary = f"(?:(?<=[{word}])(?![{word}])|(?<![{word}])(?=[{word}]))"
    ws = r"\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
    rest = f"[0-9]+[0-9{ws}][A-Za-z0-9_][A-Za-z0-9_ç][^0-9][^A-Za-z0-9_][^{ws}]"
    assert ascii_pattern(r"\b\d+[\d\s]\w[\wç]\D\W\S", _fast=False) == boundary + rest
    # a leading \b before a word character is the look-behind alone; any other \b is the full boundary
    assert ascii_pattern(r"\b\d+[\d\s]\w[\wç]\D\W\S") == f"(?<![{word}])" + rest
    # alternatives that all start with \b + a word character share one boundary in front of the group
    ahead = f"(?![{word}])"  # a \b after a word character only has to look ahead
    assert ascii_pattern(r"\b(?:\d|x)y|\b[a-z]+\b") == f"(?<![{word}])(?:(?:[0-9]|x)y|[a-z]+" + ahead + ")"
    assert ascii_pattern(r"\b(?:\d|x)y|\b[a-z]+\b", _fast=False) == boundary + "(?:[0-9]|x)y|" + boundary + "[a-z]+" + boundary
    # one alternative that does not start with a word character: no sharing
    assert ascii_pattern(r"\b(?:\d|x)y|\b\+z") == f"(?<![{word}])(?:[0-9]|x)y|" + boundary + r"\+z"
    assert ascii_pattern(r"\b(?:\+|x)y|\b\d?z|\b[-a]|\b[^a]|\b(?:x|\d)?y") == (
        boundary + r"(?:\+|x)y|" + boundary + r"[0-9]?z|" + boundary + "[-a]|" + boundary + "[^a]|" + boundary + "(?:x|[0-9])?y")
    assert ascii_pattern(r"\\d") == r"\\d"  # an escaped backslash followed by d stays
    assert ascii_pattern(r"[\b]") == r"[\b]"  # a backspace inside a class stays
    with pytest.raises(ValueError):
        ascii_pattern(r"[\D]")
    with pytest.raises(ValueError):
        ascii_pattern(r"[\S]")


def test_fullwidth_and_arabic_indic_digits_are_not_digits():
    c = {k: True for k in ("tc_kimlik", "tr_vkn", "creditCard", "tr_phone", "phone", "ipAddress", "cardCvv", "pin")}
    for text in ("TC １０００００００１４６", "VKN ４５４０５３６９２０", "kart ４５３２０１５１１２８３０３６６",
                 "tel ٠٥٣٢ ١٢٣ ٤٥ ٦٧", "cvv ١٢٣", "pin １２３４"):
        assert pii.detect(text, categories=c, languages=["tr"])["findings"] == [], text


def test_validators_ignore_non_ascii_digits():
    from cognipeer_pii.categories import validate_ipv4, validate_luhn, validate_tc_kimlik
    assert not validate_tc_kimlik("１０００００００１４６")
    assert not validate_luhn("４５３２０１５１１２８３０３６６")
    assert not validate_ipv4("１９２.168.1.1")
    assert not validate_ipv4("².168.1.1")  # str.isdigit() is True for a superscript two
    assert validate_ipv4("192.168.1.1")


# ── C1: the shared country-code list ──────────────────────────────────────

def test_iso_3166_alpha2_list_matches_the_shared_fixture():
    assert sorted(ISO_3166_ALPHA2) == FIXTURE["isoAlpha2"]
    assert len(ISO_3166_ALPHA2) == 249
    assert all(re.fullmatch(r"[A-Z]{2}", c) for c in ISO_3166_ALPHA2)
    assert {"TR", "DE", "GB", "US", "NZ"} <= ISO_3166_ALPHA2
    assert not ISO_3166_ALPHA2 & {"XK", "BU", "UK", "EU"}


def test_swift_real_format_bic_next_to_swift_and_without_context():
    c = {"swift": True}
    next_to = pii.detect("SWIFT kodu TCZBTR2A", categories=c)["findings"]
    assert [(f["category"], f["value"]) for f in next_to] == [("swift", "TCZBTR2A")]
    # no context word: positions 5-6 are TR and it stands alone
    alone = pii.detect("hedef TCZBTR2A olarak girildi", categories=c)["findings"]
    assert [f["value"] for f in alone] == ["TCZBTR2A"]


def test_swift_all_caps_words_without_context_are_dropped():
    c = {"swift": True}
    for text in ("ISTANBUL", "KULLANICI SOZLESMESI VE SARTLARI", "ODEME ISLEMLERI YAPILDI", "YONETIM KURULU TOPLANTISI HAKKINDA"):
        assert pii.detect(text, categories=c)["findings"] == [], text


# ── review fixes ──────────────────────────────────────────────────────────

def test_a_run_of_turkish_capitals_and_ascii_capitals_is_one_word():
    c = {"swift": True}
    for text in ("ÇALIŞMAKTADIR", "ŞİKAYETLERİMİZ", "ÇOCUKLARIMIZ", "ÇOCUKLARINIZ", "ŞARTLARIMIZI", "ÇALIŞMAKTADIR."):
        assert pii.detect(text, categories=c)["findings"] == [], text


def test_the_word_boundary_treats_turkish_letters_as_letters():
    from cognipeer_pii.categories import PII_CATEGORIES_BY_ID
    token = PII_CATEGORIES_BY_ID["apiKey"].pattern
    assert token.search("şifre3Kf9aB2cD4eF6gH8jK1mN3pQ5rS7tU9vABCD") is None
    assert token.search("x:3Kf9aB2cD4eF6gH8jK1mN3pQ5rS7tU9vABCD").group(0) == "3Kf9aB2cD4eF6gH8jK1mN3pQ5rS7tU9vABCD"


def test_swift_caps_run_count_stops_at_the_limit():
    from cognipeer_pii.detector import CAPS_RUN_LIMIT, _caps_run_length
    text = "DEUTDEFF " * 5000
    assert _caps_run_length(text, 20000, 20008) == CAPS_RUN_LIMIT
    assert _caps_run_length(text, 0, 8) == CAPS_RUN_LIMIT
    assert _caps_run_length("DEUTDEFF alici", 0, 8) == 1


def test_swift_on_a_long_all_caps_text_is_linear():
    text = "DEUTDEFF " * 6000
    started = time.perf_counter()
    pii.detect(text, categories={"swift": True})
    # quadratic: 6000 words took about 40 s; linear: well under a second. A loose bound.
    assert time.perf_counter() - started < 10


def test_api_key_is_only_dropped_for_the_wallet_shapes_it_would_misname():
    secret = "key=1a2b3c4d5e6f7a8b9c1d2e3f4a5b6c7d"
    assert [f["category"] for f in pii.detect(secret, categories={"apiKey": True})["findings"]] == ["apiKey"]
    both = pii.detect(secret, categories={"apiKey": True, "cryptoWallet": True})["findings"]
    assert [f["category"] for f in both] == ["cryptoWallet"]


def test_the_word_iban_takes_a_suffix_of_up_to_four_letters():
    from cognipeer_pii.confidence import find_bounded_context_word
    for text, expected in (("ibanım X", "iban"), ("ibanımız X", "iban"), ("ibanı X", "iban"), ("IBANIM X", "iban"),
                           ("ibanlarımız X", None), ("kaiban X", None), ("iban1 X", None)):
        assert find_bounded_context_word(text + " ", len(text) - 1, len(text), ["iban"], 4) == expected, text
    # without a suffix allowance a four-letter word stays whole-token only
    assert find_bounded_context_word("ibanım X", 7, 8, ["iban"]) is None


def test_python_and_javascript_share_one_white_space_set():
    ws = set(FIXTURE["whitespace"])
    pattern = re.compile(ascii_pattern(r"\s"))
    for cp in list(range(0, 0x3100)) + [0xFEFF, 0xFFFF]:
        assert bool(pattern.fullmatch(chr(cp))) == (cp in ws), hex(cp)
    # the exotic ones, by name: Python's own \s would say the opposite on all six
    for cp in (0x1C, 0x1D, 0x1E, 0x1F, 0x85):
        assert cp not in ws and not pattern.fullmatch(chr(cp))
    assert 0xFEFF in ws and pattern.fullmatch("\ufeff")


def test_validators_use_the_same_white_space_set():
    from cognipeer_pii.categories import validate_calendar_date, validate_geo_coordinates
    assert validate_iban_mod97("TR33\ufeff0006\ufeff1005\ufeff1978\ufeff6457\ufeff8413\ufeff26")
    assert not validate_iban_mod97("TR33\x1c0006\x1c1005\x1c1978\x1c6457\x1c8413\x1c26")
    assert validate_geo_coordinates("41.0082\u00a028.9784")
    assert not validate_geo_coordinates("41.0082\x1c28.9784")
    assert validate_calendar_date("\ufeff4 Haziran 1987\ufeff")
    assert not validate_calendar_date("\x854 Haziran 1987\x85")


def test_case_insensitive_patterns_fold_ascii_letters_only():
    c = {k: True for k in ("password", "pin", "username", "cardCvv")}
    for text, category in (("ŞİFRE: abc123", "password"), ("PİN: 1234", "pin"), ("KULLANICI ADI: ali", "username"),
                           ("GÜVENLİK KODU: 123", "cardCvv")):
        assert [f["category"] for f in pii.detect(text, categories=c)["findings"]] == [category], text
    for text in ("uſername: bob", "paſsword: abc123", "\u212aullanici: ali"):  # long s, Kelvin sign
        assert pii.detect(text, categories=c)["findings"] == [], text


def test_every_category_has_the_same_labels_as_the_other_port():
    assert [c.id for c in PII_CATEGORIES] == list(FIXTURE["labels"])
    for cat in PII_CATEGORIES:
        want = FIXTURE["labels"][cat.id]
        assert category_label(cat, "en") == want["en"], cat.id
        assert category_label(cat, "tr") == want["tr"], cat.id
    f = pii.detect("ip 192.168.1.5", categories={"ipAddress": True}, locale="tr")["findings"][0]
    assert (f["label"], f["message"]) == ("IP adresi", "IP adresi tespit edildi")


def test_a_context_less_vkn_never_takes_the_span_of_a_phone_number():
    out = pii.detect("telefonum 5061234567", categories={"tr_vkn": True, "phone": True})["findings"]
    assert [(f["category"], f["confidence"]) for f in out] == [("phone", 0.85)]
    verified = __import__("asyncio").run(pii.detect_async(
        "telefonum 5061234567", categories={"tr_vkn": True, "phone": True}, detection={"mode": "pattern+ner-verified"}))
    assert [f["category"] for f in verified["findings"]] == ["phone"]


def test_the_leading_boundary_shortcut_means_the_same_as_the_full_boundary():
    """``ascii_pattern`` writes a leading ``\\b`` before a word character as one
    look-behind. Same matches as the full form, on the shared fixture texts with
    Turkish letters, white space and word characters inserted at every position."""
    import random
    rng = random.Random(11)
    texts = [c["text"] for c in FIXTURE["detect"]]
    spelled_path = _PACKAGES_DIR / "js" / "test" / "spelled_parity_fixture.json"
    if not spelled_path.is_file():
        spelled_path = _DEV.parent / "spelled_fixtures.json"
    if spelled_path.is_file():
        texts += [c["text"] for c in json.loads(spelled_path.read_text(encoding="utf-8"))["detect"][:120]]
    inserts = ["ş", "İ", "ğ", "ı", "_", "-", " ", "\x1c", "\ufeff", "7", "A", "+", "😀"]
    for t in list(texts):
        for _ in range(3):
            i = rng.randint(0, len(t))
            texts.append(t[:i] + rng.choice(inserts) + t[i:])
    checked = 0
    for cat in PII_CATEGORIES:
        if cat.pattern is None:
            continue
        full = re.compile(ascii_pattern(cat.source, _fast=False), cat.flags)
        for t in texts:
            assert [m.span() for m in cat.pattern.finditer(t)] == [m.span() for m in full.finditer(t)], (cat.id, t)
        checked += 1
    assert checked >= 25


# ── round 2: dotless i in context words, IBAN tiers ──────────────────────

def test_fold_general_folds_the_dotless_i_and_fold_exact_keeps_it():
    from cognipeer_pii.confidence import fold_exact, fold_general
    for s in ("ıban", "IBAN", "İBAN", "iban", "İban", "Iban"):
        assert fold_general(s) == "iban", s
    assert fold_general("KİMLİK NUMARASI") == fold_general("kimlik numarası") == "kimlik numarasi"
    assert fold_exact("ısı") == "ısı" and fold_exact("ISI") == "isi" and fold_exact("İSİ") == "isi"


def test_custom_phrases_keep_the_dotless_i_distinct():
    """``scan_custom_phrases`` uses ``fold_exact``: a caller's phrase is exact data."""
    from cognipeer_pii.dictionary import scan_custom_phrases
    dotless = [{"value": "ısı", "categoryId": "term"}]
    dotted = [{"value": "isi", "categoryId": "term"}]
    assert [m["value"] for m in scan_custom_phrases("sıcak ısı değeri", dotless)] == ["ısı"]
    assert scan_custom_phrases("sicak isi degeri", dotless) == []
    assert scan_custom_phrases("sıcak ısı değeri", dotted) == []
    assert [m["value"] for m in scan_custom_phrases("sicak ISI degeri", dotted)] == ["ISI"]


def test_a_failing_generic_iban_is_never_floored_in_verified_mode():
    import asyncio
    out = asyncio.run(pii.detect_async("IBAN GB29 NWBK 6016 1331 9268 18", categories={"iban": True},
                                       detection={"mode": "pattern+ner-verified"}))
    for f in out["findings"]:
        assert "checksum/format validated" not in f["evidence"]


def test_a_rejected_iban_leaves_no_fragment_in_verified_mode_either():
    import asyncio
    out = asyncio.run(pii.detect_async("GB29 NWBK 6016 1331 9268 18", categories={"iban": True, "phone": True},
                                       detection={"mode": "pattern+ner-verified"}))
    assert out["findings"] == []


def test_a_rejected_iban_does_not_drop_a_custom_pattern_finding():
    """Only built-in categories are dropped from inside a rejected IBAN: a caller's own pattern is theirs."""
    r = pii.detect("GB29 NWBK 6016 1331 9268 18", categories={"iban": True, "phone": True}, custom_patterns=[
        {"id": "c1", "categoryId": "acct", "label": "Account", "pattern": r"6016 1331", "enabled": True}])
    assert [f["category"] for f in r["findings"]] == ["acct"]


# ── round 2 review: IBAN tails, rejected spans, context words ─────────────

def _make_async_case_test(case):
    def _test():
        import asyncio
        kwargs = {"detection": case["detection"]}
        if case.get("categories"):
            kwargs["categories"] = {c: True for c in case["categories"]}
        out = asyncio.run(pii.detect_async(case["text"], **kwargs))
        actual = [(f["category"], f["value"], f["start"], f["end"], round(f["confidence"], 3), f["evidence"])
                  for f in out["findings"]]
        expected = [(e["category"], e["value"], e["start"], e["end"], e["confidence"], e["evidence"])
                    for e in case["expected"]]
        assert actual == expected, case["id"]
    _test.__name__ = "test_tr_id_async_" + re.sub(r"[^0-9A-Za-z_]", "_", case["id"])
    return _test


for _case in FIXTURE["detectAsync"]:
    _t = _make_async_case_test(_case)
    globals()[_t.__name__] = _t


def test_iban_lengths_match_the_shared_fixture():
    from cognipeer_pii.categories import IBAN_LENGTHS, iban_registry_shape
    assert IBAN_LENGTHS == FIXTURE["ibanLengths"]
    assert list(IBAN_LENGTHS) == sorted(IBAN_LENGTHS)
    assert iban_registry_shape("GB29 NWBK 6016 1331 9268 18") and iban_registry_shape("TR33-0006-1005-1978-6457-8413-26")
    assert not iban_registry_shape("GB29 NWBK 6016 1331 9268 18 TL")
    assert not iban_registry_shape("US12 4532 0151 1283 0366") and not iban_registry_shape("")


def test_a_valid_iban_with_a_tail_is_found_whatever_follows_it():
    """The valid IBAN, once, at its own span, for a tail of every kind the generic pattern swallows."""
    iban = "GB29 NWBK 6016 1331 9268 19"
    for tail in ("TL", "BIC", "BIC: NWBKGB2L", "150", "2024", "0151 2345", "EUR", "KDV 18", "AD SOYAD: ALI VELI"):
        text = f"IBAN: {iban} {tail}"
        found = [f for f in pii.detect(text, categories={"iban": True})["findings"] if f["category"] == "iban"]
        assert [(f["value"], f["confidence"]) for f in found] == [(iban, 0.99)], text
        assert text[found[0]["start"]:found[0]["end"]] == iban


def test_find_context_word_keeps_the_dotless_i_apart_and_the_bounded_one_folds_it():
    from cognipeer_pii.confidence import find_bounded_context_word, find_context_word
    assert find_context_word("Ali kept saying that it works", 0, 3, ["sayın"]) is None
    assert find_context_word("Sayın Ali", 6, 9, ["sayın"]) == "sayın"
    assert find_context_word("Madina badinage essaying", 0, 6, ["adına"]) is None
    # What the fold is for: all-caps and ASCII Turkish still meet the word, on its own and in a phrase.
    assert find_context_word("SAYIN Ali", 6, 9, ["sayın"]) == "sayın"
    assert find_context_word("sayin Ali", 6, 9, ["sayın"]) == "sayın"
    assert find_context_word("KİMLİK NUMARASININ 10000000146", 19, 30, ["kimlik numarası"]) == "kimlik numarası"
    assert find_bounded_context_word("ıban TR33", 5, 9, ["iban"], 4) == "iban"


def test_the_context_window_counts_code_points():
    from cognipeer_pii.confidence import CONTEXT_WINDOW, find_bounded_context_word, find_context_word
    emoji = "\U0001F600"
    for n, found in ((CONTEXT_WINDOW - 5, True), (CONTEXT_WINDOW - 4, False)):
        text = "kart " + emoji * n + "X"
        assert (find_context_word(text, len(text) - 1, len(text), ["kart"]) == "kart") is found, n
        assert (find_bounded_context_word(text, len(text) - 1, len(text), ["kart"]) == "kart") is found, n


# ── round 3: IBAN print forms, registry length of a prefix, claims, speed rewrites ──

def test_iban_near_and_claim_shapes_match_the_shared_fixture():
    from cognipeer_pii.categories import iban_claim_shape, iban_near_registry_shape
    for case in FIXTURE["ibanShapes"]:
        assert iban_near_registry_shape(case["value"]) is case["near"], case["value"]
        assert iban_claim_shape(case["value"]) is case["claim"], case["value"]


def _valid_iban(country: str, length: int, digits) -> str:
    """A valid IBAN of ``country``: a numeric account part from the seeded digit stream, check digits computed."""
    bban = "".join(str(next(digits)[0]) for _ in range(length - 4))
    check = 98 - int("".join(str(int(c, 36)) for c in bban + country + "00")) % 97
    return f"{country}{check:02d}{bban}"


def test_a_valid_iban_of_every_country_is_found_whole_in_every_print_form():
    """All 89 registry countries (every length mod 4, so every last-group size), compact, in groups of four and
    dashed, followed by ten kinds of tail (two of them glued to the last character): one finding, the IBAN."""
    from cognipeer_pii.categories import IBAN_LENGTHS
    digits = _lcg_digits(20261211)
    tails = ("", " TL", " EUR", " 150", " 2024", " BIC: ABCDEFGH", ", Ahmet", ".", "TL", "EUR")
    checked = 0
    for country, length in IBAN_LENGTHS.items():
        iban = _valid_iban(country, length, digits)
        assert validate_iban(iban), iban
        grouped = " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))
        for form in (iban, grouped, grouped.replace(" ", "-")):
            for tail in tails:
                text = "Odeme " + form + tail
                found = pii.detect(text, categories={"iban": True})["findings"]
                assert [(f["category"], f["value"], f["start"], f["confidence"]) for f in found] == [
                    ("iban", form, 6, 0.85)], text
                checked += 1
    assert checked == 89 * 3 * 10


def test_iban_split_needs_the_registry_length_for_a_valid_prefix():
    from cognipeer_pii.detector import _iban_split
    assert _iban_split("DE89 3704 0044 0532 0130 00 150") == ("valid", 27)
    assert _iban_split("DE89 3704 0044 0532 0130 00 5") == ("valid", 27)
    assert _iban_split("DE89370400440532013000EUR") == ("valid", 22)
    assert _iban_split("TR33 0006 1005 1978 6457 8413 26TL") == ("valid", 32)
    # a mistyped IBAN of the right length is left as it is; one with something after it is cut at a group
    assert _iban_split("GB29 NWBK 6016 1331 9268 18") is None
    assert _iban_split("GB29 NWBK 6016 1331 9268 18 TL") == ("shaped", 27)
    assert _iban_split("GB29 NWBK 6016 1331 9268 1 EUR") == ("shaped", 26)  # one character short is still an IBAN's length
    # not an IBAN country: nothing is cut. A prefix of the wrong length for its country is no IBAN even when
    # its check digits happen to fit ("AD80 8414 1225 0Z91 98A5" passes mod-97 and has 20 characters, AD has 24)
    assert _iban_split("BQ45 2GP3 CVUV ZIZY 7NFL Y6CS VZW6 VQCB") is None
    assert _iban_split("AD80 8414 1225 0Z91 98A5 X914 A1B2") == ("shaped", 29)
    # a value that passes mod-97 by chance with the wrong length for its country is no IBAN either: it is
    # cut where it has the length (IL has 23 characters: an IBAN and a group of digits after it)
    assert _iban_split("IL165358047595127277872 150") == ("valid", 23)


def test_the_phone_patterns_written_for_python_match_what_the_shared_source_means():
    """``tr_phone`` and ``de_phone`` are written for Python's engine (``_phone_sources``); their JS-style source is
    what both ports document. Same spans and groups on a boundary corpus: what stands before, inside and after."""
    from cognipeer_pii.categories import PII_CATEGORIES_BY_ID
    cores = ["+905321234567", "+90 532 123 45 67", "+90-532.123.45.67", "05321234567", "0532 123 45 67", "5321234567",
             "444 1 234", "444.1.234", "4441234", "0850 123 45 67", "850 123 45 67", "2121234567", "0 212 123 45 67",
             "+49 30 12345678", "030 1234567", "+4915112345678", "0049 30 1234567", "905321234567", "+905321234",
             "555.123.45.67", "0532 123 4567 89", "0416 123 45 67", "3121234567", "4651234567", "4701234567"]
    before = ["", " ", "x", "ş", "_", ".", "-", "+", "a1", "0", "﻿", " ", "０"]
    after = ["", "x", " ", ".", "5", "ş", "-1", " 12", "_", "ı"]
    for cid in ("tr_phone", "de_phone"):
        cat = PII_CATEGORIES_BY_ID[cid]
        reference = re.compile(ascii_pattern(cat.source, _fast=False), cat.flags)
        hits = 0
        for b in before:
            for core in cores:
                for a in after:
                    t = b + core + a
                    got = [(m.span(), m.regs) for m in cat.pattern.finditer(t)]
                    assert got == [(m.span(), m.regs) for m in reference.finditer(t)], (cid, t)
                    hits += len(got)
        assert hits > 300, cid


def test_a_boundary_after_a_word_character_only_looks_ahead():
    from cognipeer_pii.categories import _boundaries_after_word
    at = lambda src, flags=0: _boundaries_after_word(src, flags) == {src.index(r"\b")}
    none = lambda src, flags=0: _boundaries_after_word(src, flags) == frozenset()
    assert at(r"\d{4}\b") and at(r"[A-Z]+\b") and at(r"(?:ab|\d)\b") and at(r"\d?\d\b") and at(r"(?:[ -]?\d{2,6}){2,8}\b")
    assert at(r"[a-z]\b") and none(r"[a-z]\b", re.IGNORECASE)  # the Kelvin sign and the long s fold onto k and s
    assert none(r"[ -]\b") and none(r"(?:\d[ -]*?){13,19}\b") and none(r"\d\+\b") and none(r"\d?\b") and none(r"\b")
    assert none(r"\d(?=x)\b") and none(r"(\d)\b")  # a look-around or a capturing group: unreadable, nothing rewritten
    # an alternative that consumes nothing leaves what was before it
    src = r"\d(?:[ -]\d\b|\b)"
    assert _boundaries_after_word(src) == {src.index(r"\b"), src.rindex(r"\b")}
    assert not _boundaries_after_word(r"(?:\b|\d)")
