"""Built-in PII categories: pattern (regex), checksum validator, base
confidence, mask strategy, i18n labels.

Ported 1:1 from ``packages/js/src/categories.js`` -- keep the two in sync;
``tests/parity/`` checks they produce identical findings on the same
fixtures. See that file's docstring for what ``baseScore`` means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional


# ── Validators ──────────────────────────────────────────────────────────

def validate_phone(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if not 7 <= len(digits) <= 15:
        return False
    # A phone number never has three dots. Without this, the deliberately loose
    # phone pattern swallows every IPv4 address ("10.35.239.107"), and because
    # `phone` outranks `ipAddress` on severity the IP finding is then discarded
    # -- measured as 0/69 IP recall on the external Turkish PII benchmark
    # before this guard existed.
    # Only IP-SHAPED dotted values though: "0552.832.01.90" is a Turkish mobile
    # written with dots, and the blanket three-dots rule was dropping it.
    # A bare 11-digit run starting 2-9 is deliberately NOT rejected here. An
    # earlier guard did reject it as "the shape of a checksum-invalid TCKN",
    # but it also dropped real PII of the same shape. Measured on nym-pii, it
    # missed 68.8% of 11-digit phone numbers written without a trunk 0 and
    # 83.1% of 11-digit government IDs, and a mistyped TCKN went through a
    # guardrail with no finding at all. Such a run is a `phone` finding again,
    # unless `tc_kimlik` claims it first (see `TC_UNVERIFIED`).
    groups = value.strip().split(".")
    if (len(groups) >= 4 and all(re.fullmatch(r"\d{1,3}", g) for g in groups)
            and (len(groups) > 4 or all(int(g) <= 255 for g in groups))):
        return False
    # ...nor is a date a phone number. "26.05.1953" satisfies the loose digit
    # pattern, and because `phone` outranks `birthDate` on severity the date
    # finding was being discarded -- measured on the external Turkish PII
    # benchmark, where dotted birth dates were reported as phone numbers.
    if re.fullmatch(r"\s*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\s*", value):
        return False
    # ISO order too: "INV-2024-11-08" left "2024-11-08" as a phone, measured on
    # a held-out identifier-probe set (6 of the date false positives).
    return not re.fullmatch(r"\s*\d{4}[./-]\d{1,2}[./-]\d{1,2}\s*", value)


def validate_iban_length(value: str) -> bool:
    """An IBAN is 15-34 characters once its grouping spaces/dashes are removed."""
    compact = re.sub(r"[\s-]", "", value)
    return 15 <= len(compact) <= 34


def validate_ipv4(value: str) -> bool:
    """Reject 999.999.999.999 and friends: every octet must be 0-255."""
    parts = value.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not p.isdigit() or len(p) > 3 or int(p) > 255:
            return False
    return True


def validate_luhn(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    alternate = False
    for ch in reversed(digits):
        n = int(ch)
        if alternate:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alternate = not alternate
    return total % 10 == 0


def validate_tc_kimlik(value: str) -> bool:
    """Turkish national ID (TC Kimlik No).

    1) 11 digits, first digit != 0
    2) (sum of digits 1,3,5,7,9 x 7) - (sum of digits 2,4,6,8) == digit10 (mod 10)
    3) sum of digits 1..10 == digit11 (mod 10)
    """
    d = re.sub(r"\D", "", value)
    if len(d) != 11 or d[0] == "0":
        return False
    n = [int(c) for c in d]
    odd_sum = n[0] + n[2] + n[4] + n[6] + n[8]
    even_sum = n[1] + n[3] + n[5] + n[7]
    c10 = (odd_sum * 7 - even_sum) % 10
    if (c10 + 10) % 10 != n[9]:
        return False
    return sum(n[0:10]) % 10 == n[10]


# A bare 11-digit run that FAILS `validate_tc_kimlik` is still reported as
# `tc_kimlik` when a TC context word sits within `CONTEXT_WINDOW` of it ("TC
# numaram 22345678901"). It gets a medium score and the evidence 'checksum
# failed', so it never earns `checksumFloor`. A mistyped or test TCKN is still
# a TCKN to the person who wrote it. Without a context word nothing is claimed
# here, and `phone` picks the run up instead.
#
# Only the bare form: grouped 11-digit runs that fail the checksum are IPv4
# addresses and account-number fragments on the external Turkish PII
# benchmark ("115.93.253.254", "9478-5727128-953").
#
# The words are matched on a word boundary, unlike `find_context_word`'s
# substring match, because "tc" alone is a substring of "etc" and "tcp".
TC_UNVERIFIED = {
    "shape": re.compile(r"[1-9]\d{10}"),
    "score": 0.6,
    "contextWords": ["tc", "t.c.", "tckn", "tc kimlik", "tc no", "kimlik no", "kimlik numara",
                     "vatandaşlık no", "vatandaslik no", "nüfus cüzdanı", "nufus cuzdani"],
}


def validate_vkn(value: str) -> bool:
    """Turkish VKN (Vergi Kimlik Numarasi) checksum -- best-effort port of the
    algorithm commonly published for GIB-issued tax IDs. NOT verified against
    an official test vector -- see ``tr_vkn``'s deliberately low base_score.
    """
    d = re.sub(r"\D", "", value)
    if len(d) != 10:
        return False
    digits = [int(c) for c in d]
    total = 0
    for i in range(9):
        tmp = (digits[i] + (9 - i)) % 10
        if tmp == 0:
            total += 9
        else:
            v = (tmp * (2 ** (9 - i))) % 9
            total += 9 if v == 0 else v
    check = (10 - (total % 10)) % 10
    return check == digits[9]


def validate_calendar_date(value: str) -> bool:
    """Rejects "31.02.2024"-style dates a bare regex accepts. Not a
    future-date or age-plausibility check -- just "could this date exist"."""
    parts = re.split(r"[./-]", value)
    if len(parts) != 3:
        return validate_month_name_date(value)
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return validate_month_name_date(value)
    a, b, c = nums
    is_iso = len(parts[0]) == 4 or a > 31
    year = a if is_iso else c
    month = b
    day = c if is_iso else a
    return _days_in_month_ok(day, month, year)


def _days_in_month_ok(day: int, month: int, year: int) -> bool:
    if not (1 <= month <= 12) or day < 1:
        return False
    is_leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    days_in_month = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return day <= days_in_month[month - 1]


TR_MONTH_NAMES = ["ocak", "subat", "mart", "nisan", "mayis", "haziran",
                   "temmuz", "agustos", "eylul", "ekim", "kasim", "aralik"]
EN_MONTH_NAMES = ["january", "february", "march", "april", "may", "june",
                   "july", "august", "september", "october", "november", "december"]

# A manual, explicit character map -- NOT Python's default `str.lower()`
# (which does not fold Turkish "İ"/"I" the Turkish-locale way) and not
# `.lower()` under a locale switch either -- because this exact fold must
# produce byte-identical output to `packages/js/src/categories.js`'s
# `foldTrAscii`, and a fixed table sidesteps the "whose Unicode casing
# tables agree with which locale" question for both languages at once.
_TR_ASCII_FOLD_MAP = {
    "İ": "i", "I": "i", "ı": "i", "i": "i", "Ş": "s", "ş": "s", "Ğ": "g", "ğ": "g",
    "Ü": "u", "ü": "u", "Ö": "o", "ö": "o", "Ç": "c", "ç": "c",
}


def _fold_tr_ascii(word: str) -> str:
    return "".join(_TR_ASCII_FOLD_MAP.get(ch, ch.lower()) for ch in word)


def _month_number_from_word(word: str) -> int:
    """Turkish or English month NAME to its 1-12 number (0 if not recognised)."""
    folded = _fold_tr_ascii(word)
    if folded in TR_MONTH_NAMES:
        return TR_MONTH_NAMES.index(folded) + 1
    if folded in EN_MONTH_NAMES:
        return EN_MONTH_NAMES.index(folded) + 1
    return 0


_MONTH_NAME_DAY_FIRST = re.compile(r"^(\d{1,2})\s+([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+(\d{4})$")
_MONTH_NAME_MONTH_FIRST = re.compile(r"^([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+(\d{1,2}),\s*(\d{4})$")


def validate_month_name_date(value: str) -> bool:
    """"4 Haziran 1987" / "4 June 1987" (day MonthName year) and
    "June 4, 1987" (MonthName day, year). Reached only once the plain
    numeric dd/mm/yyyy or yyyy/mm/dd parse above has already failed --
    ``validate_calendar_date`` is this function's only caller."""
    v = value.strip()
    m = _MONTH_NAME_DAY_FIRST.match(v)
    if m:
        month = _month_number_from_word(m.group(2))
        return month != 0 and _days_in_month_ok(int(m.group(1)), month, int(m.group(3)))
    m = _MONTH_NAME_MONTH_FIRST.match(v)
    if m:
        month = _month_number_from_word(m.group(1))
        return month != 0 and _days_in_month_ok(int(m.group(2)), month, int(m.group(3)))
    return False


def validate_geo_coordinates(value: str) -> bool:
    """A decimal "lat, lon" (or "lat lon") pair. Re-splits the matched string
    rather than reading capture groups (the pattern has none), then checks
    both halves are within real-world range (latitude +/-90, longitude
    +/-180)."""
    parts = re.split(r"\s*,\s*|\s+", value.strip())
    if len(parts) != 2:
        return False
    try:
        lat = float(parts[0])
        lon = float(parts[1])
    except ValueError:
        return False
    return -90 <= lat <= 90 and -180 <= lon <= 180


def validate_mac_address(value: str) -> bool:
    """Six hex octet pairs, one consistent separator (enforced by the
    pattern's own backreference). Rejects the all-zero and broadcast
    addresses."""
    hex_only = re.sub(r"[:-]", "", value).lower()
    if len(hex_only) != 12:
        return False
    if hex_only == "0" * 12:
        return False
    if hex_only == "f" * 12:
        return False
    return True


@dataclass
class MaskStrategy:
    kind: str  # 'fixed' | 'keep-edges' | 'keep-domain' | 'keep-last'
    replacement: Optional[str] = None
    head: int = 0
    tail: int = 0
    fill_char: str = "*"


@dataclass
class PiiCategory:
    id: str
    label: str
    description: str
    languages: list
    severity: str  # 'low' | 'medium' | 'high'
    base_score: float
    mask: MaskStrategy
    default_enabled: bool
    pattern: Optional[re.Pattern] = None
    validate: Optional[Callable[[str], bool]] = None
    labels: dict = field(default_factory=dict)
    # This category's finding is capture group N of `pattern`, not the whole
    # match -- e.g. `username`/`password`, where the introducing keyword is
    # context, not part of the value. See `detector.py`'s `detect()`.
    value_group: Optional[int] = None


def _cat(id_, label, description, languages, severity, base_score, mask, default_enabled,
         pattern=None, validate=None, labels=None, flags=0, value_group=None):
    return PiiCategory(
        id=id_, label=label, description=description, languages=languages, severity=severity,
        base_score=base_score, mask=mask, default_enabled=default_enabled,
        pattern=re.compile(pattern, flags) if pattern else None, validate=validate, labels=labels or {},
        value_group=value_group,
    )


PII_CATEGORIES: list[PiiCategory] = [
    _cat("email", "Email address", "RFC-style email addresses (user@domain.tld).",
         ["global"], "high", 0.9, MaskStrategy("keep-domain"), True,
         pattern=r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
         labels={"tr": "E-posta adresi"}),
    _cat("phone", "Phone number", "International or local phone numbers (7-15 digits).",
         ["global"], "medium", 0.5, MaskStrategy("keep-last", tail=4), True,
         pattern=r"(?:\+?\d[\d\s().-]{7,}\d)", validate=validate_phone,
         labels={"tr": "Telefon numarası"}),
    _cat("creditCard", "Credit card number", "13-19 digit credit card numbers (Luhn-validated).",
         ["global"], "high", 0.9, MaskStrategy("keep-last", tail=4), True,
         pattern=r"\b(?:\d[ -]*?){13,19}\b", validate=validate_luhn,
         labels={"tr": "Kredi kartı numarası"}),
    _cat("iban", "IBAN", "International Bank Account Number.",
         ["global"], "high", 0.85, MaskStrategy("keep-edges", head=4, tail=4), True,
         # Whitespace-tolerant, like `tr_iban` already was: the normal way a
         # human writes an IBAN is in four-character groups, and requiring one
         # unbroken run silently missed every correctly-formatted non-Turkish
         # IBAN. Dashes too ("TR78-3084-7760-7414-9124-9631-34" is a real
         # grouping style, measured on the external Turkish PII benchmark).
         pattern=r"\b[A-Z]{2}[0-9]{2}(?:[ -]?[0-9A-Z]{2,6}){2,8}\b",
         validate=validate_iban_length, labels={"tr": "IBAN"}),
    _cat("swift", "SWIFT/BIC code", "SWIFT (BIC) bank identifier code.",
         ["global"], "medium", 0.5, MaskStrategy("keep-edges", head=4, tail=0), False,
         pattern=r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b"),
    _cat("ipAddress", "IP address", "IPv4 addresses.",
         ["global"], "low", 0.5, MaskStrategy("fixed", replacement="[IP]"), False,
         pattern=r"\b(?:\d{1,3}\.){3}\d{1,3}\b", validate=validate_ipv4),
    _cat("url", "URL", "Web URLs (http/https/www).",
         ["global"], "low", 0.6, MaskStrategy("fixed", replacement="[URL]"), False,
         pattern=r"\b(?:https?://|www\.)\S+\b"),
    _cat("socialHandle", "Social handle", "@handle-style social media usernames.",
         ["global"], "low", 0.4, MaskStrategy("fixed", replacement="[@handle]"), False,
         pattern=r"@[a-zA-Z0-9_]{3,30}\b"),
    _cat("apiKey", "API token or secret", "Long opaque tokens (32+ characters of [A-Za-z0-9_-]).",
         ["global"], "high", 0.7, MaskStrategy("keep-edges", head=4, tail=4), False,
         pattern=r"\b[A-Za-z0-9_-]{32,}\b"),
    _cat("cryptoWallet", "Crypto wallet address", "Bitcoin or Ethereum wallet addresses.",
         ["global"], "medium", 0.6, MaskStrategy("keep-edges", head=6, tail=4), False,
         pattern=r"\b(?:0x[a-fA-F0-9]{40}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b"),
    _cat("birthDate", "Date of birth",
         "Common date formats (dd/mm/yyyy, dd.mm.yyyy, yyyy-mm-dd) plus Turkish/English "
         'month-name dates ("4 Haziran 1987", "June 4, 1987"), calendar-validated.',
         ["global"], "medium", 0.4, MaskStrategy("fixed", replacement="[DOB]"), False,
         # Turkish month names (all 12, ALL-CAPS and ASCII-folded via the
         # classes below) and English "Month day, year" / "day Month year" --
         # see categories.js's birthDate entry for the full rationale; ported
         # 1:1 (same alternatives, same order).
         pattern=(r"\b\d{2}[./-]\d{2}[./-]\d{4}\b|\b\d{4}[./-]\d{2}[./-]\d{2}\b"
                  r"|\b\d{1,2}\s+(?:Ocak|[ŞS]ubat|Mart|N[İIıi]san|May[İIıi]s|Haz[İIıi]ran|"
                  r"Temmuz|A[ĞG]ustos|Eyl[ÜU]l|Ek[İIıi]m|Kas[İIıi]m|Aral[İIıi]k)\s+\d{4}\b"
                  r"|\b(?:January|February|March|April|May|June|July|August|September|"
                  r"October|November|December)\s+\d{1,2},\s*\d{4}\b"
                  r"|\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
                  r"September|October|November|December)\s+\d{4}\b"),
         validate=validate_calendar_date, flags=re.IGNORECASE),
    _cat("address_en", "Street address", "English-language street addresses (Street, Ave, Blvd, ...).",
         ["en"], "medium", 0.5, MaskStrategy("fixed", replacement="[ADDRESS]"), False,
         pattern=r"\d+\s[A-Za-z]+\s(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|Dr|Court|Ct|Square|Sq|Place|Pl|Terrace|Ter|Parkway|Pkwy|Commons|Cmns)\b"),
    _cat("ssn_us", "US Social Security Number", "US SSN in 123-45-6789 format.",
         ["en"], "high", 0.55, MaskStrategy("keep-last", tail=4), False,
         pattern=r"\b\d{3}[-.\s]\d{2}[-.\s]\d{4}\b"),
    _cat("passport_en", "Passport number", "Common passport number patterns (e.g. A1234567, AB123456).",
         ["en"], "high", 0.4, MaskStrategy("keep-edges", head=2, tail=2), False,
         pattern=r"\b(?:[A-Z]{1}\d{6,8}|[A-Z]{2}\d{6,7})\b"),
    _cat("tc_kimlik", "Turkish National ID (TC Kimlik No)",
         "11-digit Turkish national identification number (with checksum). "
         "Tolerates the space- and hyphen-grouped forms people actually type.",
         ["tr"], "high", 0.95, MaskStrategy("keep-last", tail=4), True,
         # Grouped forms ("645-175-336-66") are common in real records and every
         # one of them in the external Turkish PII benchmark is checksum-valid;
         # requiring one fixed 3-3-3-2 grouping missed differently-grouped ones
         # ("3782 5513 262", a 4-4-3 grouping, is also checksum-valid and
         # real). So: any grouping of the 11 digits, with a single
         # space/dash/dot between any two of them -- one optional separator
         # per digit boundary, never two in a row. The checksum runs on the
         # digits alone and rejects a leading zero, so ordinary Turkish phone
         # numbers written with spaces do not slip through.
         pattern=r"\b[1-9](?:[-\s.]?\d){10}\b",
         validate=validate_tc_kimlik, labels={"tr": "TC Kimlik No"}),
    _cat("tr_phone", "Turkish phone number",
         "Turkish mobile (5xx), landline (2xx/3xx/4xx area code), 444 short-code and 0850 numbers (BTK numbering plan).",
         ["tr"], "medium", 0.55, MaskStrategy("keep-last", tail=4), True,
         pattern=r"\b(?:\+90[\s.-]?|0)?(?:5\d{2}|4[0-6]\d|3\d{2}|2\d{2}|850)[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}\b|\b444[\s.-]?\d[\s.-]?\d{3}\b",
         validate=validate_phone, labels={"tr": "Türkiye telefon numarası"}),
    _cat("tr_iban", "Turkish IBAN", "Turkish IBAN starting with TR followed by 24 digits.",
         ["tr"], "high", 0.9, MaskStrategy("keep-edges", head=4, tail=4), True,
         # Dashes as well as spaces between groups ("TR78-3084-7760-7414-9124-
         # 9631-34" is a real grouping style, measured on the external
         # Turkish PII benchmark).
         pattern=r"\bTR\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{2}\b",
         labels={"tr": "Türkiye IBAN"}),
    _cat("tr_vkn", "Turkish Tax ID (VKN)",
         "10-digit Turkish tax identification number, checksum-validated. Low base confidence -- "
         'needs a nearby context word ("vergi no", "VKN") to become a real finding.',
         ["tr"], "high", 0.25, MaskStrategy("keep-last", tail=4), False,
         pattern=r"\b\d{10}\b", validate=validate_vkn, labels={"tr": "Vergi Kimlik Numarası (VKN)"}),
    _cat("tr_plaka", "Turkish license plate",
         "Turkish vehicle plate: 2-digit province code (01-81) + 1-3 letters + 2-5 digits.",
         ["tr"], "medium", 0.5, MaskStrategy("keep-edges", head=2, tail=0), False,
         pattern=r"\b(?:0[1-9]|[1-7]\d|8[01])\s?[A-PR-VYZ]{1,3}\s?\d{2,5}\b"),
    _cat("tr_passport", "Turkish passport number", "Current-format Turkish passport number (U + 8 digits).",
         ["tr"], "high", 0.35, MaskStrategy("keep-edges", head=1, tail=2), False,
         pattern=r"\bU\d{8}\b"),
    _cat("address_tr", "Turkish street address",
         'Neighbourhood (Mahalle/Mah.) + a following "No:" building number, optionally with Daire/Kat.',
         ["tr"], "medium", 0.55, MaskStrategy("fixed", replacement="[ADRES]"), False,
         pattern=r"(?:[A-ZÇĞİÖŞÜ][\wçğıöşüÇĞİÖŞÜ.]*\s+){1,3}(?:Mahallesi|Mah\.)[^.;\n]{0,80}?No\s*:?\s*\d+(?:[^.;\n]{0,20}?(?:Daire|D\.?|Kat)\s*:?\s*\d+)?"),
    _cat("de_phone", "German phone number", "German phone numbers (+49 / 0 prefix).",
         ["de"], "medium", 0.5, MaskStrategy("keep-last", tail=4), False,
         pattern=r"\b(?:\+49[\s-]?|0)\d{2,4}[\s-]?\d{3,4}[\s-]?\d{2,6}\b"),
    _cat("geoCoordinates", "GPS coordinates",
         "A decimal latitude,longitude pair (comma- or space-separated, at least 4 decimal "
         'places each), range-validated so it cannot be a Turkish amount ("1.250,00 TL") or an IP.',
         # default_enabled: measured 3/3000 findings on a random 3,000-row
         # sample of realistic text (all genuine-looking coordinate
         # mentions) and 0/157 on a held-out identifier-probe set's
         # negatives -- precise enough to be on.
         ["global"], "high", 0.55, MaskStrategy("fixed", replacement="[GEO]"), True,
         # 4+ decimal digits is the load-bearing guard: a Turkish thousands/
         # decimal amount ("66.500", "1.250,00") never has more than 2-3
         # digits after its last dot, and an IPv4 octet run has none at all.
         pattern=r"[+-]?\d{1,2}\.\d{4,}(?:\s*,\s*|\s+)[+-]?\d{1,3}\.\d{4,}",
         validate=validate_geo_coordinates, labels={"tr": "GPS koordinatları"}),
    _cat("username", "Username",
         'The token right after a username-introducing keyword ("kullanıcı adı", '
         '"username", "login", ...) -- only the value itself is the finding, not the keyword.',
         # default_enabled stays false: measured on a random 3,000-row
         # sample of realistic text, roughly half of all findings were false
         # positives -- the bare "kullanıcı"/"login" keywords (no "adı"
         # suffix) fire on ordinary following words ("kullanıcı profili",
         # "kullanıcı tarafından", "login alert", "username is X") as often
         # as on a real value.
         ["global"], "medium", 0.75, MaskStrategy("fixed", replacement="[USERNAME]"), False,
         # Group 1 (the value) is the only capturing group -- see detector.py's
         # `value_group` handling. [İIıi] covers Turkish "ı" and its ASCII
         # fold "i" plus both capitals in one class; IGNORECASE folds the
         # plain-ASCII letters around it. The separator before the value must
         # be NON-EMPTY (see categories.js's username entry) -- otherwise the
         # bare "kullanıcı" branch glues onto a Turkish suffix with no space
         # at all ("Kullanıcının" -> value "nın"), measured on a random
         # 3,000-row sample of realistic text.
         pattern=(r"(?:kullan[İIıi]c[İIıi]\s+ad(?:[İIıi]n[İIıi]z|[İIıi]m|[İIıi])"
                  r"|kullan[İIıi]c[İIıi]|user\s*name|login)(?:\s+[:=]?|[:=])\s*"
                  r"([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)"),
         flags=re.IGNORECASE, value_group=1, labels={"tr": "Kullanıcı adı"}),
    _cat("password", "Password",
         'The token right after a password-introducing keyword ("şifre(m/mi/si)", '
         '"parola(m)", "password", "pwd") -- only the value is the finding.',
         # default_enabled stays false: measured on a random 3,000-row
         # sample of realistic text, roughly half of all findings were false
         # positives -- bare "şifre" (no suffix) fires on ordinary following
         # words ("şifre kilitlenme", "şifre sıfırlama"), "parola" collides
         # with ordinary Italian vocabulary in the multilingual corpus, and a
         # linking word between keyword and value ("password temporanea
         # <value>") captures the wrong token.
         ["global"], "high", 0.85, MaskStrategy("fixed", replacement="[PASSWORD]"), False,
         # See categories.js's password entry for the comma/semicolon
         # exclusion, trailing-dot, non-empty-separator, suffix-ordering and
         # "şifre pin" lookahead rationale -- ported 1:1.
         pattern=r"(?:şifre(?:mi|si|m)?(?!\s*pin\b)|parola(?:m)?|password|pwd)(?:\s+[:=]?|[:=])\s*([^\s,;.]+(?:\.[^\s,;.]+)*)",
         flags=re.IGNORECASE, value_group=1, labels={"tr": "Şifre/Parola"}),
    _cat("cardCvv", "Card CVV/CVC code",
         'A 3-4 digit card security code right after "cvv"/"cvc"/"güvenlik kodu", including '
         'the Turkish possessive-suffix form ("cvv si 369" = "cvv\'si").',
         # default_enabled: measured 10/3000 findings on a random 3,000-row
         # sample of realistic text, every one a genuine "CVV"/"güvenlik
         # kodu" mention with a real digit value next to it (spot-checked
         # against full, untruncated text) -- precise enough to be on.
         ["global"], "high", 0.85, MaskStrategy("fixed", replacement="[CVV]"), True,
         pattern=r"(?:g[üu]venlik\s*kodu|cvv|cvc)(?:\s*'?\s*si)?(?:\s+[:=]?|[:=])\s*(\d{3,4})(?!\d)",
         flags=re.IGNORECASE, value_group=1, labels={"tr": "Kart güvenlik kodu (CVV/CVC)"}),
    _cat("pin", "PIN code",
         'A 4-6 digit PIN right after "pin"/"pin kodu"/"şifre pin", including the Turkish '
         'possessive-suffix form ("pin i 7951" = "pin\'i").',
         # default_enabled: measured 1/3000 findings on a random 3,000-row
         # sample of realistic text (a genuine "PIN"-context match) and
         # 0/157 on a held-out identifier-probe set's negatives -- precise
         # enough to be on.
         ["global"], "high", 0.85, MaskStrategy("fixed", replacement="[PIN]"), True,
         pattern=r"(?:şifre\s*pin|pin\s*kodu|pin)(?:\s*'?\s*[iı])?(?:\s+[:=]?|[:=])\s*(\d{4,6})(?!\d)",
         flags=re.IGNORECASE, value_group=1, labels={"tr": "PIN kodu"}),
    _cat("macAddress", "MAC address",
         "Six hex octet pairs, one consistent ':' or '-' separator throughout; rejects the "
         "all-zero and broadcast (FF:FF:FF:FF:FF:FF) addresses.",
         # default_enabled: measured 14/3000 findings on a random 3,000-row
         # sample of realistic text, every one a well-formed, genuine-
         # looking MAC address, and 0/157 on a held-out identifier-probe
         # set's negatives -- precise enough to be on.
         ["global"], "high", 0.75, MaskStrategy("fixed", replacement="[MAC]"), True,
         pattern=r"\b[0-9A-Fa-f]{2}([:-])(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}\b",
         validate=validate_mac_address, labels={"tr": "MAC adresi"}),
    # Dictionary-only -- no pattern. base_score 0 is never read on this path.
    _cat("person", "Person name",
         "A person's name, found by the gazetteer (dictionary) pass -- not a regex category.",
         ["global"], "high", 0.0, MaskStrategy("fixed", replacement="[PERSON]"), False,
         labels={"tr": "Kişi adı"}),
    _cat("organization", "Organization name",
         "A company/organization name, found by the gazetteer pass.",
         ["global"], "medium", 0.0, MaskStrategy("fixed", replacement="[ORG]"), False,
         labels={"tr": "Kurum/şirket adı"}),
    _cat("location", "Location",
         "A province/district or other place name, found by the gazetteer pass.",
         ["global"], "low", 0.0, MaskStrategy("fixed", replacement="[LOCATION]"), False,
         labels={"tr": "Konum"}),
]

PII_CATEGORIES_BY_ID: dict[str, PiiCategory] = {c.id: c for c in PII_CATEGORIES}


def filter_categories_by_languages(requested, categories=None):
    categories = categories or PII_CATEGORIES
    if not requested:
        return categories
    requested_set = set(requested)
    return [c for c in categories if "global" in c.languages or requested_set.intersection(c.languages)]


def category_label(category: PiiCategory, locale: str = "en") -> str:
    return category.labels.get(locale, category.label)
