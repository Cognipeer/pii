"""Mirrors packages/js/test/run.js case-for-case -- see that file for why
each case exists. Keep the two suites in sync."""

import asyncio
import time

import cognipeer_pii as pii


def cats(*ids):
    return {i: True for i in ids}


# ── Pattern layer (L1) ────────────────────────────────────────────────────

def test_detects_an_email_address():
    r = pii.detect("contact me at a@b.com", categories=cats("email"))
    assert len(r["findings"]) == 1
    assert r["findings"][0]["value"] == "a@b.com"
    assert r["findings"][0]["detector"] == "pattern"


def test_rejects_a_credit_card_shaped_number_that_fails_luhn():
    r = pii.detect("4111 1111 1111 1112", categories=cats("creditCard"))
    assert len(r["findings"]) == 0


def test_detects_a_checksum_valid_tckn_and_rejects_an_invalid_one():
    good = pii.detect("10000000146", categories=cats("tc_kimlik"), languages=["tr"])
    assert len(good["findings"]) == 1
    bad = pii.detect("10000000147", categories=cats("tc_kimlik"), languages=["tr"])
    assert len(bad["findings"]) == 0


def test_a_checksum_invalid_bare_tckn_with_a_tc_context_word_is_an_unverified_tc_kimlik():
    c = cats("tc_kimlik", "phone", "tr_phone")
    for text in ["TC numaram 22345678901 olan", "TCKN'si 12345678901", "Vatandaşlık No: 57683610266"]:
        r = pii.detect(text, categories=c, languages=["tr"])
        assert len(r["findings"]) == 1, text
        assert r["findings"][0]["category"] == "tc_kimlik", text
        assert r["findings"][0]["confidence"] == 0.6, text
        assert r["findings"][0]["evidence"][0] == "checksum failed", text
    valid = pii.detect("TC numaram 10000000146", categories=c, languages=["tr"])
    assert valid["findings"][0]["confidence"] == 0.95


def test_a_checksum_invalid_bare_11_digit_run_without_tc_context_is_a_phone_never_dropped():
    c = cats("tc_kimlik", "phone", "tr_phone")
    for text in ["sipariş no 22345678901 tamam", "etc 22345678901", "tcp 22345678901"]:
        r = pii.detect(text, categories=c, languages=["tr"])
        assert len(r["findings"]) == 1, text
        assert r["findings"][0]["category"] == "phone", text


def test_only_the_bare_form_is_an_unverified_tc_kimlik_a_grouped_invalid_run_is_left_to_phone():
    r = pii.detect("TC no 223 456 789 01", categories=cats("tc_kimlik", "phone"), languages=["tr"])
    assert len(r["findings"]) == 1
    assert r["findings"][0]["category"] == "phone"


def test_tr_vkn_low_confidence_without_context_higher_with_vergi_no():
    # 4540536920 passes the VKN checksum (python-stdnum's tr/vkn.py doctest vector)
    bare = pii.detect("sipariş no 4540536920 işlendi", categories=cats("tr_vkn"), languages=["tr"])
    assert len(bare["findings"]) == 1
    assert bare["findings"][0]["confidence"] < 0.5
    with_context = pii.detect("Vergi No: 4540536920", categories=cats("tr_vkn"), languages=["tr"])
    assert with_context["findings"][0]["confidence"] >= 0.5


def test_tr_phone_matches_mobile_landline_444_and_0850():
    c = cats("tr_phone")
    assert len(pii.detect("0532 123 45 67", categories=c, languages=["tr"])["findings"]) == 1
    assert len(pii.detect("0312 123 45 67", categories=c, languages=["tr"])["findings"]) == 1
    assert len(pii.detect("0850 123 45 67", categories=c, languages=["tr"])["findings"]) == 1
    assert len(pii.detect("444 1 444 hattından arayın", categories=c, languages=["tr"])["findings"]) == 1


def test_tr_plaka_accepts_valid_and_rejects_out_of_range_province_code():
    c = cats("tr_plaka")
    assert len(pii.detect("34 ABC 123", categories=c, languages=["tr"])["findings"]) == 1
    assert len(pii.detect("99 ABC 1234", categories=c, languages=["tr"])["findings"]) == 0


def test_address_tr_requires_a_building_number():
    c = cats("address_tr")
    assert len(pii.detect("Kızılay Mahallesi Atatürk Caddesi No:12", categories=c, languages=["tr"])["findings"]) == 1
    assert len(pii.detect("Kızılay Mahallesi çok kalabalıktı", categories=c, languages=["tr"])["findings"]) == 0


def test_birth_date_calendar_validation():
    c = cats("birthDate")
    assert len(pii.detect("31.02.2024", categories=c)["findings"]) == 0
    assert len(pii.detect("29.02.2023", categories=c)["findings"]) == 0
    assert len(pii.detect("29.02.2024", categories=c)["findings"]) == 1


# ── New categories: geoCoordinates, username, password, cardCvv, pin, macAddress ──

def test_geo_coordinates_finds_a_lat_lon_pair_and_rejects_out_of_range_values():
    c = cats("geoCoordinates")
    r = pii.detect("son konum 41.6849, 31.2242", categories=c, languages=["tr"])
    assert len(r["findings"]) == 1
    assert r["findings"][0]["value"] == "41.6849, 31.2242"
    assert len(pii.detect("95.1234, 200.5678 buraya git", categories=c, languages=["tr"])["findings"]) == 0


def test_geo_coordinates_does_not_fire_on_tr_amounts_ips_or_versions():
    c = cats("geoCoordinates")
    assert len(pii.detect("1.250,00 TL öderim", categories=c, languages=["tr"])["findings"]) == 0
    assert len(pii.detect("66.500 TL maaş aldım", categories=c, languages=["tr"])["findings"]) == 0
    assert len(pii.detect("server is at 192.168.1.100", categories=c)["findings"]) == 0
    assert len(pii.detect("app version 2.1.045678 released", categories=c)["findings"]) == 0


def test_username_reports_only_the_value_tr_ascii_folded_allcaps_and_english():
    c = cats("username")
    r = pii.detect("kullanıcı adı gulozge_ekin73", categories=c, languages=["tr"])
    assert len(r["findings"]) == 1
    assert r["findings"][0]["value"] == "gulozge_ekin73"
    r = pii.detect("kullanıcı adım hkurt74 şifremi Yaz4837#", categories=c, languages=["tr"])
    assert r["findings"][0]["value"] == "hkurt74"
    r = pii.detect("kullanici adi ozge_73", categories=c, languages=["tr"])  # ASCII-folded
    assert r["findings"][0]["value"] == "ozge_73"
    r = pii.detect("KULLANICI ADI dmanco67", categories=c, languages=["tr"])  # ALL CAPS
    assert r["findings"][0]["value"] == "dmanco67"
    r = pii.detect("login: jdoe.42", categories=c, languages=["en"])
    assert r["findings"][0]["value"] == "jdoe.42"


def test_password_reports_only_value_trims_trailing_period_yields_to_pin():
    c = cats("password")
    r = pii.detect("kullanıcı adım hkurt74 şifremi Yaz4837#", categories=c, languages=["tr"])
    assert len(r["findings"]) == 1
    assert r["findings"][0]["value"] == "Yaz4837#"
    r = pii.detect("kullanıcı adı dmanco67, şifresi Marmara.9553.", categories=c, languages=["tr"])
    assert r["findings"][0]["value"] == "Marmara.9553"  # trailing sentence period stripped
    r = pii.detect("şifresi Bulut-1939!", categories=c, languages=["tr"])
    assert r["findings"][0]["value"] == "Bulut-1939!"  # non-period trailing punctuation kept
    assert len(pii.detect("şifre pin 7951", categories=c, languages=["tr"])["findings"]) == 0


def test_card_cvv_matches_cvv_cvc_guvenlik_kodu_and_suffix_form():
    c = cats("cardCvv")
    assert pii.detect("kartımın cvv si 369", categories=c, languages=["tr"])["findings"][0]["value"] == "369"
    assert pii.detect("güvenlik kodu: 4321", categories=c, languages=["tr"])["findings"][0]["value"] == "4321"
    assert len(pii.detect("cvv 12", categories=c, languages=["tr"])["findings"]) == 0  # too short


def test_pin_matches_pin_pin_kodu_and_suffix_form():
    c = cats("pin")
    assert pii.detect("pin i 7951", categories=c, languages=["tr"])["findings"][0]["value"] == "7951"
    assert pii.detect("pin kodu 84213", categories=c, languages=["tr"])["findings"][0]["value"] == "84213"


def test_mac_address_requires_consistent_separator_and_rejects_zero_broadcast():
    c = cats("macAddress")
    assert len(pii.detect("cihaz adresi CD:D8:B6:BF:6F:1B", categories=c, languages=["tr"])["findings"]) == 1
    assert len(pii.detect("AA-BB-CC-DD-EE-FF", categories=c)["findings"]) == 1
    assert len(pii.detect("00:00:00:00:00:00", categories=c)["findings"]) == 0
    assert len(pii.detect("FF:FF:FF:FF:FF:FF", categories=c)["findings"]) == 0


def test_birth_date_recognises_month_name_dates_tr_and_en():
    c = cats("birthDate")
    assert pii.detect("doğum tarihim 4 Haziran 1987", categories=c, languages=["tr"])["findings"][0]["value"] == "4 Haziran 1987"
    assert len(pii.detect("doğum tarihi 23 Aralık 1997", categories=c, languages=["tr"])["findings"]) == 1
    assert len(pii.detect("4 HAZIRAN 1987", categories=c, languages=["tr"])["findings"]) == 1  # ALL CAPS, ASCII-folded
    assert len(pii.detect("4 subat 1997", categories=c, languages=["tr"])["findings"]) == 1  # ASCII-folded
    assert pii.detect("born on June 4, 1987", categories=c, languages=["en"])["findings"][0]["value"] == "June 4, 1987"
    assert pii.detect("born on 4 June 1987", categories=c, languages=["en"])["findings"][0]["value"] == "4 June 1987"
    assert len(pii.detect("31 Haziran 1987 tarihinde", categories=c, languages=["tr"])["findings"]) == 0
    assert len(pii.detect("February 30, 1990", categories=c, languages=["en"])["findings"]) == 0


def test_birth_date_dogan_context_words_boost_a_date_with_no_dogum_tarihi_phrase():
    bare = pii.detect("2 Ekim 2006 civarında bir şeyler oldu", categories=cats("birthDate"), languages=["tr"])
    assert bare["findings"][0]["confidence"] == 0.4
    with_context = pii.detect("2 Ekim 2006'da doğanlara mektup", categories=cats("birthDate"), languages=["tr"])
    assert with_context["findings"][0]["confidence"] > 0.4


# ── Grouping relaxation (tc_kimlik / iban dash+dot separators) ────────────

def test_tc_kimlik_accepts_any_grouping_with_dash_or_dot_separators():
    c = cats("tc_kimlik")
    # A 4-4-3 grouping, checksum-valid -- measured on the external Turkish
    # PII benchmark, missed before because the pattern only allowed 3-3-3-2.
    grouped = pii.detect("3782 5513 262", categories=c, languages=["tr"])
    assert len(grouped["findings"]) == 1
    assert grouped["findings"][0]["value"] == "3782 5513 262"
    dotted = pii.detect("645.175.336.66", categories=c, languages=["tr"])
    assert len(dotted["findings"]) == 1
    bad = pii.detect("3782 5513 263", categories=c, languages=["tr"])
    assert len(bad["findings"]) == 0


def test_iban_and_tr_iban_accept_dash_separated_groups():
    generic = pii.detect("GB29-NWBK-6016-1331-9268-19", categories=cats("iban"))
    assert len(generic["findings"]) == 1
    # A mod-97-valid IBAN: a failing one is only a finding next to the word "iban".
    tr = pii.detect("TR33-0006-1005-1978-6457-8413-26", categories=cats("tr_iban"), languages=["tr"])
    assert len(tr["findings"]) == 1
    assert tr["findings"][0]["value"] == "TR33-0006-1005-1978-6457-8413-26"


# ── Spelled-out digits (front tier only) ───────────────────────────────────


def test_counting_out_loud_is_not_a_spelled_phone():
    opts = dict(categories=cats("tr_phone"), languages=["tr"])
    assert pii.detect("çocuklar bir iki üç dört beş altı yedi sekiz dokuz diye saydı", **opts)["findings"] == []
    assert len(pii.detect("beni sıfır beş üç iki bir iki üç dört beş altı yedi numarasından arayın", **opts)["findings"]) == 1
    assert len(pii.detect("tel bir iki üç dört beş altı yedi", **opts)["findings"]) == 1

def test_turkish_spelled_tckn_is_normalised_and_checksum_validated():
    good = pii.detect(
        "bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört altı",
        categories=cats("tc_kimlik"), languages=["tr"],
    )
    assert len(good["findings"]) == 1
    assert good["findings"][0]["category"] == "tc_kimlik"
    assert good["findings"][0]["evidence"] == ["spelled digits"]
    assert good["findings"][0]["confidence"] == 0.95

    bad = pii.detect(
        "bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört yedi",
        categories=cats("tc_kimlik"), languages=["tr"],
    )
    assert len(bad["findings"]) == 0


def test_all_caps_and_ascii_folded_turkish_spelled_digits():
    r = pii.detect(
        "BIR SIFIR SIFIR SIFIR SIFIR SIFIR SIFIR SIFIR BIR DORT ALTI",
        categories=cats("tc_kimlik"), languages=["tr"],
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["category"] == "tc_kimlik"


def test_spelled_digits_separated_by_commas_still_form_one_run():
    r = pii.detect(
        "bir, sıfır, sıfır, sıfır, sıfır, sıfır, sıfır, sıfır, bir, dört, altı",
        categories=cats("tc_kimlik"), languages=["tr"],
    )
    assert len(r["findings"]) == 1


def test_spelled_digit_run_stops_at_a_sentence_boundary():
    # "bir iki üç dört" (4 digit words) + a full stop + "beş altı yedi" (3
    # more) would concatenate to a valid 7-digit phone shape ("1234567") if
    # the full stop did not end the run.
    r = pii.detect("bir iki üç dört. beş altı yedi", categories=cats("phone", "tr_phone"), languages=["tr"])
    assert len(r["findings"]) == 0


def test_turkish_spelled_phone_number_is_recognised_as_tr_phone():
    r = pii.detect(
        "sıfır beş üç iki bir iki üç dört beş altı yedi",
        categories=cats("tr_phone", "phone"), languages=["tr"],
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["category"] == "tr_phone"
    assert r["findings"][0]["value"] == "sıfır beş üç iki bir iki üç dört beş altı yedi"


def test_english_spelled_luhn_valid_credit_card_is_recognised():
    r = pii.detect(
        "four five three two zero one five one one two eight three zero three six six",
        categories=cats("creditCard"),
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["category"] == "creditCard"
    assert r["findings"][0]["confidence"] == 0.9


def test_spelled_out_turkish_iban_is_recognised_as_tr_iban():
    r = pii.detect(
        "TR üç üç sıfır sıfır sıfır altı bir sıfır sıfır beş bir dokuz yedi sekiz altı dört beş yedi sekiz dört bir üç iki altı",
        categories=cats("tr_iban", "iban"), languages=["tr"],
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["category"] == "tr_iban"


def test_disabled_category_gets_no_spelled_digit_finding():
    r = pii.detect(
        "bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört altı",
        categories=cats("email"), languages=["tr"],
    )
    assert len(r["findings"]) == 0


def test_redact_and_mask():
    r = pii.redact("a@b.com", categories=cats("email"))
    assert r["outputText"] == "[REDACTED_EMAIL]"
    m = pii.mask("a@b.com", categories=cats("email"))
    assert m["outputText"].endswith("@b.com")
    assert m["outputText"] != "a@b.com"


def test_tokenize_detokenize_round_trip():
    t = pii.tokenize_text("a@b.com said hi, then a@b.com again", categories=cats("email"))
    assert len({f["replacement"] for f in t["findings"]}) == 1
    back = pii.detokenize_text(t["outputText"], t["vault"])
    assert back["outputText"] == "a@b.com said hi, then a@b.com again"


# ── Dictionary layer (L2) ─────────────────────────────────────────────────

def test_dictionary_finds_title_first_surname_person():
    asyncio.run(_test_dictionary_finds_title_first_surname_person())


async def _test_dictionary_finds_title_first_surname_person():
    plain = pii.detect("Sayın Ahmet Yılmaz, talebiniz alındı.", categories=cats("person"))
    assert len(plain["findings"]) == 0
    r = await pii.detect_async(
        "Sayın Ahmet Yılmaz, talebiniz alındı.",
        categories=cats("person"), languages=["tr"], detection={"mode": "pattern+dictionary"},
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["value"] == "Sayın Ahmet Yılmaz"
    assert r["findings"][0]["confidence"] > 0.9


def test_ambiguous_capitalized_name_scores_low():
    asyncio.run(_test_ambiguous_capitalized_name_scores_low())


async def _test_ambiguous_capitalized_name_scores_low():
    r = await pii.detect_async(
        "Bugün deniz çok dalgalıydı ama Deniz de geldi.",
        categories=cats("person"), languages=["tr"], detection={"mode": "pattern+dictionary"},
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["value"] == "Deniz"
    assert r["findings"][0]["confidence"] < 0.5


def test_org_suffix_with_internal_dot():
    asyncio.run(_test_org_suffix_with_internal_dot())


async def _test_org_suffix_with_internal_dot():
    r = await pii.detect_async(
        "Cognipeer Teknoloji A.Ş. ile görüştük.",
        categories=cats("organization"), languages=["tr"], detection={"mode": "pattern+dictionary"},
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["value"] == "Cognipeer Teknoloji A.Ş."


def test_does_not_merge_two_people_across_a_comma():
    asyncio.run(_test_does_not_merge_two_people_across_a_comma())


async def _test_does_not_merge_two_people_across_a_comma():
    r = await pii.detect_async(
        "Katılımcılar: Ahmet Yılmaz, Ayşe Kaya.",
        categories=cats("person"), languages=["tr"], detection={"mode": "pattern+dictionary"},
    )
    assert [f["value"] for f in r["findings"]] == ["Ahmet Yılmaz", "Ayşe Kaya"]


# ── Fusion ────────────────────────────────────────────────────────────────

def test_min_confidence_filters_a_weak_dictionary_hit():
    asyncio.run(_test_min_confidence_filters_a_weak_dictionary_hit())


async def _test_min_confidence_filters_a_weak_dictionary_hit():
    r = await pii.detect_async(
        "Bugün Can çok mutluydu.",
        categories=cats("person"), languages=["tr"], detection={"mode": "pattern+dictionary", "minConfidence": 0.5},
    )
    assert len(r["findings"]) == 0


# ── Custom patterns ───────────────────────────────────────────────────────

def test_custom_pattern_is_applied():
    r = pii.detect(
        "order code XZ-9911", categories={},
        custom_patterns=[{"id": "c1", "categoryId": "order_code", "label": "Order code", "pattern": r"XZ-\d{4}", "enabled": True}],
    )
    assert len(r["findings"]) == 1
    assert r["findings"][0]["category"] == "order_code"
    assert r["findings"][0]["value"] == "XZ-9911"


def test_catastrophic_custom_pattern_is_cut_off():
    text = "a" * 30 + "!"
    t0 = time.monotonic()
    r = pii.detect(
        text, categories={},
        custom_patterns=[{"id": "c1", "categoryId": "x", "label": "x", "pattern": r"(a+)+$", "enabled": True}],
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"expected the sweep to be cut off quickly, took {elapsed}s"
    assert len(r["findings"]) == 0
