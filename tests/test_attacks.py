import pandas as pd
import pytest

from spamrob.attacks import (
    ATTACKS,
    HOMOGLYPH_MAP,
    LEET_MAP,
    apply_attack,
    attack_spam,
    changed_fraction,
)

MESSAGE = "URGENT! You have WON a guaranteed Free prize. Call now to claim your cash"


@pytest.mark.parametrize("kind", sorted(ATTACKS))
def test_rate_zero_leaves_text_unchanged(kind):
    assert apply_attack(MESSAGE, kind, rate=0.0, seed=1) == MESSAGE


@pytest.mark.parametrize("kind", sorted(ATTACKS) + ["mixed"])
def test_same_seed_gives_same_output(kind):
    first = apply_attack(MESSAGE, kind, rate=0.5, seed=7)
    second = apply_attack(MESSAGE, kind, rate=0.5, seed=7)
    assert first == second


@pytest.mark.parametrize("kind", sorted(ATTACKS))
def test_full_rate_changes_text(kind):
    assert apply_attack(MESSAGE, kind, rate=1.0, seed=0) != MESSAGE


def test_leetspeak_full_rate_replaces_every_mapped_letter():
    attacked = apply_attack(MESSAGE, "leetspeak", rate=1.0)
    assert not any(ch in LEET_MAP for ch in attacked)
    assert len(attacked) == len(MESSAGE)


def test_homoglyph_keeps_length_and_uses_cyrillic():
    attacked = apply_attack(MESSAGE, "homoglyph", rate=1.0)
    assert len(attacked) == len(MESSAGE)
    assert not any(ch in HOMOGLYPH_MAP for ch in attacked)
    assert any("Ѐ" <= ch <= "ӿ" for ch in attacked)  # Cyrillic block


def test_spacing_can_be_undone_by_removing_separators():
    attacked = apply_attack("free prize", "spacing", rate=1.0, seed=3)
    for sep in [" ", ".", "-", "*"]:
        attacked = attacked.replace(sep, "")
    assert attacked == "freeprize"


def test_spacing_ignores_short_words():
    assert apply_attack("to u ok", "spacing", rate=1.0) == "to u ok"


def test_synonym_preserves_case():
    assert apply_attack("FREE", "synonym", rate=1.0) == "COMPLIMENTARY"
    assert apply_attack("Free", "synonym", rate=1.0) == "Complimentary"
    assert apply_attack("free", "synonym", rate=1.0) == "complimentary"


def test_synonym_only_matches_whole_words():
    # "freedom" contains "free" but is not a spam word
    assert apply_attack("freedom", "synonym", rate=1.0) == "freedom"


def test_unknown_attack_and_bad_rate_raise():
    with pytest.raises(ValueError):
        apply_attack(MESSAGE, "rot13", rate=0.5)
    with pytest.raises(ValueError):
        apply_attack(MESSAGE, "leetspeak", rate=1.5)


def test_attack_spam_only_changes_spam_rows():
    df = pd.DataFrame({"text": [MESSAGE, "see you at lunch tomorrow"], "label": [1, 0]})
    attacked = attack_spam(df, "leetspeak", rate=1.0)
    assert attacked.loc[0, "text"] != MESSAGE
    assert attacked.loc[1, "text"] == "see you at lunch tomorrow"
    assert df.loc[0, "text"] == MESSAGE  # original DataFrame not modified


def test_changed_fraction():
    assert changed_fraction("abc", "abc") == 0.0
    assert changed_fraction("abc", "xyz") == 1.0
