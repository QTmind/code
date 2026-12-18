from collections import Counter

import pytest

from sms_spam_detector import (
    SMSSpamDetector,
    build_detector,
    load_training_data,
)


@pytest.fixture
def detector():
    model, _ = build_detector()
    return model


def test_builtin_detector_classifies_spam_and_ham(detector):
    spam = detector.predict("URGENT! You won a free cash prize. Claim now!")
    ham = detector.predict("Can you send me the report before our meeting?")

    assert spam.label == "spam"
    assert ham.label == "ham"
    assert spam.spam_probability > ham.spam_probability


@pytest.mark.parametrize("message", ["", "unknown vocabulary", "☎️", "  free prize  "])
def test_probabilities_are_normalized(detector, message):
    probabilities = detector.predict_proba(message)

    assert set(probabilities) == {"ham", "spam"}
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert all(0 <= value <= 1 for value in probabilities.values())


def test_tokenize_handles_case_punctuation_contractions_and_unicode():
    assert SMSSpamDetector.tokenize("Don't STOP, café!") == ["don't", "stop", "café"]


def test_retraining_replaces_previous_training_data():
    detector = SMSSpamDetector()
    detector.fit(["old ham", "old spam"], ["ham", "spam"])
    detector.fit(["new ham", "new spam"], ["ham", "spam"])

    assert detector.class_counts == Counter({"ham": 1, "spam": 1})
    assert detector.vocabulary == {"new", "ham", "spam"}


def test_predict_requires_training():
    with pytest.raises(RuntimeError, match="must be trained"):
        SMSSpamDetector().predict("hello")


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf")])
def test_invalid_smoothing_is_rejected(alpha):
    with pytest.raises(ValueError, match="alpha"):
        SMSSpamDetector(alpha=alpha)


@pytest.mark.parametrize("threshold", [0, 1, -0.1, 1.1, float("nan")])
def test_invalid_threshold_is_rejected(detector, threshold):
    with pytest.raises(ValueError, match="Threshold"):
        detector.predict("hello", threshold=threshold)


@pytest.mark.parametrize(
    ("messages", "labels", "match"),
    [
        ([], [], "cannot be empty"),
        (["one"], ["ham", "spam"], "same length"),
        (["one", "two"], ["ham", "other"], "Unknown label"),
        (["one"], ["ham"], "no examples"),
    ],
)
def test_invalid_training_data_is_rejected(messages, labels, match):
    with pytest.raises(ValueError, match=match):
        SMSSpamDetector().fit(messages, labels)


def test_load_csv_with_header_and_quoted_comma(tmp_path):
    path = tmp_path / "messages.csv"
    path.write_text(
        'label,message\nham,"Meet me at noon, please"\nspam,"Win cash, claim now"\n',
        encoding="utf-8",
    )

    messages, labels = load_training_data(path)

    assert messages == ["Meet me at noon, please", "Win cash, claim now"]
    assert labels == ["ham", "spam"]


def test_load_tsv_without_header(tmp_path):
    path = tmp_path / "messages.tsv"
    path.write_text("ham\tSee you tomorrow\nspam\tClaim your prize\n", encoding="utf-8")

    assert load_training_data(path) == (
        ["See you tomorrow", "Claim your prize"],
        ["ham", "spam"],
    )


def test_load_csv_allows_blank_lines_before_header(tmp_path):
    path = tmp_path / "messages.csv"
    path.write_text(
        "\nlabel,message\nham,Hello friend\nspam,Free prize\n",
        encoding="utf-8",
    )

    assert load_training_data(path) == (
        ["Hello friend", "Free prize"],
        ["ham", "spam"],
    )


@pytest.mark.parametrize(
    ("contents", "match"),
    [
        ("ham\n", "expected a label and a message"),
        ("other,Hello\n", "label must be 'ham' or 'spam'"),
        ("ham,   \n", "message cannot be empty"),
    ],
)
def test_invalid_training_file_is_rejected(tmp_path, contents, match):
    path = tmp_path / "messages.csv"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_training_data(path)
