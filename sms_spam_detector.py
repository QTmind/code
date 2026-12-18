import argparse
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


TRAINING_EXAMPLES = (
    ("ham", "Hey, are we still meeting for lunch tomorrow?"),
    ("ham", "Can you pick up some milk on your way home?"),
    ("ham", "The project meeting has moved to 3 pm."),
    ("ham", "Happy birthday! I hope you have a wonderful day."),
    ("ham", "I'll call you when I get off the train."),
    ("ham", "Please send me the notes from today's class."),
    ("ham", "Thanks for your help with the assignment."),
    ("ham", "Dinner is ready. Come downstairs when you can."),
    ("ham", "Are you free to talk this evening?"),
    ("ham", "Your dentist appointment is scheduled for Tuesday at 10 am."),
    ("ham", "I left the keys on the kitchen table."),
    ("ham", "Let me know when you arrive safely."),
    ("ham", "The report is attached for your review."),
    ("ham", "Can we reschedule our call to Friday morning?"),
    ("ham", "Don't forget to bring your umbrella; it might rain."),
    ("ham", "Great job on the presentation today!"),
    ("ham", "I'm running about ten minutes late."),
    ("ham", "Would you like to join us for coffee after work?"),
    ("ham", "Mom says hello and sends her love."),
    ("ham", "The library book you requested is ready for collection."),
    ("ham", "Please confirm whether you can attend the workshop."),
    ("ham", "I found your jacket in my car."),
    ("spam", "Congratulations! You have won a $1000 cash prize. Call now to claim!"),
    ("spam", "URGENT! You are a winner. Text CLAIM to 80085 to receive your reward."),
    ("spam", "Free entry into our weekly prize draw. Text WIN to 81215 now!"),
    ("spam", "You have been selected for a free gift card. Click here to claim."),
    ("spam", "Limited offer! Get cheap loans with no credit check. Apply now."),
    ("spam", "Your account has won the lottery. Send your bank details to collect $5000."),
    ("spam", "Exclusive deal: buy one get one free! Visit our link today."),
    ("spam", "Claim your free ringtone now by texting TONE to 88888."),
    ("spam", "Final notice: claim your unclaimed cash reward before it expires."),
    ("spam", "You qualify for a special low-interest loan. Reply YES for instant approval."),
    ("spam", "WINNER! Your mobile number was selected for a luxury cruise."),
    ("spam", "Earn easy money from home. Make $500 per day. Join now!"),
    ("spam", "Get your free trial now. No payment required. Click this link."),
    ("spam", "Important: your prize is waiting. Call 09061234567 immediately."),
    ("spam", "Double your income with this amazing investment opportunity!"),
    ("spam", "Free coupons are available for a limited time. Reply FREE to get yours."),
    ("spam", "Congratulations, your entry was chosen! Claim your car today."),
    ("spam", "Cheap meds online. Huge discounts available while stocks last."),
    ("spam", "You have 24 hours to claim your bonus cash. Act now!"),
    ("spam", "Text SUBSCRIBE for daily offers and exclusive mobile content."),
    ("spam", "Selected customer: collect your complimentary holiday voucher today."),
    ("spam", "Your mobile credits are low. Win free credit by entering our prize draw."),
)


@dataclass(frozen=True)
class Prediction:
    label: str
    spam_probability: float


class SMSSpamDetector:
    LABELS = ("ham", "spam")

    def __init__(self, alpha=1.0):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Smoothing alpha must be a finite number greater than zero.")
        self.alpha = alpha
        self.class_counts = Counter()
        self.token_counts = {label: Counter() for label in self.LABELS}
        self.total_tokens = Counter()
        self.vocabulary = set()

    @staticmethod
    def tokenize(text):
        return re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.lower(), re.UNICODE)

    def fit(self, messages, labels):
        if len(messages) != len(labels):
            raise ValueError("Messages and labels must have the same length.")
        if not messages:
            raise ValueError("Training data cannot be empty.")

        class_counts = Counter()
        token_counts = {label: Counter() for label in self.LABELS}
        total_tokens = Counter()
        vocabulary = set()

        for message, label in zip(messages, labels):
            if label not in self.LABELS:
                raise ValueError(f"Unknown label: {label!r}. Use 'ham' or 'spam'.")
            tokens = self.tokenize(message)
            class_counts[label] += 1
            token_counts[label].update(tokens)
            total_tokens[label] += len(tokens)
            vocabulary.update(tokens)

        missing = [label for label in self.LABELS if not class_counts[label]]
        if missing:
            raise ValueError(f"Training data has no examples for: {', '.join(missing)}.")

        self.class_counts = class_counts
        self.token_counts = token_counts
        self.total_tokens = total_tokens
        self.vocabulary = vocabulary
        return self

    def _log_probability(self, text, label):
        message_count = sum(self.class_counts.values())
        score = math.log(self.class_counts[label] / message_count)
        denominator = self.total_tokens[label] + self.alpha * len(self.vocabulary)
        counts = self.token_counts[label]

        for token in self.tokenize(text):
            if token in self.vocabulary:
                numerator = counts[token] + self.alpha
                score += math.log(numerator / denominator)
        return score

    def predict_proba(self, text):
        if not self.class_counts:
            raise RuntimeError("The detector must be trained before prediction.")

        log_scores = {
            label: self._log_probability(text, label) for label in self.LABELS
        }
        maximum = max(log_scores.values())
        weights = {
            label: math.exp(score - maximum) for label, score in log_scores.items()
        }
        total = sum(weights.values())
        return {label: weight / total for label, weight in weights.items()}

    def predict(self, text, threshold=0.5):
        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between zero and one.")
        spam_probability = self.predict_proba(text)["spam"]
        label = "spam" if spam_probability >= threshold else "ham"
        return Prediction(label, spam_probability)


def load_training_data(path):
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    messages = []
    labels = []

    with path.open(encoding="utf-8-sig", newline="") as source:
        for line_number, row in enumerate(csv.reader(source, delimiter=delimiter), 1):
            if not row or not any(cell.strip() for cell in row):
                continue
            if not messages and not labels and row[0].strip().lower() in {"label", "v1"}:
                continue
            if len(row) < 2:
                raise ValueError(f"Line {line_number}: expected a label and a message.")

            label = row[0].strip().lower()
            message = delimiter.join(row[1:]).strip()
            if label not in SMSSpamDetector.LABELS:
                raise ValueError(
                    f"Line {line_number}: label must be 'ham' or 'spam', got {label!r}."
                )
            if not message:
                raise ValueError(f"Line {line_number}: message cannot be empty.")
            labels.append(label)
            messages.append(message)

    return messages, labels


def build_detector(data_path=None):
    if data_path:
        messages, labels = load_training_data(data_path)
    else:
        labels, messages = zip(*TRAINING_EXAMPLES)
    detector = SMSSpamDetector().fit(list(messages), list(labels))
    return detector, len(messages)


def print_prediction(message, prediction):
    print(f"Message: {message}")
    print(f"Prediction: {prediction.label.upper()}")
    print(f"Spam probability: {prediction.spam_probability:.2%}")


def main():
    parser = argparse.ArgumentParser(
        description="Classify SMS messages as ham (legitimate) or spam."
    )
    parser.add_argument("message", nargs="?", help="SMS message to classify")
    parser.add_argument(
        "--data",
        help="CSV or TSV training file with label and message columns",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="spam probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="classify messages entered on standard input",
    )
    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between zero and one")
    if args.interactive and args.message is not None:
        parser.error("provide a message or use --interactive, not both")

    try:
        detector, training_size = build_detector(args.data)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    if args.interactive:
        print(f"Detector trained on {training_size} messages. Press Ctrl+D to exit.")
        try:
            while True:
                message = input("\nSMS> ").strip()
                if message:
                    print_prediction(message, detector.predict(message, args.threshold))
        except (EOFError, KeyboardInterrupt):
            print()
    elif args.message is not None:
        print_prediction(args.message, detector.predict(args.message, args.threshold))
    else:
        print(f"Detector trained on {training_size} example messages.\n")
        examples = (
            "Congratulations! You won a free cash prize. Claim now!",
            "Can you send me the report before our meeting tomorrow?",
        )
        for index, message in enumerate(examples):
            if index:
                print()
            print_prediction(message, detector.predict(message, args.threshold))
        print("\nClassify your own message: python sms_spam_detector.py \"your message\"")


if __name__ == "__main__":
    main()
