"""Messages Tafo answers without the AI: greetings, thanks, goodbyes and "what can you do"."""
import re

GREETING = "greeting"
THANKS = "thanks"
FAREWELL = "farewell"
HELP = "help"
QUESTION = "question"

_NAME = r"(?:\s+(?:tafo|there|team|all|everyone|bot))?"
_PATTERNS = (
    (GREETING, rf"(?:hi+|hello+|hey+|hiya|yo|namaste|hai|good\s+(?:morning|afternoon|evening|day)){_NAME}"),
    (THANKS, rf"(?:thanks?(?:\s+(?:a\s+lot|so\s+much|you(?:\s+(?:so|very)\s+much)?))?|thx|ty|cheers|thank\s+u){_NAME}"),
    (FAREWELL, rf"(?:bye+|goodbye|good\s+night|see\s+(?:you|ya)(?:\s+later)?|cya){_NAME}"),
    (HELP, r"(?:help|what\s+can\s+you\s+do|what\s+do\s+you\s+do|who\s+are\s+you|what\s+are\s+you|how\s+can\s+you\s+help(?:\s+me)?)"),
)


def classify(message: str) -> str:
    """The kind of message. Only a message that is entirely a greeting, thanks or the like counts as one:
    "hi, what is my leave balance?" is a question."""
    text = re.sub(r"[^\w\s']", " ", (message or "").lower())
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return QUESTION
    for kind, pattern in _PATTERNS:
        if re.fullmatch(rf"(?:{pattern})(?:\s+(?:tafo))?", text):
            return kind
    return QUESTION
