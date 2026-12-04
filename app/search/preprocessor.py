"""Shared NLP text preprocessing for document indexing and search queries."""

from dataclasses import dataclass
import re
import unicodedata

from nltk.stem import SnowballStemmer

from app.exceptions import InvalidQueryError

# Curated built-in English stopwords to avoid runtime NLTK corpus download failures.
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "could",
        "did", "do", "does", "doing", "down", "during", "each", "few", "for",
        "from", "further", "had", "has", "have", "having", "he", "her", "here",
        "hers", "herself", "him", "himself", "his", "how", "i", "if", "in",
        "into", "is", "it", "its", "itself", "just", "me", "more", "most",
        "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
        "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
        "s", "same", "she", "should", "so", "some", "such", "t", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "you", "your", "yours",
        "yourself", "yourselves",
    }
)

# Conversational question filler removed in natural-language query mode while
# keeping domain nouns such as "search", "document", or "guide" intact.
QUESTION_SCAFFOLDING_WORDS: frozenset[str] = frozenset(
    {
        "anyone", "detail", "details", "explain", "find", "give", "help",
        "info", "information", "know", "learn", "looking", "need", "please",
        "regarding", "related", "show", "tell", "understand", "want",
    }
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_SEPARATOR_PATTERN = re.compile(r"[-_/]+")


@dataclass(frozen=True, slots=True)
class PreprocessedTokens:
    """Output of text preprocessing retaining both stems and surface tokens."""

    stems: list[str]
    surface_tokens: list[str]
    token_pairs: list[tuple[str, str]]


class TextPreprocessor:
    """Deterministic NLP pipeline shared by document indexing and search queries."""

    def __init__(
        self,
        *,
        stopwords: frozenset[str] = ENGLISH_STOPWORDS,
        question_scaffolding: frozenset[str] = QUESTION_SCAFFOLDING_WORDS,
        min_query_alnum_chars: int = 2,
    ) -> None:
        self.stopwords = stopwords
        self.question_scaffolding = question_scaffolding
        self.min_query_alnum_chars = min_query_alnum_chars
        self._stemmer = SnowballStemmer("english")

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize Unicode, lowercase text, and split hyphen/underscore separators."""
        normalized = unicodedata.normalize("NFKC", text).lower()
        normalized = _SEPARATOR_PATTERN.sub(" ", normalized)
        return normalized

    @staticmethod
    def tokenize(normalized_text: str) -> list[str]:
        """Extract lowercase alphanumeric tokens."""
        return _TOKEN_PATTERN.findall(normalized_text)

    def preprocess_text(
        self,
        text: str,
        *,
        natural_language: bool = False,
        deduplicate: bool = False,
    ) -> PreprocessedTokens:
        """Run normalize -> tokenize -> stopword filter -> Snowball stemming."""
        normalized = self.normalize_text(text)
        raw_tokens = self.tokenize(normalized)

        excluded = (
            self.stopwords | self.question_scaffolding
            if natural_language
            else self.stopwords
        )

        stems: list[str] = []
        surface_tokens: list[str] = []
        token_pairs: list[tuple[str, str]] = []
        seen_stems: set[str] = set()

        for token in raw_tokens:
            if token in excluded:
                continue
            stem = self._stemmer.stem(token)
            if deduplicate:
                if stem in seen_stems:
                    continue
                seen_stems.add(stem)
            stems.append(stem)
            surface_tokens.append(token)
            token_pairs.append((token, stem))

        return PreprocessedTokens(
            stems=stems,
            surface_tokens=surface_tokens,
            token_pairs=token_pairs,
        )

    def preprocess_document_text(self, text: str) -> PreprocessedTokens:
        """Preprocess a document field, preserving term frequency for BM25."""
        return self.preprocess_text(text, natural_language=False, deduplicate=False)

    def preprocess_query(
        self,
        query: str,
        *,
        natural_language: bool = False,
    ) -> PreprocessedTokens:
        """Validate and preprocess a keyword or natural-language query."""
        if not query or not query.strip():
            raise InvalidQueryError(
                "Search query cannot be empty.",
                code="EMPTY_QUERY",
            )

        normalized = self.normalize_text(query)
        alnum_chars = "".join(_TOKEN_PATTERN.findall(normalized))
        if len(alnum_chars) < self.min_query_alnum_chars:
            raise InvalidQueryError(
                f"Query must contain at least {self.min_query_alnum_chars} alphanumeric characters.",
                code="QUERY_TOO_SHORT",
                details={"min_length": self.min_query_alnum_chars},
            )

        processed = self.preprocess_text(
            query,
            natural_language=natural_language,
            deduplicate=True,
        )
        if not processed.stems:
            raise InvalidQueryError(
                "Query contains no meaningful search terms after stopword filtering. "
                "Please include specific topic keywords.",
                code="NO_MEANINGFUL_TERMS",
            )

        return processed
