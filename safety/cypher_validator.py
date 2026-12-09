"""Deterministic tokenizer-based read-only Cypher safety and best-practices validator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config.schema import GraphSchema
from config.settings import TranslatorSettings


@dataclass(frozen=True)
class Token:
    """Lexical token from a Cypher query."""

    kind: str  # WORD, STRING, BACKTICK, PARAM, NUMBER, SYMBOL, OP
    value: str
    pos: int


@dataclass
class ValidationResult:
    """Structured result from validating a Cypher query."""

    is_valid: bool
    is_read_only: bool
    cypher: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    used_labels: list[str] = field(default_factory=list)
    used_relationships: list[str] = field(default_factory=list)
    used_parameters: list[str] = field(default_factory=list)
    detected_limit: int | None = None


_FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "CREATE",
        "MERGE",
        "SET",
        "DELETE",
        "DETACH",
        "REMOVE",
        "DROP",
        "FOREACH",
        "LOAD",
        "ALTER",
        "RENAME",
        "GRANT",
        "DENY",
        "REVOKE",
        "SHOW",
        "TERMINATE",
        "STOP",
        "START",
        "CALL",
        "USING",
        "IMPORT",
        "EXPORT",
        "EXPLAIN",
        "PROFILE",
    }
)

_ALLOWED_START_KEYWORDS: frozenset[str] = frozenset({"MATCH", "OPTIONAL", "WITH", "UNWIND"})

_CYPHER_CLAUSE_KEYWORDS: frozenset[str] = frozenset(
    {
        "MATCH",
        "OPTIONAL",
        "WHERE",
        "WITH",
        "RETURN",
        "ORDER",
        "BY",
        "SKIP",
        "LIMIT",
        "UNWIND",
        "UNION",
        "ALL",
        "AS",
        "DISTINCT",
        "AND",
        "OR",
        "NOT",
        "XOR",
        "IN",
        "IS",
        "NULL",
        "TRUE",
        "FALSE",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "ASC",
        "DESC",
        "CONTAINS",
        "STARTS",
        "ENDS",
    }
)


def tokenize_cypher(query: str) -> tuple[list[Token], list[str]]:
    """Lex a Cypher query while stripping comments and preserving literals/identifiers.

    Returns (tokens, lex_errors).
    """
    tokens: list[Token] = []
    errors: list[str] = []
    i = 0
    n = len(query)

    while i < n:
        ch = query[i]

        if ch.isspace():
            i += 1
            continue

        # Single-line comment // ...
        if ch == "/" and i + 1 < n and query[i + 1] == "/":
            newline = query.find("\n", i + 2)
            i = n if newline == -1 else newline + 1
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < n and query[i + 1] == "*":
            end = query.find("*/", i + 2)
            if end == -1:
                errors.append("Unterminated block comment '/*'.")
                break
            i = end + 2
            continue

        # String literals '...' or "..."
        if ch in ("'", '"'):
            quote = ch
            start = i
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                cur = query[i]
                if cur == "\\" and i + 1 < n:
                    buf.append(query[i : i + 2])
                    i += 2
                    continue
                if cur == quote:
                    # Cypher also allows doubled quote escape '' inside '...'
                    if i + 1 < n and query[i + 1] == quote:
                        buf.append(quote)
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                buf.append(cur)
                i += 1
            if not closed:
                errors.append(f"Unterminated string literal starting at position {start}.")
                break
            tokens.append(Token("STRING", "".join(buf), start))
            continue

        # Backtick-escaped identifier `...`
        if ch == "`":
            start = i
            i += 1
            buf = []
            closed = False
            while i < n:
                cur = query[i]
                if cur == "`":
                    if i + 1 < n and query[i + 1] == "`":
                        buf.append("`")
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                buf.append(cur)
                i += 1
            if not closed:
                errors.append(f"Unterminated backtick identifier starting at position {start}.")
                break
            tokens.append(Token("BACKTICK", "".join(buf), start))
            continue

        # Parameter $name
        if ch == "$":
            start = i
            i += 1
            name_start = i
            while i < n and (query[i].isalnum() or query[i] == "_"):
                i += 1
            param_name = query[name_start:i]
            if not param_name:
                errors.append(f"Empty parameter placeholder '$' at position {start}.")
            else:
                tokens.append(Token("PARAM", param_name, start))
            continue

        # Numbers
        if ch.isdigit():
            start = i
            while i < n and (query[i].isdigit() or (query[i] == "." and i + 1 < n and query[i + 1].isdigit())):
                i += 1
            tokens.append(Token("NUMBER", query[start:i], start))
            continue

        # Words / identifiers / keywords
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (query[i].isalnum() or query[i] == "_"):
                i += 1
            tokens.append(Token("WORD", query[start:i], start))
            continue

        # Multi-char operators
        if query[i : i + 2] in ("..", "->", "<-", "<>", "<=", ">=", "=~"):
            tokens.append(Token("OP", query[i : i + 2], i))
            i += 2
            continue

        # Single-char symbols / operators
        tokens.append(Token("SYMBOL", ch, i))
        i += 1

    return tokens, errors


class CypherValidator:
    """Validates that generated Cypher is strictly read-only, schema-compliant, and well-formed."""

    def __init__(self, schema: GraphSchema, settings: TranslatorSettings) -> None:
        self.schema = schema
        self.settings = settings

    def validate(
        self,
        cypher: str,
        parameters: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Run all read-only safety, schema allowlist, and best-practice checks."""
        raw = cypher.strip()
        if not raw:
            return ValidationResult(
                is_valid=False,
                is_read_only=False,
                cypher="",
                errors=["Generated Cypher query is empty."],
            )

        tokens, lex_errors = tokenize_cypher(raw)
        if lex_errors:
            return ValidationResult(
                is_valid=False,
                is_read_only=False,
                cypher=raw,
                errors=lex_errors,
            )

        if not tokens:
            return ValidationResult(
                is_valid=False,
                is_read_only=False,
                cypher=raw,
                errors=["Generated Cypher contains only comments or whitespace."],
            )

        errors: list[str] = []
        warnings: list[str] = []
        is_read_only = True

        # 1. Multi-statement check (disallow ';' except single trailing semicolon)
        semicolon_indices = [idx for idx, tok in enumerate(tokens) if tok.kind == "SYMBOL" and tok.value == ";"]
        if semicolon_indices:
            if len(semicolon_indices) > 1 or semicolon_indices[0] != len(tokens) - 1:
                errors.append("Multi-statement Cypher queries (';') are prohibited.")
                is_read_only = False
            else:
                tokens = tokens[:-1]
                raw = raw.rstrip(";").strip()

        # 2. Balanced brackets check
        bracket_err = self._check_balanced_delimiters(tokens)
        if bracket_err:
            errors.append(bracket_err)

        # 3. Forbidden write/destructive/admin keyword check
        # Note: Check all WORD tokens (and even BACKTICK tokens? Backtick is identifier, not keyword,
        # unless someone tries `CALL` — still, WORD tokens represent Cypher clauses).
        # Also handle property names vs clauses: a WORD preceded by '.' is a property access (e.g. p.status),
        # and a WORD inside `{prop: val}` followed by ':' is a map key, not a clause keyword.
        for idx, tok in enumerate(tokens):
            if tok.kind != "WORD":
                continue
            upper = tok.value.upper()
            prev_tok = tokens[idx - 1] if idx > 0 else None
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else None

            is_property_name = prev_tok is not None and prev_tok.kind == "SYMBOL" and prev_tok.value == "."
            is_map_key = next_tok is not None and next_tok.kind == "SYMBOL" and next_tok.value == ":"
            if is_property_name or is_map_key:
                continue

            if upper in _FORBIDDEN_KEYWORDS:
                is_read_only = False
                errors.append(
                    f"Forbidden non-read-only or restricted keyword '{upper}' detected at position {tok.pos}."
                )

        # 4. Starting clause and RETURN presence
        first_word = next((t for t in tokens if t.kind == "WORD"), None)
        if first_word is None or first_word.value.upper() not in _ALLOWED_START_KEYWORDS:
            is_read_only = False
            found = first_word.value.upper() if first_word else "none"
            errors.append(
                f"Query must start with a read-only clause ({', '.join(sorted(_ALLOWED_START_KEYWORDS))}), found '{found}'."
            )

        has_return = any(
            t.kind == "WORD"
            and t.value.upper() == "RETURN"
            and not (idx > 0 and tokens[idx - 1].kind == "SYMBOL" and tokens[idx - 1].value == ".")
            for idx, t in enumerate(tokens)
        )
        if not has_return:
            errors.append("Read-only Cypher query must include a RETURN clause.")

        # 5. Extract and validate labels, relationship types, hop bounds, and property accesses
        used_labels, used_rels, pattern_errors, pattern_warnings = self._inspect_patterns(tokens)
        errors.extend(pattern_errors)
        warnings.extend(pattern_warnings)

        # 6. Validate LIMIT and SKIP
        detected_limit, limit_errors = self._check_limit_and_skip(tokens)
        errors.extend(limit_errors)

        # 7. Validate parameters
        used_params = sorted({t.value for t in tokens if t.kind == "PARAM"})
        if parameters is not None:
            missing_params = [p for p in used_params if p not in parameters]
            if missing_params:
                errors.append(f"Missing values for Cypher parameters: {', '.join(missing_params)}.")

        if self.settings.require_parameterized_literals:
            literal_err = self._check_unparameterized_literals(tokens)
            if literal_err:
                errors.append(literal_err)

        # 8. Best-practice style warnings (non-blocking unless strict)
        if used_rels and "DISTINCT" not in {t.value.upper() for t in tokens if t.kind == "WORD"}:
            # Informational only; not an error
            pass

        return ValidationResult(
            is_valid=len(errors) == 0 and is_read_only,
            is_read_only=is_read_only,
            cypher=raw,
            errors=errors,
            warnings=warnings,
            used_labels=sorted(used_labels),
            used_relationships=sorted(used_rels),
            used_parameters=used_params,
            detected_limit=detected_limit,
        )

    def _check_balanced_delimiters(self, tokens: list[Token]) -> str | None:
        pairs = {")": "(", "]": "[", "}": "{"}
        stack: list[str] = []
        for tok in tokens:
            if tok.kind == "SYMBOL" and tok.value in ("(", "[", "{"):
                stack.append(tok.value)
            elif tok.kind == "SYMBOL" and tok.value in pairs:
                if not stack or stack[-1] != pairs[tok.value]:
                    return f"Unbalanced delimiter '{tok.value}' at position {tok.pos}."
                stack.pop()
        if stack:
            return f"Unclosed delimiter '{stack[-1]}' in Cypher query."
        return None

    def _inspect_patterns(
        self, tokens: list[Token]
    ) -> tuple[set[str], set[str], list[str], list[str]]:
        """Inspect node/relationship patterns for schema allowlist, hop bounds, and property checks."""
        used_labels: set[str] = set()
        used_rels: set[str] = set()
        errors: list[str] = []
        warnings: list[str] = []
        bound_vars: dict[str, set[str]] = {}
        match_node_count = 0
        labeled_node_count = 0

        # Track whether we are inside a MATCH / OPTIONAL MATCH pattern before WHERE/WITH/RETURN
        in_match_clause = False
        i = 0
        n = len(tokens)

        while i < n:
            tok = tokens[i]

            if tok.kind == "WORD":
                upper = tok.value.upper()
                is_prop = i > 0 and tokens[i - 1].kind == "SYMBOL" and tokens[i - 1].value == "."
                if not is_prop:
                    if upper in ("MATCH", "OPTIONAL"):
                        in_match_clause = True
                    elif upper in ("WHERE", "WITH", "RETURN", "ORDER", "SKIP", "LIMIT", "UNWIND", "UNION"):
                        in_match_clause = False

            # Inspect node pattern (...) when inside MATCH
            if in_match_clause and tok.kind == "SYMBOL" and tok.value == "(":
                end_idx = self._find_matching_delimiter(tokens, i, "(", ")")
                if end_idx is not None:
                    inner = tokens[i + 1 : end_idx]
                    # Check if this is a node pattern (not a function call like count(...) if preceded by WORD)
                    prev_is_word = i > 0 and tokens[i - 1].kind == "WORD" and tokens[i - 1].value.upper() not in _CYPHER_CLAUSE_KEYWORDS
                    if not prev_is_word:
                        match_node_count += 1
                        var_name, labels, prop_keys, node_errs = self._parse_node_pattern(inner)
                        errors.extend(node_errs)
                        if labels:
                            labeled_node_count += 1
                            used_labels.update(labels)
                            if var_name:
                                bound_vars.setdefault(var_name, set()).update(labels)
                        elif var_name and var_name in bound_vars:
                            # Re-referencing an already bound labeled variable is fine
                            labeled_node_count += 1
                        elif self.settings.require_labeled_patterns and not self._has_adjacent_typed_rel(tokens, i, end_idx):
                            errors.append(
                                f"Unlabeled standalone node pattern at position {tok.pos}; specify an approved node label."
                            )

                        # Validate inline properties on node pattern
                        for prop_key in prop_keys:
                            self._validate_property(prop_key, labels or bound_vars.get(var_name or "", set()), errors)

                    i = end_idx + 1
                    continue

            # Inspect relationship pattern [...] when inside MATCH
            if in_match_clause and tok.kind == "SYMBOL" and tok.value == "[":
                end_idx = self._find_matching_delimiter(tokens, i, "[", "]")
                if end_idx is not None:
                    inner = tokens[i + 1 : end_idx]
                    rels, prop_keys, rel_errs = self._parse_rel_pattern(inner, tok.pos)
                    used_rels.update(rels)
                    errors.extend(rel_errs)
                    for prop_key in prop_keys:
                        if prop_key not in self.schema.all_allowed_properties:
                            errors.append(f"Property '{prop_key}' is not in the approved graph schema.")
                    i = end_idx + 1
                    continue

            i += 1

        # Also check standalone unlabeled relationships like ()--() or ()-->() inside MATCH
        for idx, tok in enumerate(tokens):
            if tok.kind == "OP" and tok.value in ("->", "<-") and idx >= 2:
                prev_tok = tokens[idx - 1]
                # Normal typed rel ends with `]-` -> prev_tok is `-` and before that `]`
                if prev_tok.kind == "SYMBOL" and prev_tok.value == "-":
                    before_dash = tokens[idx - 2] if idx >= 2 else None
                    if before_dash is None or before_dash.value != "]":
                        if self.settings.require_labeled_patterns:
                            errors.append(
                                f"Untyped relationship traversal at position {tok.pos}; specify an approved relationship type."
                            )

        if self.settings.require_labeled_patterns and match_node_count > 0 and labeled_node_count == 0:
            errors.append("Query must anchor at least one MATCH node with an approved label.")

        # Validate dotted property accesses like `p.title` outside MATCH patterns
        for idx, tok in enumerate(tokens):
            if tok.kind == "SYMBOL" and tok.value == "." and idx > 0 and idx + 1 < len(tokens):
                var_tok = tokens[idx - 1]
                prop_tok = tokens[idx + 1]
                if var_tok.kind == "WORD" and prop_tok.kind in ("WORD", "BACKTICK"):
                    var_name = var_tok.value
                    prop_name = prop_tok.value
                    if var_name in bound_vars:
                        self._validate_property(prop_name, bound_vars[var_name], errors)

        # Check all used labels and relationships against allowlists
        for label in sorted(used_labels):
            if label not in self.schema.allowed_labels:
                errors.append(
                    f"Node label ':{label}' is not in the approved schema ({', '.join(sorted(self.schema.allowed_labels))})."
                )
        for rel in sorted(used_rels):
            if rel not in self.schema.allowed_relationships:
                errors.append(
                    f"Relationship type ':{rel}' is not in the approved schema ({', '.join(sorted(self.schema.allowed_relationships))})."
                )

        return used_labels, used_rels, errors, warnings

    def _has_adjacent_typed_rel(self, tokens: list[Token], start_idx: int, end_idx: int) -> bool:
        """Allow an unlabeled endpoint node if it is directly connected via a typed relationship."""
        # Check right side: )-[...]- or )<-[...]-
        if end_idx + 2 < len(tokens):
            if tokens[end_idx + 1].value in ("-", "<-") and tokens[end_idx + 2].value == "[":
                return True
        # Check left side: ]->( or ]-(
        if start_idx >= 2:
            if tokens[start_idx - 1].value in ("-", "->") and tokens[start_idx - 2].value == "]":
                return True
        return False

    def _find_matching_delimiter(
        self, tokens: list[Token], start_idx: int, open_ch: str, close_ch: str
    ) -> int | None:
        depth = 0
        for idx in range(start_idx, len(tokens)):
            tok = tokens[idx]
            if tok.kind == "SYMBOL" and tok.value == open_ch:
                depth += 1
            elif tok.kind == "SYMBOL" and tok.value == close_ch:
                depth -= 1
                if depth == 0:
                    return idx
        return None

    def _parse_node_pattern(
        self, inner: list[Token]
    ) -> tuple[str | None, set[str], list[str], list[str]]:
        """Extract variable name, labels, and inline property keys from a (...) node pattern."""
        var_name: str | None = None
        labels: set[str] = set()
        prop_keys: list[str] = []
        errors: list[str] = []

        idx = 0
        if idx < len(inner) and inner[idx].kind in ("WORD", "BACKTICK"):
            var_name = inner[idx].value
            idx += 1

        while idx < len(inner):
            tok = inner[idx]
            if tok.kind == "SYMBOL" and tok.value == ":":
                idx += 1
                if idx < len(inner) and inner[idx].kind in ("WORD", "BACKTICK"):
                    labels.add(inner[idx].value)
                    idx += 1
                    # Support Neo4j 5 label expressions like :Role|Policy
                    while idx + 1 < len(inner) and inner[idx].kind == "SYMBOL" and inner[idx].value == "|":
                        idx += 1
                        if inner[idx].kind in ("WORD", "BACKTICK"):
                            labels.add(inner[idx].value)
                            idx += 1
                else:
                    errors.append("Expected node label after ':'.")
                    break
            elif tok.kind == "SYMBOL" and tok.value == "{":
                prop_end = self._find_matching_delimiter(inner, idx, "{", "}")
                if prop_end is not None:
                    prop_keys.extend(self._extract_map_keys(inner[idx + 1 : prop_end]))
                    idx = prop_end + 1
                else:
                    break
            else:
                idx += 1

        return var_name, labels, prop_keys, errors

    def _parse_rel_pattern(
        self, inner: list[Token], pos: int
    ) -> tuple[set[str], list[str], list[str]]:
        """Extract relationship types, inline property keys, and enforce hop bounds on [...]."""
        rels: set[str] = set()
        prop_keys: list[str] = []
        errors: list[str] = []

        idx = 0
        if idx < len(inner) and inner[idx].kind in ("WORD", "BACKTICK"):
            idx += 1

        while idx < len(inner):
            tok = inner[idx]
            if tok.kind == "SYMBOL" and tok.value == ":":
                idx += 1
                if idx < len(inner) and inner[idx].kind in ("WORD", "BACKTICK"):
                    rels.add(inner[idx].value)
                    idx += 1
                    while idx + 1 < len(inner) and inner[idx].kind == "SYMBOL" and inner[idx].value == "|":
                        idx += 1
                        if idx < len(inner) and inner[idx].kind in ("WORD", "BACKTICK"):
                            rels.add(inner[idx].value)
                            idx += 1
                        elif idx < len(inner) and inner[idx].kind == "SYMBOL" and inner[idx].value == ":":
                            # Support [:A|:B] syntax
                            idx += 1
                            if idx < len(inner) and inner[idx].kind in ("WORD", "BACKTICK"):
                                rels.add(inner[idx].value)
                                idx += 1
                else:
                    errors.append(f"Expected relationship type after ':' at position {pos}.")
                    break
            elif tok.kind == "SYMBOL" and tok.value == "*":
                hop_err, next_idx = self._validate_hop_bounds(inner, idx)
                if hop_err:
                    errors.append(hop_err)
                idx = next_idx
            elif tok.kind == "SYMBOL" and tok.value == "{":
                prop_end = self._find_matching_delimiter(inner, idx, "{", "}")
                if prop_end is not None:
                    prop_keys.extend(self._extract_map_keys(inner[idx + 1 : prop_end]))
                    idx = prop_end + 1
                else:
                    break
            else:
                idx += 1

        if self.settings.require_labeled_patterns and not rels:
            errors.append(
                f"Relationship pattern at position {pos} must specify an approved relationship type."
            )

        return rels, prop_keys, errors

    def _validate_hop_bounds(self, inner: list[Token], star_idx: int) -> tuple[str | None, int]:
        """Validate variable-length relationship hop bounds (e.g., *1..4)."""
        hop_tokens: list[Token] = []
        idx = star_idx + 1
        while idx < len(inner) and not (inner[idx].kind == "SYMBOL" and inner[idx].value == "{"):
            hop_tokens.append(inner[idx])
            idx += 1

        if not hop_tokens:
            return (
                f"Unbounded variable-length path '*' is forbidden; bound hops up to {self.settings.max_hops} (e.g., *1..{self.settings.max_hops}).",
                idx,
            )

        # Case: *N (exact hops)
        if len(hop_tokens) == 1 and hop_tokens[0].kind == "NUMBER":
            val = int(float(hop_tokens[0].value))
            if val < 1 or val > self.settings.max_hops:
                return (
                    f"Path hop count *{val} exceeds allowed maximum of {self.settings.max_hops}.",
                    idx,
                )
            return None, idx

        # Case: *..M or *N..M or *N..
        raw_hop = "".join(t.value for t in hop_tokens)
        match = re.fullmatch(r"(\d*)\.\.(\d*)", raw_hop)
        if not match:
            return f"Invalid variable-length hop specification '*{raw_hop}'.", idx

        min_str, max_str = match.groups()
        if not max_str:
            return (
                f"Unbounded upper path hop '*{raw_hop}' is forbidden; specify an upper bound <= {self.settings.max_hops}.",
                idx,
            )

        min_hops = int(min_str) if min_str else 1
        max_hops = int(max_str)
        if min_hops < 0 or max_hops < 1 or min_hops > max_hops:
            return f"Invalid path hop range '*{raw_hop}'.", idx
        if max_hops > self.settings.max_hops:
            return (
                f"Path hop upper bound '*{raw_hop}' exceeds max_hops={self.settings.max_hops}.",
                idx,
            )
        return None, idx

    def _extract_map_keys(self, map_tokens: list[Token]) -> list[str]:
        keys: list[str] = []
        for idx, tok in enumerate(map_tokens):
            if tok.kind in ("WORD", "BACKTICK") and idx + 1 < len(map_tokens):
                if map_tokens[idx + 1].kind == "SYMBOL" and map_tokens[idx + 1].value == ":":
                    keys.append(tok.value)
        return keys

    def _validate_property(self, prop_name: str, labels: set[str], errors: list[str]) -> None:
        if not self.schema.nodes:
            return
        if labels:
            allowed: set[str] = set()
            for label in labels:
                allowed.update(self.schema.allowed_properties_for_label(label))
            if allowed and prop_name not in allowed:
                errors.append(
                    f"Property '{prop_name}' is not approved for label(s) {', '.join(sorted(labels))}."
                )
        elif prop_name not in self.schema.all_allowed_properties:
            errors.append(f"Property '{prop_name}' is not in the approved graph schema.")

    def _check_limit_and_skip(self, tokens: list[Token]) -> tuple[int | None, list[str]]:
        errors: list[str] = []
        detected_limit: int | None = None

        limit_indices = [
            idx
            for idx, tok in enumerate(tokens)
            if tok.kind == "WORD"
            and tok.value.upper() == "LIMIT"
            and not (idx > 0 and tokens[idx - 1].kind == "SYMBOL" and tokens[idx - 1].value == ".")
        ]

        if not limit_indices:
            if self.settings.require_limit:
                errors.append(
                    f"Read-only queries must include an explicit LIMIT <= {self.settings.max_limit} (e.g., LIMIT {self.settings.default_limit})."
                )
        else:
            last_limit_idx = limit_indices[-1]
            if last_limit_idx + 1 >= len(tokens) or tokens[last_limit_idx + 1].kind != "NUMBER":
                errors.append("LIMIT must be followed by a positive integer literal.")
            else:
                val_str = tokens[last_limit_idx + 1].value
                if "." in val_str:
                    errors.append("LIMIT must be an integer.")
                else:
                    detected_limit = int(val_str)
                    if detected_limit < 1 or detected_limit > self.settings.max_limit:
                        errors.append(
                            f"LIMIT {detected_limit} is out of bounds; must be between 1 and {self.settings.max_limit}."
                        )

        for idx, tok in enumerate(tokens):
            if tok.kind == "WORD" and tok.value.upper() == "SKIP":
                if idx + 1 >= len(tokens) or tokens[idx + 1].kind != "NUMBER":
                    errors.append("SKIP must be followed by a non-negative integer literal.")

        return detected_limit, errors

    def _check_unparameterized_literals(self, tokens: list[Token]) -> str | None:
        for tok in tokens:
            if tok.kind == "STRING":
                return (
                    f"Unparameterized string literal '{tok.value}' detected; use Cypher query parameters ($param_name) instead."
                )
        return None
