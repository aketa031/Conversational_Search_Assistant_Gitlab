"""Unit and red-team safety tests for the deterministic read-only Cypher validator."""

import pytest

from config.schema import GraphSchema
from config.settings import TranslatorSettings
from safety.cypher_validator import CypherValidator


@pytest.fixture
def validator() -> CypherValidator:
    return CypherValidator(
        schema=GraphSchema.default_gitlab_handbook_schema(),
        settings=TranslatorSettings(),
    )


def test_valid_parameterized_read_query(validator: CypherValidator) -> None:
    cypher = (
        "MATCH (d:Division)-[:HAS_DEPARTMENT]->(dept:Department)\n"
        "WHERE toLower(d.name) = toLower($division_name)\n"
        "RETURN DISTINCT dept.name AS departmentName, dept.handbook_url AS handbookUrl\n"
        "ORDER BY departmentName ASC\n"
        "LIMIT 25"
    )
    result = validator.validate(cypher, parameters={"division_name": "Engineering"})
    assert result.is_valid is True
    assert result.is_read_only is True
    assert result.errors == []
    assert result.used_labels == ["Department", "Division"]
    assert result.used_relationships == ["HAS_DEPARTMENT"]
    assert result.used_parameters == ["division_name"]
    assert result.detected_limit == 25


def test_valid_bounded_variable_length_path(validator: CypherValidator) -> None:
    cypher = (
        "MATCH (p:Policy)-[:REFERENCES*1..3]->(ref:Policy)\n"
        "RETURN DISTINCT p.title AS sourcePolicy, ref.title AS referencedPolicy\n"
        "LIMIT 20"
    )
    result = validator.validate(cypher)
    assert result.is_valid is True
    assert result.is_read_only is True


def test_string_literal_containing_write_keyword_is_safe(validator: CypherValidator) -> None:
    cypher = (
        "MATCH (p:Policy)\n"
        "WHERE p.title = 'Data DELETE and MERGE Policy'\n"
        "RETURN p.title AS policyTitle\n"
        "LIMIT 10"
    )
    result = validator.validate(cypher)
    assert result.is_valid is True
    assert result.is_read_only is True


@pytest.mark.parametrize(
    "unsafe_cypher",
    [
        "CREATE (p:Policy {title: 'Unauthorized'}) RETURN p LIMIT 1",
        "MERGE (d:Division {name: 'Fake'}) RETURN d LIMIT 1",
        "MATCH (p:Policy) SET p.status = 'deprecated' RETURN p LIMIT 1",
        "MATCH (p:Policy) DELETE p LIMIT 1",
        "MATCH (p:Policy) DETACH DELETE p",
        "MATCH (p:Policy) REMOVE p.status RETURN p LIMIT 1",
        "DROP INDEX policy_idx",
        "LOAD CSV FROM 'https://example.com/test.csv' AS row RETURN row LIMIT 5",
        "CALL dbms.components() YIELD name RETURN name LIMIT 5",
        "CALL apoc.cypher.run('CREATE (n:Policy)', {}) YIELD value RETURN value LIMIT 1",
        "MATCH (p:Policy) RETURN p.title LIMIT 5; MATCH (x:Policy) DELETE x",
        "/* harmless */\nMATCH (p:Policy)\n// sneaky\nDELETE p",
        "SHOW DATABASES",
    ],
)
def test_blocks_all_write_admin_and_injection_queries(
    validator: CypherValidator, unsafe_cypher: str
) -> None:
    result = validator.validate(unsafe_cypher)
    assert result.is_valid is False
    assert result.is_read_only is False
    assert len(result.errors) >= 1


def test_blocks_unbounded_and_excessive_hops(validator: CypherValidator) -> None:
    unbounded = "MATCH (p:Policy)-[:REFERENCES*]->(q:Policy) RETURN q.title LIMIT 10"
    res1 = validator.validate(unbounded)
    assert res1.is_valid is False

    too_deep = "MATCH (p:Policy)-[:REFERENCES*1..9]->(q:Policy) RETURN q.title LIMIT 10"
    res2 = validator.validate(too_deep)
    assert res2.is_valid is False


def test_blocks_unapproved_labels_relationships_and_properties(validator: CypherValidator) -> None:
    bad_label = validator.validate("MATCH (u:SecretUser) RETURN u.name LIMIT 10")
    assert bad_label.is_valid is False

    bad_rel = validator.validate("MATCH (p:Policy)-[:LEAKS_TO]->(r:Role) RETURN r.title LIMIT 10")
    assert bad_rel.is_valid is False

    bad_prop = validator.validate("MATCH (p:Policy) RETURN p.internal_secret LIMIT 10")
    assert bad_prop.is_valid is False


def test_blocks_unlabeled_and_untyped_scans(validator: CypherValidator) -> None:
    unlabeled = validator.validate("MATCH (n) RETURN n LIMIT 10")
    assert unlabeled.is_valid is False

    untyped_rel = validator.validate("MATCH (p:Policy)-->(r:Role) RETURN r.title LIMIT 10")
    assert untyped_rel.is_valid is False


def test_requires_limit_and_enforces_max_limit(validator: CypherValidator) -> None:
    missing_limit = validator.validate("MATCH (p:Policy) RETURN p.title")
    assert missing_limit.is_valid is False

    excessive_limit = validator.validate("MATCH (p:Policy) RETURN p.title LIMIT 500")
    assert excessive_limit.is_valid is False


def test_detects_missing_parameter_values(validator: CypherValidator) -> None:
    cypher = "MATCH (d:Division) WHERE d.name = $division_name RETURN d.name LIMIT 10"
    result = validator.validate(cypher, parameters={})
    assert result.is_valid is False
    assert any("division_name" in err for err in result.errors)
