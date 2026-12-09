"""Approved read-only Neo4j graph schema models aligned with the GitLab Handbook."""

from __future__ import annotations

from pydantic import BaseModel, Field


class NodeSchema(BaseModel):
    """Schema specification for a Neo4j node label."""

    description: str = ""
    properties: list[str] = Field(default_factory=list)


class RelationshipSchema(BaseModel):
    """Schema specification for a directed Neo4j relationship type."""

    from_labels: list[str] = Field(default_factory=list, alias="from")
    to_labels: list[str] = Field(default_factory=list, alias="to")
    description: str = ""
    properties: list[str] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class GraphSchema(BaseModel):
    """Allowlisted Neo4j schema used to ground and validate Cypher queries."""

    description: str = "Approved read-only graph schema."
    nodes: dict[str, NodeSchema] = Field(default_factory=dict)
    relationships: dict[str, RelationshipSchema] = Field(default_factory=dict)

    @property
    def allowed_labels(self) -> set[str]:
        """Return the set of approved node labels."""
        return set(self.nodes.keys())

    @property
    def allowed_relationships(self) -> set[str]:
        """Return the set of approved relationship types."""
        return set(self.relationships.keys())

    @property
    def all_allowed_properties(self) -> set[str]:
        """Return the union of all approved node and relationship property names."""
        props: set[str] = set()
        for node in self.nodes.values():
            props.update(node.properties)
        for rel in self.relationships.values():
            props.update(rel.properties)
        return props

    def allowed_properties_for_label(self, label: str) -> set[str]:
        """Return approved properties for a specific node label."""
        node = self.nodes.get(label)
        return set(node.properties) if node else set()

    def to_prompt_context(self) -> str:
        """Render a concise schema specification suitable for LLM system prompts."""
        lines: list[str] = [f"Schema: {self.description}", "", "Node Labels:"]
        for label, node in self.nodes.items():
            props = ", ".join(node.properties) if node.properties else "(none)"
            desc = f" — {node.description}" if node.description else ""
            lines.append(f"- :{label} {{ {props} }}{desc}")

        lines.append("")
        lines.append("Directed Relationships:")
        for rel_type, rel in self.relationships.items():
            src = "|".join(rel.from_labels) or "*"
            dst = "|".join(rel.to_labels) or "*"
            props = f" {{ {', '.join(rel.properties)} }}" if rel.properties else ""
            desc = f" — {rel.description}" if rel.description else ""
            lines.append(f"- (:{src})-[:{rel_type}{props}]->(:{dst}){desc}")

        return "\n".join(lines)

    @classmethod
    def default_gitlab_handbook_schema(cls) -> GraphSchema:
        """Return the default GitLab Handbook aligned schema from the implementation plan."""
        return cls(
            description="Approved read-only GitLab Handbook organizational & policy graph schema.",
            nodes={
                "Division": NodeSchema(
                    description="Top-level GitLab organizational division.",
                    properties=["name", "slug", "description", "handbook_url"],
                ),
                "Department": NodeSchema(
                    description="Department within a Division.",
                    properties=["name", "slug", "description", "handbook_url"],
                ),
                "Team": NodeSchema(
                    description="Operational team within a Department.",
                    properties=["name", "slug", "description", "handbook_url"],
                ),
                "Role": NodeSchema(
                    description="Job role or function inside the organization.",
                    properties=["title", "name", "level", "description", "handbook_url"],
                ),
                "Policy": NodeSchema(
                    description="GitLab Handbook policy, guideline, or standard.",
                    properties=["title", "name", "category", "status", "summary", "handbook_url"],
                ),
                "Workflow": NodeSchema(
                    description="Operational workflow or approval process.",
                    properties=["name", "title", "category", "summary", "handbook_url"],
                ),
            },
            relationships={
                "HAS_DEPARTMENT": RelationshipSchema(
                    **{"from": ["Division"], "to": ["Department"]},
                    description="Links a Division to its Departments.",
                ),
                "CONTAINS_TEAM": RelationshipSchema(
                    **{"from": ["Department"], "to": ["Team"]},
                    description="Links a Department to its Teams.",
                ),
                "HAS_ROLE": RelationshipSchema(
                    **{"from": ["Team", "Department"], "to": ["Role"]},
                    description="Links a Team or Department to its Roles.",
                ),
                "OWNS_POLICY": RelationshipSchema(
                    **{"from": ["Role", "Team", "Department"], "to": ["Policy"]},
                    description="Indicates ownership of a Policy.",
                    properties=["since"],
                ),
                "OWNS_WORKFLOW": RelationshipSchema(
                    **{"from": ["Role", "Team", "Department"], "to": ["Workflow"]},
                    description="Indicates ownership of a Workflow.",
                    properties=["since"],
                ),
                "REFERENCES": RelationshipSchema(
                    **{"from": ["Policy", "Workflow"], "to": ["Policy", "Workflow", "Role", "Team"]},
                    description="Cross-reference between policies, workflows, roles, or teams.",
                ),
                "REQUIRES_APPROVAL_FROM": RelationshipSchema(
                    **{"from": ["Policy", "Workflow"], "to": ["Role", "Policy"]},
                    description="Indicates an approval requirement.",
                    properties=["stage"],
                ),
            },
        )
