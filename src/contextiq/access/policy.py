"""Who may see which documents.

Every chunk carries two metadata fields set at indexing time:
  audience:   "public" (customers may see it) or "internal" (employees only)
  department: "all" or one department name (e.g. "hr", "engineering")

Access is enforced by a metadata filter on the vector search itself, so a document the
user may not see is never retrieved and can never reach the model. The default user is
the least-privileged one (an anonymous customer).
"""
from dataclasses import dataclass

AUDIENCES = ("public", "internal")
DEPARTMENTS = (
    "all", "engineering", "sales", "hr", "finance",
    "it", "support", "product", "marketing", "executive",
)
ROLES = ("customer", "employee", "hr", "admin")


@dataclass(frozen=True)
class UserContext:
    role: str = "customer"
    department: str = ""
    username: str = "anonymous"


def _departments_for(user: UserContext) -> list[str] | None:
    """Departments an internal-document reader may see. None = nothing internal."""
    if user.role == "hr":
        return ["all", "hr"]
    if user.role == "employee":
        dept = user.department.strip().lower()
        return ["all", dept] if dept and dept != "all" else ["all"]
    return None  # customer, admin (handled separately) or unknown role


def build_filter(user: UserContext | None) -> dict | None:
    """Chroma metadata filter for this user. None means 'no restriction' (admin only)."""
    user = user or UserContext()
    if user.role == "admin":
        return None
    depts = _departments_for(user)
    if depts is None:  # customer or unknown role: least privilege
        return {"audience": "public"}
    return {
        "$and": [
            {"audience": {"$in": list(AUDIENCES)}},
            {"department": {"$in": depts}},
        ]
    }


def is_allowed(user: UserContext | None, audience: str, department: str) -> bool:
    """Plain-Python version of build_filter, used for tests and UI checks."""
    user = user or UserContext()
    if user.role == "admin":
        return True
    depts = _departments_for(user)
    if depts is None:
        return audience == "public"
    return audience in AUDIENCES and department in depts
