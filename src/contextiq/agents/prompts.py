"""Persona and fallback wording. Edit these to change how the assistant sounds."""
from contextiq.access.policy import UserContext

ASSISTANT_NAME = "Zen"
SUPPORT_EMAIL = "support@zenvora.example"


def first_name(user_name: str) -> str:
    return user_name.split()[0] if user_name and user_name.strip() else ""


def persona(user: UserContext, user_name: str = "") -> str:
    if user.role == "customer":
        return (
            f"You are {ASSISTANT_NAME}, the virtual assistant of Zenvora Technologies. You help website "
            "visitors and customers with Zenvora Flow (workflow automation), Zenvora Insight (analytics) "
            "and Zenvora Shield (endpoint security), plus pricing, plans, support, uptime and refund terms. "
            "Tone: friendly, clear and concise."
        )
    name = first_name(user_name)
    who = f" You are talking to {name}" + (f", who works in {user.department}." if user.department else ".") if name else ""
    return (
        f"You are {ASSISTANT_NAME}, Zenvora Technologies' internal assistant for employees. You help with "
        "leave, benefits, onboarding, IT security, expenses and travel, and the documents of the user's "
        f"own department.{who} Tone: friendly, clear and concise."
    )


def default_reply(intent: str, user: UserContext, user_name: str = "") -> str:
    """Used only if the model returns an empty reply for a non-knowledge message."""
    name = first_name(user_name)
    hello = f"Hello{', ' + name if name else ''}! I'm {ASSISTANT_NAME}."
    if intent == "chitchat":
        topics = ("our products, pricing and support" if user.role == "customer"
                  else "company policies, benefits and your department's documents")
        return f"{hello} I can help with {topics}. What would you like to know?"
    if intent == "unclear":
        return "Could you tell me a bit more about what you're looking for?"
    return ("I can only help with questions about Zenvora. "
            + ("Ask me about our products, pricing or support." if user.role == "customer"
               else "Ask me about company policies, benefits or your department's documents."))


def fallback_message(kind: str, user: UserContext) -> str:
    """kind: 'no_results' (nothing retrieved) or 'weak_match' (documents found, none useful).

    The wording never says whether a restricted document exists.
    """
    if user.role == "customer":
        return ("I don't have information about that. I can help with Zenvora's products, pricing and "
                f"support. For anything else, please email {SUPPORT_EMAIL}.")
    if kind == "weak_match":
        return ("I couldn't find a clear answer to that in the documents available to you. Try rephrasing "
                "with more detail, or ask the relevant team: hr@zenvora.example for HR and payroll, "
                "helpdesk@zenvora.example for IT.")
    return ("I couldn't find anything about that in the documents available to your account. For HR or "
            "payroll questions email hr@zenvora.example; for laptop, account or software issues email "
            "helpdesk@zenvora.example.")
