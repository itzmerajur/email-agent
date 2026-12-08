import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from triage import MODEL_NAME, SAMPLE_EMAILS, classify_email

load_dotenv()

llm = ChatGoogleGenerativeAI(model=MODEL_NAME, max_retries=2)

AVAILABLE_SLOTS = [
    "Wednesday 11:00 AM IST",
    "Thursday 3:30 PM IST",
    "Friday 10:00 AM IST",
]

# 1. Custom State: every node reads from and updates this shared dictionary
class EmailState(TypedDict, total=False):
    email: dict
    triage: dict
    draft_reply: str
    human_decision: str
    final_status: str


def _extract_text(content) -> str:
    """Safely extracts plain text from Gemini's response content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


# 2. Graph Nodes
def triage_node(state: EmailState) -> dict:
    """Step 1: Classify the incoming email into structured fields."""
    email = state["email"]
    print(f"\n[Triage] Analyzing: '{email['subject']}'...", flush=True)
    result = classify_email(email)
    # model_dump() converts the Pydantic object into a JSON-serializable dict for the checkpointer
    return {"triage": result.model_dump()}


def archive_node(state: EmailState) -> dict:
    """Auto-archive spam or newsletters without bothering the human."""
    triage = state["triage"]
    print(f"[Archive] Auto-archived ({triage['category']}).", flush=True)
    return {
        "final_status": f"Archived automatically (category: {triage['category']})."
    }


def draft_reply_node(state: EmailState) -> dict:
    """Step 2: Draft an appropriate reply before pausing for human approval."""
    email = state["email"]
    triage = state["triage"]

    print(
        f"[Draft] Writing reply (priority: {triage['priority']}, action: {triage['suggested_action']})...",
        flush=True,
    )

    tone_note = (
        "This is an URGENT escalation. Apologize briefly, acknowledge the outage/issue, "
        "and reassure them that an engineer is investigating immediately."
        if triage["suggested_action"] == "escalate"
        else "Keep the tone polite, clear, and helpful."
    )

    prompt = (
        "Draft a concise professional email reply (under 80 words). "
        "Return ONLY the email body text—no subject line.\n"
        f"Guidance: {tone_note}\n\n"
        f"Original Email From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body:\n{email['body']}"
    )

    response = llm.invoke(prompt)
    return {"draft_reply": _extract_text(response.content)}

def draft_meeting_reply_node(state: EmailState) -> dict:
    """Step 2b: Draft a scheduling reply offering available calendar slots."""
    email = state["email"]
    triage = state["triage"]
    slots_text = "\n".join(f"- {slot}" for slot in AVAILABLE_SLOTS)

    print(
        f"[Draft Meeting] Proposing slots (priority: {triage['priority']})...",
        flush=True,
    )

    prompt = (
        "Draft a concise, friendly professional email reply (under 90 words). "
        "Return ONLY the email body text—no subject line.\n"
        "Thank the sender for reaching out and offer these exact available time slots:\n"
        f"{slots_text}\n"
        "Ask them which slot works best.\n\n"
        f"Original Email From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body:\n{email['body']}"
    )

    response = llm.invoke(prompt)
    return {"draft_reply": _extract_text(response.content)}

def human_review_node(state: EmailState) -> dict:
    """Step 3: Pause execution and wait for the human to approve, edit, or reject."""
    # Because LangGraph re-runs this node from line 1 upon resume, keep LLM calls
    # and side effects OUT of this node—only pause and collect the decision here.
    decision = interrupt(
        {
            "sender": state["email"]["sender"],
            "subject": state["email"]["subject"],
            "category": state["triage"]["category"],
            "priority": state["triage"]["priority"],
            "summary": state["triage"]["summary"],
            "draft_reply": state["draft_reply"],
        }
    )

    action = decision["action"]
    updated_draft = decision.get("edited_reply") or state["draft_reply"]

    return {
        "human_decision": action,
        "draft_reply": updated_draft,
    }


def send_reply_node(state: EmailState) -> dict:
    """Step 4a: Send the approved reply (Milestone 4 will swap this to real Gmail)."""
    email = state["email"]
    print(f"\n[Send] Sending reply to {email['sender']}...")
    print("-" * 50)
    print(state["draft_reply"])
    print("-" * 50)
    return {"final_status": f"Sent reply to {email['sender']}."}


def discard_node(state: EmailState) -> dict:
    """Step 4b: Cancel sending if the human rejected the draft."""
    print("\n[Discard] Draft rejected. No email was sent.")
    return {"final_status": "Rejected by human — no email sent."}


# 3. Conditional Routers
def route_after_triage(state: EmailState) -> str:
    triage = state["triage"]
    if triage["suggested_action"] == "archive" or not triage["needs_reply"]:
        return "archive"
    elif triage["suggested_action"] == "propose_slots" or triage["category"] == "meeting_request":
        return "draft_meeting_reply"
    return "draft_reply"


def route_after_review(state: EmailState) -> str:
    if state["human_decision"] in ("approve", "edit"):
        return "send_reply"
    return "discard"


# 4. Assemble and Compile the Graph
def build_email_agent():
    workflow = StateGraph(EmailState)

    workflow.add_node("triage", triage_node)
    workflow.add_node("archive", archive_node)
    workflow.add_node("draft_reply", draft_reply_node)
    workflow.add_node("draft_meeting_reply", draft_meeting_reply_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("send_reply", send_reply_node)
    workflow.add_node("discard", discard_node)

    workflow.add_edge(START, "triage")
    workflow.add_conditional_edges(
        "triage",
        route_after_triage,
        {"archive": "archive", "draft_reply": "draft_reply","draft_meeting_reply":"draft_meeting_reply"},
    )
    workflow.add_edge("archive", END)
    workflow.add_edge("draft_reply", "human_review")
    workflow.add_edge("draft_meeting_reply", "human_review")
    workflow.add_conditional_edges(
        "human_review",
        route_after_review,
        {"send_reply": "send_reply", "discard": "discard"},
    )
    workflow.add_edge("send_reply", END)
    workflow.add_edge("discard", END)

    # A checkpointer is REQUIRED so LangGraph can save state when interrupt() pauses
    checkpointer = InMemorySaver()
    return workflow.compile(checkpointer=checkpointer)


email_agent = build_email_agent()


# 5. Interactive CLI Runner (Tests Auto-Archive + Pause/Resume)
def process_inbox():
    for email in SAMPLE_EMAILS:
        print("\n" + "=" * 65)
        print(f"INCOMING EMAIL ({email['id']}) from {email['sender']}")

        # Each email gets its own thread_id so the checkpointer tracks it independently
        config = {"configurable": {"thread_id": email["id"]}}

        # Run until the graph either finishes (archive) or hits interrupt() (human_review)
        result = email_agent.invoke({"email": email}, config=config)

        # Check if the graph paused for human approval
        if "__interrupt__" in result:
            review_data = result["__interrupt__"][0].value

            print("\n*** HUMAN APPROVAL REQUIRED ***")
            print(f"From:     {review_data['sender']}")
            print(f"Subject:  {review_data['subject']}")
            print(f"Category: {review_data['category']} | Priority: {review_data['priority']}")
            print(f"Summary:  {review_data['summary']}")
            print("\nProposed Reply:")
            print("-" * 50)
            print(review_data["draft_reply"])
            print("-" * 50)

            while True:
                choice = input("\nChoose action — [A]pprove, [E]dit, or [R]eject: ").strip().lower()
                if choice in ("a", "approve"):
                    resume_payload = {"action": "approve"}
                    break
                elif choice in ("e", "edit"):
                    edited = input("Type your replacement reply: ").strip()
                    resume_payload = {"action": "edit", "edited_reply": edited}
                    break
                elif choice in ("r", "reject"):
                    resume_payload = {"action": "reject"}
                    break
                print("Please enter A, E, or R.")

            # Resume the exact paused thread with your decision
            result = email_agent.invoke(Command(resume=resume_payload), config=config)

        print(f"Result: {result['final_status']}")


if __name__ == "__main__":
    process_inbox()