import os
from typing import Literal
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# 1. Define the exact JSON shape the LLM MUST return
class EmailTriage(BaseModel):
    category: Literal["urgent_client", "meeting_request", "support", "billing", "newsletter", "spam"] = Field(
        description="The single best category for this email."
    )
    priority: Literal["high", "medium", "low"] = Field(
        description="Urgency level based on deadlines, revenue impact, or customer frustration."
    )
    needs_reply: bool = Field(
        description="True if a human or agent should send a reply; False for spam or newsletters."
    )
    summary: str = Field(
        description="A concise 1-sentence summary of what the sender wants."
    )
    suggested_action: Literal["draft_reply","propose_slots", "archive", "escalate"] = Field(
        description="Use 'archive' for spam/newsletters, 'draft_reply' for normal requests, 'propose_slots' for clients asking fro Demo ,'escalate' for angry clients or legal/security issues."
    )


# 2. Sample inbox we will reuse across Milestones 1–3
SAMPLE_EMAILS = [
    {
        "id": "email_001",
        "sender": "ananya@acmecorp.com",
        "subject": "Production checkout failing after update!",
        "body": (
            "Hi team, our customers are getting a 500 error at checkout since 9 AM. "
            "We are losing orders every minute. Can someone jump on a call ASAP?"
        ),
    },
    {
        "id": "email_002",
        "sender": "deals@mega-promo-blast.net",
        "subject": "90% OFF Limited Time Crypto Masterclass!!!",
        "body": "Click here right now to unlock secret trading strategies before midnight!",
    },
    {
        "id": "email_003",
        "sender": "rohan.mehta@brightstudio.in",
        "subject": "Copy of October invoice",
        "body": (
            "Hello, could you please resend the PDF invoice for our October subscription "
            "so our accounting team can close the books this week? Thanks!"
        ),
    },
    {
        "id": "email_004",
        "sender": "john@driveproducts.com",
        "subject": "Demo Call",
        "body": (
            "Hello, could you please arrange a 30 minute demo call by this week? "
            "so our finance team can have hands on accountigng modules.Thanks!"
        ),
    },
]


# 3. Bind the Pydantic schema to Gemini
llm = ChatGoogleGenerativeAI(model=MODEL_NAME, max_retries=2)
triage_llm = llm.with_structured_output(EmailTriage)


def classify_email(email: dict) -> EmailTriage:
    """Classifies a raw email dict into a validated EmailTriage object."""
    prompt = (
        "Analyze the following incoming email and classify it accurately.\n\n"
        f"From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body:\n{email['body']}"
    )
    return triage_llm.invoke(prompt)


if __name__ == "__main__":
    for email in SAMPLE_EMAILS:
        print("=" * 60)
        print(f"Email ID: {email['id']} | Subject: {email['subject']}")
        result = classify_email(email)
        print(f"  Category:         {result.category}")
        print(f"  Priority:         {result.priority}")
        print(f"  Needs Reply:      {result.needs_reply}")
        print(f"  Suggested Action: {result.suggested_action}")
        print(f"  Summary:          {result.summary}")