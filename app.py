import os
import uuid
import streamlit as st
from dotenv import load_dotenv

st.set_page_config(
    page_title="AI Email Triage & Approval Agent",
    page_icon="📬",
    layout="wide",
)

# Load local .env for development AND bridge Streamlit Cloud secrets for deployment
load_dotenv()
try:
    for secret_key in ("GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_FALLBACK_MODEL"):
        if secret_key in st.secrets:
            os.environ[secret_key] = str(st.secrets[secret_key])
except Exception:
    pass

from langgraph.types import Command
from email_agent import build_email_agent
from triage import SAMPLE_EMAILS

# Keep one isolated LangGraph agent + checkpointer per browser session
if "agent" not in st.session_state:
    st.session_state.agent = build_email_agent()
if "emails" not in st.session_state:
    st.session_state.emails = [dict(e) for e in SAMPLE_EMAILS]
if "records" not in st.session_state:
    st.session_state.records = {}


def run_triage(email: dict) -> None:
    """Runs an email through the graph until it finishes (archived) or pauses at interrupt()."""
    config = {"configurable": {"thread_id": email["id"]}}
    result = st.session_state.agent.invoke({"email": email}, config=config)

    if "__interrupt__" in result:
        st.session_state.records[email["id"]] = {
            "status": "paused",
            "review_data": result["__interrupt__"][0].value,
        }
    else:
        st.session_state.records[email["id"]] = {
            "status": "done",
            "result": result,
        }


def resume_email(email_id: str, payload: dict) -> None:
    """Wakes up a paused LangGraph thread with the human's decision."""
    config = {"configurable": {"thread_id": email_id}}
    result = st.session_state.agent.invoke(Command(resume=payload), config=config)
    st.session_state.records[email_id] = {
        "status": "done",
        "result": result,
    }


# --- Sidebar: Controls & Live Email Simulator ---
with st.sidebar:
    st.header("Inbox Controls")

    unread_emails = [
        e for e in st.session_state.emails if e["id"] not in st.session_state.records
    ]

    if st.button("Process All Unread", type="primary", disabled=not unread_emails):
        with st.spinner("Triaging unread emails..."):
            for email in unread_emails:
                try:
                    run_triage(email)
                except Exception as exc:
                    st.error(f"Failed on '{email['subject']}': {exc}")
        st.rerun()

    if st.button("Reset Demo Inbox"):
        st.session_state.agent = build_email_agent()
        st.session_state.emails = [dict(e) for e in SAMPLE_EMAILS]
        st.session_state.records = {}
        st.rerun()

    st.divider()
    st.subheader("Simulate Incoming Email")
    with st.form("simulate_email", clear_on_submit=True):
        sender = st.text_input("From", placeholder="client@company.com")
        subject = st.text_input("Subject", placeholder="Need refund for duplicate charge")
        body = st.text_area("Body", placeholder="Write any test email message here...")
        submitted = st.form_submit_button("Send & Triage")

        if submitted:
            if not sender.strip() or not subject.strip() or not body.strip():
                st.warning("Fill in From, Subject, and Body.")
            else:
                new_email = {
                    "id": f"custom_{uuid.uuid4().hex[:6]}",
                    "sender": sender.strip(),
                    "subject": subject.strip(),
                    "body": body.strip(),
                }
                st.session_state.emails.insert(0, new_email)
                with st.spinner("Triaging incoming email..."):
                    try:
                        run_triage(new_email)
                    except Exception as exc:
                        st.error(f"Agent error: {exc}")
                st.rerun()


# --- Main Dashboard ---
st.title("AI Email Triage & Approval Agent")
st.caption(
    "LangGraph workflow with Pydantic routing, automatic spam archiving, and human-in-the-loop interrupts."
)

paused_ids = [
    eid for eid, rec in st.session_state.records.items() if rec["status"] == "paused"
]
done_ids = [
    eid for eid, rec in st.session_state.records.items() if rec["status"] == "done"
]

col1, col2, col3 = st.columns(3)
col1.metric("Unread", len(unread_emails))
col2.metric("Awaiting Approval", len(paused_ids))
col3.metric("Completed / Archived", len(done_ids))

tab_review, tab_unread, tab_done = st.tabs(
    [
        f"Needs Approval ({len(paused_ids)})",
        f"Unread Inbox ({len(unread_emails)})",
        f"Completed ({len(done_ids)})",
    ]
)

# Tab 1: Paused at human_review_node
with tab_review:
    if not paused_ids:
        st.info("No drafts waiting for approval. Click 'Process All Unread' in the sidebar.")
    for email in st.session_state.emails:
        if email["id"] not in paused_ids:
            continue
        review = st.session_state.records[email["id"]]["review_data"]

        with st.container(border=True):
            st.subheader(review["subject"])
            st.markdown(
                f"**From:** `{review['sender']}`  |  "
                f"**Category:** `{review['category']}`  |  "
                f"**Priority:** `{review['priority'].upper()}`"
            )
            st.write(f"**AI Summary:** {review['summary']}")

            with st.expander("View Original Email"):
                st.write(email["body"])

            edited_reply = st.text_area(
                "Proposed Reply (edit directly before approving if needed):",
                value=review["draft_reply"],
                height=140,
                key=f"draft_{email['id']}",
            )

            btn_col1, btn_col2 = st.columns([1, 4])
            with btn_col1:
                if st.button("Approve & Send", type="primary", key=f"send_{email['id']}"):
                    is_edited = edited_reply.strip() != review["draft_reply"].strip()
                    payload = (
                        {"action": "edit", "edited_reply": edited_reply.strip()}
                        if is_edited
                        else {"action": "approve"}
                    )
                    resume_email(email["id"], payload)
                    st.rerun()
            with btn_col2:
                if st.button("Reject Draft", key=f"reject_{email['id']}"):
                    resume_email(email["id"], {"action": "reject"})
                    st.rerun()

# Tab 2: Unread emails not yet processed
with tab_unread:
    if not unread_emails:
        st.success("Inbox zero — all emails have been processed.")
    for email in unread_emails:
        with st.container(border=True):
            st.markdown(f"**{email['subject']}** — `{email['sender']}`")
            st.write(email["body"])
            if st.button("Run Triage", key=f"triage_{email['id']}"):
                with st.spinner("Running LangGraph triage..."):
                    try:
                        run_triage(email)
                    except Exception as exc:
                        st.error(f"Agent error: {exc}")
                st.rerun()

# Tab 3: Auto-archived, sent, or rejected
with tab_done:
    if not done_ids:
        st.info("No completed emails yet.")
    for email in st.session_state.emails:
        if email["id"] not in done_ids:
            continue
        res = st.session_state.records[email["id"]]["result"]
        triage = res.get("triage", {})

        with st.container(border=True):
            st.markdown(
                f"**{email['subject']}** — `{email['sender']}`  |  "
                f"**Category:** `{triage.get('category', 'n/a')}`"
            )
            st.success(res.get("final_status", "Completed"))
            if res.get("human_decision") in ("approve", "edit") and res.get("draft_reply"):
                with st.expander("View Sent Reply"):
                    st.write(res["draft_reply"])