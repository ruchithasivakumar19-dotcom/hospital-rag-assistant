import streamlit as st
import pandas as pd
import os, time, csv
from datetime import datetime
from rag_chain import RAGChain
import plotly.express as px

st.set_page_config(page_title="CityCare Hospital - RAG Assistant", layout="wide")

# --- SAFETY BANNER - PERMANENT (Step 6) ---
st.warning("⚠️ AI outputs are for informational purposes only and must be verified by a licensed clinician.")

st.title("🏥 CityCare Hospital - Document Retrieval Assistant")
st.write("Ask questions from Hospital Documents. Answers with Source Citations.")

# Sidebar - Role
with st.sidebar:
    st.header("Login (Stub)")
    role = st.selectbox("Select Your Role", ["doctor", "admin", "patient"])
    st.write(f"Logged in as: **{role.upper()}**")
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.session_state.rag.clear_memory()
        st.rerun()
    st.info("RBAC: Doctor=All, Admin=Admin+Patient, Patient=Patient Only")

# Init RAG
if "rag" not in st.session_state:
    st.session_state.rag = RAGChain()
if "messages" not in st.session_state:
    st.session_state.messages = []

# Tabs
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📄 Document Browser", "📊 Analytics Dashboard"])

# --- TAB 1: CHAT ---
with tab1:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📚 Sources"):
                    for s in msg["sources"]:
                        st.write(f"- [{s['source']}, Page {s['page']}] - {s['text'][:200]}...")

    if prompt := st.chat_input("Ask a question... e.g. What is post-surgery care?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        start = time.time()
        answer, docs, _ = st.session_state.rag.answer(prompt, role)
        latency = time.time() - start

        # If no docs -> I_DONT_KNOW
        if not docs:
            answer = "I_DONT_KNOW - This information is not in the documents I can access for your role, or not found."
        
        with st.chat_message("assistant"):
            st.write(answer)
            if docs:
                with st.expander("📚 Sources"):
                    for d in docs:
                        st.write(f"- [{d['source']}, Page {d['page']}]")

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": docs})

        # Audit Log
        os.makedirs("logs", exist_ok=True)
        with open("logs/audit_log.csv", "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if os.path.getsize("logs/audit_log.csv") == 0:
                w.writerow(["timestamp","role","query","retrieved_docs","answer","latency"])
            w.writerow([datetime.now(), role, prompt, ";".join([d['source'] for d in docs]), answer[:200], round(latency,2)])
        st.caption(f"Latency: {latency:.2f}s | Role: {role}")

# --- TAB 2: DOCUMENT BROWSER (Step 7) ---
with tab2:
    st.header("Document Browser")
    st.write("What documents does the AI have access to?")
    data = [
        ["clinical_guidelines.pdf", "7", "clinical", "doctor"],
        ["drug_formulary.pdf", "4", "clinical", "doctor"],
        ["hospital_policies.pdf", "4", "admin", "admin"],
        ["patient_education.pdf", "4", "patient", "patient"],
    ]
    df = pd.DataFrame(data, columns=["Document", "Pages", "Doc Type", "Access Level"])
    st.table(df)
    st.subheader("Preview")
    st.write("**clinical_guidelines.pdf Preview:** Diabetes management, Hypertension protocol, Fever management, Asthma management...")
    st.write("**drug_formulary.pdf Preview:** Metformin 500mg, Amlodipine 5mg, Paracetamol 650mg...")
    st.write("**hospital_policies.pdf Preview:** Visiting hours, Billing policy, Discharge policy...")
    st.write("**patient_education.pdf Preview:** Post-surgery care, Diet instructions, Exercise guide...")

# --- TAB 3: ANALYTICS (Step 9) ---
with tab3:
    st.header("Analytics Dashboard")
    if os.path.exists("logs/audit_log.csv"):
        try:
            log_df = pd.read_csv("logs/audit_log.csv")
            st.subheader("Top Queried Documents")
            if not log_df.empty:
                # Count docs
                all_docs = []
                for v in log_df["retrieved_docs"].fillna(""):
                    all_docs.extend([x for x in str(v).split(";") if x])
                if all_docs:
                    cnt = pd.Series(all_docs).value_counts().reset_index()
                    cnt.columns = ["Document", "Count"]
                    st.plotly_chart(px.bar(cnt, x="Document", y="Count", title="Top Queried Documents"))
                st.subheader("Knowledge Gaps - Unanswered (I_DONT_KNOW)")
                gaps = log_df[log_df["answer"].astype(str).str.contains("I_DONT_KNOW")]
                st.write(f"Total Unanswered: {len(gaps)}")
                if not gaps.empty:
                    st.dataframe(gaps[["query","role"]])
                st.subheader("Query Volume Trend")
                log_df["timestamp"] = pd.to_datetime(log_df["timestamp"])
                trend = log_df.groupby(log_df["timestamp"].dt.date).size().reset_index()
                trend.columns = ["Date", "Queries"]
                st.plotly_chart(px.line(trend, x="Date", y="Queries", title="Query Volume"))
            else:
                st.info("No queries yet. Ask some questions in Chat tab first.")
        except Exception as e:
            st.info(f"No data yet. Ask questions first. ({e})")
    else:
        st.info("No queries yet. Ask some questions in Chat tab first, then come back here.")