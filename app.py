import streamlit as st
import os
from dotenv import load_dotenv
from agents import run_dora_chat, run_dora_audit, run_quick_scan

# Load Environment Variables
load_dotenv()

# Page Config
st.set_page_config(page_title="DORA SME AI", layout="wide", page_icon="🇪🇺")

# Initialize Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am your DORA SME. \n\n**Quick Start:**\n1. Ask me a question about DORA below.\n2. Upload a file in the sidebar to run an audit."}]

# --- HEADER ---
st.title("EU DORA Compliance Partner")

# --- SIDEBAR ---
with st.sidebar:
    st.header("📚 Knowledge Base")
    
    # Ensure data folder exists
    if not os.path.exists("./data"):
        os.makedirs("./data")
        
    dora_files = [f for f in os.listdir("./data") if f.endswith('.pdf')]
    if dora_files:
        st.success(f"Loaded: {len(dora_files)} DORA Docs")
        with st.expander("View Files"):
            for f in dora_files:
                st.caption(f"📄 {f}")
    else:
        st.error("⚠️ No Files in /data")
        st.info("Please add 'Official DORA.pdf' to the data folder.")

    st.markdown("---")
    
    # AUDIT CONTROLS
    st.header("📂 Policy Audit")
    uploaded_file = st.file_uploader("Upload Policy (PDF)", type="pdf")
    
    # Buttons - Using Session State to trigger actions
    if uploaded_file:
        st.markdown("### Select Action:")
        
        # Action 1: Quick Scan
        if st.button("⚡ Quick Scan (30s)", type="primary", use_container_width=True):
            st.session_state['trigger_quick_scan'] = True
            st.session_state['trigger_deep_audit'] = False

        st.markdown("---")

        # Action 2: Deep Audit
        audit_scope = st.text_input("Deep Audit Scope (Optional)", placeholder="e.g. Article 28 - ICT Risk")
        if st.button("🕵️‍♂️ Start Deep Audit", use_container_width=True):
            st.session_state['trigger_deep_audit'] = True
            st.session_state['trigger_quick_scan'] = False
            st.session_state['audit_scope_text'] = audit_scope if audit_scope else "Check for general DORA compliance gaps."

# --- MAIN CHAT DISPLAY ---
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# --- LOGIC HANDLERS ---

# 1. HANDLE QUICK SCAN
if st.session_state.get('trigger_quick_scan') and uploaded_file:
    # Append user request to chat
    user_msg = "**[ACTION]** Running Quick 30s Scan..."
    st.session_state.messages.append({"role": "user", "content": user_msg})
    st.chat_message("user").write(user_msg)
    
    with st.spinner("⚡ Scanning document structure..."):
        try:
            # Save temp file
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Run Logic
            result = run_quick_scan(temp_path)
            
            # Display & Save Result
            st.session_state.messages.append({"role": "assistant", "content": result})
            st.chat_message("assistant").write(result)
            
            # Cleanup
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
        except Exception as e:
            st.error(f"Error: {e}")
            
    # Reset trigger
    st.session_state['trigger_quick_scan'] = False

# 2. HANDLE DEEP AUDIT
elif st.session_state.get('trigger_deep_audit') and uploaded_file:
    scope = st.session_state.get('audit_scope_text')
    
    user_msg = f"**[ACTION]** Starting Deep Audit. Scope: {scope}"
    st.session_state.messages.append({"role": "user", "content": user_msg})
    st.chat_message("user").write(user_msg)
    
    with st.spinner("🕵️‍♂️ CrewAI Agents are analyzing (this may take 1-2 mins)..."):
        try:
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Run Logic
            result = run_dora_audit(scope, temp_path)
            final_response = str(result)
            
            # Display & Save
            st.session_state.messages.append({"role": "assistant", "content": final_response})
            st.chat_message("assistant").write(final_response)
            
            # Cleanup
            if os.path.exists(temp_path):
                os.remove(temp_path)

        except Exception as e:
            st.error(f"Error: {e}")
            
    # Reset trigger
    st.session_state['trigger_deep_audit'] = False

# 3. HANDLE STANDARD CHAT
if prompt := st.chat_input("Ask a question about DORA regulations..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    
    with st.spinner("🤖 Consulting DORA Knowledge Base..."):
        try:
            # We assume standard chat is about DORA generally
            # If you wanted to chat *about* the file, you'd add logic here
            result = run_dora_chat(prompt)
            final_response = str(result)
            
            st.session_state.messages.append({"role": "assistant", "content": final_response})
            st.chat_message("assistant").write(final_response)
            
        except Exception as e:
            st.error(f"Error: {e}")