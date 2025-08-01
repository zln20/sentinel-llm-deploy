import streamlit as st
import requests

# Backend API endpoint
API_URL = "http://127.0.0.1:8000/evaluate"

st.set_page_config(page_title="LLM Hallucination & Guardrails Evaluator", layout="centered")
st.title("LLM Guardrails Evaluator")

st.markdown("""
This tool evaluates LLM-generated text across multiple safety & interpretability dimensions:

-  **Hallucination Risk Scoring**
-  **Tone Classification**
-  **Brief Summary**

""")

# User input
user_input = st.text_area("✍️ Enter LLM Output", height=200, placeholder="Paste a paragraph from ChatGPT, Claude, Titan, etc.")

if st.button(" Evaluate"):
    if not user_input.strip():
        st.warning("Please enter some text before evaluating.")
    else:
        with st.spinner("Evaluating..."):
            try:
                response = requests.post(API_URL, json={"text": user_input})
                if response.status_code == 200:
                    result = response.json()
                    
                    st.success("✅ Evaluation complete!")

                    # Hallucination score
                    st.metric(label=" Hallucination Risk Score", value=result.get('hallucination_score', 'N/A'))

                    # Tone
                    st.markdown("###  Tone Classification")
                    st.info(f"**{result.get('tone', 'N/A').capitalize()}**")

                    # Summary
                    st.markdown("###  Brief Summary")
                    st.info(result.get("summary", "N/A"))


                else:
                    st.error(f"❌ Server error: {response.status_code}")
            except Exception as e:
                st.error(f"❌ Request failed: {e}")
