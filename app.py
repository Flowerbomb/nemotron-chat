import os

import streamlit as st
from openai import OpenAI


st.set_page_config(
    page_title="Nemotron Chat",
    page_icon="🧠",
)

st.title("🧠 NVIDIA Nemotron Chat")
st.caption("Powered by NVIDIA Nemotron 3 Ultra")

# Read the API key securely from the PowerShell environment.
api_key = os.getenv("NVIDIA_API_KEY", "").strip()

if not api_key:
    st.error(
        "NVIDIA_API_KEY was not found. "
        "Start Streamlit from the PowerShell window where the key is loaded."
    )
    st.stop()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
)

# Store the conversation while the app is open.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept a new user message.
prompt = st.chat_input("Ask Nemotron something...")

if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_box = st.empty()
        full_response = ""

        try:
            stream = client.chat.completions.create(
                model="nvidia/nemotron-3-ultra-550b-a55b",
                messages=st.session_state.messages,
                temperature=0.7,
                top_p=0.95,
                max_tokens=4096,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": True
                    },
                    "reasoning_budget": 2048,
                },
                stream=True,
            )

            for chunk in stream:
                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content

                if content:
                    full_response += content
                    response_box.markdown(full_response + "▌")

            response_box.markdown(full_response)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                }
            )

        except Exception as error:
            st.error(f"NVIDIA API error: {error}")