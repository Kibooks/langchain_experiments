#################################################################################################################################################
# In this script we made a simple UI to demonstrate the conversation analyser.
# We use streamlit for the UI, and the information is from https://docs.streamlit.io/develop/tutorials/llms/build-conversational-apps
# This file is still under development so it does not function as desired

import os
import openai
import streamlit as st

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from conversation_manager import main
chatbot = main()

st.title("🦜🔗 Chatbot with excellent memory")


### Initialise conversation
initialisation_id = st.sidebar.text_input("input the id of the conversation you want to initialise.")
chatbot.init_conversation(initialisation_id)

### Get conversation
conversation_id = st.sidebar.text_input("input the id of the conversation you want to retrieve.")
conv_manager = chatbot._get_conversation_manager(conversation_id)

### Drop conversation
drop_id = st.sidebar.text_input("input the id of the conversation you want to delete.")
chatbot._drop_conversation_manager(drop_id)

### Chat Box
if prompt := st.chat_input("Say something"):
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        response = chatbot.human_interaction(conv_manager, conversation_id, prompt)
        st.markdown(response)