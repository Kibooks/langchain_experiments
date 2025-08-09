#################################################################################################################################################
# This file contains the configurations commonly used in the code flow

from langchain.embeddings import OpenAIEmbeddings
# from langchain.chat_models import ChatOpenAI

import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']



# model="gpt-4o-mini"
# gpt_4o_token = "o200k_base"
embedding_model = OpenAIEmbeddings()
# llm = ChatOpenAI()

llama3_path = '/raid/general/llm/llama3.1-hf/Llama-3.1-8B-Instruct-withpad_mean-embs-head'
llama3_token = "meta-llama"


template = """
Answer the user question with the context provided below:
{history}

(You do not need to use these pieces of information if not relevant)

Question: {input}
"""

chunk_size = 1000
chunk_overlap = 250

from langchain_chroma import Chroma
vectorstore = Chroma()


top_k = 5

system_prompt = "The following is a question and answer session between a human and an AI. The AI provides lots of specific details from its context in a professional and concise way to answer the question asked. If the AI does not know the answer to a question, it truthfully says it does not know."
human_prompt = template

decision_system_prompt = """You are an intelligent agent that is excellent at analysing text. The human will input a text that is part of a conversation, and you have to decide whether the text contains useful information 
that should be stored or it is not significant enough to be helpful. For example, a question with no answer or detailed information is not useful, and an answer that simply acknowledge an action or agrees with
a statement is not useful."""

decision_human_prompt = """Output yes if you think the input text is useful and no otherwise. Only output yes or no, do not generate any explanation or extra characters.\n{input}"""

rag_system_prompt = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know."""
rag_human_prompt = """Question: {question}\nContext: {context}"""
