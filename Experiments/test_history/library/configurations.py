# from langchain.embeddings import OpenAIEmbeddings
# from langchain.chat_models import ChatOpenAI

import library.documents as doc

model="gpt-4o-mini"
gpt_4o_token = "o200k_base"
# embedding_model = OpenAIEmbeddings()
# llm = ChatOpenAI()

llama3_path = '/raid/general/llm/llama3.1-hf/Llama-3.1-8B-Instruct-withpad_mean-embs-head'
llama3_token = "meta-llama"


template = """
Answer the user question with the context provided below:
{history}

(You do not need to use these pieces of information if not relevant)

Question: {input}
"""

system_prompt_template = {"role": "system", "content": "The following is a question and answer session between a human and an AI. The AI provides lots of specific details from its context in a professional and concise way to answer the question asked. If the AI does not know the answer to a question, it truthfully says it does not know."},
human_prompt_template = {"role": "user", "content": template},



questions = [
    "Hi my name is Kibaek, and I am studying in the UK. I am 21 years old, and my birthday is on 21st May 2003.",
    "I am going to give you two pieces of documents and ask you some questions about them.",
    doc.content,
    "Can you make a summary for each document?",
    "What is the salary stated in the senior contract?",
    "What about for the Junior contract?",
    "What is the difference between them?",
    "Can you tell me about the healthcare benefits stated in both contracts?",
    "What are the other benefits stated?",
    "Do you know when are the two documents written? Who wrote them?",
    "Can you recall the summary of the two contracts and generate a short paragraph that compares them?",
    "If you have to post the senior engineer job position on the internet, what points are you going to highlight in the job descriptions?",
    "What about for the Junior engineer?",
    "Do you still remember my name and date of birth?",
    "Did I tell you which university I go to? Tell me if you know the university, and guess for one if you don't remember.",
    "Guess for a university in the country I told you I am studying in.",
    "Well, the answer is Oxford University. Well done if you got it!",
    "Can you summarise our conversation up until now?",
    "Do you still have a record of the contracts I showed you before?",
    "What are the contracts for? And what are the important features present in the contracts?",
    "Which position would you choose if you were the employee?"
    "Can you retrieve the full content of the two contracts?"
]



chunk_size = 1000
chunk_overlap = 250

from langchain_chroma import Chroma
vectorstore = Chroma()

prompt_decision = [
    {"role": "system", "content": """You are an intelligent agent that is excellent at analysing text. The human will input a text that is part of a conversation, and you have to decide whether the text contains useful information 
that should be stored or it is not significant enough to be helpful. For example, a question with no answer or detailed information is not useful, and an answer that simply acknowledge an action or agrees with
a statement is not useful."""},
    {"role": "user", "content": """Output yes if you think the input text is useful and no otherwise. Only output yes or no, do not generate any explanation or extra characters.\n{input}"""},
]