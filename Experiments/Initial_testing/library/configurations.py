from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI

import documents as doc

model="gpt-4o-mini"

embedding_model = OpenAIEmbeddings()
llm = ChatOpenAI()


template = """
You are an expert in question-answering. Below you will be given a user query and 
possibly the related documents to the user query. 
If the related documents are provided, answer the user query accurately based on the information from the documents. 
If no related document is provided, keep the section blank, and answer the user query based on your own knowledge and the chat history.

User Query:
{{user_query}}

Related Documents:
{{context}}"""


questions = [
    "Hi my name is Kibaek, and I am studying in the UK. I am 21 years old, and my birthday is on 21st May 2024.",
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

