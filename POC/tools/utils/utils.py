#################################################################################################################################################
# This file contains the function search_document that is commonly used by the tool functions

from utils.utils import cosine_similarity
import os 
import openai
from services.data_models.conversation_data import ConversationData

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain_openai import OpenAIEmbeddings

# We perform an embedding cosine similarity search between the user input and the list of document names we have in store to find the most suitable document as context
def search_document(conversation_data: ConversationData, name: str, type: str) -> str:
    """Return the text document that is asked for in the user query"""
    query_embedding = OpenAIEmbeddings().embed_query(name)
    
    if type == "text":
        similarities = [cosine_similarity(query_embedding, doc.name_embedding) for doc in conversation_data.document_store]
        
        ind = similarities.index(max(similarities))
        
    elif type == "csv":
        similarities = [cosine_similarity(query_embedding, doc.name_embedding) for doc in conversation_data.csv_store]
        
        ind = similarities.index(max(similarities))
    
    return ind