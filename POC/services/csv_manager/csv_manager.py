##########################################################################################
# This class manages the csv documents stored in the conversation data. Includes initialisation and update.
from services.data_models.csv_data import CSVData
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import OpenAIEmbeddings

import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

class CsvManager:
    
    def __init__(self):
        pass
    
    def initialise_csv_store(self):
        return []
    
    def update_csv_store(self, csv_store, metadata, content, llm):
        # For each csv document we create a csv agent that is able to analyse it
        csv_agent = create_pandas_dataframe_agent(llm=llm, df=content,verbose=True, allow_dangerous_code=True, agent_executor_kwargs={'handle_parsing_errors':True})
        
        # We add a name embedding to make the documents easier to search
        name_embedding = OpenAIEmbeddings().embed_query(metadata["name"])
        
        # We append the csv data into the csv store
        data = CSVData(name=metadata["name"], name_embedding=name_embedding, content=content, csv_agent=csv_agent)
        csv_store.append(data)
        return csv_store