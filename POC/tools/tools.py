#################################################################################################################################################
# This file has the main tool class that calls the tool managers to instantiate each tools and store the tools into a list to be implemented by the agent manager
from tools.tool_manager.call_csv_manager import call_csv_setup
from tools.tool_manager.call_document_manager import call_document_setup
from tools.tool_manager.wikipedia_search_manager import wikipedia_search_setup
from tools.tool_manager.rag_manager import rag_setup
from tools.tool_manager.summary_manager import summary_setup
from tools.tool_manager.summary_qa_manager import summary_qa_setup
from tools.tool_manager.comparison_qa_manager import comparison_qa_setup
from tools.tool_manager.csv_query_manager import csv_search_setup

class tools:
    
    def __init__(self, conversation_data = None) -> None:
        self.wikipedia_search_tool = wikipedia_search_setup()
        self.call_document_tool = call_document_setup(conversation_data=conversation_data)
        self.call_csv_tool = call_csv_setup(conversation_data=conversation_data)
        self.rag_tool = rag_setup(conversation_data=conversation_data)
        self.summary_tool = summary_setup(conversation_data=conversation_data)
        self.summary_qa_tool = summary_qa_setup(conversation_data=conversation_data)
        self.comparison_qa_tool = comparison_qa_setup(conversation_data=conversation_data)
        self.csv_search_tool = csv_search_setup(conversation_data=conversation_data)
        
        # We store the tools that are not None to the tool list. This depends on whether a kind of document is present in the store
        self.tool_list = [tool for tool in [self.wikipedia_search_tool, self.call_document_tool, 
                                            self.call_csv_tool, self.summary_tool, self.summary_qa_tool, 
                                            self.rag_tool, self.comparison_qa_tool, self.csv_search_tool] if tool is not None]
