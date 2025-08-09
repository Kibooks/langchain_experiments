#################################################################################################################################################
# This dataclass is for the conversation data for each individual client. Each client's conversation session has access to the chat history and the documents stored in the local environment
from dataclasses import dataclass
@dataclass
class ConversationData:
    chat_history: any
    document_store: any
    csv_store: any