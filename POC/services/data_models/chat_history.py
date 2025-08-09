#################################################################################################################################################
# This dataclass is for the chat history. Each chat history should have the user message, the AI response, and an unique identifier when stored
from dataclasses import dataclass

@dataclass
class ChatHistory:
    identifier: int
    user_message: str
    ai_response: str