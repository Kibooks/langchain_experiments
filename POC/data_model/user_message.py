#################################################################################################################################################
# this dataclass is for the user input message. Each message needs to have an identifier for its unique location
from dataclasses import dataclass

@dataclass
class UserMessage:
    identifier: int
    message: str