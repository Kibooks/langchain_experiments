from pydantic.v1 import BaseModel, Field

class ComparisonInput(BaseModel):
    question: str = Field(description="the question asked by the user in the user input")
    type_1: int = Field(description="the type of the first document mentioned in the user input. Return 1 if it is a csv document, and return 2 if it is a text document.")
    name_1: str = Field(description="the name or description of the first document mentioned in the user input to retrieve from the store")
    type_2: int = Field(description="the type of the second document mentioned in the user input. Return 1 if it is a csv document, and return 2 if it is a text document.")
    name_2: str = Field(description="the name or description of the second document mentioned in the user input to retrieve from the store")