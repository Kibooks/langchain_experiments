from langchain.pydantic_v1 import BaseModel, Field

class CSVSearchInput(BaseModel):
    name: str = Field(description="the name or description of the document mentioned in the user input to retrieve from the store")
    question: str = Field(description="the question asked by the user in the user input")
    