from typing import Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel


# Create the app
app = FastAPI()


# Query params for /greet, with dummy defaults
class GreetParams(BaseModel):
    name: str = "stranger"
    age: int = 0


@app.get("/")
def root():
    return {"message": "Hello!"}


@app.get("/greet")
def greet(params: Annotated[GreetParams, Query()]):
    return {"greeting": f"Hi {params.name}, you are {params.age}"}
