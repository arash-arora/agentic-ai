import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import httpx
# Load environment variables
load_dotenv()
# Prepare the API key for use
api_key = os.getenv("GROQ_API_KEY")
# Create the ChatGroq client with disabled SSL verification for testing (not recommended long-term)
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=api_key,
)
# Invoke the model
response = llm.invoke([
    {"role": "user", "content": "What's up?"}
])
# Print the response
print(response)