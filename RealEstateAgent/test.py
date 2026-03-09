from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
llm=ChatGroq(model="llama-3.3-70b-versatile",temperature=0.9,max_tokens=500)
result = llm.invoke("Hi what is captil of India")
print(result)