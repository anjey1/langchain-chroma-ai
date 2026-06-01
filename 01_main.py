import os
from dotenv import load_dotenv
from importlib.metadata import version

load_dotenv()

core_version = version("langchain-core")
lg_version = version("langgraph")

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

print(f"langchain-core version: {core_version}")
print(f"langgraph version: {lg_version}")
print(f"OPENAI_BASE_URL : {os.getenv('OPENAI_BASE_URL')}")
print(f"CHAT_MODEL      : {os.getenv('CHAT_MODEL')}")
print(f"EMBEDDING_MODEL : {os.getenv('EMBEDDING_MODEL')}")


def main():
    # Test Google Gemini via AI Studio
    llm = ChatGoogleGenerativeAI(model=os.getenv("CHAT_MODEL", "gemini-3.1-flash-lite"), temperature=0, request_timeout=10)
    response = llm.invoke("say hi")
    print(f"\nChat model response: {response.content}")

    # Test Google embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"))
    vector = embeddings.embed_query("test embedding")
    print(f"Embedding model response: vector of {len(vector)} dimensions")

    print("\nSetup complete!")


if __name__ == "__main__":
    main()
