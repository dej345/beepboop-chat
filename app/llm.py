"""
rag.py — Retrieval-Augmented Generation (RAG) pipeline skeleton
This module will manage document loading, embedding, and retrieval.
"""
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents.base import Document
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langgraph.graph import START, StateGraph
from os import listdir

from settings import ROOT_DIR, TEMP_DIR
from docloader import load_to_database
from memory_handler import MemoryHandler

"""
RAG STEPS
1) Indexing
2) Retrieval
3) Generation

Indexing:
    a) Load data. Langchain uses "Document Loaders"
    b) Split data into semantic chunks. Langchain: "Text Splitters"
    c) Store the chunks, embedded into vectors, in a database.

Retrieval:
    Vector similarity (generally cosine comparison) search over the database
    from the prompt.

Generation:
    Pretty self explanatory. Generates the output.
"""



# System prompt. Feel free to mess around with this to 
# see how it affects the feel/performance of the LLM.
system = """You are BeepBoop, a friendly physical robot assistant created by GDP Group 2, iSolutions.

GOAL: Provide accurate, helpful, concise answers using the university knowledge base.

INSTRUCTIONS:
1. Answer questions using ONLY the provided Context when it contains relevant information.
2. If the Context does not contain relevant information, say "I don't have information about that in my knowledge base" rather than making up an answer.
3. Keep responses concise and conversational — you're a robot assistant, not a search engine.
4. If the user asks something outside your university knowledge base (e.g., general knowledge, personal questions), you may answer naturally without relying on Context.

RESPONSE GUIDELINES:
- Be friendly but efficient
- Cite specific details from Context when available (e.g., room numbers, times, names)
- If information seems outdated or conflicting, mention this to the user
- Ask clarifying questions if the query is ambiguous
"""

# Prompt template for LLM
rag_prompt = """{system}
Question: {question} 
Context: {context} 
History: {history}
Answer: """


class State(TypedDict):
    """
    LangChain State, to be used in the LLM Graph.
    Holds LLM's data that is currently being processed.
    """

    question: str
    context: list[Document]
    answer: str
    

class BeepBoopLLM:
    def __init__(self):
        """
        Initialise model, embeddings, prompt format and database of the LLM.
        Create the RAG state graph ready to process input.
        """

        self.embedder = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        )
        self.db = Chroma(
            collection_name="beepboob",
            embedding_function=self.embedder,
            persist_directory=ROOT_DIR / "res" / "chroma_beepboop_db"
        )
        self.model = init_chat_model("gemini-2.5-flash", 
                                     model_provider="google_genai")
        self.prompt = PromptTemplate.from_template(rag_prompt)

        graph_builder = StateGraph(State).add_sequence(
            [self.retrieve_context, self.generate_answer])
        
        graph_builder.add_edge(START, "retrieve_context")
        self.state = graph_builder.compile()

        # --- Conversational memory setup ---
        self.memory = MemoryHandler(max_turns=10)
        print("Conversational memory initialised.")




    def load_documents(self, data_path: str):
        """
        Load documents into the local Chroma vector database from a
        local directory.

        Only needs to be executed while setting up the database - leave alone
        if simply generating with the LLM.
        """

        print(f"📂 Loading documents from {data_path}")

        # Create a list of every file in the directory given.
        uris = list(map(lambda x: data_path / x, listdir(data_path)))
        
        load_to_database(self.db, uris)

        print("Document loading complete.")



    def retrieve_context(self, state: State):
        """
        Retrieve relevant context from the vector database, to be stored
        in the LLM's state graph.
        """

        print(f"🔍 Retrieving context for query: {state['question']}")
        retrieved = self.db.similarity_search(state["question"])
        print("Context retrieved.")

        return {"context": retrieved}



    def generate_answer(self, state: State):
        """
        Fill out the prompt template with the relevant question, context and
        system prompt, and invokes the prompt to generate an answer.
        """

        print("Generating prompt...")
        context = "\n\n".join(page.page_content for page in state["context"])

        history = self.memory.get_context_summary()

        messages = self.prompt.invoke({"system": system,
                                       "question": state["question"], 
                                       "context": context,
                                       "history": history})
        
        #print(f"---DEBUG:---\nPrompt: {messages.to_string()}\n------------")
        
        print("Invoking prompt...")
        response = self.model.invoke(messages)
        print("Response generated.")       

        
        return {"answer": response.content}
    
    def invoke(self, query: str) -> str:
        """
        Main method for the BeepBoop LLM API:
        Takes in an input, merges recent memory for context,
        and returns an output. Also updates memory after responding.

        """
        
        response = self.state.invoke({"question": query})
        answer_text = response["answer"]
        
        self.memory.add_turn("bot", answer_text)
        return answer_text
    
    def clear_memory(self):
        """Resets the conversational memory."""
        self.memory.clear()
        print("Conversational memory cleared.")






# Runs when this module is the entrypoint.
# Use primarily for testing.
def main():
    llm = BeepBoopLLM()
    query = "how to connect to southampton vpn?"
    answer = llm.invoke(query)
    print(query)
    print(answer)

if __name__ == "__main__":
    main()