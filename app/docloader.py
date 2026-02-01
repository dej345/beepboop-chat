from langchain_community.document_loaders import PyPDFLoader, BSHTMLLoader
from langchain_community.document_loaders.telegram import text_to_docs
from langchain_community.document_transformers import Html2TextTransformer
from langchain_core.documents.base import Document
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
import time
from dotenv import load_dotenv
from itertools import chain
from bs4 import BeautifulSoup
from bs4.element import Comment
from settings import TEMP_DIR
import os

load_dotenv()

"""
IMPORTANT:

Currently, the documents are loaded from a PDF form.
This is unlikely to be the form they are stored in by iSolutions,
so the proper loading will be added at a later date.

This method allows validating the embedding, chunking and loading functions
without requiring access to the true data.

For the meantime, until I have cleaned up and created better functions,
imagine this page doesn't exist.
"""






# Old conversion method - produced very sloppy, dirty outputs.
"""# Loads a PDF of an iSolutions page into LangChain documents, to be split.
async def load_doc_PDF(uri: str) -> list[Document]:
    loader = PyPDFLoader(uri)
    pages = []

    async for page in loader.alazy_load():
        pages.append(page)

    return pages"""

# Selects relevant, text-based tags from the HTML of the document.
def tag_filter(tag):
    headers = ["h1", "h2", "h3", "h4"]
    texts = ["p"]
    lists = ["ol", "ul"]
    if tag.name in headers:
        return True
    
    if tag.name in texts:
        for child in tag.find_all("a"):
            if child.has_attr("href"):
                if "#top" in child["href"]:
                    return False
        return True
    
    if tag.name in lists:
        if tag.has_attr("class"):
            return False
        
        for child in tag.find_all("a"):
            if child.has_attr("href"):
                if "mcetoc" in child["href"]:
                    return False
                
        return True
    
    return False

# Formats a tag into a string.
def create_doc_string(tag, string: str) -> str:
    match tag.name:
        case "h1":
            return "\n\n\n\n" + "".join(tag.find_all(string=True)) + "\n"
        
        case "h2":
            return "\n\n\n" + "".join(tag.find_all(string=True)) + "\n"
        
        case "h3":
            return "\n\n" + "".join(tag.find_all(string=True)) + "\n"
        
        case "h4":
            return "\n" + "".join(tag.find_all(string=True)) + "\n"
        
        case "p":
            if tag.find_all("img"):
                return " [image]"
            else:
                return "\n" + "".join(tag.find_all(string=True))
        
        case "li":
            return "".join(tag.find_all(string=True)) + "\n"
        
        case "ul":
            list_str = "\n"
            for child in tag.find_all(recursive=False):
                list_str += " - " + create_doc_string(child, string)
            return list_str
        
        case "ol":
            list_str = "\n"
            for index, child in enumerate(tag.find_all(recursive=False), start=1):
                list_str += f" {index}) " + create_doc_string(child, string)
            return list_str
    return " "

# Formats all selected tags into a large string.
def create_doc_strings(tags) -> str:
    string = ""
    for tag in tags:
        string += create_doc_string(tag, string)

    #path = TEMP_DIR / "TEST.txt"
    
    #with open(path, "w") as file:
    #    file.write(string)

    return string

def format_doc_HTML(uri: str) -> str:
    source = ""

    with open(uri, "r", encoding="utf-8") as HTMLFile:
        source = HTMLFile.read()
    
    soup = BeautifulSoup(source, "html.parser")
    texts = soup.find("body").find_all(tag_filter)

    text = create_doc_strings(texts)
    return text

def HTML_to_text():
    in_path = TEMP_DIR / "html"
    out_path = TEMP_DIR / "texts"
    for path in os.listdir(in_path):
        html_file_path = os.path.join(in_path, path)
        
        HTML = format_doc_HTML(html_file_path)

        with open(os.path.join(out_path, path.replace(".html", ".txt")), "w") as txt_file:
            txt_file.write(HTML)

# Loads HTML from an iSolutions page into LangChain documents, to be split.
# Not currently needed, as HTML is pre-processed into text (see above)
"""async def load_doc_HTML(html: str) -> list[Document]:
    pages = text_to_docs()

    async for page in loader.alazy_load():
        pages.append(page)

    html_to_text = Html2TextTransformer()
    transformed_pages = html_to_text.transform_documents(pages)

    return pages"""

# Initialise the text splitter for document chunking.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
                                               chunk_overlap=200)


# Main function - performs the document splitting.
def load_to_database(db: Chroma, uris = list[str]):

    #load_tasks = []
    docs = []
    print("Loading documents...")

    # Create a task for loading each file simultaneously.
    for uri in uris:
        print(f"Loading {uri} to ChromaDB...")

        """ OLD HTML BEFORE PREPROCESSING. TODO: delete if possible
        load_task = asyncio.create_task(load_doc_HTML(uri))
        load_tasks.append(load_task)"""

        with open(uri, "r") as text_file:
            text = text_file.read()
            docs.extend(text_to_docs(text))
    
    # Wait for pages to load. Gather them in this list.
    #pages = await asyncio.gather(*load_tasks)

    # Flatten the pages list from a list of lists into a single list.
    #pages = list(chain.from_iterable(pages))



    print("Documents loaded.\nSplitting documents...")
    splits = text_splitter.split_documents(docs)
    print("Documents split.")

    total = len(splits)
    stagger = 1000
    current = 0
    while current <= total:
        staggered_splits = splits[current:current+stagger]
        print(f"Embedding {stagger} documents...")
        _ = db.add_documents(documents=staggered_splits)
        current += stagger
        print(f"{current}/{total} documents embedded. Waiting for 90 seconds.")
        time.sleep(90)

    #_ = db.add_documents(documents=splits)
    print("Stored the chunked documents into Chroma DB.")