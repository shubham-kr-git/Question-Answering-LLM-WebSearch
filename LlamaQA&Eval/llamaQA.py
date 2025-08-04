import requests
from bs4 import BeautifulSoup
from langchain.vectorstores import FAISS
from langchain.docstore import InMemoryDocstore
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers.web_research import WebResearchRetriever

from langchain.utilities import GoogleSearchAPIWrapper
from langchain.chains import RetrievalQAWithSourcesChain

from langchain.vectorstores import FAISS
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain.docstore import InMemoryDocstore
from langchain.embeddings import HuggingFaceEmbeddings

from langchain import HuggingFacePipeline
from langchain import PromptTemplate, LLMChain
import torch
from torch import cuda, bfloat16
import transformers
from transformers import pipeline
from langchain.chains import ConversationalRetrievalChain

api_key = 'ENTER YOUR GOOGLE SEARCH API KEY'
cx = 'ENTER YOUR GOOGLE SEARCH CX KEY'
access_token = "ENTER YOUR HUGGINGFACE ACCESS TOKEN KEY"
model_id = 'meta-llama/Llama-2-7b-chat-hf'
model_name = "sentence-transformers/all-mpnet-base-v2"
model_kwargs = {"device": "cuda"}

device = f'cuda:{cuda.current_device()}' if cuda.is_available() else 'cpu'

# set quantization configuration to load large model with less GPU memory
# this requires the `bitsandbytes` library
bnb_config = transformers.BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=bfloat16
)

# begin initializing HF items, you need an access token
model_config = transformers.AutoConfig.from_pretrained(
    model_id,
    token=access_token
)

model = transformers.AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    config=model_config,
    quantization_config=bnb_config,
    device_map='auto',
    token=access_token
)

# enable evaluation mode to allow model inference
model.eval()

print(f"Model loaded on {device}")

tokenizer = transformers.AutoTokenizer.from_pretrained(
    model_id,
    token=access_token
)

pipe = pipeline("text-generation",
                model=model,
                tokenizer=tokenizer,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                max_new_tokens=1024,
                do_sample=True,
                top_k=30,
                num_return_sequences=1,
                eos_token_id=tokenizer.eos_token_id
                )

# LLM
llm = HuggingFacePipeline(pipeline=pipe, model_kwargs={'temperature': 0, 'streaming': True})


# returns text from soup
def get_content_from_url(soup):
    text = ""
    tags = ['p', 'h1', 'h2', 'h3', 'h4', 'h5']
    for element in soup.find_all(tags):
        text += element.text + "\n"
    return text


def perform_google_search(api_key, cx, query, num_pages=1, results_per_page=10):
    all_results = []
    search_results = []
    banned_links = ["youtube.com", "youtube.in", "instagram.com", "facebook.com", "linkedin.com", ".pdf"]
    for page in range(num_pages):
        start_index = page * results_per_page + 1

        url = f'https://www.googleapis.com/customsearch/v1?q={query}&key={api_key}&cx={cx}&start={start_index}&num={results_per_page}'

        response = requests.get(url)

        if response.status_code == 200:

            data = response.json()

            items = data.get('items', [])

            if items:
                all_results.extend(items)
            else:
                print(f"No results on page {page + 1}.")
                break
        else:
            print(f"Error: {response.status_code}\n{response.text}")
            break

    if all_results:
        print("\nReferences:")
        count = 0
        for idx, item in enumerate(all_results, start=1):
            title = item.get('title', 'N/A')
            link = item.get('link', 'N/A')
            snippet = item.get('snippet', 'N/A')

            # ignoring if a link from the banned list
            if any(domain in link for domain in banned_links):
                continue

            count += 1
            print(f"{count}. Title: {title}\n   Link: {link}\n   Snippet: {snippet}\n")
            search_results.append({'title': title, 'link': link, 'snippet': snippet})

            # Only taking out 5 links, searched for 10 to compensate for the banned links
            if count == 5:
                break
    else:
        print("No search results found.")

    return search_results


print("------------------------------------------------------------------------------------------------------------")

query = input("\nPlease enter your question: ")

# fetching google search top web links
web_links = perform_google_search(api_key, cx, query)

# TO LOAD WEBPAGES CONCURRENTLY
# loader = WebBaseLoader(web_links)
# loader.requests_per_second = 2
# documents = loader.aload()

documents = []
for page in web_links:
    html_doc = requests.get(page['link'])
    soup = BeautifulSoup(html_doc.text, 'html.parser')
    if soup:
        # text is stripped of html tags
        text = get_content_from_url(soup)

        metadata = {
            'title': page['title'],
            'link': page['link'],
            'snippet': page['snippet']
        }

        # creating a langchain document
        document = Document(text=text, metadata=metadata, page_content=html_doc.text)

        documents.append(document)

# splitting the documents in chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
all_splits = text_splitter.split_documents(documents)

# creating an embeddings
embeddings = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs)

# storing chunks embeddings in the vector store
vectorstore = FAISS.from_documents(all_splits, embeddings)

# prompt passed to the llm with [web fetched] context [stored in vectorstore] to generate an answer to the user's
# question
prompt_template = """
Use the following pieces of context and if required your own knowledge to generate a concise and 
informative and accurate answer to the question at the end. And don't ask any follow up questions and don't write any 
unhelpful answer and unnecessary comments. Also don't make up any answers. If the context has references from an 
online forum prefer most upvoted answers. {context} 

Question: {question}
Helpful Answer:"""

prompt = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

chain = ConversationalRetrievalChain.from_llm(llm, vectorstore.as_retriever(), return_source_documents=True,
                                              combine_docs_chain_kwargs={"prompt": prompt})

chat_history = []

result = chain({"question": query, "chat_history": chat_history})

print("Answer:")
print(result['answer'])
