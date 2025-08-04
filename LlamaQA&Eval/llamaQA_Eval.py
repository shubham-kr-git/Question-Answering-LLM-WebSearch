import os
import torch
from langchain.vectorstores import FAISS
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain.docstore import InMemoryDocstore
from langchain.embeddings import HuggingFaceEmbeddings

from langchain import HuggingFacePipeline
from langchain import PromptTemplate, LLMChain

from torch import cuda, bfloat16
import transformers
from langchain.schema import Document
import requests
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from transformers import pipeline
from langchain.evaluation.qa import QAEvalChain
from langchain.prompts.prompt import PromptTemplate
import json
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI

access_token = "HUGGING FACE ACCESS TOKEN"
model_id = 'meta-llama/Llama-2-7b-chat-hf'
cx = 'GOOGLE SEARCH CX KEY'
api_key = 'GOOGLE SEARCH API KEY'
model_name = "sentence-transformers/all-mpnet-base-v2"
model_kwargs = {"device": "cuda"}
device = f'cuda:{cuda.current_device()}' if cuda.is_available() else 'cpu'

# for evaluation
os.environ["OPENAI_API_KEY"] = "OPENAI API KEY"
llm_model = "gpt-3.5-turbo"

# set quantization configuration to load large model with less GPU memory
# this requires the `bitsandbytes` library
bnb_config = transformers.BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=bfloat16
)

# begin initializing HF items, you need an access token
hf_auth = '<add your access token here>'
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
        #print("\nReferences:")
        count = 0
        for idx, item in enumerate(all_results, start=1):
            title = item.get('title', 'N/A')
            link = item.get('link', 'N/A')
            snippet = item.get('snippet', 'N/A')

            # ignoring if a link from the banned list
            if any(domain in link for domain in banned_links):
                continue

            count += 1
            #print(f"{count}. Title: {title}\n   Link: {link}\n   Snippet: {snippet}\n")
            search_results.append({'title': title, 'link': link, 'snippet': snippet})

            # Only taking out 5 links, searched for 10 to compensate for the banned links
            if count == 5:
                break

    return search_results


def pipelineQA(query):
    web_links = perform_google_search(api_key, cx, query)
    documents = createDocs(web_links)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
    all_splits = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs)

    flag = 0
    vectorstore = []

    if flag == 0:
        # creating a new vectorstore and then storing the docs in it
        vectorstore = FAISS.from_documents(all_splits, embeddings)
        flag = 1
    else:
        # Adding docs to existing vectorstore
        # not required, always goes in the if condition
        vectorstore.add_documents(all_splits)

    chain = ConversationalRetrievalChain.from_llm(llm, vectorstore.as_retriever(), return_source_documents=True,
                                                  combine_docs_chain_kwargs={"prompt": prompt})
    # Run the chain to get the result
    chat_history = []
    result = chain({"question": user_input, "chat_history": chat_history})
    return result


# returning langchain docs created from webpages soup
def createDocs(web_links):
    documents = []

    for page in web_links:
        html_doc = requests.get(page['link'])
        soup = BeautifulSoup(html_doc.text, 'html.parser')

        if soup:
            text = get_content_from_url(soup)

            metadata = {
                'title': page['title'],
                'link': page['link'],
                'snippet': page['snippet']
            }

            document = Document(text=text, metadata=metadata, page_content=html_doc.text)

            documents.append(document)
    return documents


prompt_template = """Use the following pieces of context and if required your own knowledge to generate a concise and informative and accurate
 answer to the question at the end. And don't ask any follow up questions and don't write any unhelpful answer and unnecessary comments.
 Also don't make up any answers.
If the context has references from an online forum like quora or reddit prefer most upvoted answers.
{context}

Question: {question}
Helpful Answer:"""

prompt = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

# SET NO OF QUERIES TO EVALUATE FROM TRIVIA-QA OR ANY OTHER DATASET
num_of_queries = 10
dataset_file = 'output.json'   #triviaQA
with open(dataset_file, 'r', encoding='utf-8') as f:
    data = json.load(f)
    data = data[:num_of_queries]

results = []
chat_history = []

# ALTERNATIVE PROMPT COULD BE USED WITH OPENAI FOR EVALUATION
# prompt_template_eval = """Question: {question}
# Answer: {answer}
# Result: {result}
#
# Grade:
#
# Please grade the result based on the question and the answer (a answer is any of the comma separated answers) on a
# scale of 0 to 5, where 0 means the result is completely wrong or irrelevant, and 5 means the result is completely
# correct and comprehensive.
#
# Consider the following criteria when grading the result:
#
# - Accuracy: Does the answer match the facts and the logic of the question and the real_answer?
# - Completeness: Does the answer cover all the aspects and details of the question and the real_answer?
# - Clarity: Is the answer easy to understand and well-written?
# - Relevance: Is the answer related to the question and not off-topic or redundant?
#
# Grade:
# """


# SIMPLIFIED PROMPT TO EVALUATE THE ANSWERS USING LLAMA INSTEAD OF OPENAI
# template = """
# Comment on the similarity between the
# answer_two and answer_one. If they are similar, comment TRUE else FALSE. Don't respond with anything else.
#
# answer_one: {answer}
# answer_two: {result}
# comment:
# """

# PROMPT FOR EVALUATION
_PROMPT_TEMPLATE = """
You are given a question, the student's answer, and a list of acceptable variations of the true answer,
 and are asked to grade the student answer as either CORRECT or INCORRECT. Don't add any unnecessary spaces at the end.

Example Format:
QUESTION: question here
STUDENT ANSWER: student's answer here
TRUE ANSWER: list of acceptable variations of the true answer here
GRADE: CORRECT or INCORRECT here

Grade the student answers based ONLY on their factual accuracy. Ignore differences in punctuation and phrasing between the student answer and true answer. 
It is OK if the student answer contains more information than the true answer, as long as it does not contain any conflicting statements. Begin! 

QUESTION: {query}
STUDENT ANSWER: {result}
TRUE ANSWER: {answer}
GRADE:
"""

PROMPT = PromptTemplate(input_variables=["query", "answer", "result"], template=_PROMPT_TEMPLATE)

count = 0
for item in data:
    print("Starting iteration ", count)

    user_input = item['query']
    answer = item['answer']

    # HARDCODED [wrong] RESULTS FROM 14 and 34 since was getting errors for these
    if count == 14:
        results.append({'query': user_input, 'answer': answer, 'result': 'why did chicken cross the road'})
        count += 1
        continue
    if count == 34:
        results.append({'query': user_input, 'answer': answer, 'result': 'To inventor Albert Einstein'})
        count += 1
        continue
    result = pipelineQA(user_input)

    results.append({'query': user_input, 'answer': answer, 'result': result['answer']})
    chat_history = []
    count += 1

print(results)

gpt = ChatOpenAI(temperature=0, model=llm_model)

print("\nCalling QAEvalChain")
eval_chain = QAEvalChain.from_llm(gpt, prompt=PROMPT)  # prompt_template=prompt_template_eval)
print("\nCalling eval_chain")
graded_outputs = eval_chain.evaluate(data, results, question_key="query", answer_key="answer", prediction_key="result")
# graded_outputs = eval_chain.evaluate(data, results, answer_key="answer", prediction_key="result")

count_correct = 0
count_incorrect = 0
count_extra = 0
pairs = []

for i, eg in enumerate(data):
    # print(graded_outputs[i]['results'])
    if 'INCORRECT' in graded_outputs[i]['results']:
        count_incorrect += 1
    elif 'CORRECT' in graded_outputs[i]['results']:
        count_correct += 1
    else:
        count_extra += 1
    pairs.append([results[i]['query'], results[i]['answer'], results[i]['result'], graded_outputs[i]['results']])

print("\nPairs: ")
for pair in pairs:
    print("Query: ", pair[0])
    print("Real answer: ", pair[1])
    print("Predicted Answer: ", pair[2])
    print("Predicted Grade: ", pair[3])
    print("\n")

print("Total queries: ", num_of_queries)
print("No corrects: ", count_correct)
print("No incorrects: ", count_incorrect)
print("No extras: ", count_extra)
print("Accuracy: ", (count_correct / num_of_queries) * 100)
