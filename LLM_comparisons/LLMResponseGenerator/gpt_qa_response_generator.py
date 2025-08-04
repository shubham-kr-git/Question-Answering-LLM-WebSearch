from langchain.chat_models import ChatOpenAI
import os
from langchain.chains import LLMChain
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate

import json

no_query = 5
with open('naturalQuestion.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    first_5 = data[:]
    data = first_5

os.environ["OPENAI_API_KEY"] = "ENTER YOUR OPENAI API KEY"
llm_model = "gpt-3.5-turbo"

llm = ChatOpenAI(temperature=0.0, model=llm_model)
template = """Question: {question}

Answer: Let's think step by step."""

prompt = PromptTemplate(template=template, input_variables=["question"])
llm_chain = LLMChain(prompt=prompt, llm=llm)


count = 0
results = []
for item in data:
    print("Starting iteration ", count)

    question = item['query']
    

    result = llm_chain.run(question)
    dictionary = {"query": question,"answer":result}
    json_object = json.dumps(dictionary, indent=4)
    with open("1.json", "a") as outfile:
                        outfile.write(json_object)
                        outfile.write(",\n")
    print(result)

    #result = llm(prompt=user_input)
    # result = chain({"question": user_input, "chat_history": chat_history})

    results.append({'query': question, 'result': result})
    count += 1
