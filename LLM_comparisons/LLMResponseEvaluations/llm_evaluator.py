from langchain.chat_models import ChatOpenAI
import os
from langchain.chains import LLMChain
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate

import json

no_query = 5
json_file_name = 'WebGLM_NaturalLangAns.json'
with open(json_file_name, 'r', encoding='utf-8') as f:
    data = json.load(f)
    first_5 = data[:]
    data = first_5

os.environ["OPENAI_API_KEY"] = "ENTER YOUR OPENAI API KEY"
# llm_model = "gpt-3.5-turbo"
llm_model = 'gpt-4-1106-preview'  # to evaluate

llm = ChatOpenAI(temperature=0.0, model=llm_model)
# template = """Question: {question}
#
# Answer: Let's think step by step."""

_PROMPT_TEMPLATE = """
Let's think step by step.
Grade the following subjective answer strictly on a scale of 0 to 10 based on how well it meets the criteria listed below, 
where:
- A grade of 0 indicates the answer is completely wrong or irrelevant.
- A grade of 10 indicates the answer is completely correct and comprehensive.

Consider only the following criteria when assigning the grade:
- Accuracy: The answer must reflect the true facts and logical interpretation of the question.
- Completeness: The answer must touch upon all essential aspects and details pertinent to the question.
- Clarity: The answer should be easy to understand and expressed in a coherent manner.
- Relevance: The answer should pertain directly to the question without veering off-topic or including superfluous information.

Only provide a single numerical grade number as your response after considering the answer in light of the question posed; 
do not include any explanations or justifications for the grade.

You response MUST only be a single grade number like: "5" and not like "Grade: 5" 

Question: {question}
Answer: {answer}
Grade:
"""

prompt = PromptTemplate(template=_PROMPT_TEMPLATE, input_variables=["question", "answer"])
llm_chain = LLMChain(prompt=prompt, llm=llm)

count = 0
results = []
avg_score = 0
running_score_total = 0
for item in data:
    print("Starting iteration ", count)

    question = item['query']
    answer = item['answer']

    # if count == 7:
    #     count += 1
    #     continue

    score = llm_chain.run({'question': question, 'answer': answer})
    print(score)
    running_score_total = running_score_total + int(score)
    print(running_score_total)

    dictionary = {"query": question, "answer": answer, "score": score}
    json_object = json.dumps(dictionary, indent=4)
    with open("eval_results_webGLM.json", "a") as outfile:
        outfile.write(json_object)
        outfile.write(",\n")

    print("Question: ", question)
    print("Answer: ", answer)
    print("Score: ", score)
    print("Running Average Score: ", running_score_total/(count+1) )
    print("\n")

    # result = llm(prompt=user_input)
    # result = chain({"question": user_input, "chat_history": chat_history})

    #results.append({'query': question, 'result': result})
    count += 1

print("\nFinal Average: ", running_score_total/count)
