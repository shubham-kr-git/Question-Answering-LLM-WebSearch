import json

with open("trivia_qa.jsonl", "r", encoding="utf-8") as f:
    lines = f.readlines()

triviaqa = []


for line in lines:

    obj = json.loads(line)

    question = obj["question"]
    answer = obj["answer"]

    answer = ", ".join(answer)

    triviaqa_dict = {"query": question, "answer": answer}

    triviaqa.append(triviaqa_dict)

with open("output.json", "w", encoding="utf-8") as f:
    # Dump the triviaqa list as a json object with ensure_ascii=False
    json.dump(triviaqa, f, ensure_ascii=False, indent=4)


print("The output.json file has been created successfully.")
