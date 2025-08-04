import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


json_file_list = ['eval_results_gpt.json', 'eval_results_llama.json', 'eval_results_webGLM.json']

llm_answers_list = []
llm_dict_list = []
for json_file in json_file_list:
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    llm_dict = {}
    for item in data:
        llm_dict[item['query']] = item['score']

    llm_dict_list.append(llm_dict)

for llm_dict in llm_dict_list:
    print(len(llm_dict.keys()))
    # print(llm_dict)

d1 = llm_dict_list[0]
d2 = llm_dict_list[1]
d3 = llm_dict_list[2]

gp = []
index = 1
for key in d1.keys():
    if int(d2[key]) != -1:
        gp.append([index, key, int(d1[key])/10, int(d2[key])/10, int(d3[key])/10])
    index += 1

correct_count_gpt = 0
correct_count_llama = 0
correct_count_webGLM = 0

for i in gp:
    if i[2] >= 0.5:
        correct_count_gpt += 1
    if i[3] >= 0.5:
        correct_count_llama += 1
    if i[4] >= 0.5:
        correct_count_webGLM += 1

print(len(gp))
# print(gp)

a = pd.DataFrame(gp, columns=['index', 'question', 'gpt', 'llama', 'glm'])

print(a)

# Sample data
# data = {
#     'Question': ['What is the capital of France?', 'Who wrote Hamlet?', 'How does photosynthesis work?',
#                  'What is the largest mammal on Earth?', 'Who discovered penicillin?',
#                  'What is the formula for water?'],
#     'LLM_Model_1': [0.75, 0.82, 0.68, 0.91, 0.87, 0.78],
#     'LLM_Model_2': [0.88, 0.76, 0.91, 0.79, 0.92, 0.85],
#     'LLM_Model_3': [0.92, 0.79, 0.85, 0.88, 0.81, 0.93],
# }

# Create DataFrame
df = pd.DataFrame(gp, columns=['index', 'question', 'gpt', 'llama', 'glm'])

print("\n")
print(f"Mean: {df['gpt'].mean()}, Median: {df['gpt'].median()}, Accuracy: {correct_count_gpt/len(gp)}")
print(f"Mean: {df['llama'].mean()}, Median: {df['llama'].median()}, Accuracy: {correct_count_llama/len(gp)}")
print(f"Mean: {df['glm'].mean()}, Median: {df['glm'].median()}, Accuracy: {correct_count_webGLM/len(gp)}")

# Plotting
plt.plot(df.index + 1, df['gpt'], color='red', label='gpt')
plt.plot(df.index + 1, df['llama'], color='green', label='llama')
plt.plot(df.index + 1, df['glm'], color='orange', label='glm')

# Adding labels and title
plt.xlabel('Question No.')
plt.ylabel('Score')
plt.title('Score awarded to each LLM per question')

# Display legend
plt.legend()

# Show the plot
plt.show()
