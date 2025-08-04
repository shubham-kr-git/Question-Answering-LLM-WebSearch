# DM_PROJECT: Large Language Model Question-Answering and Evaluation Framework

A comprehensive framework for implementing web-augmented question-answering systems and comparing the performance of multiple Large Language Models (LLMs).

## Project Overview

This project consists of two main components:

1. **LlamaQA&Eval**: Web-augmented question-answering system using Llama-2-7B
2. **LLM_comparisons**: Comparative evaluation framework for multiple LLMs using GPT-4 as an evaluator

## Project Structure

```
DM_PROJECT/
├── LlamaQA&Eval/               # Main Q&A system implementation
│   ├── llamaQA.py              # Interactive web-based Q&A system
│   ├── llamaQA_Eval.py         # Evaluation pipeline using TriviaQA
│   ├── script.py               # Additional utilities
│   ├── output.json             # TriviaQA evaluation results
│   └── trivia_qa.jsonl         # TriviaQA dataset
├── LLM_comparisons/            # Multi-LLM comparison framework
│   ├── LLMResponseGenerator/   # Response generation scripts
│   │   ├── gpt_qa_response_generator.py    # GPT-3.5 response generator
│   │   ├── llama_qa_response_generator.py  # Llama-7B response generator
│   │   ├── WebGLM_qa_response_generator.py # WebGLM-2B response generator
│   │   ├── naturalQuestion.json            # Subjective questions dataset
│   │   └── generated_responses/            # Generated response files
│   └── LLMResponseEvaluations/ # Evaluation and analysis
│       ├── llm_evaluator.py    # GPT-4 based evaluation script
│       ├── llm_comparison.py   # Statistical analysis and visualization
│       ├── Dataframe.csv       # Processed evaluation data
│       ├── Plot.png            # Performance visualization
│       └── eval_results_*.json # Evaluation results for each model
├── requirement.txt             # Project dependencies
└── README.md                   # This file
```

## Features

### LlamaQA System
- **Web-Augmented Retrieval**: Integrates Google Search API for real-time web information
- **Document Processing**: Automatic web scraping and document chunking
- **Vector Store**: FAISS-based similarity search for relevant context retrieval
- **LLM Integration**: Llama-2-7B model with 4-bit quantization for efficient inference
- **Evaluation Pipeline**: Automated evaluation using TriviaQA dataset

### LLM Comparison Framework
- **Multi-Model Support**: GPT-3.5, Llama-7B, and WebGLM-2B
- **Subjective Question Evaluation**: 265 carefully curated subjective questions
- **GPT-4 Judge**: Automated scoring using GPT-4 as an evaluator (0-10 scale)
- **Statistical Analysis**: Comprehensive performance metrics and visualizations
- **Response Generation**: Standardized response generation across all models

## Requirements

Install dependencies using:
```bash
pip install -r requirement.txt
```

### Key Dependencies
- **LangChain**: Framework for LLM applications
- **Transformers**: Hugging Face model implementations
- **FAISS**: Vector similarity search
- **OpenAI**: GPT model access
- **PyTorch**: Deep learning framework
- **Beautiful Soup**: Web scraping
- **Pandas/Matplotlib**: Data analysis and visualization

## Setup Instructions

### 1. API Keys Configuration

Before running the scripts, configure the following API keys:

**For LlamaQA System:**
```python
# In llamaQA.py and llamaQA_Eval.py
api_key = 'YOUR_GOOGLE_SEARCH_API_KEY'
cx = 'YOUR_GOOGLE_SEARCH_CX_KEY'
access_token = "YOUR_HUGGINGFACE_ACCESS_TOKEN"
os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"
```

**For LLM Comparisons:**
```python
# In response generators and evaluators
os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"
```

### 2. Hardware Requirements

- **GPU**: CUDA-compatible GPU recommended (for Llama-2-7B)
- **Memory**: Minimum 16GB RAM, 8GB+ VRAM for optimal performance
- **Storage**: At least 20GB free space for models and datasets

## Usage

### Interactive Q&A System

Run the interactive question-answering system:
```bash
cd LlamaQA&Eval/
python llamaQA.py
```

The system will:
1. Prompt for your question
2. Perform Google search for relevant web content
3. Extract and process information from top 5 web results
4. Generate a comprehensive answer using Llama-2-7B

### Evaluation Pipeline

Evaluate the Q&A system on TriviaQA dataset:
```bash
cd LlamaQA&Eval/
python llamaQA_Eval.py
```

### LLM Comparison Workflow

1. **Generate Responses** (for each model):
```bash
cd LLM_comparisons/LLMResponseGenerator/
python gpt_qa_response_generator.py
python llama_qa_response_generator.py
python WebGLM_qa_response_generator.py  # Run from WebGLM main folder
```

2. **Evaluate Responses**:
```bash
cd LLM_comparisons/LLMResponseEvaluations/
python llm_evaluator.py
```

3. **Compare and Visualize**:
```bash
python llm_comparison.py
```

## Evaluation Methodology

### Question-Answering Evaluation
- **Dataset**: TriviaQA - factual questions with definitive answers
- **Evaluator**: GPT-3.5-turbo for binary correctness assessment
- **Metrics**: Accuracy, precision of factual responses

### Subjective Response Evaluation
- **Dataset**: 265 subjective questions covering various topics
- **Evaluator**: GPT-4 scoring responses on a 0-10 scale
- **Criteria**: 
  - Accuracy: Factual correctness and logical reasoning
  - Completeness: Coverage of essential aspects
  - Clarity: Coherence and understandability
  - Relevance: Direct pertinence to the question

## Key Features and Innovations

### Web-Augmented RAG
- Real-time web search integration
- Intelligent link filtering (excludes social media, PDFs)
- Content extraction from top 5 relevant sources
- Vector-based similarity retrieval

### Multi-LLM Benchmarking
- Standardized evaluation framework
- GPT-4 as a consistent judge
- Statistical analysis with visualizations
- Comprehensive performance metrics

### Efficient Model Deployment
- 4-bit quantization for Llama-2-7B
- CUDA optimization for GPU inference
- Memory-efficient document processing

## Results and Analysis

The framework generates comprehensive evaluation results including:
- Individual model performance scores
- Statistical comparisons (mean, median, accuracy)
- Visual performance charts
- Detailed response analysis

Results are saved in JSON format and visualized through matplotlib charts.

## Technical Specifications

### Models Used
- **Llama-2-7B-Chat**: Primary Q&A model with web augmentation
- **GPT-3.5-turbo**: Response generation and evaluation
- **GPT-4**: Primary evaluator for subjective assessments
- **WebGLM-2B**: Web-enhanced language model for comparison

### Embedding Models
- **sentence-transformers/all-mpnet-base-v2**: Document embeddings for retrieval

### Search Integration
- **Google Custom Search API**: Real-time web content retrieval
- **Beautiful Soup**: HTML parsing and content extraction