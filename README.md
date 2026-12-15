# ReMatter AI

**ReMatter AI: An Agentic RAG-Based Intelligent Material Analysis and Action Recommendation System**

## Overview
ReMatter AI helps users analyze everyday objects, materials, and substances (plastics, wood, paper, glass, metal, rubber, textiles, electronics, batteries, and hazardous household items) and provides safe, sustainable action plans.

It combines:
- **Local TF-IDF + Cosine Similarity RAG** (`rag.py` + `knowledge_base.txt`)
- **Six Specialized Tools & Safety Guardrails** (`tools.py`)
- **Two-Mode Tool-Calling Agent** (`agent.py`)
- **Responsive Green-Themed Streamlit UI** (`app.py`)

## Operating Modes
1. **Automatic Agent Mode**: Analyzes the item, condition, and user goal, retrieves RAG knowledge, asks clarification questions when input is ambiguous, selects and executes the best tool (via Groq tool calling with deterministic fallback), and synthesizes a grounded action plan.
2. **Manual Tool Selection Mode**: Executes the user-selected tool (`Repair`, `Reuse`, `Recycle`, `Upcycle`, `Disposal`, or `Safety Check`) using the same RAG engine, while enforcing safety restrictions that override unsafe requests.

## Project Structure
```text
ReMatter_AI/
├── app.py              # Streamlit web application UI
├── agent.py            # Automatic & Manual mode agent orchestration
├── rag.py              # TF-IDF + Cosine Similarity RAG retriever
├── tools.py            # 6 specialized tools & safety override rules
├── knowledge_base.txt  # Curated material, recycling, and hazard knowledge base
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template (GROQ_API_KEY)
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation
```

## Setup & Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Configure Groq API key for LLM-powered tool calling and answer synthesis:
   ```bash
   cp .env.example .env
   # Add your GROQ_API_KEY in .env (or enter it in the sidebar LLM Settings)
   ```
   *Note: If no Groq API key is provided, ReMatter AI still runs cleanly using deterministic RAG-grounded tool execution and safety rules.*
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
