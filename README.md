
# 📚 GenAI Document Q&A Assistant Using RAG

### Developed by Divi Dedipya

<p align="center">
  <b>A Generative AI-powered application for intelligent PDF question answering using Retrieval-Augmented Generation (RAG).</b>
</p>

---

## 🚀 Live Application

**Try the application here:**

[GenAI Document Q&A Assistant](https://genai-document-app.streamlit.app/)

---

## 📌 Project Overview

The GenAI Document Q&A Assistant is a Python-based application that allows users to upload PDF documents and ask questions based on their content.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate accurate, context-based responses using a Large Language Model (LLM).

It combines document processing, semantic search, vector databases, and Generative AI to provide an interactive document question-answering experience.

## ✨ Key Features

- Upload multiple PDF documents.
- Extract text from PDF files.
- Split documents into smaller text chunks.
- Generate text embeddings using Hugging Face.
- Store and retrieve document embeddings using ChromaDB.
- Retrieve relevant information using semantic search.
- Generate AI-powered answers using the Groq API.
- Display source document names and page numbers.
- Interactive chat interface built with Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | User interface |
| LangChain | RAG pipeline development |
| Hugging Face | Text embeddings |
| Sentence Transformers | Semantic text representation |
| ChromaDB | Vector database |
| Groq API | Large Language Model integration |
| PyPDF | PDF text extraction |

## ⚙️ How It Works

1. **Document Upload:** Users upload one or more PDF documents.
2. **Text Extraction:** Text is extracted from the uploaded PDFs.
3. **Text Chunking:** Extracted text is divided into smaller chunks.
4. **Embedding Generation:** Hugging Face generates vector embeddings.
5. **Vector Storage:** Embeddings are stored in ChromaDB.
6. **Information Retrieval:** Relevant chunks are retrieved based on the user's question.
7. **Answer Generation:** Groq LLM generates responses using the retrieved context.
8. **Source Display:** Relevant document names and page numbers are displayed.

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd GenAI-Document-QA
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Groq API Key

Create a `.env` file in the project directory and add:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/

### 7. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

http://localhost:8501

## 📂 Project Structure

```text
GenAI-Document-QA/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .env
```

**Note:** The `.env` file is for local configuration only and should never be uploaded to GitHub.

## 🎯 Key Learnings

- Understanding Retrieval-Augmented Generation (RAG).
- Working with Large Language Models.
- Implementing semantic search using vector embeddings.
- Processing and extracting information from PDF documents.
- Integrating LangChain with Groq API.
- Working with ChromaDB for vector storage.
- Building interactive GenAI applications using Streamlit.

## 🔮 Future Enhancements

- Support for additional document formats.
- Improved document retrieval and ranking.
- Conversation memory.
- Document summarization.
- Enhanced response evaluation.

---

## 👩‍💻 Author

**Divi Dedipya**

Artificial Intelligence and Data Science Graduate

