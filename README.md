# 🤖 VilaBot

VilaBot is a friendly smart assistant that helps you get answers from your **documents** and **spreadsheets** just by asking normal questions in plain language.

Instead of opening many PDF files or building formulas in Excel, you simply type a question in the chat. VilaBot reads the right files, calculates the right numbers, and replies with a clear answer (in French) plus where the information came from.

![Version](https://img.shields.io/badge/version-2.8.1-blue?style=flat-square)
![Python](https://img.shields.io/badge/python-3.8%2B-blue?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

---

## 📸 Screenshot

The VilaBot chat screen with the sidebar showing system status, indexed documents in the Knowledge Base, and a full demo conversation combining document search, a sortable sales table, and source citations.

![VilaBot Main Chat Interface](screenshots/frontend-home.png)

---

## What Can VilaBot Do?

- **Answer questions from documents** — Upload PDF, Word (`.docx`), or text (`.txt`) files and ask about policies, guides, warranties, and more. Every answer shows which document it came from.
- **Analyze spreadsheets** — Add CSV or Excel files and ask for totals, averages, lists, or comparisons. VilaBot runs calculations on the **whole file**, not just a small sample, so the numbers are accurate.
- **Combine both at once** — Ask a question that needs both a document and a spreadsheet (for example, asking about a return policy *and* how many returns happened).
- **Remember the conversation** — Each browser session keeps its own short chat history, so you can ask follow-up questions naturally.
- **Clear your chat in one click** — Use the **Clear Chat History** button in the sidebar to start fresh anytime.

---

## How It Works (In Simple Terms)

VilaBot has two parts:

1. **The Chat Screen (Frontend)** — The web page you see and type into. Built with **Streamlit**.
2. **The Brain (Backend)** — Runs behind the scenes to read your files, understand your question, and send back the answer. Built with **FastAPI**.

When you ask a question:

```
You type a question
        │
        ▼
  Chat Screen (Frontend)
        │
        ▼
    The Brain (Backend)
        │
        ├── Question about text/policies?  ──► Searches your documents (PDF, Word, TXT)
        ├── Question about numbers/lists?  ──► Calculates from your spreadsheets (CSV, Excel)
        └── Question about both?           ──► Does both at the same time
        │
        ▼
Sends back a clear answer + sources + data table
```

---

## Quick Start

### What You Need

- **Python 3.8 or newer** installed on your computer
- An **OpenRouter API key** (only needed if you also run the backend)

### 1. Download the Project

```bash
git clone https://github.com/saada124/Rag-Analytics-Chatbot.git
cd Rag-Analytics-Chatbot
```

### 2. Run the Chat Screen (Frontend Only)

You can open and preview the chat interface by itself in two commands:

```bash
pip install -r frontend_streamlit/requirements.txt
streamlit run frontend_streamlit/app.py
```

Then open your browser at **http://localhost:8501**.

> **Note:** If you only run the frontend, the sidebar will show **Backend Disconnected**. That is normal until you start the backend server below.

### 3. Run the Brain (Backend) — Optional

If you want VilaBot to actually answer questions:

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # On Mac/Linux use: source venv/bin/activate
pip install -r requirements.txt
```

Create a file named `.env` inside the `backend/` folder and add your API key:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
MODEL_NAME=openai/gpt-4o-mini
```

Put your files in the right folders:

- **PDF files:** `backend/data/documents/pdf/`
- **Word files:** `backend/data/documents/docx/`
- **Text files:** `backend/data/documents/txt/`
- **CSV or Excel files:** `backend/data/csv/`

Load your files and start the backend:

```bash
python ingest.py
python app.py
```

The backend will run at **http://localhost:8000**, and the sidebar on the chat screen will switch to **Connected to Backend**.

---

## Usage

**About your documents:**
- *"What are the warranty terms?"*
- *"Explain the return policy."*
- *"What payment options are available?"*

**About your spreadsheets:**
- *"Show total sales by region."*
- *"List all customers who signed up in 2023."*
- *"What is the average order value?"*

**About both at the same time:**
- *"What is the return policy, and how many returns happened last month?"*

---

## Simple Settings (Optional)

Most settings work great out of the box. If you want to change them, add them to `backend/.env`:

| Setting | Default | What It Means (In Plain English) |
| --- | --- | --- |
| `MODEL_NAME` | `openai/gpt-4o-mini` | Which AI model writes the answers |
| `CHUNK_SIZE` | `1000` | How big each piece of a document is when VilaBot reads it |
| `CHUNK_OVERLAP` | `200` | How much text overlaps between two pieces so nothing gets cut off |
| `TOP_K` | `20` | How many document pieces VilaBot checks first |
| `TOP_N` | `5` | How many of the best pieces VilaBot uses to write the answer |
| `MEMORY_SIZE` | `5` | How many recent messages VilaBot remembers in the chat |

---

## Project Folders

```text
Rag-Analytics-Chatbot/
├── frontend_streamlit/   # The chat screen web app (Streamlit)
│   ├── app.py            # Main frontend code
│   └── requirements.txt  # Packages needed for the frontend
├── backend/              # The brain that searches files & runs calculations
│   ├── app.py            # Starts the backend server
│   ├── config.py         # Settings and folder paths
│   ├── ingest.py         # Reads and saves your documents and spreadsheets
│   ├── rag.py            # Searches your documents for answers
│   ├── analytics.py      # Calculates numbers from your spreadsheets
│   ├── router.py         # Decides whether to check documents, spreadsheets, or both
│   ├── session.py        # Keeps each user's chat history separate
│   ├── models.py         # Loads the AI helper models
│   └── data/             # Where you put your PDF, Word, TXT, and CSV files
├── screenshots/          # Screenshots shown in this README
└── README.md             # This guide
```

---

## Backend Endpoints (For Developers)

If you want to connect another app to the backend:

| Action | Address | What It Does |
| --- | --- | --- |
| `GET` | `/health` | Checks if the backend is running and counts indexed documents |
| `POST` | `/chat` | Sends a user message and gets back an answer |
| `POST` | `/ingest` | Re-reads all documents and spreadsheets in the `data/` folder |
| `POST` | `/clear-memory` | Clears the current chat history |

---

## Latest Changes

What's new in **v2.8.1**:

### Better Accuracy & Answers
- **Full spreadsheet calculations** — Numbers are now calculated using the **entire spreadsheet**, not just a small 5-row preview.
- **No made-up numbers** — Answers only use real numbers found in your documents or calculated from your spreadsheets.
- **Clearer replies** — Multi-part questions come back with a bold title, bullet points for each item, and a clean results table.
- **Better CSV support** — Automatically detects column separators (`,`, `;`, tab, `|`) and handles European decimal commas.

### Safer & More Stable
- **Safe spreadsheet calculations** — Any code the AI creates to analyze your data is checked first so it cannot touch system files or run unsafe commands.
- **Private chat memory per session** — Each browser session keeps its own separate chat history using cookies.
- **Cleaner server reloads** — Development mode ignores data, cache, and database files so heavy models only load once.

### Easier to Use & Faster
- **Better logs** — Uses clean, timestamped log messages instead of plain print statements.
- **Faster startup** — Dates are read faster without slow guessing or extra warnings.

> **Tip:** After updating, run `python ingest.py` (or `POST /ingest`) so your spreadsheet summaries are rebuilt cleanly.

---

## Roadmap

### Coming Soon (Short-Term)
- [x] Separate chat memory for each browser session *(v2.8.0)*
- [ ] User login (accounts / API keys)
- [ ] Time and row limits for spreadsheet calculations
- [ ] Upload documents directly from the chat screen
- [ ] Charts and graphs for spreadsheet answers
- [ ] Request limits to protect the server
- [ ] Docker setup and automated testing/deployment

### Next Up (Medium-Term)
- [ ] Combined keyword and meaning-based search
- [ ] Document version history
- [ ] Live streaming answers (text appears as it is written)
- [ ] User feedback to improve answer quality
- [ ] Connections to other tools (webhooks)

### Future Ideas (Long-Term)
- [ ] Support for images, audio, and video
- [ ] More advanced document search methods
- [ ] Custom AI model tuning for specific topics
- [ ] Scaling to handle many users at once
- [ ] Plugin system for extra features

---

## Quick Troubleshooting

- **Sidebar says `Backend Disconnected`** — Make sure the backend server is running at `http://127.0.0.1:8000` (or set the `API_URL` environment variable to point to the right address).
- **Updated files don't show up in answers** — Run `python ingest.py` inside `backend/` after adding or changing documents or spreadsheets.
- **Safety note** — When VilaBot calculates numbers from a spreadsheet, the code it creates is checked first so it cannot access your system files or run unsafe commands.

---

## License

This project is open source under the **MIT License**. See the [LICENSE](LICENSE) file for details.

## Feedback & Issues

Found a bug or have an idea to make VilaBot better? Open an issue or submit a pull request on GitHub!

---

<div align="center">

Made with ❤️ · **VilaBot v2.8.1**

</div>
