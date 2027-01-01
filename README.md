# DeepSeek Prompt Studio

A Streamlit-based DeepSeek chat and prompt management app. Beyond basic streaming chat, it provides long-term memory updates (System Prompt refresh), context control, a chat trash bin, prompt templates, note review, and Markdown export. Data can be stored locally with SQLite or in PostgreSQL (for example, Neon).

## Features

- **Streaming chat**: Real-time responses via the DeepSeek OpenAI-compatible API.
- **Model switching**: Built-in support for `deepseek-flash` and `deepseek-v4-pro`, with UI features enabled according to each model's capabilities.
- **Deep thinking**: Optional thinking mode that displays the reasoning process and elapsed thinking time.
- **Reply style**: Toggle between concise and detailed reply styles from the input area.
- **Image input**: When the selected model supports vision, images can be attached to a question (up to 4 images, 10 MB each).
- **System Prompt management**:
  - Editable before the first turn of a conversation, or apply a reusable template.
  - Locked after the first turn to keep the conversation consistent.
  - **Refresh chat** generates a rewritten System Prompt draft from the current prompt and in-context turns; the draft is applied only after confirmation.
- **Context control**:
  - Remove individual turns from context or truncate from a specific turn onward.
  - **Edit message**: removes that turn and all later turns from context and puts the same message back into the input area as an editable draft; submitting regenerates the reply.
  - Removed turns stay visible in the conversation but are greyed out and can be restored to context.
  - Truncated turns can be undone before submitting a new question.
- **Chat management**:
  - Create, rename, and delete chats.
  - Trash bin supports restore and permanent deletion.
  - Chats unused for more than 7 days are automatically moved to trash.
- **Prompt templates**: Save, apply, and manage reusable System Prompt templates.
- **Notes**:
  - Save assistant replies as notes with tags and search.
  - Random review mode with review count tracking.
  - Export notes as Markdown.
- **Token usage estimate**: Shows total/in-context turn counts, estimated character count, and last response token/cache usage.
- **Access gate**: When `APP_PASSWORD` is set, users must enter it before accessing the app.
- **Persistent storage**: Uses SQLite by default and supports PostgreSQL. Tables and missing columns are created/migrated automatically on startup.

## Tech Stack

- Python 3.10+
- Streamlit
- OpenAI Python SDK (connected to the DeepSeek API)
- SQLAlchemy 2.x
- psycopg 3 (PostgreSQL driver)
- python-dotenv
- certifi

## Project Structure

```text
normalChatbot/
├── main.py             # Streamlit UI and entry point
├── db.py               # SQLAlchemy models, engine/session, migrations
├── services.py         # build_messages, summary validation, cache and note logic
├── tests/
│   └── test_services.py # pytest service tests
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable example
├── uploads/            # Uploaded images directory (created at runtime)
├── prompt_studio.db    # Default SQLite database (created at runtime)
├── pyproject.toml      # ruff / mypy configuration
└── README.md
```

## Quick Start

### 1. Install Dependencies

Create a virtual environment first:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root (or use Streamlit Secrets, described below):

```dotenv
# Required: DeepSeek API key
DEEPSEEK_API_KEY=your_deepseek_api_key

# Optional: access password shown before entering the app; leave empty to disable
APP_PASSWORD=your_app_password

# Optional: database connection string; defaults to prompt_studio.db in the project directory
# DATABASE_URL=postgresql+psycopg://user:password@host/dbname?sslmode=require

# Optional: API endpoint and default model (read from environment variables / .env)
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

### 3. Run the App

```bash
streamlit run main.py
```

Open the URL shown in the terminal to use the app.

## Configuration

| Variable | Required | Description |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | Yes | DeepSeek API key. Read from Streamlit Secrets first, then environment variables / `.env`. |
| `APP_PASSWORD` | No | When set, an access password is required before entering the app. |
| `DATABASE_URL` | No | Database connection string. Defaults to `sqlite:///<project-dir>/prompt_studio.db`. |
| `DEEPSEEK_BASE_URL` | No | API base URL. Defaults to `https://api.deepseek.com`. |
| `DEEPSEEK_MODEL` | No | Default model. Defaults to `deepseek-flash`. Falls back to the first supported model if unsupported. |

### Streamlit Cloud Secrets

When deploying to Streamlit Cloud, set the following in **App → Settings → Secrets** (TOML format):

```toml
DEEPSEEK_API_KEY = "your_deepseek_api_key"
APP_PASSWORD = "your_app_password"
DATABASE_URL = "postgresql+psycopg://user:password@host/dbname?sslmode=require"
```

Save and reboot the app. Never commit real keys or passwords to Git; `.env` is already ignored by `.gitignore`.

## Database Configuration

### SQLite (Default)

If `DATABASE_URL` is not set, `prompt_studio.db` is created automatically in the project directory. This is the simplest option for local use and quick trials.

### PostgreSQL / Neon

You can use PostgreSQL, such as a connection string from Neon. The app automatically:

- Normalizes `postgresql://`, `postgres://`, and `postgresql+psycopg2://` to `postgresql+psycopg://`.
- Connects using psycopg 3.
- Enables `pool_pre_ping=True` to recover from idle/dropped connections after database suspension.
- Disables prepared statements for compatibility with Neon pooler transaction pooling.
- Uses the `certifi` CA bundle when `sslmode=verify-full` or `verify-ca` is set without `sslrootcert`, avoiding libpq root-certificate errors.

If you reset your Neon database password, remember to update `DATABASE_URL` in Streamlit Secrets or `.env` as well; otherwise you will see `password authentication failed`.

## Usage Notes

### System Prompt and Context

- Each chat has its own System Prompt, which is locked after the first turn.
- Clicking **Refresh chat** in the top-right corner generates a new System Prompt draft that incorporates long-term information from the in-context turns; it replaces the old prompt only after confirmation.
- Only turns currently in context are sent to the model. Removed or truncated turns remain visible in the UI but do not affect later replies.

### Image Input

- Images can only be attached when the selected model supports vision.
- Supported formats: `jpg`, `jpeg`, `png`, `webp`, `gif`.
- Uploaded images are stored in the `uploads/` directory with a content hash prefixed to the original filename.

### Notes

- Create a note from the **Note** button next to any assistant reply.
- Notes support tags, search, random review, and Markdown export.

## Troubleshooting

- **`password authentication failed`**: The database password has changed or the connection string is wrong. Update `DATABASE_URL`. URL-encode the password if it contains special characters.
- **`DEEPSEEK_API_KEY` not found**: Make sure it is set in `.env` or Streamlit Secrets, and restart the app after saving.
- **Streamlit Cloud deployment fails**: Ensure the requirements file is `requirements.txt` and the main file path is `main.py`.
- **A feature is unavailable for the selected model**: The **Model & reasoning** section in the sidebar shows the selected model's capabilities. Vision, thinking, and other features vary by model.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
