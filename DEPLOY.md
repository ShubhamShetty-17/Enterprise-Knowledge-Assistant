# Deploying ContextIQ (free) on Streamlit Community Cloud

1. Push the repo to GitHub (public). Check `git status` first: `.env`, `data/users.json`,
   `data/chroma_db/` and `data/raw/` must NOT be listed. `data/company/` (fictional documents) SHOULD be.
2. Add `requirements.txt` to the repo root (the file in this folder).
3. Go to share.streamlit.io, sign in with GitHub, **Create app**, choose the repo, branch `main`,
   main file `app.py`. Under **Advanced settings** choose Python 3.12 and paste the contents of
   `.streamlit/secrets.toml.example` into **Secrets** with your real `GOOGLE_API_KEY`.
4. Deploy. The first start indexes the 14 documents (about 1-2 minutes, shown as a status box).
   If the free quota interrupts it, wait a minute and refresh: it continues where it stopped.
5. Put the app URL in the README and on the resume.

Notes
- The hosted disk is temporary. After the app sleeps and wakes, it rebuilds the index and demo
  accounts by itself, so nothing has to be uploaded again.
- `CONTEXTIQ_DEMO=1` hides the admin upload panel and limits each visitor session to 40 questions
  so strangers cannot use up your free Gemini quota or change the shared documents.
- If the API key ever leaks, delete it in Google AI Studio and create a new one.
