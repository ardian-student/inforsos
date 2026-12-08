# AGENTS.md

## Commands & Development Workflow
- **Project Structure**: Monorepo/Multi-app structure containing Django backend project `inforsos_scraping/`.
- **Environment**: Virtual environment located at `inforsos/`. Activate via `source inforsos/bin/activate`.
- **Django Management**: Use `python inforsos_scraping/manage.py runserver`, `python inforsos_scraping/manage.py migrate`, etc.

## Architecture & Conventions
- **Backend**: Django (Python) handling routing, database models, and inference pipelines.
- **Frontend**: Django Templates + Tailwind CSS / Bootstrap with JavaScript (Fetch API) for asynchronous interactions.
- **Models**: Fine-tuned Deep Learning / Transformer LLMs (e.g., IndoBERT for Indonesian, DistilBERT/RoBERTa for English) targeted for sentiment analysis classification (Binary: Positive/Negative based on Play Store 5-star & 1-star reviews).

## Key Constraints & PRD Summary
- **Dataset**: 40,000 balanced reviews from Google Play Store (20,000 Positive / 5-star, 20,000 Negative / 1-star).
- **Languages**: Indonesian (ID) and English (ENG).
- Refer to `inforsos_scraping/tasklist.md` for the full Product Requirement Document (PRD).
