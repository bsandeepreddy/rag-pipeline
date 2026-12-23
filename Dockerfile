FROM python:3.12-slim

# unstructured needs these system libs for PDF/DOCX/image-based parsing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 poppler-utils tesseract-ocr libreoffice \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# `unstructured`'s HTML/Markdown partitioners use NLTK for sentence/POS
# tagging during title-vs-narrative-text classification, and NLTK fetches
# this data from GitHub on first use if it isn't already present. Baking it
# into the image here means ingestion doesn't need outbound internet access
# to NLTK's data repo at runtime -- only this build step does.
RUN python -c "import nltk; nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"

COPY app/ app/
COPY sample_docs/ sample_docs/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
