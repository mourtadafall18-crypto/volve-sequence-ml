# Image de l'application Streamlit (lecture des resultats). Les donnees ne sont PAS dans l'image :
# elles sont montees au lancement (licence Equinor Open Data : pas de redistribution).
FROM python:3.12-slim
WORKDIR /projet
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY app/ app/
EXPOSE 8501
ENV STREAMLIT_SERVER_HEADLESS=true
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
