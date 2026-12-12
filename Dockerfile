FROM python:3.14-slim
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    USE_AGENT=true \
    STORAGE_PATH=storage_demo \
    PORT=7860
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user src/ src/
COPY --chown=user build_index.py .
COPY --chown=user demo_docs/ demo_docs/
RUN python build_index.py

EXPOSE 7860
CMD ["python", "-m", "src.kh_server"]