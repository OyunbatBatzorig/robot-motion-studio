# UI-only demo image for Hugging Face Spaces: this packages the web app exactly as it runs for
# real, but the sibling projects it normally shells out to (Isaac Lab, MuJoCo, GVHMR/GMR) are not
# installed here, so pages render and the UI is fully browsable, while any action that starts a
# real job (train, robustness test, MuJoCo render, deploy package) will show this app's own
# existing "something went wrong" error state instead of actually running. See README.md.
FROM python:3.11-slim

WORKDIR /app

# ffmpeg/ffprobe are called directly (not through a conda env) for thumbnails, clip previews, and
# duration/codec probing on every uploaded recording -- cheap to install and needed even for just
# browsing the Upload/Report pages with a real video, unlike the heavier sim/training stack.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY static/ static/
COPY templates/ templates/

# Hugging Face Spaces (Docker SDK) expects the app to listen on 7860.
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
