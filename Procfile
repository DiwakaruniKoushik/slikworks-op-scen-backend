web: bash -c "Xvfb :99 -screen 0 1280x720x24 & export DISPLAY=:99 && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-5005}"
worker: bash -c "Xvfb :99 -screen 0 1280x720x24 & export DISPLAY=:99 && celery -A app.tasks.generation_tasks worker --loglevel=info --concurrency=4"
