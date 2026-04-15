import logging

from fastapi import FastAPI

from app.api.routes import chat, models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(title="Debate Coach API", version="1.0.0")

app.include_router(chat.router)
app.include_router(models.router)
