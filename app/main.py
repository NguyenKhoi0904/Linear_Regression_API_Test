from fastapi import FastAPI

from app.routers.predict import router

app = FastAPI(
    title="Linear Regression API"
)
    
@app.get("/")
def home():
    return {
        "message" : "Linear Regression is running"
    }

app.include_router(router)
