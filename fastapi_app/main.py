from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi_app.routers import chat, facilities

app = FastAPI(title="Food Safety AI")

# ✅ Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Register routers
app.include_router(chat.router)
app.include_router(facilities.router)

@app.get("/")
async def root():
    return {"message": "API is running"}
