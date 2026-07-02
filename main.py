import uvicorn

if __name__ == "__main__":
    uvicorn.run("app:api", host="localhost", port=5000, reload=True)