import os
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai

app = FastAPI()

# Enable CORS so your Chrome Extension can communicate with Render
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Gemini using an Environment Variable for security
# On Render, you will add GEMINI_API_KEY in the 'Environment' settings dashboard.
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel('gemini-2.0-flash') 

class WritingTask(BaseModel):
    text: str
    context: str

@app.post("/refine")
async def refine_text(task: WritingTask):
    # Professional prompt engineering for high-quality results
    prompt = f"""
    Context: {task.context}
    Task: Act as a professional writing assistant. Refine the following text to be 
    clear, impactful, and grammatically perfect while maintaining the user's intent.
    Text to refine: {task.text}
    """
    
    try:
        response = model.generate_content(prompt)
        return {"refined_text": response.text}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    # Render uses the $PORT environment variable automatically
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)