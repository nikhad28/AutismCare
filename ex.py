import os
from dotenv import load_dotenv
load_dotenv()

print(os.getenv('GOOGLE_API_KEY'))  # Should show your key
print(os.getenv('GEMINI_MODEL'))     # Should show gemini-1.5-flash