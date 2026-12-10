# Install the project dependencies with:
# python -m pip install -r requirements.txt

from dotenv import load_dotenv
from openai import OpenAI


if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()
    print("Setup complete.")
