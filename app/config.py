"""
Configuration — environment variables and paths.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
REPO_DIR = ROOT / "repo_snapshot"
RESULTS_PATH = DATA_DIR / "eval_results.json"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL")
TOKEN = os.getenv("GITHUB_TOKEN")

USE_ADO = True
ADO_ORG = os.getenv("ADO_ORG", "")
ADO_PROJECT = os.getenv("ADO_PROJECT", "")
ADO_PAT = os.getenv("ADO_PAT", "")

# Agent model
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
# Judge model
judge_model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
# model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
