# Policy → JSON → Profile Matcher (Upgraded)

Upgraded Streamlit app that:
- Extracts structured rules from policy text (TXT / PDF).
- Allows loading multiple policies and comparing them (TF-IDF similarity).
- Runs heuristic + semantic matching of user profiles vs policy rules.
- Shows heatmaps, RMSE between heuristic and semantic scores, and downloadable JSON.

## Quick Start (macOS — M1)

1. Clone or create project folder and save files as in the structure.
2. Create & activate virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
