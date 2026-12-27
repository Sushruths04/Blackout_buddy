<img src="docs/media/header.webp" width="100%" alt="Blackout Buddy. First-aid and emergency help that works offline.">

**When the power goes, so does the search bar.** Blackout Buddy keeps short, sourced emergency cards on your own computer, so help is there without a signal.

> It gives general first-aid information. It does not replace a doctor or emergency services. If you can call for help, call first.

[Try it](#try-it)

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="1. Ask: Choose or describe the emergency. 2. Find: It searches a guide stored on your device. 3. Show: A card with its source appears right away. 4. Explain: A small local model can add detail.">

## Why it is built this way

- **The card comes first.** It appears at once, without waiting for an AI model.
- **Nothing leaves your computer.** There is no cloud service behind it.
- **It still works when the model does not.** The guide alone is a full way to use it.

The cards link to their sources but still need a medical review before real use.

## Try it

```bash
git clone https://github.com/Sushruths04/Blackout_buddy.git
cd Blackout_buddy
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860. On Windows, activate with `.venv\Scripts\activate`. To add a local model, see [MODELS.md](MODELS.md).

---

Built for the Build Small Hackathon, June 2026. Code: Apache-2.0. [Other licences](THIRD_PARTY_NOTICES.md)

<sub><a href="docs/README_previous.md">Earlier version of this page</a></sub>
