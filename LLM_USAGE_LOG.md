# LLM Usage Log

Running record for the report's "LLM Usage Disclosure" section.
The exam permits LLM use only for coding, debugging and environment setup;
results and the scientific interpretation in the report are my own.

| Date | Tool | Purpose | Prompt (summary) | How the output was used |
|---|---|---|---|---|
| 2026-12-02 | Claude (Anthropic) | Understanding the assignment | Asked for a summary of the exam PDF's requirements | Read as an overview; requirements checked against the PDF |
| 2026-12-02 | Claude (Anthropic) | Dataset options | Asked for candidate datasets with pros/cons | Final choice (Bank Marketing, California Housing) made by me |
| 2026-12-02 | Claude (Anthropic) | Environment setup / coding | Asked for project structure, download script, requirements | Files reviewed and run by me: `src/*.py`, `requirements.txt`, `README.md` |
| 2026-12-05 | Claude (Anthropic) | Coding | Asked for the Q1 notebook: audit code, split code, preprocessing pipeline, leakage-demo code, protocol diagram | Code reviewed and run by me; interpretation cells written by me |
| 2026-12-05 | Claude (Anthropic) | Explanations | Asked for a step-by-step explanation (in Turkish) of the Q1 notebook, its terms and outputs | Used to understand the results; interpretation written by me |
| 2026-12-07 | Claude (Anthropic) | Coding | Asked for the Q2-Q5 notebooks and shared modules (`src/models.py`, `src/evaluation.py`) | Code reviewed and run by me; interpretation cells written by me |
| 2026-12-07 | Claude (Anthropic) | Report formatting | Asked for a LaTeX skeleton (section structure, figure/table includes, configuration tables) | All discussion/interpretation text written by me |
| 2026-12-07 | Claude (Anthropic) | Debugging / checking | Asked to check all results for errors or unexpected findings; it fixed the error-example ranking in Q2e and added a grid-boundary check notebook | Fixes reviewed and re-run by me |
| 2026-12-07 | Claude (Anthropic) | Explanations | Asked for Turkish explanation notes of the Q1-Q5 outputs and terminology (kept outside the submission) | Used only to understand the results; all report text written by me |
| 2026-12-08 | Gemini (Google), Claude (Anthropic) | Language and consistency check | Asked to point out grammar errors, unclear wording, missing context and factual inconsistencies in my own report draft | Issues were only listed; all corrections and additions were written by me |
| 2026-12-08 | Gemini (Google) | LaTeX formatting | Asked to convert numbers, variable names and symbols in my handwritten text into LaTeX markup (math mode, monospaced variable names, escaped special characters) | Wording and content unchanged; the formatted text was checked by me |
