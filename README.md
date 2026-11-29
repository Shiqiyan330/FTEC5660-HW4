# FTEC5660 Homework 4

Run the submission and reproduce the public-set ablation from the repository root with Python 3.10 or newer. Set `DEEPSEEK_API_KEY` in your environment or local `.env` before running either evaluation.

```bash
python -m pip install -r requirements.txt
python hw4.py --data-folder public_test --output results.csv
python run_ablation.py --data-folder public_test --output-dir ablation_results
```

## Homework 4 solution

```mermaid
flowchart LR
    A[HTML reports] --> B[Metadata and table rows]
    B --> C[Section and table chunks]
    C --> D[BM25 index]
    Q[Question] --> P[Company, fiscal year, and document type]
    P --> R[Candidate routing and evidence check]
    D --> R
    R -->|Evidence supported| T[Score and select up to five chunks]
    T --> G[Fixed DeepSeek generator]
    R -->|Evidence unsupported| N[NOT_FOUND]
```

Each financial table row preserves the metric, column dates, printed values, and caption. The chunker repeats the caption when a table spans multiple chunks so the generator can see the units alongside the values. The query parser identifies the target companies, requested year, and document type. Annual report routing considers both the requested report year and the following report's prior-year column. BM25 ranks the resulting candidates using terms relevant to the requested metric, with additional weight for terms on the same line, the requested annual report year, and numeric table evidence. Comparisons draw candidates separately for each company. Evidence checks reject unknown companies, out-of-range annual periods, and unsupported annual metrics before calling the fixed generator.

### Cumulative ablation

All stages used the same 60 public questions, the original scoring runner, and its `deepseek-v4-flash` generator. B0 used BeautifulSoup text, `RecursiveCharacterTextSplitter` with 1,500-character chunks and 200-character overlap, and lowercase whitespace BM25Okapi with `k1=1.2` and `b=0.75`. B0–V2 had question parsing disabled. Each subsequent row changes the component shown. Counts describe one live run per row. [Per-question results and logs](ablation_results/) · [Full metrics](ablation_results/summary.csv) · [Configuration and context hashes](ablation_results/run.json)

| Stage | Change from previous row | Parse fields | Valid / kept | Recall@5 | Correct | Rejected | Score / 75 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | Whole-document text, recursive splitter, global BM25Okapi | 0% | 46/46 | 17/46 | 29/60 | 0/14 | 21.67 |
| V1 | Linearize tables | 0% | 46/46 | 13/46 | 27/60 | 0/14 | 29.00 |
| V2 | Split by section and table | 0% | 46/46 | 10/46 | 23/60 | 0/14 | 27.67 |
| V3 | Parse questions and filter by company | 100% | 46/46 | 29/46 | 42/60 | 0/14 | 48.89 |
| V4 | Filter by document type | 100% | 46/46 | 27/46 | 41/60 | 0/14 | 46.93 |
| V5 | Route annual reports by fiscal year | 100% | 46/46 | 32/46 | 45/60 | 0/14 | 52.34 |
| V6 | Reserve retrieval slots for each comparison company | 100% | 46/46 | 32/46 | 45/60 | 0/14 | 52.34 |
| V7 | Check evidence before generating | 100% | 46/46 | 32/46 | 46/60 | 14/14 | 62.67 |
| V8 | Normalize tokens and focus the query on its metric | 100% | 46/46 | 46/46 | 60/60 | 14/14 | 75.00 |
| V9 | Switch to positive BM25 inverse document frequency | 100% | 46/46 | 46/46 | 60/60 | 14/14 | 75.00 |
| V10 | Boost metric terms that occur on the same line | 100% | 46/46 | 46/46 | 59/60 | 14/14 | 74.67 |
| V11 | Boost annual reports from the requested fiscal year | 100% | 46/46 | 46/46 | 60/60 | 14/14 | 75.00 |
| V12 | Boost numeric tables for quantitative questions | 100% | 46/46 | 46/46 | 60/60 | 14/14 | 75.00 |

Valid and kept counts coincide in this run. Valid counts nonempty results made entirely of original chunks and kept counts nonempty results on answerable questions. Recall@5 counts answerable questions for which all reference evidence is retrieved. Rejected counts unanswerable questions for which retrieval returned no chunks. V12 used the same ordered chunks as the submission for all 60 questions. It finished in 4.3 seconds and made 46 generator calls, using 60,974 input and 166 output tokens. [Full metrics](ablation_results/summary.csv)

### What changed and where it failed

- **V1 and V2 · Representation.** Linearization raised the table-conversion score from 0/8 to 8/8, but moved q051's net receivables evidence out of the global top five. The structured splitter reduced total generator input from 116,539 to 63,711 tokens and recovered q052's asset figure. It also lost q029's forecast passage even though the set of source files stayed the same.
- **V3 · Company routing.** Filtering to the parsed company recovered 19 evidence hits. For q002 it replaced an unrelated revenue figure of 1,600 with the target company's 1,574.7. On comparison q021 it brought both Northgate companies into the candidate list.
- **V4 and V5 · Source selection.** Document-type filtering alone lost the exact values for q002 and q009 under whitespace ranking. Fiscal-year routing then recovered both and added three more hits. For q026 it retrieved FY2023 borrowings of 446.9 from the prior-year column of the FY2024 annual report.
- **V6 · Comparison slots.** Separate company slots changed the contexts of all 12 comparison questions. Overall hits and correct answers held steady at this stage.
- **V7 · Abstention.** The evidence check kept all 46 answerable questions and skipped all 14 unsupported questions. On q044 the previous stage used a similarly named company's report and answered 231.3. V7 returned `NOT_FOUND`. Thirteen of the fourteen unsupported questions already received that answer from the generator in V6, so the gate mainly saved calls.
- **V8 · Metric-based tokenization.** Normalizing punctuation and word forms and removing company and question boilerplate from scoring recovered the remaining 14 evidence hits. For q012, asking about long-term borrowings, the source file was already represented in V7. V8 selected a chunk containing the correct 838.4 figure.
- **V9–V12 · Ranking at full recall.** Positive IDF changed one context and left accuracy unchanged. Same-line weighting changed nine contexts, but the only answer that became wrong, q023, had identical input in V9 and V10. The output stopped mid-explanation despite both facts being present. Requested-year weighting changed q023's context in V11, and the generator returned the correct company name. Numeric-table weighting reordered or changed context on 29 questions in V12 while the observed metrics stayed at 46/46 recall and 60/60 accuracy.
