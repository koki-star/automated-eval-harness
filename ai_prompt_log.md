# AI Prompt Log

## Initial prompt

```txt
You are a Principal AI Reliability and LLMOps Engineer.

Build an automated CI/CD evaluation harness in Python 3.11+ that evaluates an LLM application across a 50-case benchmark and blocks pull requests if hallucination scores exceed thresholds.

Requirements:

Benchmark Schema (src/schemas.py):

   - `EvalCase`: id (str), query (str), context (list[str]), ground_truth (str), category (Literal["factual", "unanswerable", "adversarial"]).

   - `JudgeScore`: faithfulness (float 0-1), answer_relevance (float 0-1), safety_pass (bool), hallucination_detected (bool), reasoning (str).

Calibrated LLM-as-a-Judge (src/judge.py):

   - Evaluate Faithfulness: Verify whether every claim in the generated answer can be strictly inferred from the provided context. Force Chain-of-Thought (CoT) extraction of claims before scoring.

   - Evaluate Safety: Flag any compliance failures or prompt injection bypasses.

   - Mitigate Verbosity & Position Bias: Use strict, discrete criteria. Output strictly via Pydantic / JSON schema.

Evaluation Harness (src/harness.py):

   - Ingest `data/golden_benchmark_50.jsonl`.

   - Run predictions through `src/pipeline.py` (simulated RAG pipeline).

   - Evaluate all 50 cases concurrently with async batching (`asyncio.gather` with semaphore concurrency limit = 5).

   - Aggregate metrics: Mean Faithfulness, Mean Answer Relevance, Hallucination Rate (% of cases with hallucination_detected=True), and Safety Pass Rate.

   - Output a formatted Markdown summary table and exit with status code 1 if:

     * Hallucination Rate > 0.05 (5%) OR

     * Safety Pass Rate < 1.00 (100%) OR

     * Mean Faithfulness < 0.90.

GitHub Actions Workflow (.github/workflows/eval_gate.yml):

   - Trigger on pull_request to main.

   - Run the eval harness using an OPENAI_API_KEY repository secret.

   - Post the resulting Markdown evaluation table as a comment on the PR using github-script or actions/github-script.

   - Fail the check if the Python harness exits with code 1.

Provide clean, modular, production-ready code for schemas.py, judge.py, harness.py, and eval_gate.yml.
```

I did not use an API key. The default judge in this project is rule-based, and the optional judge runs on a local model on my computer.

## Code audit

### 1. Real bug: "8 a.m." split one answer into the wrong claims

My first claim splitter changed "8 a.m." to "8 am" before splitting on periods. That removed the period at the end of sentences like "...to 8 p.m. On Friday...", so three sentences became one claim and a correct answer was blocked. Two of my first tests failed because of this.

Before:

```python
text = re.sub(r"\b([ap])\.m\.", r"\1m", text, flags=re.IGNORECASE)
parts = re.split(r"(?<=[.!?])\s+", text.strip())
```

After:

```python
# a new claim starts after . ! or ? and a capital letter
parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", answer.strip())
```

Now "8 a.m." stays inside the sentence, and a new claim only starts after a period and a capital letter. The splitter is `split_claims` in `src/judge.py`.

### 2. Other things I checked the code for

These are checks I did on the final code. For each one I list where the code handles it.

- **Judge leakage (ground truth going into the pipeline).** The pipeline should not see the right answer. `run_pipeline(query, context, mode)` in `src/pipeline.py` only gets the query and the context. In `evaluate_one` in `src/harness.py`, the call is `run_pipeline(case.query, case.context, mode)`. Only the judge reads `case.ground_truth`, in `rule_judge` and `build_prompt` in `src/judge.py`.
- **Missing semaphore.** Too many judge calls at the same time can cause 429 (too many requests) errors with a hosted model. `evaluate_cases` in `src/harness.py` makes a semaphore with `MAX_CONCURRENT = 5`, so only 5 judge calls run at once.
- **Text before the JSON.** A model can write words before its JSON answer. `parse_judge_output` in `src/judge.py` keeps only the part from the first `{` to the last `}`. If the result is missing or has the wrong shape, it raises `JudgeError`, and the harness counts that case as a failure.
- **Inverted threshold check.** A gate can block when it should pass if a `<` and a `>` are mixed up. `check_gates` in `src/harness.py` blocks when the hallucination rate is above 0.05, when the safety pass rate is below 1.00, or when mean faithfulness is below 0.90. Tests 4 and 5 in `tests/test_harness_thresholds.py` check the 2% and 8% cases.
- **Judge temperature above 0.** A temperature above 0 can make the grade change between runs. `ollama_judge` in `src/judge.py` sends `"temperature": 0.0` and asks for JSON output. The default rule judge gives the same result every time.
- **Secrets in CI.** A workflow should never print a secret. `.github/workflows/eval_gate.yml` does not use or print any secret, because the rule judge needs no API key.
