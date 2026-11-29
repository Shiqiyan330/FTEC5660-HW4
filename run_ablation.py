"""Run cumulative Homework 4 ablations with the original public scoring runner."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from functools import partial
from importlib.metadata import version
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4


STAGES = (
    ("B0", "Recursive character splitting and whitespace-token BM25Okapi"),
    ("V1", "Linearize tables"),
    ("V2", "Use section- and table-aware chunks"),
    ("V3", "Parse questions and filter by company"),
    ("V4", "Filter by document type"),
    ("V5", "Route annual reports by fiscal year and prior-year columns"),
    ("V6", "Allocate slots separately to comparison companies"),
    ("V7", "Enable evidence-based abstention"),
    ("V8", "Normalize lexical tokens and focus queries on the metric"),
    ("V9", "Use positive BM25 inverse document frequency"),
    ("V10", "Boost metric terms that occur on the same line"),
    ("V11", "Boost annual reports from the requested fiscal year"),
    ("V12", "Boost numeric tables for quantitative questions"),
)
FINAL_STAGE = STAGES[-1][0]
SUBMISSION_TABLE = hw4.table_to_text
SUBMISSION_CHUNK = hw4.chunk_document
SUBMISSION_PARSE = hw4.parse_query
SUBMISSION_RETRIEVE = hw4.retrieve
SUBMISSION_INDEX = hw4.build_index
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=hw4.MAX_CHUNK_CHARS, chunk_overlap=200)


def plain_table(html: str) -> str:
    return BeautifulSoup(html, "html.parser").get_text(" ", strip=True)


def recursive_chunks(file_name: str, html: str, *, linearize: bool) -> list:
    soup = BeautifulSoup(html, "html.parser")
    report = hw4._report_metadata(file_name, soup.body or soup)
    if report is None:
        return []
    if linearize:
        for table in soup.find_all("table"):
            if table.find_parent("table") is None:
                table.replace_with(SUBMISSION_TABLE(str(table)))
    return SPLITTER.create_documents([soup.get_text(" ", strip=True)], metadatas=[report[2]])


def experiment_index(chunks: list, *, stage: int) -> dict:
    index = SUBMISSION_INDEX(chunks)
    if chunks and stage < 9:
        tokenize = hw4._terms if stage >= 8 else lambda text: text.lower().split()
        index["okapi"] = BM25Okapi([tokenize(c.page_content) for c in chunks], k1=1.2, b=0.75)
    return index


def experiment_retrieve(index: dict, question: str, *, stage: int) -> list:
    chunks = index["chunks"]
    if not chunks:
        return []
    parsed = SUBMISSION_PARSE(question) if stage >= 3 else {}
    companies = list(dict.fromkeys(hw4.company_key(name) for name in parsed.get("companies", [])))
    doc_type = parsed.get("doc_type")
    year = parsed.get("fiscal_year")
    terms = hw4._query_terms(question, companies)
    pools = [hw4._candidate_pool(index, company, doc_type if stage >= 4 else None, year if stage >= 5 else None)
             for company in companies]

    if stage >= 7 and hw4._should_abstain(index, question, companies, doc_type, year, terms, pools):
        return []
    if stage < 6 and pools:
        pools = [sorted({i for pool in pools for i in pool})]

    if stage < 8:
        scores = index["okapi"].get_scores(question.lower().split())
    elif stage < 9:
        scores = index["okapi"].get_scores(sorted(terms or set(hw4._terms(question))))
    else:
        scores = hw4._bm25_scores(index, terms or set(hw4._terms(question)))
    if stage >= 10:
        scores = hw4._rank_scores(index, question, terms, doc_type, year, scores, line_weight=8,
                                 year_weight=2 if stage >= 11 else 0, table_weight=2 if stage >= 12 else 0)
    return hw4._select_chunks(chunks, pools, scores)


def run_stage(stage: int, data_folder: Path, output: Path, context_output: Path) -> None:
    contexts = []
    if stage == 0:
        hw4.table_to_text = plain_table
    if stage < 2:
        hw4.chunk_document = partial(recursive_chunks, linearize=stage == 1)
    if stage < 3:
        hw4.parse_query = lambda question: {}
    if stage < 9:
        hw4.build_index = partial(experiment_index, stage=stage)

    def capture_retrieval(index: dict, question: str) -> list:
        chunks = experiment_retrieve(index, question, stage=stage)
        if stage == len(STAGES) - 1:
            submission_chunks = SUBMISSION_RETRIEVE(index, question)
            if [c.model_dump() for c in chunks] != [c.model_dump() for c in submission_chunks]:
                raise AssertionError(f"Final variant differs from the submission for {question!r}")
            chunks = submission_chunks
        contexts.append(hashlib.sha256(hw4.format_context(chunks).encode("utf-8")).hexdigest())
        return chunks

    hw4.retrieve = capture_retrieval
    sys.argv = [sys.argv[0], "--data-folder", str(data_folder), "--output", str(output)]
    hw4.main()
    context_output.write_text(json.dumps(contexts), encoding="utf-8")


def collect_metrics(name: str, description: str, rows: list[dict], log: str) -> dict:
    truth = [row for row in rows if row["retrieval_hit"]]
    unanswerable = [row for row in rows if not row["retrieval_hit"]]
    usage = ast.literal_eval(re.search(r"^Generator usage: (\{.*\})$", log, re.M)[1])
    own_usage = ast.literal_eval(re.search(r"^Your usage: (\{.*\})$", log, re.M)[1])
    points = {task: float(score) for task, score in re.findall(r"^  Task ([\d.]+)\s+([\d.]+) /", log, re.M)}
    number_with_context = sum(bool(row["retrieved"]) for row in rows)
    if usage["llm_calls"] != number_with_context or own_usage["llm_calls"] != 0:
        raise RuntimeError(f"{name} reported unexpected model call counts")
    if any(row["valid"] != "True" or not row["answer"].strip() for row in rows):
        raise RuntimeError(f"{name} produced an invalid retrieval or an empty answer")
    result = {
        "version": name,
        "change": description,
        "parse_field_accuracy": round(sum(float(row["parse_score"]) for row in rows) / len(rows), 6),
        "valid_answerable": sum(bool(row["retrieved"]) for row in truth),
        "retrieval_hits": sum(row["retrieval_hit"] == "True" for row in truth),
        "answerable": len(truth),
        "correct_answers": sum(row["correct"] == "True" for row in rows),
        "questions": len(rows),
        "kept_answerable": sum(bool(row["retrieved"]) for row in truth),
        "rejected_unanswerable": sum(not row["retrieved"] for row in unanswerable),
        "unanswerable": len(unanswerable),
        "runner_seconds": float(re.search(r"^Time: ([\d.]+)s", log, re.M)[1]),
        "generator_calls": usage["llm_calls"],
        "generator_input_tokens": usage["llm_input_tokens"],
        "generator_output_tokens": usage["llm_output_tokens"],
        "estimated_cost_usd": usage["cost_usd"],
        "auto_points": float(re.search(r"^  Total\s+([\d.]+) /", log, re.M)[1]),
    }
    for task in hw4.POINTS:
        result[f"task_{task}"] = points[task]
    return result


def run_all(data_folder: Path, output_dir: Path) -> None:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("Set DEEPSEEK_API_KEY in the environment or local .env before running the ablation.")
    expected_ids = list(hw4.load_json(data_folder / "questions.json"))
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    contexts = {}
    for stage, (name, description) in enumerate(STAGES):
        with tempfile.TemporaryDirectory(prefix=f"hw4-{name}-") as temp:
            output = Path(temp) / "results.csv"
            context_output = Path(temp) / "contexts.json"
            command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--stage", str(stage),
                       "--data-folder", str(data_folder), "--stage-output", str(output),
                       "--stage-context", str(context_output)]
            run = subprocess.run(command, capture_output=True, encoding="utf-8")
            log = (run.stdout + run.stderr).replace(key, "[redacted]").replace(str(output), f"results_{name}.csv")
            (output_dir / f"{name}.log").write_text(log, encoding="utf-8")
            if run.returncode or "Generator failed on" in log or "Traceback" in log or re.search(r"failed on|WARNING:", log):
                raise RuntimeError(f"{name} failed. See {output_dir / f'{name}.log'}.")
            with output.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            hashes = json.loads(context_output.read_text(encoding="utf-8"))
            if [row["id"] for row in rows] != expected_ids or len(hashes) != len(rows):
                raise RuntimeError(f"{name} results do not cover the same questions in order")
            metric = collect_metrics(name, description, rows, log)
            (output_dir / f"results_{name}.csv").write_bytes(output.read_bytes())
            metrics.append(metric)
            contexts[name] = dict(zip(expected_ids, hashes))
        print(f"{name}: {metric['retrieval_hits']}/{metric['answerable']} evidence hits, "
              f"{metric['correct_answers']}/{metric['questions']} correct", flush=True)

    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    provenance = {
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("rank-bm25", "langchain-text-splitters", "langchain-deepseek", "langchain-core", "beautifulsoup4")},
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for path in (Path(hw4.__file__), Path(__file__))},
        "data_sha256": {path.relative_to(data_folder).as_posix(): hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                        for path in sorted([*data_folder.glob("*.json"), *data_folder.glob("corpus/*.html")])},
        "generator": hw4.LLM_MODEL,
        "recursive_chunk_size": hw4.MAX_CHUNK_CHARS,
        "recursive_chunk_overlap": 200,
        "final_matches_submission": FINAL_STAGE,
        "context_sha256_by_question": contexts,
    }
    (output_dir / "run.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", type=Path, default=Path("public_test"))
    parser.add_argument("--output-dir", type=Path, default=Path("ablation_results"))
    parser.add_argument("--stage", type=int, choices=range(len(STAGES)), help=argparse.SUPPRESS)
    parser.add_argument("--stage-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stage-context", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage is None:
        run_all(args.data_folder.resolve(), args.output_dir.resolve())
    else:
        run_stage(args.stage, args.data_folder, args.stage_output, args.stage_context)
