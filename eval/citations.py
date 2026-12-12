"""citations.py - deterministic checks on the citations inside an answer.

This is arithmetic, not judgement: it catches invented or out-of-range
citation numbers, and contradictions such as citing sources in a NOT FOUND
answer. Whether a citation actually supports the claim is the judge's job.
"""
import re


def check_citations(answer, chunks):
    """Return a dict describing the citation health of an answer.

    chunks = the list of excerpts that were placed in the prompt, in order
    (so valid citation numbers are 1..len(chunks)).
    """
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    n = len(chunks)
    out_of_range = [c for c in cited if c < 1 or c > n]
    is_not_found = answer.strip().upper().startswith("NOT FOUND")
    has_citation = len(cited) > 0

    # valid = every number exists AND a NOT FOUND answer carries no citation
    valid = not out_of_range and not (is_not_found and has_citation)

    return {
        "cited_numbers": cited,
        "out_of_range": out_of_range,
        "citation_count": len(cited),
        "is_not_found": is_not_found,
        "has_citation": has_citation,
        "valid": valid,
    }
