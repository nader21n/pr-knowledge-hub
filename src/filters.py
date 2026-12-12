"""filters.py - build Chroma `where` filters from simple arguments.
Supported: sources (one or many), doc_type, page range.
Returns a dict Chroma understands, or None when nothing is set.
"""


def build_filter(sources=None, doc_type=None, page_min=None, page_max=None):
    """Turn plain arguments into a Chroma `where` clause.
    A single clause is returned directly (the $eq shorthand);
    several clauses are combined with $and.
    """
    clauses = []
    if sources:
        # accept one string OR a list of strings
        sources = [sources] if isinstance(sources, str) else list(sources)
        if len(sources) == 1:
            clauses.append({"source": sources[0]})  # $eq shorthand
        else:
            clauses.append({"source": {"$in": sources}})  # one of these
    if doc_type:
        clauses.append({"doc_type": doc_type})  # $eq shorthand
    if page_min is not None:
        clauses.append({"page": {"$gte": page_min}})  # page >= min
    if page_max is not None:
        clauses.append({"page": {"$lte": page_max}})  # page <= max
    if not clauses:
        return None  # no filter at all
    if len(clauses) == 1:
        return clauses[0]  # no $and needed
    return {"$and": clauses}  # ALL must match
