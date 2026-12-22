"""GraphRAG question answering over the GILD / Kite / Yescarta knowledge graph with gpt-oss.

Pipeline (every step is printed and saved to outputs/qa_runs/graphrag_q<n>.json)
1. Receive a natural-language question (CLI argument, or the three built-in evaluation questions).
2. Identify entities and relations in it:
   - entity linking against the KG's own labels and aliases (rdfs:label, skos:altLabel) of companies,
     institutions, regulators, products, diseases and trials - longest match first, short
     upper-case aliases (FDA, ALL, EC) matched case-sensitively;
   - a quoted news headline (or "article A06") is linked to its FinancialNews node, and its words
     are masked, so the traversal must start from the article;
   - intent keywords -> event types (approval -> RegulatoryDecision, acquire -> AcquisitionEvent,
     partner -> PartnershipEvent, trial/data -> ClinicalTrialResult) and relations (develop,
     partner, acquire, market impact).
3. Retrieve nodes and relationships with a predefined SPARQL template chosen from the entities
   and intents (TEMPLATES below; no free NL->SPARQL). Fallback: the 1-hop neighbourhood.
4. Retrieve the news articles linked to the retrieved graph elements (fin:reports, and the
   FinancialNews nodes in the result), with their text (headline + press-release excerpt).
5. Build a context of graph facts (triples, event details, market impacts, explicit multi-hop
   paths) plus the supporting news text.
6. Send context + question to gpt-oss (common/qa.py: same prompt as the vector-RAG baseline,
   same generation settings as the classifiers).
7. Print the answer and the cited sources; check that every cited article id was in the context.

Multi-hop: the template ``news_event_product_developer_acquirer_impact`` follows
FinancialNews -reports-> Event -relatesTo-> ProductOrService <-develops- Company
<-acquiredCompany- AcquisitionEvent -acquirer-> Company, plus Event -isAssociatedWith-> MarketImpact
for both events (6+ relationships); the path is printed.

Usage:
    python graph_rag.py                  # the three evaluation questions (common/qa.py)
    python graph_rag.py "Which companies has Kite Pharma partnered with?"
"""

import argparse
import json
import re
from pathlib import Path

from rdflib import RDF, RDFS, Graph
from rdflib.namespace import SKOS

from common.config import KG_DIR, QA_DIR, ensure_dirs
from common.llm_client import settings
from common.qa import QUESTIONS, answer
from kg.ontology import FIN, KG

PREFIXES = f"PREFIX fin: <{FIN}>\nPREFIX kg: <{KG}>\nPREFIX rdfs: <{RDFS}>\n"
LINKABLE = ["Company", "ResearchInstitution", "Regulator", "ProductOrService", "Disease", "ClinicalTrial"]
EVENT_KEYWORDS = {
    "RegulatoryDecision": ["approv", "authori", "recommend", "regulator", "clearance", "opinion"],
    "AcquisitionEvent": ["acqui", "bought", "purchase", "takeover"],
    "PartnershipEvent": ["partner", "collaborat", "alliance"],
    "ClinicalTrialResult": ["trial", "study", "data", "results"],
    "AnalystAction": ["analyst", "upgrade", "downgrade"],
}
RELATION_KEYWORDS = {
    "develops": ["develop", "maker", "makes"],
    "partnersWith": ["partner", "collaborat"],
    "acquirer": ["acquired", "acquire", "bought", "owner", "owns"],
    "isAssociatedWith": ["market impact", "impact", "stock react", "iis", "abnormal return"],
    "reports": ["news article", "reported", "articles"],
}
EXCERPT_CHARS = 600
MAX_ARTICLES = 8


# --- 1-2: entity and intent recognition ------------------------------------------------------------

def load_graph():
    return Graph().parse(KG_DIR / "ontology.ttl").parse(KG_DIR / "knowledge_graph.ttl")


def alias_index(g):
    idx = []
    for cls in LINKABLE:
        for s in g.subjects(RDF.type, FIN[cls]):
            names = [str(o) for o in g.objects(s, RDFS.label)] + [str(o) for o in g.objects(s, SKOS.altLabel)]
            for n in names:
                for alias in {n, n.split(" (")[0]}:
                    if len(alias) >= 2:
                        idx.append((alias, s, cls))
    return sorted(set(idx), key=lambda x: -len(x[0]))


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def link_news(g, question):
    """Quoted headline or 'article Axx' -> FinancialNews node; returns (nodes, spans to mask)."""
    found, spans = [], []
    headlines = {norm(str(h)): s for s, h in g.subject_objects(FIN.headline)}
    for m in re.finditer(r"(?:^|\s)['\"‘“](.{15,}?)['\"’”](?=[\s,.?;:]|$)", question):
        q = norm(m.group(1))
        for h, s in headlines.items():
            hw, qw = set(h.split()), set(q.split())
            if h == q or len(hw & qw) / max(len(hw | qw), 1) >= 0.8:
                found.append(s)
                spans.append(m.span(1))
    for m in re.finditer(r"\barticle\s+(A\d{2})\b", question):
        found += [s for s, a in g.subject_objects(FIN.articleId) if str(a) == m.group(1)]
        spans.append(m.span(1))
    return list(dict.fromkeys(found)), spans


def link_entities(question, index, masked):
    found, taken = {}, list(masked)
    for alias, node, cls in index:
        flags = 0 if (alias.isupper() and len(alias) <= 5) else re.IGNORECASE
        for m in re.finditer(r"(?<![\w-])" + re.escape(alias) + r"(?![\w-])", question, flags):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append(m.span())
            found.setdefault(node, {"class": cls, "matched": m.group(0)})
    return found


def detect_intents(question, masked):
    q = question.lower()
    for a, b in sorted(masked, reverse=True):
        q = q[:a] + " " * (b - a) + q[b:]
    events = [t for t, kws in EVENT_KEYWORDS.items() if any(k in q for k in kws)]
    rels = [r for r, kws in RELATION_KEYWORDS.items() if any(k in q for k in kws)]
    return events, rels


# --- 3: predefined SPARQL templates -----------------------------------------------------------------

def t_partners(company):
    return f"""SELECT ?partner ?partnerLabel ?event ?eventLabel ?date ?news WHERE {{
  <{company}> fin:partnersWith ?partner .
  ?partner rdfs:label ?partnerLabel .
  OPTIONAL {{ ?event a fin:PartnershipEvent ; fin:partner <{company}>, ?partner ;
             rdfs:label ?eventLabel ; fin:eventDate ?date .
             ?news fin:reports ?event . }}
}} ORDER BY ?date"""


def t_developer(product):
    return f"""SELECT ?company ?companyLabel ?parent ?parentLabel WHERE {{
  ?company fin:develops <{product}> ; rdfs:label ?companyLabel .
  OPTIONAL {{ ?company fin:subsidiaryOf ?parent . ?parent rdfs:label ?parentLabel . }}
}}"""


def t_events_of_product(product, event_type):
    return f"""SELECT ?event ?eventLabel ?date ?regulator ?regulatorLabel ?news ?headline ?iis ?car WHERE {{
  ?event a fin:{event_type} ; fin:relatesTo <{product}> ; rdfs:label ?eventLabel ; fin:eventDate ?date .
  OPTIONAL {{ ?event fin:decidedBy ?regulator . ?regulator rdfs:label ?regulatorLabel . }}
  ?news fin:reports ?event ; fin:headline ?headline .
  OPTIONAL {{ ?event fin:isAssociatedWith ?mi . ?mi fin:iisScore ?iis ; fin:carValue ?car . }}
}} ORDER BY ?date ?news"""


def t_events_of_company(company, event_type):
    return f"""SELECT ?event ?eventLabel ?date ?news ?headline ?iis WHERE {{
  ?event a fin:{event_type} ; fin:involves|fin:acquirer|fin:acquiredCompany|fin:partner <{company}> ;
         rdfs:label ?eventLabel ; fin:eventDate ?date .
  ?news fin:reports ?event ; fin:headline ?headline .
  OPTIONAL {{ ?event fin:isAssociatedWith ?mi . ?mi fin:iisScore ?iis . }}
}} ORDER BY ?date"""


def t_multihop(news):
    return f"""SELECT ?news ?event ?eventLabel ?eventDate ?product ?productLabel ?developer ?developerLabel
       ?mi1 ?iis1 ?car1 ?day1 ?acq ?acqLabel ?acqDate ?acquirer ?acquirerLabel ?mi2 ?iis2 ?car2 ?day2 ?parent WHERE {{
  BIND(<{news}> AS ?news)
  ?news fin:reports ?event .                                   # hop 1: FinancialNews -> Event
  ?event fin:relatesTo ?product ;                              # hop 2: Event -> ProductOrService
         rdfs:label ?eventLabel ; fin:eventDate ?eventDate ;
         fin:isAssociatedWith ?mi1 .                           # Event -> MarketImpact
  ?mi1 fin:iisScore ?iis1 ; fin:carValue ?car1 ; fin:tradingDate ?day1 .
  ?product rdfs:label ?productLabel .
  ?developer fin:develops ?product ; rdfs:label ?developerLabel .   # hop 3: Product <- Company
  OPTIONAL {{
    ?acq fin:acquiredCompany ?developer ;                      # hop 4: Company <- AcquisitionEvent
         fin:acquirer ?acquirer ;                              # hop 5: AcquisitionEvent -> Company
         rdfs:label ?acqLabel ; fin:eventDate ?acqDate ;
         fin:isAssociatedWith ?mi2 .                           # hop 6: AcquisitionEvent -> MarketImpact
    ?acquirer rdfs:label ?acquirerLabel .
    ?mi2 fin:iisScore ?iis2 ; fin:carValue ?car2 ; fin:tradingDate ?day2 .
  }}
  OPTIONAL {{ ?developer fin:subsidiaryOf ?parent . }}
}}"""


def t_neighbourhood(nodes):
    vals = " ".join(f"<{n}>" for n in nodes)
    return f"""SELECT ?s ?p ?o WHERE {{
  VALUES ?x {{ {vals} }}
  {{ ?x ?p ?o . BIND(?x AS ?s) FILTER(isIRI(?o)) }} UNION {{ ?s ?p ?x . BIND(?x AS ?o) }}
  FILTER(STRSTARTS(STR(?p), STR(fin:)))
}}"""


def choose_template(news, entities, events, rels):
    """Rule-based template choice from the recognized entities and intents."""
    by_cls = {}
    for node, info in entities.items():
        by_cls.setdefault(info["class"], []).append(node)
    products, companies = by_cls.get("ProductOrService", []), by_cls.get("Company", [])
    if news and ("develops" in rels or "acquirer" in rels or "isAssociatedWith" in rels):
        return "news_event_product_developer_acquirer_impact", t_multihop(news[0]), "multi-hop"
    if products and events:
        ev = events[0]
        return f"events_of_product[{ev}]", t_events_of_product(products[0], ev), "event"
    if companies and "partnersWith" in rels:
        return "partners_of_company", t_partners(companies[0]), "direct"
    if products and "develops" in rels:
        return "developer_of_product", t_developer(products[0]), "direct"
    if companies and events:
        return f"events_of_company[{events[0]}]", t_events_of_company(companies[0], events[0]), "event"
    nodes = news + list(entities)
    return "neighbourhood", t_neighbourhood(nodes), "fallback"


# --- 3-5: retrieval, supporting articles, context -----------------------------------------------------

def label(g, node):
    for o in g.objects(node, RDFS.label):
        return str(o)
    return str(node).rsplit("/", 1)[-1]


def short(node):
    return str(node).rsplit("/", 1)[-1] if str(node).startswith(str(KG)) else str(node)


def run_query(g, sparql):
    res = g.query(PREFIXES + sparql)
    return [{str(k): (str(v) if v is not None else None) for k, v in zip(res.vars, row)} for row in res]


def subgraph(g, rows):
    """Nodes in the result rows (+ news reporting retrieved events) and the KG edges among them."""
    nodes = {v for r in rows for v in r.values() if v and v.startswith(str(KG))}
    from rdflib import URIRef
    for n in list(nodes):
        for news in g.subjects(FIN.reports, URIRef(n)):
            nodes.add(str(news))
    edges = []
    for n in nodes:
        for p, o in g.predicate_objects(URIRef(n)):
            if str(p).startswith(str(FIN)) and str(o) in nodes:
                edges.append((n, str(p).replace(str(FIN), ""), str(o)))
    return nodes, sorted(set(edges))


def node_facts(g, node):
    from rdflib import URIRef
    u = URIRef(node)
    cls = [str(c).replace(str(FIN), "") for c in g.objects(u, RDF.type)]
    lits = {str(p).replace(str(FIN), ""): str(o) for p, o in g.predicate_objects(u)
            if str(p).startswith(str(FIN)) and not str(o).startswith("http://example.org")}
    return cls[0] if cls else "", lits


def article_text(article_id):
    p = KG_DIR / "articles" / f"{article_id}.txt"
    if not p.exists():  # bodies are local only (git-ignored); fall back to the KG headline
        return None
    parts = p.read_text(encoding="utf-8").split("\n\n", 1)
    body = " ".join(parts[1].split()) if len(parts) > 1 else ""
    return body[:EXCERPT_CHARS] + ("..." if len(body) > EXCERPT_CHARS else "")


def supporting_articles(g, nodes):
    from rdflib import URIRef
    arts = []
    for n in nodes:
        if (URIRef(n), RDF.type, FIN.FinancialNews) in g:
            _, lit = node_facts(g, n)
            pub = label(g, next(g.objects(URIRef(n), FIN.publishedBy)))
            arts.append({"article_id": lit["articleId"], "date": lit["publicationDate"], "publisher": pub,
                         "headline": lit["headline"], "url": lit["url"],
                         "press_release": lit.get("supportingText", ""), "excerpt": article_text(lit["articleId"])})
    return sorted(arts, key=lambda a: a["article_id"])[:MAX_ARTICLES]


def multihop_paths(g, rows):
    paths = []
    for r in rows:
        if not r.get("event"):
            continue
        p = (f"{short(r['news'])} --reports--> {short(r['event'])} [{r['eventLabel']}] --relatesTo--> "
             f"{short(r['product'])} <--develops-- {short(r['developer'])} [{r['developerLabel']}]")
        if r.get("acq"):
            p += (f" <--acquiredCompany-- {short(r['acq'])} [{r['acqLabel']}] --acquirer--> "
                  f"{short(r['acquirer'])} [{r['acquirerLabel']}]")
        p2 = (f"{short(r['event'])} --isAssociatedWith--> {short(r['mi1'])} (IIS {int(r['iis1']):+d}, "
              f"CAR {100 * float(r['car1']):+.2f}%, {r['day1']})")
        paths += [p, p2]
        if r.get("acq"):
            paths.append(f"{short(r['acq'])} --isAssociatedWith--> {short(r['mi2'])} (IIS {int(r['iis2']):+d}, "
                         f"CAR {100 * float(r['car2']):+.2f}%, {r['day2']})")
    return list(dict.fromkeys(paths))


def build_context(g, nodes, edges, paths, arts):
    lines = ["Knowledge-graph facts:"]
    for s, p, o in edges:
        if p in ("publishedBy",):
            continue
        lines.append(f"- {label(g, s)} [{short(s)}] --{p}--> {label(g, o)} [{short(o)}]")
    lines.append("\nEvent and market-impact details:")
    for n in sorted(nodes):
        cls, lit = node_facts(g, n)
        if "eventDate" in lit:
            reps = sorted(node_facts(g, str(x))[1].get("articleId", "") for x in g.subjects(FIN.reports, _u(n)))
            lines.append(f"- {short(n)} {label(g, n)} | {cls} | {lit['eventDate']} | {lit.get('description', '')} | "
                         f"reported by {', '.join(f'[{r}]' for r in reps)}")
        if "iisScore" in lit:
            lines.append(f"- {short(n)}: Gilead (GILD) market impact on trading day {lit['tradingDate']}: IIS "
                         f"{int(lit['iisScore']):+d}, CAR {100 * float(lit['carValue']):+.2f}%")
    if paths:
        lines.append("\nMulti-hop paths in the graph:")
        lines += [f"- {p}" for p in paths]
    lines.append("\nSupporting news articles:")
    for a in arts:
        lines.append(f"[{a['article_id']}] {a['date']} | {a['publisher']} | \"{a['headline']}\"")
        if a["excerpt"]:
            lines.append(f"     press release excerpt: {a['excerpt']}")
    return "\n".join(lines)


def _u(n):
    from rdflib import URIRef
    return URIRef(n)


# --- 6-7: run one question -----------------------------------------------------------------------------

def run(g, index, question, qid=None, qtype=None):
    bar = "=" * 100
    print(f"\n{bar}\nGraphRAG question {qid or ''} ({qtype or 'ad hoc'})\n{bar}")
    print(f"[1] Question: {question}")
    news, spans = link_news(g, question)
    entities = link_entities(question, index, spans)
    events, rels = detect_intents(question, spans)
    print("[2] Entities and relations identified:")
    for n in news:
        print(f"      news article   {short(n)}  \"{label(g, n)}\"")
    for n, info in entities.items():
        print(f"      {info['class']:<16} {short(n)}  (matched '{info['matched']}')")
    print(f"      event types: {events or '-'}   relations: {rels or '-'}")

    name, sparql, kind = choose_template(news, entities, events, rels)
    rows = run_query(g, sparql)
    print(f"[3] SPARQL template: {name} ({kind})")
    print("      " + sparql.replace("\n", "\n      "))
    print(f"      -> {len(rows)} result rows")
    nodes, edges = subgraph(g, rows)
    print(f"[4] Retrieved {len(nodes)} nodes and {len(edges)} relationships:")
    for s, p, o in edges:
        if p != "publishedBy":
            print(f"      {short(s)} --{p}--> {short(o)}   ({label(g, s)[:45]} -> {label(g, o)[:45]})")
    paths = multihop_paths(g, rows) if kind == "multi-hop" else []
    if paths:
        print(f"[5] Multi-hop path(s) traversed ({max(p.count('--') // 2 for p in paths)} relationships in the longest):")
        for p in paths:
            print(f"      {p}")
    arts = supporting_articles(g, nodes)
    print(f"[6] Supporting news articles ({len(arts)}):")
    for a in arts:
        src = "press release" if a["excerpt"] else "headline only"
        print(f"      [{a['article_id']}] {a['date']} {a['publisher'][:22]:<22} {a['headline'][:80]}  ({src})")
    context = build_context(g, nodes, edges, paths, arts)
    print(f"[7] Context for gpt-oss: {len(context):,} characters, {len(edges)} graph facts, {len(arts)} articles")
    res = answer(question, context)
    cited = re.findall(r"\[(A\d{2})\]", res["answer"]) + [s for s in res["sources"] if re.fullmatch(r"A\d{2}", str(s))]
    available = {a["article_id"] for a in arts}
    cited = sorted(set(cited))
    print(f"[8] Answer (gpt-oss):\n      {res['answer']}")
    print(f"      cited sources: {cited}  | all cited ids were in the context: {set(cited) <= available}")
    return {"question_id": qid, "question_type": qtype, "question": question, "system": "GraphRAG",
            "news_linked": [short(n) for n in news],
            "entities": {short(n): info for n, info in entities.items()},
            "event_intents": events, "relation_intents": rels, "template": name, "template_kind": kind,
            "sparql": sparql, "rows": rows,
            "nodes": sorted(short(n) for n in nodes),
            "relationships": [[short(s), p, short(o)] for s, p, o in edges],
            "paths": paths, "supporting_articles": arts, "context": context,
            "answer": res["answer"], "cited_sources": cited, "cited_subset_of_context": set(cited) <= available,
            "generation_settings": {k: v for k, v in settings().items() if k != "base_url"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question", nargs="?", help="a question; default: the three evaluation questions")
    args = ap.parse_args()
    ensure_dirs()
    g = load_graph()
    index = alias_index(g)
    s = settings()
    print(f"Knowledge graph: {len(g):,} triples (ontology + instances) | gpt-oss model {s['model']} | "
          f"temperature {s['temperature']} | max_tokens {s['max_tokens']} | reasoning_effort {s['reasoning_effort']}")
    if args.question:
        out = run(g, index, args.question)
        (QA_DIR / "graphrag_adhoc.json").write_text(json.dumps(out, indent=2))
        return
    for q in QUESTIONS:
        out = run(g, index, q["question"], q["id"], q["type"])
        (QA_DIR / f"graphrag_q{q['id']}.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved outputs/qa_runs/graphrag_q1..q{len(QUESTIONS)}.json")


if __name__ == "__main__":
    main()
