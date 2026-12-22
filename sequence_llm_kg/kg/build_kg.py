"""Build the OWL ontology and the RDF knowledge graph (RDFLib), with integrity checks.

Inputs : kg/ontology.py (classes and properties), kg/kg_facts.py (curated, validated facts),
         kg/selected_articles.csv (the 20 news items + the event-study IIS/CAR of their GILD trading day)
Outputs: kg/ontology.ttl              OWL ontology (Turtle)
         kg/knowledge_graph.ttl       instance graph (Turtle; imports the ontology namespace)
         kg/kg_triples_provenance.csv every instance relation with its source articles and origin
         outputs/metrics/kg_stats.json node / triple counts
Checks : every relation fits its domain/range (class hierarchy aware); every event is reported by
         >= 1 news item and has a market impact; every news item reports >= 1 event; every IIS is in
         -3..3 and equals the event-study value of the shared dataset; every non-data fact has a source article.

Usage:  python kg/build_kg.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdflib import RDF, RDFS, XSD, Graph, Literal, URIRef
from rdflib.namespace import SKOS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import KG_DIR, METRICS_DIR  # noqa: E402
from kg import kg_facts as F  # noqa: E402
from kg.ontology import EVENT_SUBCLASSES, FIN, KG, OBJECT_PROPERTIES, build_ontology  # noqa: E402

SUPER = {**{k: "Event" for k in EVENT_SUBCLASSES}, "Company": "Organization", "Regulator": "Organization",
         "ResearchInstitution": "Organization"}


def is_a(cls, target):
    while cls is not None:
        if cls == target:
            return True
        cls = SUPER.get(cls)
    return False


def slug(text):
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


class Builder:
    def __init__(self):
        self.g = Graph()
        self.g.bind("fin", FIN)
        self.g.bind("kg", KG)
        self.g.bind("skos", SKOS)
        self.types, self.prov = {}, []

    def node(self, nid, cls, label, aliases=()):
        u = KG[nid]
        self.g.add((u, RDF.type, FIN[cls]))
        self.g.add((u, RDFS.label, Literal(label)))
        for a in aliases:
            self.g.add((u, SKOS.altLabel, Literal(a)))
        self.types[nid] = cls
        return u

    def rel(self, s, p, o, src, origin):
        dom, rng = OBJECT_PROPERTIES[p][0], OBJECT_PROPERTIES[p][1]
        st, ot = self.types[s], self.types[o]
        assert (dom is None and (is_a(st, "Event") or st == "FinancialNews")) or (dom and is_a(st, dom)), \
            f"domain violation: {s} ({st}) {p}"
        assert is_a(ot, rng), f"range violation: {p} {o} ({ot})"
        self.g.add((KG[s], FIN[p], KG[o]))
        self.prov.append({"subject": s, "predicate": p, "object": o, "subject_type": st, "object_type": ot,
                          "source_articles": " ".join(src), "origin": origin})

    def lit(self, s, p, value, dtype):
        self.g.add((KG[s], FIN[p], Literal(value, datatype=dtype)))


def build():
    arts = pd.read_csv(KG_DIR / "selected_articles.csv")
    b = Builder()

    for cid, (label, ticker, aliases) in F.COMPANIES.items():
        b.node(cid, "Company", label, aliases)
        if ticker:
            b.lit(cid, "tickerSymbol", ticker, XSD.string)
    for iid, (label, aliases) in F.INSTITUTIONS.items():
        b.node(iid, "ResearchInstitution", label, aliases)
    for rid, (label, aliases) in F.REGULATORS.items():
        b.node(rid, "Regulator", label, aliases)
    for pid, (label, aliases) in F.PRODUCTS.items():
        b.node(pid, "ProductOrService", label, aliases)
    for did, (label, aliases) in F.DISEASES.items():
        b.node(did, "Disease", label, aliases)
    for tid, (label, aliases) in F.TRIALS.items():
        b.node(tid, "ClinicalTrial", label, aliases)

    # Market impacts: one per GILD trading day of the articles (event-study IIS and CAR - data, not text)
    mi_of_day = {}
    for day, g in arts.groupby("event_date"):
        r = g.iloc[0]
        mid = f"MI_GILD_{day.replace('-', '')}"
        b.node(mid, "MarketImpact", f"GILD market impact on {day}: IIS {int(r['IIS']):+d}")
        b.lit(mid, "iisScore", int(r["IIS"]), XSD.integer)
        b.lit(mid, "carValue", round(float(r["CAR"]), 5), XSD.decimal)
        b.lit(mid, "tradingDate", day, XSD.date)
        b.rel(mid, "impactOn", "Gilead", [], "event-study data (historical_impacts_values.csv)")
        mi_of_day[day] = mid

    # News items and publishers (news.csv metadata)
    for _, a in arts.iterrows():
        nid = f"News_{a['article_id']}"
        b.node(nid, "FinancialNews", a["headline"])
        b.lit(nid, "articleId", a["article_id"], XSD.string)
        b.lit(nid, "headline", a["headline"], XSD.string)
        b.lit(nid, "publicationDate", a["pub_date"], XSD.date)
        b.lit(nid, "url", a["url"], XSD.anyURI)
        if isinstance(a["press_release_url"], str) and a["press_release_url"]:
            b.lit(nid, "supportingText", a["press_release_url"], XSD.anyURI)
        pid = f"Publisher_{slug(a['publisher'])}"
        if pid not in b.types:
            b.node(pid, "Publisher", a["publisher"])
        b.rel(nid, "publishedBy", pid, [a["article_id"]], "news.csv metadata")
        b.rel(nid, "isAssociatedWith", mi_of_day[a["event_date"]], [a["article_id"]],
              "event-study data: IIS/CAR of the article's GILD trading day")

    # Static relations
    for s, p, o, src, llm in F.RELATIONS:
        b.rel(s, p, o, src, f"LLM-extracted, validated ({' '.join(llm)})" if llm else "manual (from article text)")

    # Events
    first_day = arts.set_index("article_id")["event_date"].to_dict()
    for eid, e in F.EVENTS.items():
        b.node(eid, e["type"], e["label"])
        b.lit(eid, "eventDate", e["date"], XSD.date)
        b.lit(eid, "description", e["desc"], XSD.string)
        for k in ("dealValueUSD", "pricePerShareUSD"):
            if k in e:
                b.lit(eid, k, e[k], XSD.decimal)
        origin = f"LLM-extracted, validated ({' '.join(e['llm'])})" if e.get("llm") else "manual (from article text)"
        src = e["reported_by"]
        for a in src:
            b.rel(f"News_{a}", "reports", eid, [a], origin)
        for role in ("involves", "acquirer", "acquiredCompany", "partner", "relatesTo", "decidedBy", "concernsTrial",
                     "partOf"):
            for o in e.get(role, []):
                b.rel(eid, role, o, src, origin)
        b.rel(eid, "isAssociatedWith", mi_of_day[first_day[src[0]]], src,
              "event-study data: IIS/CAR of the GILD trading day of the first report")

    # Integrity checks
    reported = {r["object"] for r in b.prov if r["predicate"] == "reports"}
    reporting = {r["subject"] for r in b.prov if r["predicate"] == "reports"}
    assert set(F.EVENTS) <= reported, "event without a reporting news item"
    assert {f"News_{a}" for a in arts["article_id"]} <= reporting, "news item without an event"
    ev_mi = {r["subject"] for r in b.prov if r["predicate"] == "isAssociatedWith" and r["subject"] in F.EVENTS}
    assert ev_mi == set(F.EVENTS), "event without market impact"
    for r in b.prov:
        assert r["source_articles"] or r["origin"].startswith("event-study data"), f"fact without source: {r}"
    for s, p, o in b.g.triples((None, FIN.iisScore, None)):
        assert -3 <= int(o) <= 3
    return b, arts


def main():
    onto = build_ontology()
    onto.serialize(KG_DIR / "ontology.ttl", format="turtle")
    b, arts = build()
    b.g.serialize(KG_DIR / "knowledge_graph.ttl", format="turtle")
    prov = pd.DataFrame(b.prov)
    prov.to_csv(KG_DIR / "kg_triples_provenance.csv", index=False)

    # sanity: the two files parse back and together form the queryable graph
    full = Graph().parse(KG_DIR / "ontology.ttl").parse(KG_DIR / "knowledge_graph.ttl")
    class_counts = Counter(b.types.values())
    stats = {"ontology_triples": len(onto), "kg_triples": len(b.g), "combined_triples": len(full),
             "nodes": len(b.types), "nodes_by_class": dict(sorted(class_counts.items())),
             "instance_relations": len(prov),
             "relations_by_predicate": prov["predicate"].value_counts().to_dict(),
             "relations_by_origin": prov["origin"].str.replace(r" \(.*", "", regex=True).value_counts().to_dict(),
             "articles": len(arts), "events": len(F.EVENTS)}
    (METRICS_DIR / "kg_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"Ontology: {len(onto)} triples -> kg/ontology.ttl")
    print(f"Knowledge graph: {len(b.g)} triples, {len(b.types)} nodes -> kg/knowledge_graph.ttl")
    print("Nodes by class: " + ", ".join(f"{k} {v}" for k, v in sorted(class_counts.items())))
    print("Instance relations by origin:")
    for k, v in stats["relations_by_origin"].items():
        print(f"  {v:>4}  {k}")
    print("All integrity checks passed (domain/range, sources, every event reported and linked to a market impact).")
    print("\nRepresentative triples (Turtle):")
    show = [(KG.News_A06, FIN.reports, KG.E05), (KG.E05, FIN.relatesTo, KG.Yescarta),
            (KG.E05, FIN.decidedBy, KG.FDA), (KG.KitePharma, FIN.develops, KG.Yescarta),
            (KG.KitePharma, FIN.subsidiaryOf, KG.Gilead), (KG.E01, FIN.acquirer, KG.Gilead),
            (KG.E01, FIN.acquiredCompany, KG.KitePharma), (KG.E01, FIN.isAssociatedWith, KG.MI_GILD_20170828),
            (KG.MI_GILD_20170828, FIN.iisScore, None)]
    for s, p, o in show:
        for t in b.g.triples((s, p, o)):
            print("  " + " ".join(x.n3(b.g.namespace_manager) for x in t) + " .")


if __name__ == "__main__":
    main()
