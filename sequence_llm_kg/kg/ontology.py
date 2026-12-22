"""OWL ontology for the GILD / Kite Pharma / Yescarta topic, built with RDFLib.

Classes (the five required ones first)
    Company            a company mentioned in the news (Gilead, Kite Pharma, Pfizer, ...)
    FinancialNews      one news item from news.csv (headline, date, publisher, URL)
    ProductOrService   a product or product candidate (Yescarta, KTE-X19, Kymriah, ...)
    Event              a business / financial event reported by the news
        AcquisitionEvent, RegulatoryDecision, ClinicalTrialResult, PartnershipEvent,
        AnalystAction, MarketReaction                          (subclasses of Event)
    MarketImpact       the observed market impact of GILD on the event's trading day
                       (IIS -3..+3, CAR, trading date)
    optional: Organization (superclass of Company, Regulator, ResearchInstitution), Publisher,
              Regulator, ResearchInstitution, ClinicalTrial, Disease

Object properties (domain -> range)
    develops            Company -> ProductOrService
    reports             FinancialNews -> Event
    involves            Event -> Organization (a Company, or e.g. a research institute)
        acquirer, acquiredCompany, partner   (sub-properties of involves)
    partOf              Event -> Event                 (a step of a larger event, e.g. antitrust clearance of a deal)
    relatesTo           Event -> ProductOrService
    isAssociatedWith    FinancialNews or Event -> MarketImpact
    impactOn            MarketImpact -> Company        (whose stock the impact is measured on)
    subsidiaryOf        Company -> Company
    partnersWith        Organization -> Organization   (symmetric)
    competesWith        ProductOrService -> ProductOrService (symmetric)
    publishedBy         FinancialNews -> Publisher
    decidedBy           RegulatoryDecision -> Regulator
    concernsTrial       ClinicalTrialResult -> ClinicalTrial
    studiedIn           ProductOrService -> ClinicalTrial
    indicatedFor        ProductOrService -> Disease

Datatype properties
    iisScore (xsd:integer, -3..3), carValue (xsd:decimal), tradingDate (xsd:date)  on MarketImpact
    headline, publicationDate, url, articleId                                        on FinancialNews
    eventDate, description, dealValueUSD, pricePerShareUSD                           on Event
    tickerSymbol                                                                     on Company
"""

from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, Namespace
from rdflib.collection import Collection

FIN = Namespace("http://example.org/gild-kg/ontology#")
KG = Namespace("http://example.org/gild-kg/resource/")

CLASSES = {
    "Company": "A company mentioned in financial news.",
    "FinancialNews": "A financial news article or report (one news.csv item).",
    "ProductOrService": "A product, product candidate or service associated with a company.",
    "Event": "A business or financial event such as an acquisition, regulatory decision or trial result.",
    "MarketImpact": "The observed market impact (event-study IIS and CAR) associated with a news event.",
    "Organization": "Any organization: a company, a regulator or a research institution.",
    "Publisher": "The outlet or author that published a news item.",
    "ResearchInstitution": "A public research institute (e.g. the U.S. National Cancer Institute).",
    "Regulator": "A regulatory authority that decides on approvals or clearances.",
    "ClinicalTrial": "A clinical study in which a product is evaluated.",
    "Disease": "A disease or indication a product is developed for.",
}
EVENT_SUBCLASSES = {
    "AcquisitionEvent": "One company agrees to buy or completes the purchase of another company or asset.",
    "RegulatoryDecision": "An approval, positive opinion or clearance by a regulator.",
    "ClinicalTrialResult": "Publication or presentation of clinical-trial data.",
    "PartnershipEvent": "A collaboration or partnership agreement between companies or institutions.",
    "AnalystAction": "An analyst rating change or analyst commentary.",
    "MarketReaction": "A notable stock-price move reported by the news.",
}
OBJECT_PROPERTIES = {
    # name: (domain, range, comment)
    "develops": ("Company", "ProductOrService", "The company develops, owns or markets the product."),
    "reports": ("FinancialNews", "Event", "The news item reports the event."),
    "involves": ("Event", "Organization", "A company or other organization taking part in the event."),
    "acquirer": ("AcquisitionEvent", "Company", "The buying company."),
    "acquiredCompany": ("AcquisitionEvent", "Company", "The company (or its assets) being bought."),
    "partner": ("PartnershipEvent", "Organization", "A party to the partnership."),
    "partOf": ("Event", "Event", "The event is a step of a larger event."),
    "relatesTo": ("Event", "ProductOrService", "The product the event is about."),
    "isAssociatedWith": (None, "MarketImpact", "The news item or event is associated with this market impact."),
    "impactOn": ("MarketImpact", "Company", "The company whose stock reaction is measured."),
    "subsidiaryOf": ("Company", "Company", "The company is owned by the other company."),
    "partnersWith": ("Organization", "Organization", "The two organizations collaborate."),
    "competesWith": ("ProductOrService", "ProductOrService", "The two products compete."),
    "publishedBy": ("FinancialNews", "Publisher", "Outlet or author of the news item."),
    "decidedBy": ("RegulatoryDecision", "Regulator", "The regulator that took the decision."),
    "concernsTrial": ("ClinicalTrialResult", "ClinicalTrial", "The trial whose results are reported."),
    "studiedIn": ("ProductOrService", "ClinicalTrial", "The product is evaluated in the trial."),
    "indicatedFor": ("ProductOrService", "Disease", "The disease the product treats or targets."),
}
SUBPROPERTY_OF = {"acquirer": "involves", "acquiredCompany": "involves", "partner": "involves"}
SYMMETRIC = {"partnersWith", "competesWith"}
DATATYPE_PROPERTIES = {
    "iisScore": ("MarketImpact", XSD.integer, "Information Impact Score (-3..+3) of the trading day."),
    "carValue": ("MarketImpact", XSD.decimal, "3-day cumulative abnormal return of the trading day."),
    "tradingDate": ("MarketImpact", XSD.date, "Trading day of the market impact (event date)."),
    "headline": ("FinancialNews", XSD.string, "Headline as in news.csv."),
    "publicationDate": ("FinancialNews", XSD.date, "Publication date (New York calendar day)."),
    "url": ("FinancialNews", XSD.anyURI, "URL of the news item."),
    "articleId": ("FinancialNews", XSD.string, "Article id in kg/selected_articles.csv (A01..A20)."),
    "supportingText": ("FinancialNews", XSD.anyURI, "Press release that the news item reports, if any."),
    "eventDate": ("Event", XSD.date, "Date of the event."),
    "description": ("Event", XSD.string, "Short description of the event."),
    "dealValueUSD": ("AcquisitionEvent", XSD.decimal, "Transaction value in US dollars."),
    "pricePerShareUSD": ("AcquisitionEvent", XSD.decimal, "Offer price per share in US dollars."),
    "tickerSymbol": ("Company", XSD.string, "Stock ticker."),
}


def build_ontology():
    g = Graph()
    g.bind("fin", FIN)
    g.bind("owl", OWL)
    onto = FIN[""]
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, RDFS.label, Literal("Financial news ontology: Gilead, Kite Pharma and Yescarta (2017-2018)")))
    g.add((onto, RDFS.comment, Literal("Classes, properties and constraints for a "
                                       "small knowledge graph linking companies, products, events, news and "
                                       "market impacts.")))
    for name, comment in CLASSES.items():
        g.add((FIN[name], RDF.type, OWL.Class))
        g.add((FIN[name], RDFS.label, Literal(name)))
        g.add((FIN[name], RDFS.comment, Literal(comment)))
    for sub in ("Company", "Regulator", "ResearchInstitution"):
        g.add((FIN[sub], RDFS.subClassOf, FIN.Organization))
    for name, comment in EVENT_SUBCLASSES.items():
        g.add((FIN[name], RDF.type, OWL.Class))
        g.add((FIN[name], RDFS.subClassOf, FIN.Event))
        g.add((FIN[name], RDFS.label, Literal(name)))
        g.add((FIN[name], RDFS.comment, Literal(comment)))
    # the five required classes are pairwise disjoint
    req = [FIN.Company, FIN.FinancialNews, FIN.ProductOrService, FIN.Event, FIN.MarketImpact]
    disj = BNode()
    g.add((disj, RDF.type, OWL.AllDisjointClasses))
    lst = BNode()
    Collection(g, lst, req)
    g.add((disj, OWL.members, lst))

    for name, (dom, rng, comment) in OBJECT_PROPERTIES.items():
        p = FIN[name]
        g.add((p, RDF.type, OWL.ObjectProperty))
        g.add((p, RDFS.label, Literal(name)))
        g.add((p, RDFS.comment, Literal(comment)))
        if dom:
            g.add((p, RDFS.domain, FIN[dom]))
        else:  # isAssociatedWith: domain = FinancialNews OR Event
            union, members = BNode(), BNode()
            Collection(g, members, [FIN.FinancialNews, FIN.Event])
            g.add((union, RDF.type, OWL.Class))
            g.add((union, OWL.unionOf, members))
            g.add((p, RDFS.domain, union))
        g.add((p, RDFS.range, FIN[rng]))
        if name in SYMMETRIC:
            g.add((p, RDF.type, OWL.SymmetricProperty))
        if name in SUBPROPERTY_OF:
            g.add((p, RDFS.subPropertyOf, FIN[SUBPROPERTY_OF[name]]))
    g.add((FIN.reports, OWL.inverseOf, FIN.reportedBy))
    g.add((FIN.reportedBy, RDF.type, OWL.ObjectProperty))

    for name, (dom, dtype, comment) in DATATYPE_PROPERTIES.items():
        p = FIN[name]
        g.add((p, RDF.type, OWL.DatatypeProperty))
        g.add((p, RDFS.label, Literal(name)))
        g.add((p, RDFS.comment, Literal(comment)))
        g.add((p, RDFS.domain, FIN[dom]))
        g.add((p, RDFS.range, dtype))
    g.add((FIN.iisScore, RDF.type, OWL.FunctionalProperty))
    return g


def schema_summary():
    """Compact text of the ontology for prompts (LLM extraction) and printing."""
    lines = ["Classes: " + ", ".join(list(CLASSES) + [f"{k} (subclass of Event)" for k in EVENT_SUBCLASSES])]
    lines.append("Relations (subject class -relation-> object class):")
    for name, (dom, rng, comment) in OBJECT_PROPERTIES.items():
        lines.append(f"  {dom or 'FinancialNews|Event'} -{name}-> {rng}: {comment}")
    return "\n".join(lines)
