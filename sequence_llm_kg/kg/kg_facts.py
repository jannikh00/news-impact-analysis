"""Step 3 - the curated, validated facts of the knowledge graph (instances of kg/ontology.py).

How these facts were made
- Entities and relations come from the 20 selected articles (kg/selected_articles.csv).
- Each relation below lists its source articles ``src`` and, where the LLM extraction found it,
  the supporting validated candidate triples ``llm`` (verdict Y or a corrected P in
  kg/validation_sample.csv). Facts without ``llm`` ids were added by hand from the article text
  (e.g. corrected directions/types, or the competitor link stated only in a headline).
- Entity resolution: name variants in the articles are mapped to one node each
  (e.g. "Gilead", "Gilead Sciences, Inc." -> Gilead; "axicabtagene ciloleucel", "axi-cel",
  "Yescarta" -> Yescarta; "KTE-C19" (ZUMA-3 context), "KTE-X19" -> KTE_X19, stated in A20:
  "KTE-X19 (formerly KTE-C19)").
- Not used: unsupported candidates (N), and every LLM-proposed MarketImpact (the article texts
  contain no impact scores). MarketImpact nodes come only from the event-study data (IIS, CAR) of the GILD
  company-day of each article; they describe the whole trading day, i.e. all GILD news that day.
"""

COMPANIES = {  # id: (label, ticker or None, aliases)
    "Gilead": ("Gilead Sciences", "GILD", ["Gilead", "Gilead Sciences, Inc."]),
    "KitePharma": ("Kite Pharma", "KITE", ["Kite", "Kite, a Gilead Company", "Kite Pharma, Inc."]),
    "JunoTherapeutics": ("Juno Therapeutics", None, ["Juno"]),
    "CellDesignLabs": ("Cell Design Labs", None, ["Cell Design Labs, Inc."]),
    "Pfizer": ("Pfizer", None, ["Pfizer, Inc."]),
    "Sangamo": ("Sangamo Therapeutics", "SGMO", ["Sangamo"]),
    "Astellas": ("Astellas Pharma", None, ["Astellas", "Astellas Pharma Inc."]),
    "Gadeta": ("Gadeta", None, ["Gadeta B.V."]),
    "HiFiBiO": ("HiFiBiO Therapeutics", None, ["HiFiBiO"]),
    "Novartis": ("Novartis", None, []),
}
INSTITUTIONS = {"NCI": ("National Cancer Institute (NCI)", ["NCI", "National Cancer Institute"])}
REGULATORS = {
    "FDA": ("U.S. Food and Drug Administration (FDA)", ["FDA", "Food and Drug Administration"]),
    "FTC_DOJ": ("U.S. FTC and DOJ Antitrust Division (HSR Act review)", ["FTC", "HSR", "antitrust"]),
    "EMA_CHMP": ("EMA Committee for Medicinal Products for Human Use (CHMP)", ["CHMP", "EMA",
                                                                                 "European Medicines Agency"]),
    "EuropeanCommission": ("European Commission (EC)", ["European Commission", "EC"]),
}
PRODUCTS = {  # id: (label, aliases)
    "Yescarta": ("Yescarta (axicabtagene ciloleucel, axi-cel)", ["Yescarta", "axicabtagene ciloleucel", "axi-cel"]),
    "KTE_X19": ("KTE-X19 (formerly KTE-C19)", ["KTE-X19", "KTE-C19"]),
    "KITE_585": ("KITE-585 (anti-BCMA CAR T candidate)", ["KITE-585"]),
    "Utomilumab": ("utomilumab (4-1BB agonist antibody)", ["utomilumab"]),
    "SynNotch": ("synNotch platform", ["synNotch"]),
    "Throttle": ("Throttle platform", ["Throttle"]),
    "ZFN": ("zinc finger nuclease (ZFN) technology", ["zinc finger", "ZFN"]),
    "TEGs": ("TEGs (gamma delta TCR-engineered T cells)", ["TEGs", "gamma delta"]),
    "HiFiBiO_Platform": ("HiFiBiO single-cell screening platform", ["single cell", "single-cell"]),
    "NovartisCART": ("Novartis CAR-T therapy", ["Novartis CAR-T"]),
}
DISEASES = {
    "LBCL": ("relapsed/refractory large B-cell lymphoma", ["large B-cell lymphoma", "lymphoma"]),
    "DLBCL": ("diffuse large B-cell lymphoma (DLBCL)", ["DLBCL", "diffuse large B-cell"]),
    "PMBCL": ("primary mediastinal large B-cell lymphoma (PMBCL)", ["PMBCL"]),
    "ALL": ("relapsed/refractory acute lymphoblastic leukemia (ALL)", ["acute lymphoblastic leukemia", "ALL"]),
    "MultipleMyeloma": ("multiple myeloma", ["multiple myeloma", "myeloma"]),
    "SolidTumors": ("solid tumors", ["solid tumor", "solid tumors"]),
}
TRIALS = {
    "ZUMA1": ("ZUMA-1 (pivotal trial of axi-cel in refractory large B-cell lymphoma)", ["ZUMA-1"]),
    "ZUMA3": ("ZUMA-3 (Phase 1/2 study of KTE-X19 in r/r ALL)", ["ZUMA-3"]),
}

# Static relations: (subject, predicate, object, source articles, supporting LLM triple ids)
RELATIONS = [
    ("KitePharma", "develops", "Yescarta", ["A01", "A06", "A09", "A19"], ["T009", "T058", "T094", "T223"]),
    ("KitePharma", "develops", "KTE_X19", ["A20"], ["T244"]),
    ("KitePharma", "develops", "KITE_585", ["A01"], ["T015"]),
    ("Pfizer", "develops", "Utomilumab", ["A10"], ["T115"]),
    ("CellDesignLabs", "develops", "SynNotch", ["A08"], ["T087"]),
    ("CellDesignLabs", "develops", "Throttle", ["A08"], ["T088"]),
    ("Sangamo", "develops", "ZFN", ["A11"], ["T127"]),
    ("Gadeta", "develops", "TEGs", ["A16"], ["T189"]),
    ("HiFiBiO", "develops", "HiFiBiO_Platform", ["A18"], ["T219"]),
    ("Novartis", "develops", "NovartisCART", ["A15"], []),            # headline: "Rival Novartis, Gilead CAR-T therapies"
    ("KitePharma", "subsidiaryOf", "Gilead", ["A06", "A08", "A12"], ["T059", "T086", "T138"]),  # not A05 (deal not closed)
    ("KitePharma", "partnersWith", "Pfizer", ["A10"], ["T117"]),
    ("KitePharma", "partnersWith", "Sangamo", ["A11"], ["T128"]),
    ("KitePharma", "partnersWith", "Gadeta", ["A16"], ["T195"]),
    ("KitePharma", "partnersWith", "HiFiBiO", ["A18"], []),           # from T214/T215 (collaboration event)
    ("KitePharma", "partnersWith", "NCI", ["A13"], []),               # T142 corrected: NCI is a research institute
    ("Yescarta", "competesWith", "NovartisCART", ["A15"], []),        # headline: "Rival"
    ("Yescarta", "indicatedFor", "LBCL", ["A06", "A09", "A10", "A19"], ["T065", "T095", "T116", "T225"]),
    ("Yescarta", "indicatedFor", "DLBCL", ["A06", "A15", "A17"], ["T105", "T179", "T206"]),
    ("Yescarta", "indicatedFor", "PMBCL", ["A06", "A15", "A17"], ["T106", "T180", "T207"]),
    ("KTE_X19", "indicatedFor", "ALL", ["A14", "A20"], ["T164", "T243"]),
    ("KITE_585", "indicatedFor", "MultipleMyeloma", ["A01"], []),     # "targets BCMA expressed in multiple myeloma"
    ("TEGs", "indicatedFor", "SolidTumors", ["A16"], ["T190"]),
    ("Yescarta", "studiedIn", "ZUMA1", ["A05", "A06", "A09", "A15", "A17", "A19"],
     ["T054", "T066", "T104", "T183", "T211"]),
    ("KTE_X19", "studiedIn", "ZUMA3", ["A14", "A20"], []),           # T247 corrected (was inverted)
]

# Events: id -> dict(type, label, date, desc, reported_by, involves, roles, relatesTo, decidedBy, trial, partOf, llm, ...)
EVENTS = {
    "E01": dict(type="AcquisitionEvent", label="Gilead agrees to acquire Kite Pharma", date="2017-08-28",
                desc="Definitive agreement: Gilead to acquire Kite for $180.00 per share in cash (about $11.9 billion); "
                     "Kite's lead CAR T candidate axi-cel was under FDA priority review.",
                reported_by=["A01", "A02", "A03"], acquirer=["Gilead"], acquiredCompany=["KitePharma"],
                relatesTo=["Yescarta"], dealValueUSD=11.9e9, pricePerShareUSD=180.0,
                llm=["T001", "T002", "T016", "T017", "T023", "T024"]),
    "E02": dict(type="MarketReaction", label="Juno Therapeutics shares jump 17% after the Gilead-Kite deal",
                date="2017-08-28", desc="Shares of CAR-T peer Juno Therapeutics rose 17% on the deal news.",
                reported_by=["A03"], involves=["JunoTherapeutics"], llm=["T028"]),
    "E03": dict(type="AnalystAction", label="Analyst upgrade of Gilead after the Kite deal", date="2017-08-31",
                desc="Gilead receives an analyst upgrade amid the 'game-changing' Kite deal.",
                reported_by=["A04"], involves=["Gilead"], llm=["T041"]),
    "E04": dict(type="RegulatoryDecision", label="HSR antitrust waiting period for the Kite tender offer expires",
                date="2017-09-25", desc="The Hart-Scott-Rodino waiting period for Gilead's cash tender offer for Kite "
                                       "expired at 11:59 p.m. on September 25, 2017; closing expected early October 2017.",
                reported_by=["A05"], involves=["Gilead", "KitePharma"], decidedBy=["FTC_DOJ"], partOf=["E01"],
                llm=["T046", "T047", "T050"]),
    "E05": dict(type="RegulatoryDecision", label="FDA approves Yescarta", date="2017-10-18",
                desc="First CAR T therapy approved for adult patients with relapsed or refractory large B-cell "
                     "lymphoma after two or more lines of systemic therapy; US list price $373,000.",
                reported_by=["A06", "A07"], involves=["KitePharma", "Gilead"], relatesTo=["Yescarta"],
                decidedBy=["FDA"], llm=["T061", "T062", "T063", "T064", "T074", "T076"]),
    "E06": dict(type="AcquisitionEvent", label="Gilead and Kite agree to acquire Cell Design Labs", date="2017-12-07",
                desc="Gilead to acquire Cell Design Labs (including the ~12.2% held by Kite) for up to about $567 "
                     "million (~$175 million upfront), adding the synNotch and Throttle platforms.",
                reported_by=["A08"], acquirer=["Gilead"], involves=["KitePharma"], acquiredCompany=["CellDesignLabs"],
                relatesTo=["SynNotch", "Throttle"], dealValueUSD=567e6, llm=["T081", "T082", "T083"]),
    "E07": dict(type="ClinicalTrialResult", label="Long-term ZUMA-1 data for Yescarta (ASH 2017)", date="2017-12-10",
                desc="Minimum one-year follow-up after a single infusion: 42% of patients still responding, 40% in "
                     "complete remission.", reported_by=["A09"], involves=["KitePharma"], relatesTo=["Yescarta"],
                concernsTrial=["ZUMA1"], llm=["T096", "T097", "T098"]),
    "E08": dict(type="PartnershipEvent", label="Kite-Pfizer clinical collaboration on Yescarta plus utomilumab",
                date="2018-01-18", desc="Phase 1/2 study of Yescarta combined with Pfizer's utomilumab in refractory "
                                       "large B-cell lymphoma, sponsored by Kite.",
                reported_by=["A10"], partner=["KitePharma", "Pfizer"], relatesTo=["Yescarta", "Utomilumab"],
                llm=["T109", "T110", "T111", "T112", "T113"]),
    "E09": dict(type="PartnershipEvent", label="Kite-Sangamo collaboration on ZFN-engineered cell therapies",
                date="2018-02-22", desc="Worldwide collaboration using Sangamo's ZFN technology for next-generation "
                                       "ex vivo cell therapies; $150 million upfront, up to $3.01 billion in payments.",
                reported_by=["A11"], partner=["KitePharma", "Sangamo"], relatesTo=["ZFN"],
                llm=["T120", "T121", "T122", "T125"]),
    "E10": dict(type="AcquisitionEvent", label="Kite buys a Santa Monica facility from Astellas", date="2018-04-18",
                desc="Kite acquires a building in Santa Monica from Astellas Pharma for cell therapy research, "
                     "development and clinical manufacturing (no terms disclosed).",
                reported_by=["A12", "A13"], acquirer=["KitePharma"], involves=["Astellas"],
                llm=["T134", "T136", "T137", "T146", "T147"]),
    "E11": dict(type="Event", label="Kite leases a cell-therapy manufacturing site in the Netherlands",
                date="2018-05-15", desc="117,000 sq ft site in Hoofddorp to manufacture cell therapies (incl. axi-cel) "
                                       "for patients in Europe; 300+ jobs when fully operational in 2020.",
                reported_by=["A13"], involves=["KitePharma"], relatesTo=["Yescarta"], llm=["T144", "T145"]),
    "E12": dict(type="PartnershipEvent", label="Kite-NCI research collaboration (CRADA) on neoantigen cell therapies",
                date="2018-05-15", desc="New Cooperative Research and Development Agreement with the National Cancer "
                                       "Institute, supported by a leased site in Gaithersburg, Maryland.",
                reported_by=["A13"], partner=["KitePharma", "NCI"], llm=["T148"]),
    "E13": dict(type="ClinicalTrialResult", label="ZUMA-1 analyses for Yescarta at ASCO 2018", date="2018-06-04",
                desc="Response status (e.g. at three months) may predict progression-free survival; responses "
                     "consistent across prior lines of therapy.",
                reported_by=["A14"], involves=["KitePharma"], relatesTo=["Yescarta"], concernsTrial=["ZUMA1"],
                llm=["T163", "T166"]),
    "E14": dict(type="ClinicalTrialResult", label="ZUMA-3 analysis of KTE-C19 in ALL at ASCO 2018", date="2018-06-04",
                desc="Patients with relapsed/refractory ALL responded to KTE-C19 regardless of prior blinatumomab.",
                reported_by=["A14"], involves=["KitePharma"], relatesTo=["KTE_X19"], concernsTrial=["ZUMA3"],
                llm=["T164"]),
    "E15": dict(type="RegulatoryDecision", label="EMA CHMP positive opinion for Yescarta", date="2018-06-29",
                desc="CHMP recommends approval of Yescarta for r/r DLBCL and PMBCL after two or more lines of "
                     "therapy; the rival Novartis CAR-T therapy also wins a CHMP recommendation (headline).",
                reported_by=["A15"], involves=["KitePharma", "Novartis"], relatesTo=["Yescarta", "NovartisCART"],
                decidedBy=["EMA_CHMP"], llm=["T171", "T172", "T173"]),
    "E16": dict(type="PartnershipEvent", label="Kite-Gadeta collaboration on gamma delta TCR therapies",
                date="2018-07-19", desc="Strategic collaboration on gamma delta TCR therapies; Kite funds R&D, buys "
                                       "equity and holds an exclusive option to acquire Gadeta.",
                reported_by=["A16"], partner=["KitePharma", "Gadeta"], relatesTo=["TEGs"],
                llm=["T185", "T186", "T199"]),
    "E17": dict(type="RegulatoryDecision", label="European Commission grants marketing authorization for Yescarta",
                date="2018-08-27", desc="Approval for r/r DLBCL and PMBCL after two or more lines of systemic therapy "
                                       "in the 28 EU countries plus Norway, Iceland and Liechtenstein.",
                reported_by=["A17"], involves=["KitePharma"], relatesTo=["Yescarta"], decidedBy=["EuropeanCommission"],
                llm=["T203", "T204", "T205"]),
    "E18": dict(type="PartnershipEvent", label="Kite-HiFiBiO research collaboration on neoantigen-reactive TCRs",
                date="2018-10-02", desc="Research collaboration and license agreement; Kite holds an exclusive option "
                                       "to license HiFiBiO's platform for TCR-engineered T cell therapies.",
                reported_by=["A18"], partner=["KitePharma", "HiFiBiO"], relatesTo=["HiFiBiO_Platform"],
                llm=["T213", "T214", "T215", "T216"]),
    "E19": dict(type="ClinicalTrialResult", label="Two-year ZUMA-1 data for Yescarta (ASH 2018)", date="2018-12-02",
                desc="Minimum two-year follow-up (median 27.1 months): 39% of patients in ongoing response; published "
                     "in The Lancet Oncology.", reported_by=["A19"], involves=["KitePharma"], relatesTo=["Yescarta"],
                concernsTrial=["ZUMA1"], llm=["T228", "T229", "T230"]),
    "E20": dict(type="ClinicalTrialResult", label="Updated ZUMA-3 data for KTE-X19 in ALL (ASH 2018)",
                date="2018-12-03", desc="Median follow-up 15.1 months: 69% of evaluable patients (25/36) achieved "
                                       "complete remission (CR/CRi); Phase 2 portion now enrolling.",
                reported_by=["A20"], involves=["KitePharma"], relatesTo=["KTE_X19"], concernsTrial=["ZUMA3"],
                llm=["T240", "T242", "T246"]),
}
