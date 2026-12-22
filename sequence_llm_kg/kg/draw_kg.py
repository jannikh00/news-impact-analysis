"""Figures: ontology diagram, knowledge-graph overview, multi-hop path of question 3.

Outputs (outputs/figures/):
    ontology_diagram.png   classes (the five required ones emphasized) and object properties
    kg_overview.png        all news, events, market impacts and entities of the KG in columns
                           (publishers omitted for readability; they are in knowledge_graph.ttl)
    kg_multihop_q3.png     the path GraphRAG traverses for question 3

Drawn with networkx and matplotlib defaults. The ontology diagram's edges are read from
kg/ontology.py (OBJECT_PROPERTIES); the overview is read from kg/knowledge_graph.ttl; the
multi-hop figure from outputs/qa_runs/graphrag_q3.json.

Usage:  python kg/draw_kg.py
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from rdflib import RDF, RDFS, Graph  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import FIG_DIR, KG_DIR, QA_DIR  # noqa: E402
from kg.ontology import EVENT_SUBCLASSES, FIN, KG, OBJECT_PROPERTIES  # noqa: E402

plt.style.use("default")
REQUIRED = ["FinancialNews", "Event", "Company", "ProductOrService", "MarketImpact"]


def draw_boxes(G, pos, ax, colors, font_size=9, edge_labels=None, edge_font=8):
    """Directed networkx graph with text-box nodes; arrows are clipped to the box borders."""
    boxes = {n: ax.text(x, y, G.nodes[n].get("label", n), ha="center", va="center", fontsize=font_size, zorder=3,
                        bbox=dict(boxstyle="round,pad=0.4", fc=colors[n], ec="black", lw=0.8))
             for n, (x, y) in pos.items()}
    for u, v in G.edges:
        ax.annotate("", xy=pos[v], xytext=pos[u], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color="gray", lw=1.2, mutation_scale=15, shrinkA=2, shrinkB=2,
                                    patchA=boxes[u].get_bbox_patch(), patchB=boxes[v].get_bbox_patch()))
    for (u, v), text in (edge_labels or {}).items():
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, text, ha="center", va="center", fontsize=edge_font, zorder=2,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.axis("off")


def ontology_diagram():
    """Classes and object properties of kg/ontology.py (event subclasses folded into Event)."""
    fold = {c: "Event" for c in EVENT_SUBCLASSES}
    fold["Organization"] = "Company"  # range Company | Regulator | ResearchInstitution, drawn at Company
    labels, loops = defaultdict(list), defaultdict(list)
    for prop, (dom, rng, _) in OBJECT_PROPERTIES.items():
        for d in (["FinancialNews", "Event"] if dom is None else [fold.get(dom, dom)]):
            r = fold.get(rng, rng)
            (loops[d] if d == r else labels[(d, r)]).append(prop)
    labels[("Company", "ResearchInstitution")].append("partnersWith")
    pos = {"FinancialNews": (0, 2), "Publisher": (0, 0), "MarketImpact": (2.6, 4), "Event": (2.6, 2),
           "Regulator": (2.6, 0), "Company": (5.2, 4), "ProductOrService": (5.2, 2), "ClinicalTrial": (5.2, 0),
           "Disease": (7.8, 2), "ResearchInstitution": (7.8, 4)}
    G = nx.DiGraph()
    for n in pos:
        G.add_node(n, label=n + (f"\n(self: {', '.join(loops[n])})" if loops[n] else ""))
    G.add_edges_from(labels)
    colors = {n: "lightblue" if n in REQUIRED else "whitesmoke" for n in pos}
    fig, ax = plt.subplots(figsize=(14, 8))
    draw_boxes(G, pos, ax, colors, edge_labels={e: "\n".join(v) for e, v in labels.items()})
    ax.set_xlim(-1, 8.8)
    ax.set_ylim(-0.6, 4.6)
    ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=12, mfc="lightblue", mec="black",
                              label="required class"),
                       Line2D([], [], marker="s", ls="", ms=12, mfc="whitesmoke", mec="black",
                              label="additional class")], loc="lower right")
    ax.set_title("Ontology (kg/ontology.ttl): classes and object properties")
    fig.text(0.01, 0.01, "Event subclasses: " + ", ".join(EVENT_SUBCLASSES) + ".  Ranges typed Organization "
             "(Company, Regulator, ResearchInstitution) are drawn at Company.", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ontology_diagram.png", dpi=150)
    plt.close(fig)


def lbl(g, n):
    return str(next(g.objects(n, RDFS.label), n)).split(" (")[0]


def kg_overview():
    g = Graph().parse(KG_DIR / "ontology.ttl").parse(KG_DIR / "knowledge_graph.ttl")
    cls_of = {s: str(o).replace(str(FIN), "") for s, o in g.subject_objects(RDF.type) if str(s).startswith(str(KG))}
    group = {}
    for n, c in cls_of.items():
        if re.fullmatch(r"E\d{2}", str(n).rsplit("/", 1)[-1]):
            group[n] = "Event"
        elif c in ("Company", "ResearchInstitution"):
            group[n] = "Company / institution"
        elif c in ("FinancialNews", "MarketImpact", "Regulator", "ProductOrService", "ClinicalTrial", "Disease"):
            group[n] = c
    G = nx.DiGraph()
    for s, p, o in g:
        if s in group and o in group and str(p).startswith(str(FIN)):
            G.add_edge(s, o)
    groups = ["FinancialNews", "Event", "MarketImpact", "Company / institution", "Regulator", "ProductOrService",
              "ClinicalTrial", "Disease"]
    color = {grp: f"C{i}" for i, grp in enumerate(groups)}

    def short(n):
        if group[n] == "FinancialNews":
            return f"{str(n).rsplit('_', 1)[-1]} {lbl(g, n)[:34]}"
        if group[n] == "Event":
            return f"{str(n).rsplit('/', 1)[-1]} {lbl(g, n)[:34]}"
        if group[n] == "MarketImpact":
            return f"{next(g.objects(n, FIN.tradingDate))}  IIS {int(next(g.objects(n, FIN.iisScore))):+d}"
        return lbl(g, n)[:22]

    columns = [["FinancialNews"], ["Event"], ["MarketImpact"], ["Company / institution", "Regulator"],
               ["ProductOrService", "ClinicalTrial", "Disease"]]
    pos = {}
    for x, col in enumerate(columns):
        nodes = [n for grp in col for n in sorted((m for m in G.nodes if group[m] == grp), key=short)]
        for i, n in enumerate(nodes):
            pos[n] = (x, 1 - i / max(len(nodes) - 1, 1))
    fig, ax = plt.subplots(figsize=(18, 13))
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowsize=7, edge_color="lightgray", width=0.8,
                           node_size=60)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=60, node_color=[color[group[n]] for n in G.nodes])
    for n, (x, y) in pos.items():
        ax.text(x + 0.03, y, short(n), fontsize=8, va="center", ha="left",
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    for x, title in enumerate(["FinancialNews", "Event", "MarketImpact (GILD IIS)", "Companies, institute, regulators",
                               "Products, trials, diseases"]):
        ax.text(x, 1.04, title, fontsize=10, fontweight="bold", ha="left")
    ax.set_xlim(-0.1, 4.75)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=color[grp], label=grp) for grp in groups],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=8)
    ax.set_title(f"Knowledge graph (kg/knowledge_graph.ttl): {G.number_of_nodes()} nodes, "
                 f"{G.number_of_edges()} relations (publishers not drawn)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kg_overview.png", dpi=150)
    plt.close(fig)


def multihop_q3():
    q = json.loads((QA_DIR / "graphrag_q3.json").read_text())
    r = q["rows"][0]
    nodes = {"news": ((0, 1), "News A06\nFDA approval article"),
             "event": ((3, 1), "E05\nFDA approves Yescarta"),
             "product": ((6, 1), "Yescarta"),
             "dev": ((9, 1), r["developerLabel"]),
             "acq": ((9, -1), "E01\nGilead agrees to\nacquire Kite"),
             "acquirer": ((12, -1), r["acquirerLabel"]),
             "mi1": ((3, -1), f"GILD {r['day1']}\nIIS {int(r['iis1']):+d}, CAR {100 * float(r['car1']):+.2f}%"),
             "mi2": ((6, -1), f"GILD {r['day2']}\nIIS {int(r['iis2']):+d}, CAR {100 * float(r['car2']):+.2f}%")}
    hops = {("news", "event"): "1 reports", ("event", "product"): "2 relatesTo", ("dev", "product"): "3 develops",
            ("acq", "dev"): "4 acquiredCompany", ("acq", "acquirer"): "5 acquirer",
            ("event", "mi1"): "6 isAssociatedWith", ("acq", "mi2"): "7 isAssociatedWith"}
    G = nx.DiGraph()
    for k, (_, text) in nodes.items():
        G.add_node(k, label=text)
    G.add_edges_from(hops)
    pos = {k: xy for k, (xy, _) in nodes.items()}
    colors = {k: "lightyellow" if k.startswith("mi") else "lightblue" for k in nodes}
    fig, ax = plt.subplots(figsize=(14, 4.8))
    draw_boxes(G, pos, ax, colors, edge_labels=hops)
    ax.set_xlim(-1.5, 13.5)
    ax.set_ylim(-1.8, 1.8)
    ax.set_title("GraphRAG question 3: multi-hop path (SPARQL template news_event_product_developer_acquirer_impact)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kg_multihop_q3.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ontology_diagram()
    kg_overview()
    multihop_q3()
    print("wrote outputs/figures/ontology_diagram.png, kg_overview.png, kg_multihop_q3.png")
