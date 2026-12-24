"""conductances.csv: the ten connections of Hoffmann et al. (2015), https://doi.org/10.1093/cercor/bhv039.

Each conductance is the sum of two components, w1 * f(t; r, d1) + w2 * exp(-t / d2) in nS, where f is a difference of exponentials
with peak 1. The time constants r, d1 and d2 (ms) and the peak conductance are in Table 2 of the article, the weights w1 and w2 (nS)
in the first table row blocks of Supplementary Table 1. Both files are free to download:
    article.xml      https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4816789/fullTextXML
    supplement.docx  supplementary data of the article in PubMed Central, PMC4816789
Usage: python3 conductances.py article.xml supplement.docx ../inputs/conductances.csv
"""

import csv, hashlib, sys, zipfile
import xml.etree.ElementTree as ET

SUPPLEMENT = (
    "bd3c12e3bc274666b666ae525d72ec57911902cd3a87637201b65bafbd76c33a"  # SHA-256 of the file that we used
)


def table2(path):
    """Connection -> peak conductance (nS), r, d1, d2 (ms)."""
    for t in ET.parse(path).iter("table-wrap"):
        if t.findtext("label") == "Table 2":
            rows = [["".join(c.itertext()).strip() for c in row] for row in t.iter("tr")]
            return {r[0]: [float(v) for v in r[1:5]] for r in rows if r[0][:4].isdigit()}


def weights(path):
    """Connection -> w1, w2 (nS), from the second table of the document."""
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SUPPLEMENT:
            print(
                "Note: the supplement differs from the file that we used. Check the result against the printed table."
            )
    doc = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    text = lambda c: "".join(w.text or "" for w in c.iter() if w.tag.endswith("}t"))
    table = list(doc.iterfind(".//{*}tbl"))[1]
    rows = [[text(c) for c in r.findall("{*}tc")] for r in table.findall("{*}tr")]
    return {r[0]: (float(r[2]), float(r[3])) for r in rows if r[0].endswith(("A", "B"))}


if __name__ == "__main__":
    kinetics, w = table2(sys.argv[1]), weights(sys.argv[2])
    assert len(w) == 10 and set(w) == set(kinetics)
    for k in w:
        assert (
            abs(sum(w[k]) - kinetics[k][0]) < 0.025
        ), k  # the weights add up to the peak conductance, apart from rounding
    with open(sys.argv[3], "w", newline="") as f:
        out = csv.writer(f)
        out.writerow("key r d1 d2 w1 w2".split())
        out.writerows([k, *kinetics[k][1:], *w[k]] for k in w)
