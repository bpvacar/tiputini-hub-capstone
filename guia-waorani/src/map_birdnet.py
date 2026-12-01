#!/usr/bin/env python3
"""Map each numbered species of the guide to a BirdNET V2.4 label.

Order of attempts: common name as written (normalized), scientific name in the
file names, then ALIASES, a hand table for names that changed after 2013-14
(splits, renamed genera, "Amazon" -> "Parrot") or are misspelled. An alias names
the BirdNET scientific name; it is checked against the label file.

Splits are resolved to the taxon of eastern Ecuador, north of the Amazon:
Lineated Woodcreeper -> Duida Woodcreeper, Blue-black Grosbeak -> Amazonian
Grosbeak, Scale-backed Antbird -> Common Scale-backed Antbird.

Usage: python src/map_birdnet.py <inventory.csv> <BirdNET_Labels.txt> mapping.csv
"""
import csv
import re
import sys

ALIASES = {
    11: "Pipile cumanensis", 13: "Ortalis guttata", 17: "Cephalopterus ornatus",
    20: "Cacicus oseryi", 31: "Amazona farinosa", 32: "Amazona amazonica",
    33: "Amazona ochrocephala", 43: "Forpus xanthopterygius", 74: "Cotinga cayana",
    77: "Trogon ramonianus", 83: "Heliodoxa schreibersii", 84: "Campylopterus villaviscensio",
    89: "Discosura popelairii", 91: "Heliomaster furcifer", 94: "Eutoxeres condamini",
    101: "Chionomesa lactea", 102: "Lophornis stictolophus", 103: "Lophornis delattrei",
    104: "Lophornis chalybeus", 105: "Discosura langsdorffi", 106: "Calliphlox mitchellii",
    110: "Heliodoxa aurescens", 112: "Taphrospilus hypostictus", 124: "Tangara callophrys",
    128: "Tangara xanthogastra", 149: "Coccycua lansbergi", 157: "Sporophila angolensis",
    172: "Leistes militaris", 174: "Saltator coerulescens", 182: "Geotrygon saphirina",
    202: "Phyllomyias zeledoni", 234: "Picumnus castelnau", 254: "Nyctidromus albicollis",
    257: "Chordeiles rupestris", 308: "Chaetura egregia", 309: "Cypseloides cryptus",
    310: "Cypseloides lemosi", 315: "Panyptila cayennensis", 316: "Tachornis squamata",
    318: "Pilherodius pileatus", 327: "Agamia agami", 344: "Nannopterum brasilianum",
    352: "Vanellus cayanus", 370: "Aramides cajaneus", 371: "Aramides calopterus",
    392: "Anabazenops dorsalis", 398: "Automolus subulatus", 413: "Hypocnemis peruviana",
    416: "Willisornis poecilinotus", 438: "Sciaphylax castanea", 445: "Laniisoma buckleyi",
    450: "Cacicus latirostris", 456: "Poecilotriccus capitalis", 464: "Cyanoloxia rothschildii",
    481: "Neopipo cinnamomea", 482: "Dendrexetastes rufigula", 494: "Cacicus sclateri",
    505: "Tolmomyias poliocephalus", 517: "Lepidocolaptes duidae", 533: "Tolmomyias viridiceps",
    536: "Heterocercus aurantiivertex", 546: "Cotinga maynana", 548: "Porphyrolaema porphyrolaema",
    553: "Myrmotherula sunensis", 561: "Riparia riparia", 572: "Microcerculus marginatus",
    578: "Epinecrophylla haematonota", 580: "Nystalus obamai", 594: "Dacnis albiventris",
    598: "Attila bolivianus", 603: "Euphonia chrysopasta", 612: "Epinecrophylla fjeldsaai",
    618: "Tolmomyias assimilis", 488: "Microcerculus marginatus",
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


inv, labels_txt, out = sys.argv[1:4]
labels = [l.strip() for l in open(labels_txt) if l.strip()]
by_common = {norm(l.split("_", 1)[1]): l for l in labels}
by_sci = {l.split("_", 1)[0]: l for l in labels}

rows, missing_alias = [], []
for r in csv.DictReader(open(inv)):
    n = int(r["number"])
    label, how = None, "none"
    if n in ALIASES:
        label, how = by_sci.get(ALIASES[n]), "alias"
        if label is None:
            missing_alias.append((n, ALIASES[n]))
    if label is None and norm(r["common_name"]) in by_common:
        label, how = by_common[norm(r["common_name"])], "common"
    if label is None and r["scientific_name_in_filenames"] in by_sci:
        label, how = by_sci[r["scientific_name_in_filenames"]], "scientific"
    rows.append({"number": n, "common_name": r["common_name"],
                 "birdnet_label": label or "", "match": how if label else "none"})

with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
mapped = {r["birdnet_label"] for r in rows if r["birdnet_label"]}
print(f"{len(rows)} numbers -> {len(mapped)} BirdNET labels; "
      f"{sum(r['match'] == 'none' for r in rows)} unmapped")
print("aliases not in BirdNET:", missing_alias)
print("unmapped:", [r["common_name"] for r in rows if r["match"] == "none"])
