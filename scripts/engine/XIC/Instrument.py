"""Read mzML header metadata without decoding the (potentially large) spectra."""
from xml.etree import ElementTree
import logging


def instrument_terms(path):
    groups, instruments = {}, []
    # Stop before binary arrays. Referenceable param groups are in the header.
    with open(path, "rb") as stream:
        for event, element in ElementTree.iterparse(stream, events=("start", "end")):
            tag = element.tag.rsplit("}", 1)[-1]
            if event == "start" and tag in ("spectrumList", "chromatogramList"):
                break
            if event != "end":
                continue
            if tag == "referenceableParamGroup":
                groups[element.get("id")] = [dict(item.attrib) for item in element
                    if item.tag.rsplit("}", 1)[-1] in ("cvParam", "userParam")]
            elif tag == "instrumentConfiguration":
                instruments.append(element)
    terms = []
    for instrument in instruments:
        for item in instrument.iter():
            tag = item.tag.rsplit("}", 1)[-1]
            if tag in ("cvParam", "userParam"):
                terms.append(dict(item.attrib))
            elif tag == "referenceableParamGroupRef":
                terms.extend(groups.get(item.get("ref"), []))
    return terms


def resolve_ms1_pairing(path, requested="auto"):
    if requested not in ("auto", "none", "previous"):
        raise ValueError("XIC Parameter.ms1_pairing must be auto, none or previous")
    if requested != "auto":
        return requested, {"selection": "config", "instrument_terms": []}
    terms = instrument_terms(path)
    if not terms or not any(term.get('name') for term in terms):
        raise ValueError(f"No instrument metadata in {path}; set XIC Parameter.ms1_pairing to previous (Astral) or none")
    astral = any("astral" in (term.get("name", "") + " " + term.get("value", "")).lower() for term in terms)
    unknown = any('unknown' in term.get('value', '').lower()
                  and 'instrument' in term.get('name', '').lower() for term in terms)
    if unknown and not astral:
        raise ValueError(f"Unknown instrument model in {path}; set XIC Parameter.ms1_pairing explicitly to previous (Astral) or none")
    mode = "previous" if astral else "none"
    logging.info("mzML instrument metadata: %s; ms1_pairing=%s", [term.get('name') for term in terms], mode)
    return mode, {"selection": "mzml_header", "instrument_terms": terms}
