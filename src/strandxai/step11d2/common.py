"""Shared parsing/IO for Step 11D.2. No analysis logic here."""
import gzip, csv, math

CFGS = ('A_B', 'A_scrB', 'scrA_B', 'scrA_scrB')
# 11D.2 notation: 11 = both intact, 10 = only A intact, 01 = only B intact, 00 = neither
CFG2CODE = {'A_B': '11', 'A_scrB': '10', 'scrA_B': '01', 'scrA_scrB': '00'}

# Assayed cell type -> the 3 biological replicate columns in the count matrix.
ASSAY = {
    'Colon':        ['Colon_1', 'Colon_2', 'Colon_3'],
    'GM12878':      ['GM_1', 'GM_2', 'GM_3'],
    'Keratinocyte': ['KCD6_1', 'KCD6_2', 'KCD6_3'],
    'Melanocyte':   ['MC_1', 'MC_2', 'MC_3'],
    'Melanoma':     ['COLO_1', 'COLO_2', 'COLO_3'],
    'cSCC':         ['A431_1', 'A431_2', 'A431_3'],
}
INPUT_COL = 'vocab_lib'

# The identifier's cell field names the SOURCE context the element was taken
# from; it is a different namespace from the assayed cell type above.
SOURCE2ASSAY = {
    'GDSD6': 'Keratinocyte', 'Colon': 'Colon', 'MM': 'Melanoma',
    'SCC': 'cSCC', 'GM12878': 'GM12878', 'Melanocytes': 'Melanocyte',
}


def parse_id(i):
    """'ARID5B::KLF5+GDSD6+1+A_B.1' -> dict, or None for a control row."""
    if '::' not in i:
        return None
    body, bc = i.rsplit('.', 1)
    parts = body.split('+')
    if len(parts) != 4:
        return None
    tf, cell, idx, cfg = parts
    if cfg not in CFG2CODE:
        return None
    return {'tf_pair': tf, 'source_cell': cell, 'instance': idx,
            'config': cfg, 'code': CFG2CODE[cfg], 'barcode': bc}


def load_matrix(path):
    """Return (sample_names, [(rowid, [float|None, ...]), ...]).

    An empty cell becomes None (missing); a literal 0 stays 0.0 (observed zero).
    These are different and are never conflated.
    """
    with gzip.open(path, 'rt') as fh:
        r = csv.reader(fh)
        hdr = next(r)
        samples = hdr[1:]
        rows = []
        for row in r:
            vals = []
            for v in row[1:]:
                v = v.strip()
                if v == '' or v.lower() in ('na', 'nan'):
                    vals.append(None)
                else:
                    f = float(v)
                    vals.append(None if math.isnan(f) else f)
            rows.append((row[0], vals))
    return samples, rows
